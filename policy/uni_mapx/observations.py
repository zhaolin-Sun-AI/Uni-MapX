"""Read-only historical measurements with calibrated camera and acquisition time."""

from __future__ import annotations

import cv2
import numpy as np

from .overlay_renderer import render_annotated_objects

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def camera(ctrl, cam, step):
    cam = ctrl._normalize_cam_name(cam)
    step = int(step)
    snapshot = ctrl._step_robot_snapshots.get(step)
    image = ctrl.ledger.step_paths.get(step, {}).get(cam)
    if snapshot is None or not image or step > ctrl.bridge.step_count:
        raise ValueError(f"No saved {cam} at step {step}. Query views() for available frames.")
    obs = {"state": {a + "_arm_joint_state": x["q"] for a, x in snapshot.items()}}
    K, T = ctrl.cal.get_camera_matrices(cam, obs)
    return dict(
        cam=cam, step=step, image_path=image, K=K, T_world_cv=T, epoch=ctrl.frame_history.epoch_of(step)
    )


def read(ctrl, cam, step):
    view = camera(ctrl, cam, step)
    image = cv2.imread(str(view["image_path"]))
    if image is None:
        raise FileNotFoundError(view["image_path"])
    return image[:, :, ::-1].copy()


def views(
    ctrl, focus=None, cam="auto", radius_m=0.04, since_step=0, limit=5, show=False, *, exact_step=None
):
    """Rank the best saved views by projected visibility and scale, per scene epoch.

    Only the robot's occlusion is predicted. Other objects, lighting and actual
    visibility are left for the user of the returned photographs to assess.
    """
    now = ctrl.bridge.step_count
    if now not in ctrl.ledger.step_paths:
        ctrl._record_obs(ctrl.latest_obs(), save_disk=True)
    current_epoch = ctrl.frame_history.epoch_of(now)
    cameras = CAMERAS if cam == "auto" else (ctrl._normalize_cam_name(cam),)
    center = None if focus is None else np.array(focus, float).reshape(3)
    if radius_m <= 0 or limit < 1:
        raise ValueError("radius_m and limit must be positive")
    # Repeated queries often evaluate the same robot poses. Cache small masks.
    cache = ctrl.__dict__.setdefault("_view_masks", {})
    rows = []
    for step in sorted(ctrl.ledger.step_paths, reverse=True):
        if exact_step is not None and step != exact_step:
            continue
        if step < since_step or step > now or step not in ctrl._step_robot_snapshots:
            continue
        for name in cameras:
            if name not in ctrl.ledger.step_paths[step]:
                continue
            frame = camera(ctrl, name, step)
            K, T = frame["K"], frame["T_world_cv"]
            if center is None:
                u, v, z = 319.5, 239.5, 0.65
                x0, y0, x1, y1 = 0, 0, 640, 480
                size = 1.0
            else:
                p = (center - T[:3, 3]) @ T[:3, :3]
                if p[2] <= 0.02:
                    continue
                u, v = (K @ p)[:2] / p[2] - 0.5
                z = p[2]
                if not (0 <= u < 640 and 0 <= v < 480):
                    continue
                size = max(3.0, K[0, 0] * radius_m / z)
                x0, y0, x1, y1 = np.rint([u - size, v - size, u + size, v + size]).astype(int)
            area = (x1 - x0) * (y1 - y0)
            x0, y0, x1, y1 = map(int, (max(0, x0), max(0, y0), min(640, x1), min(480, y1)))
            key = (step, name)
            if key not in cache:
                if len(cache) >= 768:
                    cache.pop(next(iter(cache)))
                Ksmall = K.copy()
                Ksmall[:2] *= 0.25
                cache[key] = ctrl._robot_self_mask_in_view(
                    Ksmall, T, (120, 160), ctrl.latest_obs(), step_idx=step, dilate_px=1, all_links=True
                )
            mask = cache[key]
            patch = mask[y0 // 4 : (y1 + 3) // 4, x0 // 4 : (x1 + 3) // 4]
            visible = float(1 - patch.mean()) * ((x1 - x0) * (y1 - y0) / area)
            center_visible = not bool(mask[int(v) // 4, int(u) // 4])
            same = frame["epoch"] == current_epoch
            # There is no inferred change of pose across contact. Prefer recent,
            # unoccluded views, retain old ones as priors when all current views fail.
            score = visible * (1.0 if center_visible else 0.28) * min(2.0, np.sqrt(size / 24))
            score *= 1.0 if same else 0.65
            rows.append(
                (
                    score,
                    step,
                    T,
                    dict(
                        cam=name,
                        step=step,
                        epoch=frame["epoch"],
                        current_epoch=same,
                        historical=step != now,
                        center_visible=center_visible,
                        visible_fraction=round(visible, 3),
                        roi_xyxy=[x0, y0, x1, y1],
                        uv=np.round([u, v], 1).tolist(),
                        mm_per_pixel=None if center is None else round(float(1000 * z / K[0, 0]), 3),
                    ),
                )
            )
    selected = []
    for score, step, T, info in sorted(rows, key=lambda x: (x[0], x[1]), reverse=True):
        if any(
            info["epoch"] == other["epoch"]
            and info["cam"] == other["cam"]
            and np.linalg.norm(T[:3, 3] - Q[:3, 3]) < 0.02
            and np.linalg.norm(T[:3, :3] - Q[:3, :3]) < 0.15
            and abs(info["visible_fraction"] - other["visible_fraction"]) < 0.15
            for Q, other in selected
        ):
            continue
        selected.append((T, info))
        if show:
            ctrl.load_crop(step, info["cam"], info["roi_xyxy"], zoom=1.0 if center is None else 2.0)
        if len(selected) >= min(int(limit), 20):
            break
    return [row for _, row in selected]


def historical_locate(ctrl, prompt, frame, box_xyxy, points, mode, threshold, table_z, annotate):
    """Use the saved sensor model and same-epoch stereo. Do not modify the live map or beliefs."""
    step, cam = frame["step"], frame["cam"]
    ref = camera(ctrl, cam, step)
    partners = ctrl.frame_history.select_stereo_sources(
        cam,
        ref["T_world_cv"],
        ref_step=step,
        approx_depth_m=0.65 if cam == "cam_head" else 0.22,
        max_srcs=3,
    )
    result = ctrl.perception.stereo_locate(
        ref=ref,
        srcs=partners,
        prompt=prompt,
        box_xyxy=box_xyxy,
        points=points,
        mode=mode,
        threshold=float(threshold),
        save_npz_path=None,
        plane_z=table_z,
    )
    objects = result.get("objects", [])
    for i, item in enumerate(objects):
        item.pop("mask_bits", None)
        item["obj_id"] = f"prior_{step}_{cam}_{i}"
        item["center_xyz_m"] = item["center_m"]
        item["measured_step"] = step
        item["historical"] = True
        item["cloud"] = dict(source="none", num_points=0)
    image = None
    if objects and annotate:
        image = str(ctrl.ledger.crops_dir / f"prior_{step}_{cam}_{len(ctrl.pending_images)}.png")
        render_annotated_objects(read(ctrl, cam, step), objects, out_path=image)
        ctrl.pending_images.append(image)
    return dict(
        prompt=prompt,
        cam=cam,
        measured_step=step,
        view=frame,
        historical=True,
        objects=objects,
        count=len(objects),
        annotated_image=image,
        stereo_info=result.get("stereo_info", {}),
        note="Historical evidence only. IDs are not live tracks. Verify the feature is unchanged before acting.",
    )

"""Fast (<15 ms CPU) Dual-View 3D Gripper Crossbar, Approach Axis & Crop Preview Renderer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import Step0Calibrator
from .kinematics_gjk import build_work_flange_pose


def _draw_segment(img: np.ndarray, p0, p1, color_rgb: Tuple[int, int, int], thickness: int = 2) -> None:
    if p0 is None or p1 is None:
        return
    cv2.line(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), color_rgb, thickness, cv2.LINE_AA)


def _draw_arrow(img: np.ndarray, p0, p1, color_rgb: Tuple[int, int, int], thickness: int = 2) -> None:
    if p0 is None or p1 is None:
        return
    cv2.arrowedLine(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), color_rgb, thickness, cv2.LINE_AA, tipLength=0.28)


def render_pose_preview(
    cal: Step0Calibrator,
    obs: dict,
    target_tcp: Sequence[float],
    pitch_down_deg: float = 60.0,
    yaw_deg: float = 90.0,
    roll_deg: float = 0.0,
    jaw_width_m: float = 0.060,
    arm: str = "left",
    polarity_vec_xy: Optional[Sequence[float]] = None,
    out_path: Optional[str] = None,
) -> np.ndarray:
    """Render side-by-side cam_head + cam_<arm>_wrist 3D gripper crossbar overlay in <15ms CPU."""
    p_tcp = np.asarray(target_tcp, dtype=np.float64).reshape(3)
    _, R_f = build_work_flange_pose(p_tcp, pitch_down_deg=pitch_down_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
    ax = R_f[:, 0]  # approach forward (+X)
    ay = R_f[:, 1]  # jaw opening axis (+Y)

    half_w = 0.5 * max(0.012, float(jaw_width_m))
    p_jaw_l = p_tcp + ay * half_w
    p_jaw_r = p_tcp - ay * half_w
    p_back = p_tcp - ax * 0.065
    p_tip_l = p_jaw_l + ax * 0.012
    p_tip_r = p_jaw_r + ax * 0.012
    p_base_l = p_jaw_l - ax * 0.035
    p_base_r = p_jaw_r - ax * 0.035

    wrist_cam = f"cam_{arm}_wrist"
    panels: List[np.ndarray] = []
    for cam in ("cam_head", wrist_cam):
        rgb = np.asarray(obs["vision"][cam]["color"], dtype=np.uint8).copy()
        proj = lambda pt: cal.project_world_to_pixel(pt, cam, obs)

        uv_c = proj(p_tcp)
        uv_bk = proj(p_back)
        uv_jl, uv_jr = proj(p_jaw_l), proj(p_jaw_r)
        uv_tl, uv_tr = proj(p_tip_l), proj(p_tip_r)
        uv_bl, uv_br = proj(p_base_l), proj(p_base_r)

        # Approach shaft (cyan), jaw crossbar (lime), finger tips (yellow)
        _draw_arrow(rgb, uv_bk, uv_c, (0, 220, 255), 2)
        _draw_segment(rgb, uv_jl, uv_jr, (0, 255, 80), 3)
        _draw_segment(rgb, uv_bl, uv_tl, (255, 230, 0), 2)
        _draw_segment(rgb, uv_br, uv_tr, (255, 230, 0), 2)

        if uv_c is not None:
            cv2.circle(rgb, (int(round(uv_c[0])), int(round(uv_c[1]))), 5, (255, 40, 40), -1)

        if polarity_vec_xy is not None:
            pv = np.array([float(polarity_vec_xy[0]), float(polarity_vec_xy[1]), 0.0], dtype=np.float64)
            n = float(np.linalg.norm(pv))
            if n > 1e-6:
                uv_pol = proj(p_tcp + (pv / n) * 0.045)
                _draw_arrow(rgb, uv_c, uv_pol, (255, 80, 255), 2)

        label = f"{cam} | tcp=[{p_tcp[0]:.3f},{p_tcp[1]:.3f},{p_tcp[2]:.3f}] p={pitch_down_deg:.0f} y={yaw_deg:.0f}"
        cv2.rectangle(rgb, (0, 0), (rgb.shape[1], 24), (20, 20, 20), -1)
        cv2.putText(rgb, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(rgb)

    canvas = np.concatenate(panels, axis=1)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return canvas


def render_annotated_objects(
    rgb: np.ndarray,
    objects: List[Dict],
    out_path: Optional[str] = None,
) -> np.ndarray:
    """Draw detected 2D bounding boxes, IDs, and 3D coordinates onto an RGB frame."""
    vis = rgb.copy()
    colors = [(0, 255, 80), (0, 200, 255), (255, 180, 0), (255, 80, 200), (120, 255, 200)]
    for i, obj in enumerate(objects):
        col = colors[i % len(colors)]
        box = obj.get("box_xyxy")
        if box:
            x0, y0, x1, y1 = [int(v) for v in box]
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
            obb = obj.get("obb_3d")
            tag = f"#{i} s={obj.get('score', 0):.2f}"
            if obb:
                c = obb["center_m"]
                tag += f" [{c[0]:.3f},{c[1]:.3f},{c[2]:.3f}]"
            cv2.putText(vis, tag, (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return vis


def crop_and_zoom(
    rgb: np.ndarray,
    box_xyxy: Sequence[float],
    zoom: float = 3.0,
    pad_frac: float = 0.25,
    out_path: Optional[str] = None,
) -> np.ndarray:
    """Crop an ROI with margin and upscale for close visual inspection."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    m = pad_frac * max(x1 - x0, y1 - y0) + 12.0
    ix0, iy0 = int(max(0, math.floor(x0 - m))), int(max(0, math.floor(y0 - m)))
    ix1, iy1 = int(min(W, math.ceil(x1 + m))), int(min(H, math.ceil(y1 + m)))
    patch = rgb[iy0:iy1, ix0:ix1]
    if patch.size == 0:
        patch = rgb
    nh = max(64, min(640, int(round(patch.shape[0] * zoom))))
    nw = max(64, min(640, int(round(patch.shape[1] * zoom))))
    zoomed = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_CUBIC)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path, cv2.cvtColor(zoomed, cv2.COLOR_RGB2BGR))
    return zoomed


def metric_views(points, rgb, steps, center, span_m, marks, voxel_m):
    """Orthographic projections of observed surfaces in one world-aligned cube.

    A discrete depth buffer keeps the nearest sample. A point covers up to
    its own voxel footprint; do not connect points across holes. Crosses are
    supplied hypotheses displayed through surfaces, never inferred matches.
    """
    size = 400
    margin = 53
    scale = (size-1) / span_m
    background = (24, 29, 37)
    text = (225, 232, 239)
    ink = (255, 189, 67)
    panels = []
    for title, a, b, d, sign in (("Top",0,1,2,1), ("Front",0,2,1,-1), ("Side",1,2,0,1)):
        def pixels(positions):
            return np.rint(((positions[:, [a,b]]-center[[a,b]]) * [1,-1]
                            + span_m/2)*scale).astype(int)

        uv = pixels(points).clip(0,size-1)
        # Render back to front, breaking depth ties with the latest observation.
        order = np.lexsort((steps, sign*points[:,d]))
        buf = np.full((size,size), -1, np.int32)
        np.maximum.at(buf, (uv[order,1],uv[order,0]), np.arange(len(order),dtype=np.int32))
        radius = min(2, int(scale*voxel_m/2))
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1,)*2)
            buf = cv2.dilate(buf.astype(np.float32), kernel).astype(np.int32)
        panel = np.full((size+92, size+82, 3), background, np.uint8)
        view = panel[margin:margin+size,margin:margin+size]
        known = buf >= 0
        view[known] = rgb[order[buf[known]]]
        label = f"{title}     {'XYZ'[a]} right   {'XYZ'[b]} up     mm"
        cv2.putText(panel,label,(margin,26),cv2.FONT_HERSHEY_SIMPLEX,.57,text,1,cv2.LINE_AA)
        for i in range(5):
            u = round((size-1)*i/4)
            x = round(1000*(center[a]+span_m*(i/4-.5)))
            y = round(1000*(center[b]-span_m*(i/4-.5)))
            for j in range(0,size,10):
                cv2.line(view,(u,j),(u,j+1),(100,116,137),1)
                cv2.line(view,(j,u),(j+1,u),(100,116,137),1)
            cv2.putText(panel,str(x),(margin+u-16,margin+size+22),cv2.FONT_HERSHEY_SIMPLEX,.47,text,1,cv2.LINE_AA)
            cv2.putText(panel,str(y),(4,margin+u+5),cv2.FONT_HERSHEY_SIMPLEX,.47,text,1,cv2.LINE_AA)
        for index,(u,v) in enumerate(pixels(marks)):
            for color,width in [((0,0,0),3),(ink,1)]:
                cv2.drawMarker(view,(u,v),color,cv2.MARKER_CROSS,19,width)
                cv2.putText(view,str(index),(u+6,v-5),cv2.FONT_HERSHEY_SIMPLEX,.55,color,width,cv2.LINE_AA)
        panels.append(panel)
    sheet = np.hstack(panels)
    bar = np.full((36,sheet.shape[1],3),background,np.uint8)
    caption = (f"Stereo map   |   observed steps {steps.min()}..{steps.max()}   |   "
               "blank = unknown   |   numbered marks = proposed points   |   grid in world mm")
    cv2.putText(bar, caption, (16,23), cv2.FONT_HERSHEY_SIMPLEX,.56,ink,1,cv2.LINE_AA)
    return np.vstack([bar,sheet])


def plan_preview(ctrl, segments, conflict=None):
    """Project the compiled path onto live RGB and an orthographic x-z map.

    Colours are consistent across panes. The wrist roll and the extent of a
    known payload can be inspected at a few instants without hiding the path.
    """
    from .swept import poses, body_set, world_vertices

    head = ctrl.get_rgb("cam_head")
    front = np.full_like(head, [26, 35, 49])
    K, T = ctrl.cal.get_camera_matrices("cam_head")

    def uv(points, view):
        if view is head:
            w = (points - T[:3, 3]) @ T[:3, :3]
            pixels = (w @ K.T)[:, :2] / np.maximum(w[:, 2:], 0.05) - 0.5
        else:
            pixels = points[:, [0, 2]] * [620, -620] + [320, 912]
        return np.clip(pixels, -5000, 5000).round().astype(np.int32)

    pts, rgb, _, _, _ = ctrl.scene_model.export_arrays(above_table_mm=2.0)
    coords = uv(pts, front)
    ok = ((coords >= 0) & (coords < [640, 480])).all(axis=1)
    x, y = coords[ok].T
    front[y, x] = rgb[ok]
    for z in np.arange(0.8, 1.41, 0.1):
        y = int(round(912 - 620 * z))
        cv2.line(front, (30, y), (640, y), (55, 70, 81), 1)
        cv2.putText(front, f"{z:.1f}", (2, y + 4), 0, 0.4, (210, 210, 210), 1, cv2.LINE_AA)
    for view in (head, front):
        for n, cmd in enumerate(segments):
            a, state = cmd.arm, cmd.original
            path = [cmd.start, *cmd.path]
            color = (79, 238, 214) if a == "left" else (255, 176, 67)
            points = np.array([ctrl.cal.get_tcp_T_world(a, q)[:3, 3] for q in path])
            samples = uv(points, view)
            cv2.polylines(view, [samples], False, (3, 10, 20), 4, cv2.LINE_AA)
            cv2.polylines(view, [samples], False, color, 2, cv2.LINE_AA)
            bodies = body_set(ctrl, state.payload.get(a))
            for i in sorted({len(path) // 2, len(path) - 1}):
                transforms = poses(ctrl, a, path[i], state.gap[a])
                for k, ink in [("link7", color), ("link8", color), ("payload", (242, 104, 215))]:
                    if k in bodies:
                        convex = cv2.convexHull(uv(world_vertices(bodies[k], transforms[k]), view))
                        cv2.polylines(view, [convex], True, ink, 1, cv2.LINE_AA)
            cv2.putText(view, str(n + 1), tuple(samples[-1]), 0, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        if conflict:
            pos = uv(np.asarray([conflict["xyz_m"]]), view)[0]
            cv2.drawMarker(view, tuple(pos), (255, 65, 64), cv2.MARKER_TILTED_CROSS, 26, 4)
    result = np.hstack((head, front))
    header = np.full((36, result.shape[1], 3), [12, 18, 30], np.uint8)
    title = "PREVIEW    left / cyan    right / amber    known load / pink      |      X-Z    sparse surfaces only"
    if conflict:
        title += "    X blocked"
    cv2.putText(header, title, (12, 24), 0, 0.6, (235, 240, 250), 1, cv2.LINE_AA)
    return np.vstack((header, result))

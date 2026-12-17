"""Geometric checks on a proposed rigid grasp and on observed, independent landmarks.

All transforms come from the current robot and caller-supplied measurements. The
convex approximation is for a solid grasp region. It cannot establish friction,
force closure or capture of a hollow or deformable object.
"""

from dataclasses import replace
import math

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .kinematics_gjk import ACTUATOR_GRIP_SETTLE_STEPS, GRIPPER_MAX_OPEN_MM, TABLE_Z
from .motion import Infeasible, digest, pose, rotation
from .scene_model import Region
from .swept import Body, PADS, Sweep, overlap, poses, world_vertices


def unit(direction):
    v = np.asarray(direction, float).reshape(3)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-9:
        raise ValueError("A measured direction must be nonzero and finite")
    return v / n


def orientation(ctrl, R, direction, final_pyr, goal_axis):
    if direction is None and final_pyr is None:
        return None
    if direction is None or final_pyr is None:
        raise ValueError("Supply both direction and final_pyr, or neither")
    goal = unit(goal_axis)
    final = rotation(ctrl, final_pyr)
    predicted = final @ R.T @ unit(direction)
    angle = math.degrees(math.acos(np.clip(predicted @ goal, -1, 1)))
    return dict(
        predicted_axis=predicted.round(5).tolist(),
        required_initial_axis=(R @ final.T @ goal).round(5).tolist(),
        angle_error_deg=round(angle, 3),
        reversed=bool(predicted @ goal < 0),
    )


def pad_contact(local, opening_mm, sigma_mm):
    """Intersect parallel closing rays with the solid at a grid on both pads."""
    if not 4 <= len(local) <= 4096 or not np.isfinite(local).all():
        raise Infeasible("NEED_FINITE_SOLID_VERTICES")
    try:
        faces = ConvexHull(local).equations
    except QhullError as exc:
        raise Infeasible("NEED_BOTH_FACES_AND_THICKNESS") from exc
    # Pad surface in TCP coordinates, tapered towards the tip (metres).
    x = np.linspace(-0.0075, 0.0075, 15)
    half_width = np.linspace(0.009, 0.005, len(x))
    rays = np.column_stack(
        (np.repeat(x, 15), (half_width[:, None] * np.linspace(-1, 1, 15)).ravel())
    )
    # For each plane, n_y * y <= -(n_x*x + n_z*z + b).
    rhs = -(rays @ faces[:, [0, 2]].T + faces[:, 3])
    ny = faces[:, 1]
    pos, neg = ny > 1e-8, ny < -1e-8
    high = (rhs[:, pos] / ny[pos]).min(1)
    low = (rhs[:, neg] / ny[neg]).max(1)
    hit = (high > low + 1e-6) & (rhs[:, ~(pos | neg)] >= -1e-8).all(1)
    if not hit.any():
        raise Infeasible("PADS_MISS_BODY")
    a, b = low[hit].min(), high[hit].max()
    pad = ConvexHull(local[:, [0, 2]]).equations
    edge = -pad[:, 2].max() * 1000
    thickness = (b - a) * 1000
    lead = abs(b + a) * 1000
    # Compare opposite contacts near first touch. A sloped sheet can put two
    # small patches at opposite ends of the pads even when the centre is inside.
    band = max(0.001, sigma_mm / 1000)
    positive = hit & (high >= b - band)
    negative = hit & (low <= a + band)
    common = np.mean(positive & negative)
    spread = np.linalg.norm(rays[positive].mean(0) - rays[negative].mean(0)) * 1000
    report = dict(
        projected_pad_fraction=round(float(hit.mean()), 3),
        opposed_patch_fraction=round(float(common), 3),
        contact_offset_mm=round(float(spread), 2),
        edge_margin_mm=round(float(edge), 2),
        first_touch_asymmetry_mm=round(float(lead), 2),
        gap_mm=round(float(thickness), 3),
        opening_clearance_mm=round(float(opening_mm / 2 - 1000 * max(b, -a)), 2),
    )
    if opening_mm / 2 < 1000 * max(b, -a):
        raise Infeasible("OPENING_TOO_SMALL", pad=report)
    if edge <= sigma_mm or not (a < 0 < b):
        raise Infeasible("GRASP_NOT_CENTERED_ON_MATERIAL", pad=report)
    risks = []
    if not hit.all() and edge < 7.5 + sigma_mm:
        risks.append("PARTIAL_PAD_COVERAGE")
    if lead > 2 * sigma_mm + 1:
        risks.append("ONE_PAD_TOUCHES_FIRST")
    if common < 0.15 and spread > 4:
        risks.append("OPPOSED_CONTACTS_OFFSET")
    report["risks"] = risks
    return report


def sweep_closure(ctrl, state, arm, local, gap, sigma_mm, obj_id):
    """The convex sweep of a translating finger is the hull of its two endpoints."""
    sweep = Sweep(ctrl, state, arm, 0.0, ignore=[obj_id] if obj_id else ())
    q = state.q[arm]
    stop = poses(ctrl, arm, q, gap)
    target = Body.fit(local)
    p, R = pose(ctrl, arm, q)
    scene = sweep.scene
    for link in sorted(PADS):
        verts = np.vstack(
            [world_vertices(sweep.bodies[link], t[link]) for t in (sweep.first, stop)]
        )
        if verts[:, 2].min() < TABLE_Z - 0.001:
            raise Infeasible("FINGER_SWEEP_BELOW_TABLE", link=link)
        for name, body in sweep.neighbor.items():
            if name != "payload" and overlap(verts, body, 0.001):
                raise Infeasible("FINGER_SWEEP_OTHER_ARM", link=link, other_link=name)
        for name, body in zip(sweep.track_ids, sweep.tracks):
            if overlap(verts, body, 0.001):
                raise Infeasible("FINGER_SWEEP_TRACK", link=link, obstacle=name)
        if scene is not None and len(scene.xyz):
            body = Body.fit(verts)
            ids = scene.tree.query_ball_point(body.center, body.radius + 0.003)
            ids = np.asarray([i for i in ids if i not in sweep.vacated], int)
            if len(ids):
                pts = scene.xyz[ids]
                inside = body.local_gap(pts) < 0
                # Only measured target points at the intended pinch are allowed.
                for point in pts[inside]:
                    rel = (point - p) @ R
                    if (
                        abs(rel[0]) <= 0.012
                        and target.local_gap(rel[None])[0] <= sigma_mm / 1000
                    ):
                        continue
                    raise Infeasible(
                        "FINGER_SWEEP_SURFACE", link=link, xyz_m=point.round(5).tolist()
                    )
    return dict(
        table=True,
        other_arm=True,
        other_payload_checked="payload" not in sweep.neighbor,
        surfels=sweep.summary()["surfels"],
        tracked_hulls=len(sweep.tracks),
        unobserved="unknown",
    )


def compile_grasp(
    ctrl,
    state,
    arm,
    points,
    *,
    direction=None,
    final_pyr=None,
    goal_axis=(0, 0, 1),
    tolerance_deg=10.0,
    sigma_mm=1.5,
    obj_id=None,
):
    if arm not in state.q or state.held.get(arm):
        raise Infeasible("INVALID_ARM_OR_OCCUPIED")
    if not 0 <= sigma_mm <= 20 or not 0 <= tolerance_deg <= 180:
        raise Infeasible("INVALID_TOLERANCE")
    p, R = pose(ctrl, arm, state.q[arm])
    orient = orientation(ctrl, R, direction, final_pyr, goal_axis)
    if orient and orient["angle_error_deg"] > tolerance_deg:
        raise Infeasible("WRONG_TERMINAL_DIRECTION", orientation=orient)
    local = (np.asarray(points, float).reshape(-1, 3) - p) @ R
    if np.max(np.linalg.norm(local, axis=1), initial=0) > 0.85:
        raise Infeasible("GEOMETRY_REMOTE_FROM_GRIP")
    opening = state.gap[arm]
    if arm in state.uncertain_gap:
        raise Infeasible("MEASURE_OPENING_FIRST")
    pad = pad_contact(local, opening, sigma_mm)
    gap = pad["gap_mm"]
    if gap < 0.8 or gap > GRIPPER_MAX_OPEN_MM:
        raise Infeasible("GAP_OUT_OF_RANGE", pad=pad)
    oid = ctrl.ledger.resolve_object(obj_id)
    checks = sweep_closure(ctrl, state, arm, local, gap, sigma_mm, oid)
    # Approach the predicted first touch from outside before applying preload.
    near = min(opening, gap + pad["first_touch_asymmetry_mm"] + 2 * sigma_mm)
    count = math.ceil(max(0, opening - near) / 8)
    ramp = np.linspace(opening, near, count + 1)[1:].round(3).tolist()
    next_state = state.grip(arm, gap, oid or "object", local)
    tcp = ctrl.cal.get_tcp_T_world(arm, state.q[arm])
    next_state = replace(next_state, vacated=(*state.vacated, Region.grasp(tcp, gap)))
    summary = dict(
        ok=True,
        dry_run=True,
        steps=0,
        arm=arm,
        opening_mm=opening,
        pad=pad,
        orientation=orient,
        checks=checks,
        ramp_mm=ramp,
        estimated_steps=len(ramp) + 3 + ACTUATOR_GRIP_SETTLE_STEPS,
        path_id=digest(np.r_[tcp.ravel(), opening, local.ravel(), ramp, gap]),
        capture_verified=None,
        conditional_on="convex body and rigid capture at the measured pose",
    )
    return next_state, summary


def fit(edge, slot, width_mm, thickness_mm, axis, sigma_mm):
    """Signed clearances of a straight leading edge against a measured section."""
    edge = np.asarray(edge, float).reshape(2, 3)
    a, b = np.asarray(slot, float).reshape(2, 3)
    inward = unit(axis)
    along = unit(b - a - inward * ((b - a) @ inward))
    normal = np.cross(inward, along)
    rel = 1000 * (edge - (a + b) / 2)
    sizes = np.broadcast_to(np.asarray(width_mm, float), (2,))
    if (
        not np.isfinite(np.r_[rel.ravel(), sizes, thickness_mm, sigma_mm]).all()
        or min(*sizes, thickness_mm) <= 0
        or sigma_mm < 0
    ):
        raise ValueError("Check finite geometry and positive dimensions")
    if np.linalg.norm(edge[1] - edge[0]) < 1e-8:
        raise ValueError("Leading edge needs two distinct ends")
    offset = rel @ normal
    free = (sizes - thickness_mm) / 2 - sigma_mm
    depth = rel @ inward
    return dict(
        ok=True,
        horizontal_fit=bool(np.all(abs(offset) <= free)),
        offset_mm=offset.round(2).tolist(),
        clearance_mm=(free - abs(offset)).round(2).tolist(),
        depth_mm=depth.round(2).tolist(),
        tilt_mm=round(float(np.ptp(depth)), 2),
        normal=normal.round(5).tolist(),
        center_correction_m=(-normal * offset.mean() / 1000).round(6).tolist(),
        scope="This measured cross section only. Check both ends and deeper sections. Support unknown.",
    )


def commands(preview):
    """Slew across free space, then progressively apply preload at a fixed wrist."""
    from .kinematics_gjk import jaw_gap_mm_to_cmd

    for gap in preview["ramp_mm"]:
        yield jaw_gap_mm_to_cmd(gap)
    near = preview["ramp_mm"][-1] if preview["ramp_mm"] else preview["opening_mm"]
    # Gradually close the remaining nominal gap and enter the loaded regime.
    touch = preview["pad"]["gap_mm"]
    yield jaw_gap_mm_to_cmd(min(near, touch))
    yield 0.75 * jaw_gap_mm_to_cmd(touch)
    yield 0.4 * jaw_gap_mm_to_cmd(touch)


def grayscale(obs):
    return cv2.cvtColor(
        np.asarray(obs["vision"]["cam_head"]["color"], np.uint8), cv2.COLOR_RGB2GRAY
    )


def reference(ctrl, points, obs):
    """Track only texture on the projected body away from moving fingers."""
    if "cam_head" not in obs.get("vision", {}):
        return None
    pts = [ctrl.cal.project_world_to_pixel(p, "cam_head") for p in points]
    uv = np.asarray([p[:2] for p in pts if p is not None], np.float32)
    if len(uv) < 3:
        return None
    im = grayscale(obs)
    mask = np.zeros_like(im)
    cv2.fillConvexPoly(mask, cv2.convexHull(uv).round().astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    K, T = ctrl.cal.get_camera_matrices("cam_head", obs)
    hidden = ctrl._robot_self_mask_in_view(
        K, T, im.shape, obs, dilate_px=5, all_links=True
    )
    mask[hidden.astype(bool)] = 0
    features = cv2.goodFeaturesToTrack(im, 50, 0.02, 4, mask=mask)
    if features is None or len(features) < 3:
        return None
    return im, features


def displacement(ref, obs):
    if ref is None:
        return None
    prior, p0 = ref
    now = grayscale(obs)
    p1, found, _ = cv2.calcOpticalFlowPyrLK(
        prior, now, p0, None, winSize=(11, 11), maxLevel=2
    )
    back, valid, _ = cv2.calcOpticalFlowPyrLK(
        now, prior, p1, None, winSize=(11, 11), maxLevel=2
    )
    keep = (found & valid).astype(bool) & (np.linalg.norm(back - p0, axis=2) < 1)
    if keep.sum() < max(3, len(p0) // 2):
        return None
    return float(np.median(np.linalg.norm((p1 - p0)[keep], axis=1)))


def progress(T0, T1, before, after, axis, sigma_mm):
    direction = unit(axis)
    a, b = (np.asarray(x, float).reshape(-1, 3) for x in (before, after))
    if (
        a.shape != b.shape
        or not len(a)
        or not np.isfinite(np.r_[a.ravel(), b.ravel(), sigma_mm]).all()
        or sigma_mm < 0
    ):
        raise ValueError(
            "Pass corresponding finite points and a nonnegative uncertainty"
        )
    rigid = (a - T0[:3, 3]) @ T0[:3, :3] @ T1[:3, :3].T + T1[:3, 3]
    expected = (rigid - a) @ direction * 1000
    observed = (b - a) @ direction * 1000
    errors = 1000 * np.linalg.norm(rigid - b, axis=1)
    tolerance = 2 * sigma_mm
    status = (
        "inconsistent"
        if np.any(errors > tolerance)
        else "unresolved"
        if np.max(abs(expected)) <= tolerance
        else "consistent"
    )
    return dict(
        ok=True,
        rigid_follow=status,
        expected_mm=expected.round(2).tolist(),
        measured_mm=observed.round(2).tolist(),
        residual_mm=errors.round(2).tolist(),
        observed_min_mm=round(float(observed.min()), 2),
        support_verified=None,
    )


def aperture(direction, length_mm, diameter_mm, bore_mm, axis, sigma_mm):
    """Orthographic width of a prolate spheroid sliding along a circular bore."""
    length, width, bore, margin = map(float, (length_mm, diameter_mm, bore_mm, sigma_mm))
    if not np.isfinite([length, width, bore, margin]).all() or not (
        length >= width > 0 and bore > 0 and margin >= 0
    ):
        raise ValueError("Require length >= diameter > 0, positive bore and nonnegative margin")
    v, inward = unit(direction), unit(axis)
    cosine = float(np.clip(abs(v @ inward), 0, 1))
    projected = math.hypot(length * math.sqrt(1 - cosine**2), width * cosine)
    axial = math.hypot(width * math.sqrt(1 - cosine**2), length * cosine)
    clear = bore - 2 * margin
    if clear < width:
        limit = None
    elif clear >= length:
        limit = 90.0
    else:
        ratio = (clear**2 - width**2) / (length**2 - width**2)
        limit = round(math.degrees(math.asin(math.sqrt(ratio))), 2)
    return dict(
        axis_world=v.round(5).tolist(),
        tilt_from_bore_deg=round(math.degrees(math.acos(cosine)), 2),
        max_tilt_deg=limit,
        projected_width_mm=round(projected, 2),
        axial_half_extent_mm=round(axial / 2, 2),
        radial_clearance_mm=round((clear - projected) / 2, 2),
        centered_fit=bool(projected <= clear),
        seating_verified=None,
    )

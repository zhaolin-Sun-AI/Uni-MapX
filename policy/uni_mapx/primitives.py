"""Robot controller exposed to the planner as `ctrl`.

`XingHanController` turns the planner's Python calls into 25 Hz joint-space actions for the two 6-DoF arms
and their parallel-jaw grippers, and answers its perception and geometry queries. It groups:

  - motion: `move_to`, `follow_path`, `bimanual_follow`, gripper commands, and the composite skills
    (`pick`, `place`, `insert`, `strike`, `push_or_sweep`, `pour_tilt`, `turn_wrist`, `turn_regrasp`,
    `handover`, `finish`);
  - perception: text-prompted segmentation, stereo localisation, the fused 3D scene map, per-object
    point sets (stereo surfels, silhouette hulls) and the model of an object held in a gripper;
  - state checks: reach and contact verdicts, grasp and hold verification, payload-loss detection;
  - kinematics queries that advance no simulation step (`solve_pose`, reachability and clearance).

Every action is a 14-DoF joint target:
  {"left_arm_joint_state": float32[6], "left_ee_joint_state": float32[1],
   "right_arm_joint_state": float32[6], "right_ee_joint_state": float32[1]}

Inputs are limited to the camera images, the joint states and the task instruction of the current episode.
"""

from __future__ import annotations

import difflib
import functools
import inspect
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import contact
from .values import SolutionSet
from .calibration import (
    PAD_CENTER_X,
    Step0Calibrator,
    WRIST_MIN_STANDOFF_M,
    inv_T,
)
from .kinematics_gjk import (
    ACTUATOR_GRIP_SETTLE_STEPS,
    DT_STEP,
    GRIPPER_MAX_OPEN_MM,
    ModeAKinematicsEngine,
    MotionRegime,
    SAFE_HI,
    SAFE_LO,
    TABLE_Z,
    adaptive_tau_lag_mm,
    axis_angle_to_R,
    cmd_to_unloaded_jaw_gap_mm,
    build_work_flange_pose,
    build_wrist_cam_lookat_flange,
    estimated_jaw_gap_mm,
    flange_R_to_pyr_deg,
    jaw_gap_mm_to_cmd,
    jaw_gap_mm_to_finger_m,
    obb_to_world_vertices,
)
from . import coordination, evidence, grasp, motion, observations
from .api_reference import ACTIONS, FULL_REFERENCE, PLAN_EDITS, QUERIES
from .ledger_workspace import EpisodeWorkspaceLedger, StepMetricEntry
from .overlay_renderer import crop_and_zoom, metric_views, render_annotated_objects, render_pose_preview
from .perception_service import FrameHistory, PerceptionClient, unpack_mask
from .scene_model import Region, WorldSceneModel, silhouette_grasp_check


# ---------------------------------------------------------------------------
# Synchronous Step-Bridge Between Policy Thread and XPolicyLab WebSocket Loop
# ---------------------------------------------------------------------------

class ActionStepBridge:
    """Thread-safe step bridge letting EpisodeRunner execute 25Hz closed-loop control while WS polls."""

    def __init__(self, initial_obs: dict):
        self._cond = threading.Condition()
        self._obs: dict = initial_obs
        self._obs_seq: int = 0
        self.query_only = False
        self._pending_action: Optional[Dict[str, np.ndarray]] = None
        self._cancelled: bool = False
        self._finished: bool = False
        self.step_count: int = 0

    def has_pending_action(self) -> bool:
        with self._cond:
            return self._pending_action is not None

    def is_finished(self) -> bool:
        with self._cond:
            return self._finished

    def mark_finished(self) -> None:
        with self._cond:
            self._finished = True
            self._cond.notify_all()

    def update_obs(self, obs: dict) -> None:
        with self._cond:
            self._obs = obs
            self._obs_seq += 1
            self.step_count += 1
            self._cond.notify_all()

    def latest_obs(self) -> dict:
        with self._cond:
            return self._obs

    def wait_action_ready(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            while self._pending_action is None and not self._cancelled and not self._finished:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return self._pending_action is not None

    def pop_action(self) -> Dict[str, np.ndarray]:
        with self._cond:
            if self._cancelled:
                raise RuntimeError("Episode cancelled")
            act = self._pending_action
            if act is None:
                raise RuntimeError("No action queued")
            self._pending_action = None
            self._cond.notify_all()
            return act

    def step(self, action: Dict[str, np.ndarray], timeout_s: float = 180.0) -> dict:
        """Called by the controller thread: emit one joint-space action and block until the next observation arrives."""
        with self._cond:
            if self._cancelled:
                raise RuntimeError("Episode cancelled")
            if self.query_only:
                raise PermissionError("No physical actions in the planning notebook")
            prev_seq = self._obs_seq
            self._pending_action = action
            self._cond.notify_all()
            deadline = time.monotonic() + float(timeout_s)
            while self._obs_seq == prev_seq and not self._cancelled:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError("Timed out waiting for simulator observation after action")
                self._cond.wait(timeout=rem)
            if self._cancelled:
                raise RuntimeError("Episode cancelled")
            return self._obs

    def cancel(self) -> None:
        with self._cond:
            self._cancelled = True
            self._cond.notify_all()


# ---------------------------------------------------------------------------
# Pure Projective-Geometry Orthographic SE(2) Planar Mask Registration
# ---------------------------------------------------------------------------

def _warp_cam_mask_to_world_ortho(
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cv: np.ndarray,
    x0_m: float,
    y0_m: float,
    res_m: float,
    width_px: int,
    height_px: int,
    plane_z_m: float,
) -> np.ndarray:
    """Inverse-homography warp of a camera binary mask onto a hole-free world XY orthographic grid at Z = plane_z_m."""
    T_cv_w = inv_T(T_world_cv)
    R_cw = T_cv_w[:3, :3]
    t_cw = T_cv_w[:3, 3]
    r1, r2, r3 = R_cw[:, 0], R_cw[:, 1], R_cw[:, 2]

    K_idx = np.asarray(K, dtype=np.float64).copy()
    K_idx[0, 2] -= 0.5
    K_idx[1, 2] -= 0.5

    col_x = res_m * r1
    col_y = res_m * r2
    col_0 = r1 * float(x0_m) + r2 * float(y0_m) + r3 * float(plane_z_m) + t_cw
    H_grid_to_img = K_idx @ np.column_stack([col_x, col_y, col_0])

    mask_u8 = np.ascontiguousarray(mask.astype(np.uint8) * 255)
    ortho_u8 = cv2.warpPerspective(
        mask_u8,
        H_grid_to_img,
        (int(width_px), int(height_px)),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return ortho_u8 >= 128


def _estimate_mask_world_bounds(
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cv: np.ndarray,
    plane_z_m: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Compute world XY bounding box [xmin, xmax, ymin, ymax] of a camera mask intersected with Z = plane_z_m."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 6:
        return None
    dc_x = (xs.astype(np.float64) + 0.5 - K[0, 2]) / K[0, 0]
    dc_y = (ys.astype(np.float64) + 0.5 - K[1, 2]) / K[1, 1]
    dc = np.column_stack([dc_x, dc_y, np.ones_like(dc_x)])
    R_wc = T_world_cv[:3, :3]
    orig = T_world_cv[:3, 3]
    dw = dc @ R_wc.T
    valid = np.abs(dw[:, 2]) > 1e-5
    if not np.any(valid):
        return None
    dw = dw[valid]
    t = (float(plane_z_m) - float(orig[2])) / dw[:, 2]
    t_ok = (t > 0.02) & (t < 3.5)
    if np.sum(t_ok) < 6:
        return None
    pts_xy = orig[:2] + t[t_ok, None] * dw[t_ok, :2]
    med_xy = np.median(pts_xy, axis=0)
    in_ws = np.linalg.norm(pts_xy - med_xy, axis=1) < 0.45
    if np.sum(in_ws) >= 6:
        pts_xy = pts_xy[in_ws]
    return (
        float(pts_xy[:, 0].min()),
        float(pts_xy[:, 0].max()),
        float(pts_xy[:, 1].min()),
        float(pts_xy[:, 1].max()),
    )


def _estimate_3d_silhouette_volumetric_xy(
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cv: np.ndarray,
    z_bot_m: float,
    z_top_m: float,
) -> Optional[Tuple[float, float]]:
    """Compute parallax-free world XY volumetric center of a 3D solid spanning [z_bot_m, z_top_m]
    from an overhead oblique camera silhouette by decomposing along camera-radial (near@z_bot, far@z_top)
    and parallax-free transverse (mid@z_mid) horizontal axes.
    """
    H_m, W_m = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    if int(xs.min()) <= 1 or int(xs.max()) >= W_m - 2 or int(ys.min()) <= 1 or int(ys.max()) >= H_m - 2:
        return None
    z_lo = max(TABLE_Z, float(min(z_bot_m, z_top_m)))
    z_hi = max(z_lo + 0.002, float(max(z_bot_m, z_top_m)))
    z_mid = 0.5 * (z_lo + z_hi)

    dc_x = (xs.astype(np.float64) + 0.5 - K[0, 2]) / K[0, 0]
    dc_y = (ys.astype(np.float64) + 0.5 - K[1, 2]) / K[1, 1]
    dc = np.column_stack([dc_x, dc_y, np.ones_like(dc_x)])
    R_wc = T_world_cv[:3, :3]
    orig = T_world_cv[:3, 3]
    dw = dc @ R_wc.T
    valid = dw[:, 2] < -1e-4
    if int(np.sum(valid)) < 10:
        b = _estimate_mask_world_bounds(mask, K, T_world_cv, z_mid)
        return (0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3])) if b is not None else None
    dw = dw[valid]

    t_bot = (z_lo - float(orig[2])) / dw[:, 2]
    t_mid = (z_mid - float(orig[2])) / dw[:, 2]
    t_top = (z_hi - float(orig[2])) / dw[:, 2]
    ok = (t_bot > 0.05) & (t_bot < 3.0) & (t_top > 0.05) & (t_top < 3.0)
    if int(np.sum(ok)) < 10:
        return None
    dw = dw[ok]
    d_bot = t_bot[ok, None] * dw[:, :2]
    d_mid = t_mid[ok, None] * dw[:, :2]
    d_top = t_top[ok, None] * dw[:, :2]

    med_mid = np.median(d_mid, axis=0)
    in_cluster = np.linalg.norm(d_mid - med_mid, axis=1) < 0.35
    if int(np.sum(in_cluster)) >= 10:
        d_bot, d_mid, d_top = d_bot[in_cluster], d_mid[in_cluster], d_top[in_cluster]
        med_mid = np.median(d_mid, axis=0)

    r_norm = float(np.linalg.norm(med_mid))
    if r_norm < 1e-4:
        c_xy = orig[:2] + 0.5 * (np.percentile(d_top, 1.5, axis=0) + np.percentile(d_top, 98.5, axis=0))
        return (float(c_xy[0]), float(c_xy[1]))

    v_hat = med_mid / r_norm
    u_hat = np.array([-v_hat[1], v_hat[0]], dtype=np.float64)

    # Camera-nearest ray of an upright solid contacts the base plane z_lo; camera-farthest contacts top z_hi
    v_near = float(np.percentile(d_bot @ v_hat, 1.5))
    v_far = float(np.percentile(d_top @ v_hat, 98.5))
    if v_far < v_near:
        v_mid_p = d_mid @ v_hat
        v_near, v_far = float(np.percentile(v_mid_p, 1.5)), float(np.percentile(v_mid_p, 98.5))
    v_c = 0.5 * (v_near + v_far)

    u_proj = d_mid @ u_hat
    u_c = 0.5 * (float(np.percentile(u_proj, 1.5)) + float(np.percentile(u_proj, 98.5)))

    c_xy = orig[:2] + v_c * v_hat + u_c * u_hat
    return (float(c_xy[0]), float(c_xy[1]))


def align_planar_masks_se2(
    src_mask: np.ndarray,
    dst_mask: np.ndarray,
    K_src: np.ndarray,
    T_src: np.ndarray,
    K_dst: np.ndarray,
    T_dst: np.ndarray,
    src_plane_z: float,
    dst_plane_z: float,
    res_m: float = 0.001,
) -> Dict[str, Any]:
    """Register two arbitrary planar silhouettes in world SE(2) on a 1.0 mm/px perspective-free orthographic grid.

    Transformation convention:
        Rotating `src` around `src_center_xy_m` by `delta_yaw_deg` (CCW in right-handed world XY)
        and translating by `delta_xy_m` maximally aligns `src` onto `dst`:
            p_dst = src_center_xy_m + R(delta_yaw_deg) @ (p_src - src_center_xy_m) + delta_xy_m
    """
    t0 = time.perf_counter()
    b_src = _estimate_mask_world_bounds(src_mask, K_src, T_src, src_plane_z)
    b_dst = _estimate_mask_world_bounds(dst_mask, K_dst, T_dst, dst_plane_z)
    if b_src is None or b_dst is None:
        return {"ok": False, "error": "Insufficient valid planar pixels in src or dst mask"}

    margin = 0.008
    # Unbiased orthographic area centroids at 1.0 mm/px
    ws_w = max(16, min(700, int(math.ceil((b_src[1] - b_src[0] + 2 * margin) / res_m))))
    ws_h = max(16, min(700, int(math.ceil((b_src[3] - b_src[2] + 2 * margin) / res_m))))
    sx0, sy0 = b_src[0] - margin, b_src[2] - margin
    g_src0 = _warp_cam_mask_to_world_ortho(src_mask, K_src, T_src, sx0, sy0, res_m, ws_w, ws_h, src_plane_z)

    wd_w = max(16, min(700, int(math.ceil((b_dst[1] - b_dst[0] + 2 * margin) / res_m))))
    wd_h = max(16, min(700, int(math.ceil((b_dst[3] - b_dst[2] + 2 * margin) / res_m))))
    dx0, dy0 = b_dst[0] - margin, b_dst[2] - margin
    g_dst0 = _warp_cam_mask_to_world_ortho(dst_mask, K_dst, T_dst, dx0, dy0, res_m, wd_w, wd_h, dst_plane_z)

    sy_idx, sx_idx = np.nonzero(g_src0)
    dy_idx, dx_idx = np.nonzero(g_dst0)
    if len(sx_idx) < 12 or len(dx_idx) < 12:
        return {"ok": False, "error": "Orthographic back-projection produced empty silhouette"}

    c_src = np.array([sx0 + float(sx_idx.mean()) * res_m, sy0 + float(sy_idx.mean()) * res_m], dtype=np.float64)
    c_dst = np.array([dx0 + float(dx_idx.mean()) * res_m, dy0 + float(dy_idx.mean()) * res_m], dtype=np.float64)

    r_src = float(np.sqrt(((sx0 + sx_idx * res_m - c_src[0]) ** 2) + ((sy0 + sy_idx * res_m - c_src[1]) ** 2)).max())
    r_dst = float(np.sqrt(((dx0 + dx_idx * res_m - c_dst[0]) ** 2) + ((dy0 + dy_idx * res_m - c_dst[1]) ** 2)).max())
    r_max = min(0.32, max(r_src, r_dst, 0.015))

    half_px = int(math.ceil(r_max / res_m)) + 10
    canvas_n = 2 * half_px + 1
    mid = float(half_px)

    # Render single-pass centered 1.0 mm/px orthographic patches directly from raw camera masks
    src_patch = _warp_cam_mask_to_world_ortho(
        src_mask, K_src, T_src, c_src[0] - mid * res_m, c_src[1] - mid * res_m, res_m, canvas_n, canvas_n, src_plane_z
    ).astype(np.float32)
    dst_patch = _warp_cam_mask_to_world_ortho(
        dst_mask, K_dst, T_dst, c_dst[0] - mid * res_m, c_dst[1] - mid * res_m, res_m, canvas_n, canvas_n, dst_plane_z
    ).astype(np.float32)

    area_dst_f = float((dst_patch >= 0.5).sum())
    if area_dst_f < 8.0 or float((src_patch >= 0.5).sum()) < 8.0:
        return {"ok": False, "error": "Centered orthographic patch empty"}

    def _rot_affine(c_idx: float, ang_deg: float, tx_px: float = 0.0, ty_px: float = 0.0) -> np.ndarray:
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        return np.array(
            [
                [ca, -sa, c_idx - ca * c_idx + sa * c_idx + tx_px],
                [sa, ca, c_idx - sa * c_idx - ca * c_idx + ty_px],
            ],
            dtype=np.float32,
        )

    # Stage 1: Exhaustive 0..360 deg (4 deg step) x 2D translation cross-correlation on 2.0 mm/px grid
    ds = 2 if canvas_n >= 65 else 1
    if ds == 2:
        n_c = (canvas_n // 2) | 1
        src_c = cv2.resize(src_patch, (n_c, n_c), interpolation=cv2.INTER_AREA)
        dst_c = (cv2.resize(dst_patch, (n_c, n_c), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.float32)
        mid_c = 0.5 * (n_c - 1)
        pad_c = max(5, min(12, n_c // 6))
        scale_c = float(canvas_n) / float(n_c)
    else:
        n_c, src_c, dst_c, mid_c, pad_c, scale_c = canvas_n, src_patch, dst_patch, mid, 10, 1.0

    dst_c_pad = np.pad(dst_c, pad_c, mode="constant", constant_values=0.0)
    area_dst_c = float(dst_c.sum())
    coarse_scores: List[Tuple[float, float, float, float]] = []
    for k in range(90):
        ang = k * 4.0
        M = _rot_affine(mid_c, ang)
        rot_b = (cv2.warpAffine(src_c, M, (n_c, n_c), flags=cv2.INTER_LINEAR) >= 0.5).astype(np.float32)
        a_src = float(rot_b.sum())
        if a_src < 4.0:
            continue
        cc = cv2.matchTemplate(dst_c_pad, rot_b, cv2.TM_CCORR)
        _, max_inter, _, max_loc = cv2.minMaxLoc(cc)
        denom = a_src + area_dst_c - float(max_inter)
        iou_c = float(max_inter) / denom if denom > 1e-6 else 0.0
        tx_mm = (float(max_loc[0]) - pad_c) * scale_c
        ty_mm = (float(max_loc[1]) - pad_c) * scale_c
        coarse_scores.append((iou_c, ang, tx_mm, ty_mm))

    coarse_scores.sort(key=lambda x: -x[0])
    peaks: List[Tuple[float, float, float, float]] = []
    for item in coarse_scores:
        if all(abs(((item[1] - pk[1] + 180.0) % 360.0) - 180.0) >= 15.0 for pk in peaks):
            peaks.append(item)
        if len(peaks) >= 3:
            break

    # Stage 2: 1.0 mm/px fine search (+/-2.5 deg at 0.5 deg step, +/-5 mm local window centered on coarse shift)
    pad_f = 5
    dst_f_bin = (dst_patch >= 0.5).astype(np.float32)
    dst_f_pad = np.pad(dst_f_bin, pad_f, mode="constant", constant_values=0.0)
    best_iou = -1.0
    best_ang = 0.0
    best_tx = 0.0
    best_ty = 0.0

    for _, pk_ang, pk_tx, pk_ty in peaks:
        tx0 = float(round(pk_tx))
        ty0 = float(round(pk_ty))
        for step_i in range(-5, 6):
            ang = (pk_ang + 0.5 * step_i) % 360.0
            M = _rot_affine(mid, ang, tx0, ty0)
            rot_b = (cv2.warpAffine(src_patch, M, (canvas_n, canvas_n), flags=cv2.INTER_LINEAR) >= 0.5).astype(np.float32)
            a_src = float(rot_b.sum())
            if a_src < 6.0:
                continue
            cc = cv2.matchTemplate(dst_f_pad, rot_b, cv2.TM_CCORR)
            _, max_inter, _, max_loc = cv2.minMaxLoc(cc)
            denom = a_src + area_dst_f - float(max_inter)
            iou_f = float(max_inter) / denom if denom > 1e-6 else 0.0
            if iou_f > best_iou:
                best_iou = iou_f
                best_ang = ang
                best_tx = tx0 + float(max_loc[0] - pad_f)
                best_ty = ty0 + float(max_loc[1] - pad_f)

    # Stage 3: Sub-degree (0.1 deg) & sub-millimeter (0.25 mm) separable coordinate refinement
    dst_bool = dst_patch >= 0.5
    ang_c = best_ang
    for step_i in range(-5, 6):
        ang = (ang_c + 0.1 * step_i) % 360.0
        M = _rot_affine(mid, ang, best_tx, best_ty)
        warped = cv2.warpAffine(src_patch, M, (canvas_n, canvas_n), flags=cv2.INTER_LINEAR) >= 0.5
        inter = float(np.logical_and(warped, dst_bool).sum())
        union = float(np.logical_or(warped, dst_bool).sum())
        iou_s = inter / union if union > 0 else 0.0
        if iou_s > best_iou:
            best_iou = iou_s
            best_ang = ang

    tx_c = best_tx
    for dx_i in range(-4, 5):
        tx = tx_c + 0.25 * dx_i
        M = _rot_affine(mid, best_ang, tx, best_ty)
        warped = cv2.warpAffine(src_patch, M, (canvas_n, canvas_n), flags=cv2.INTER_LINEAR) >= 0.5
        inter = float(np.logical_and(warped, dst_bool).sum())
        union = float(np.logical_or(warped, dst_bool).sum())
        iou_s = inter / union if union > 0 else 0.0
        if iou_s > best_iou:
            best_iou = iou_s
            best_tx = tx

    ty_c = best_ty
    for dy_i in range(-4, 5):
        ty = ty_c + 0.25 * dy_i
        M = _rot_affine(mid, best_ang, best_tx, ty)
        warped = cv2.warpAffine(src_patch, M, (canvas_n, canvas_n), flags=cv2.INTER_LINEAR) >= 0.5
        inter = float(np.logical_and(warped, dst_bool).sum())
        union = float(np.logical_or(warped, dst_bool).sum())
        iou_s = inter / union if union > 0 else 0.0
        if iou_s > best_iou:
            best_iou = iou_s
            best_ty = ty

    delta_yaw = ((best_ang + 180.0) % 360.0) - 180.0
    if delta_yaw <= -180.0:
        delta_yaw += 360.0
    delta_xy = (c_dst - c_src) + np.array([best_tx * res_m, best_ty * res_m], dtype=np.float64)

    return {
        "ok": True,
        "iou": round(float(best_iou), 4),
        "src_center_xy_m": [round(float(c_src[0]), 5), round(float(c_src[1]), 5)],
        "dst_center_xy_m": [round(float(c_dst[0]), 5), round(float(c_dst[1]), 5)],
        "delta_xy_m": [round(float(delta_xy[0]), 5), round(float(delta_xy[1]), 5)],
        "delta_yaw_deg": round(float(delta_yaw), 2),
        "plane_z_m": round(float(0.5 * (src_plane_z + dst_plane_z)), 5),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Ego-motion-compensated optical flow (mobility probe and thin-object lift check)
# ---------------------------------------------------------------------------

def measure_optical_flow_shift_px(
    rgb_prev: np.ndarray,
    rgb_curr: np.ndarray,
    mask: Optional[np.ndarray] = None,
    box_xyxy: Optional[Sequence[float]] = None,
) -> Tuple[float, Tuple[float, float], int]:
    """Compute median LK optical flow magnitude (px) & (du, dv) inside mask or box."""
    g0 = cv2.cvtColor(rgb_prev, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(rgb_curr, cv2.COLOR_RGB2GRAY)
    H, W = g0.shape
    roi = np.zeros((H, W), dtype=np.uint8)
    if mask is not None and mask.sum() >= 20:
        roi[mask.astype(bool)] = 255
    elif box_xyxy is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        roi[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 255
    else:
        roi[int(0.15 * H):int(0.85 * H), int(0.15 * W):int(0.85 * W)] = 255

    pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=80, qualityLevel=0.01, minDistance=4, mask=roi)
    if pts0 is None or len(pts0) < 4:
        return 0.0, (0.0, 0.0), 0
    pts1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, winSize=(15, 15), maxLevel=2)
    pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, pts1, None, winSize=(15, 15), maxLevel=2)
    fb_err = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1)
    ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 0.8)
    if ok.sum() < 3:
        return 0.0, (0.0, 0.0), 0
    flow = (pts1[ok] - pts0[ok]).reshape(-1, 2)
    du = float(np.median(flow[:, 0]))
    dv = float(np.median(flow[:, 1]))
    mag = float(np.median(np.linalg.norm(flow, axis=1)))
    return mag, (du, dv), int(ok.sum())


class ExecutionPause(BaseException):
    """Ends the planner's code block: before its next action, or inside the one that just lost its payload.

    Raised when the block has reached a state the rest of it was not written for (the held object was lost, or
    an action reported failure after moving the robot). Not an `Exception` subclass, so an `except Exception`
    in the block does not swallow it and carry on.
    """


def _acting_primitive(fn):
    """Mark a controller method that moves the robot (see `XingHanController._before_action`)."""

    # Numeric arguments (angles, distances, counts) whose signature default is a number: a caller passing
    # `None` for one of them means "the default", not a value to do arithmetic with.
    _params = list(inspect.signature(fn).parameters.values())[1:]
    _numeric_default = {
        prm.name: prm.default
        for prm in _params
        if isinstance(prm.default, (int, float)) and not isinstance(prm.default, bool)
        and "Optional" not in str(prm.annotation)  # an Optional parameter takes None as a value of its own
    }
    _positional = [prm.name for prm in _params if prm.kind in (prm.POSITIONAL_ONLY, prm.POSITIONAL_OR_KEYWORD)]

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if _numeric_default:
            for k_arg in [k for k, v in kwargs.items() if v is None and k in _numeric_default]:
                kwargs[k_arg] = _numeric_default[k_arg]
            if any(a is None for a in args):
                args = tuple(
                    _numeric_default[_positional[i]]
                    if a is None and i < len(_positional) and _positional[i] in _numeric_default
                    else a
                    for i, a in enumerate(args)
                )
        outermost = self._acting_depth == 0
        if outermost and not kwargs.get("dry_run"):
            self._before_action(fn.__name__)
            self._acting_name = fn.__name__
            self._acting_step0 = int(self.bridge.step_count)
            self._carried_in = {a for a in ("left", "right") if self._holding.get(a) is not None}
        step0 = int(self.bridge.step_count)
        self._acting_depth += 1
        try:
            res = fn(self, *args, **kwargs)
        finally:
            self._acting_depth -= 1
        if outermost and int(self.bridge.step_count) > step0:
            self._after_action(fn.__name__, step0, res)
        return res

    return wrapper


class GraspRotationPauseException(Exception):
    """Control-flow pause raised when `ctrl.pick()` detects unexpected in-hand payload rotation > tolerance."""

    def __init__(self, result: Dict[str, Any], message: str):
        super().__init__(message)
        self.result = result


def estimate_in_hand_grasp_rotation_rgb(
    rgb_close: np.ndarray,
    rgb_lift: np.ndarray,
    step0_wrist_rgb: Optional[np.ndarray] = None,
    jaw_mm: float = 60.0,
    fx: float = 385.0,
    z_tcp_m: float = 0.082,
    fk_jaw_mask_close: Optional[np.ndarray] = None,
    fk_jaw_mask_lift: Optional[np.ndarray] = None,
    tcp_uv: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """First-principles 3-projection eye-in-hand payload rotation estimator (degrees) between
    post-closure (`rgb_close`) and post-lift (`rgb_lift`) RGB wrist frames.

    Supports optional 3D URDF FK projected jaw masks (`fk_jaw_mask_close`, `fk_jaw_mask_lift`) so
    dark/low-albedo held objects are never erased by grayscale thresholding, and wraps all image
    operations defensively so unexpected degenerate crops never interrupt a turn.
    """
    try:
        if rgb_close is None or rgb_lift is None or rgb_close.shape != rgb_lift.shape:
            return {"rot_deg": 0.0, "hint": "unavailable"}
        H, W = rgb_close.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        g_c = cv2.cvtColor(rgb_close, cv2.COLOR_RGB2GRAY)
        g_l = cv2.cvtColor(rgb_lift, cv2.COLOR_RGB2GRAY)
        if (
            fk_jaw_mask_close is not None
            and fk_jaw_mask_lift is not None
            and fk_jaw_mask_close.shape == (H, W)
            and fk_jaw_mask_lift.shape == (H, W)
        ):
            not_jaw_c = ~fk_jaw_mask_close.astype(bool)
            not_jaw_l = ~fk_jaw_mask_lift.astype(bool)
            not_jaw = not_jaw_c & not_jaw_l
        else:
            not_jaw_c = g_c >= 38
            not_jaw_l = g_l >= 38
            not_jaw = not_jaw_c & not_jaw_l

        lab_c = cv2.cvtColor(rgb_close, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_l = cv2.cvtColor(rgb_lift, cv2.COLOR_RGB2LAB).astype(np.float32)

        if step0_wrist_rgb is not None and step0_wrist_rgb.shape == rgb_close.shape:
            g0 = cv2.cvtColor(step0_wrist_rgb, cv2.COLOR_RGB2GRAY)
            lab0 = cv2.cvtColor(step0_wrist_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            tbl_pts = lab0[(g0 >= 42) & (yy > 0.15 * H) & (yy < 0.75 * H)]
        else:
            tbl_pts = lab_l[not_jaw & (yy > 0.20 * H) & ((xx < 0.15 * W) | (xx > 0.85 * W))]

        if len(tbl_pts) < 50:
            return {"rot_deg": 0.0, "hint": "no_bg_ref"}

        tbl_med = np.median(tbl_pts, axis=0)
        tbl_mad = np.maximum(5.5, np.median(np.abs(tbl_pts - tbl_med), axis=0) * 1.4826)
        dc = np.sqrt(np.sum(((lab_c - tbl_med) / tbl_mad) ** 2, axis=2))
        dl = np.sqrt(np.sum(((lab_l - tbl_med) / tbl_mad) ** 2, axis=2))

        def _extract_held_mask(dist_tbl: np.ndarray, valid_non_jaw: np.ndarray) -> np.ndarray:
            fg = ((dist_tbl > 3.1) & valid_non_jaw).astype(np.uint8)
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            fg_clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
            nl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_clean)
            best_id, best_sc = 0, -1e9
            for cid in range(1, nl):
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if area < 400:
                    continue
                comp = lbl == cid
                pad_ov = int(np.sum(comp[int(0.48 * H) : int(0.95 * H), int(0.24 * W) : int(0.76 * W)]))
                if pad_ov < 85:
                    continue
                center_ov = int(np.sum(comp[int(0.52 * H) : int(0.92 * H), int(0.34 * W) : int(0.66 * W)]))
                if center_ov < 50:
                    continue
                # Penalize distant top-of-frame background slabs occupying top 20% of image
                top_bg_ov = int(np.sum(comp[: int(0.22 * H), :]))
                if top_bg_ov > 0.42 * area:
                    continue
                sc = center_ov * 3.8 + pad_ov * 1.2 + min(area, 36000) * 0.08 - top_bg_ov * 0.5
                if sc > best_sc:
                    best_sc = sc
                    best_id = cid
            if best_id == 0:
                return np.zeros((H, W), dtype=bool)
            return cv2.dilate((lbl == best_id).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

        mc = _extract_held_mask(dc, not_jaw_c)
        ml = _extract_held_mask(dl, not_jaw_l)
        area_c = int(np.sum(mc))
        area_l = int(np.sum(ml))
        union_m = (mc | ml) & not_jaw
        if int(np.sum(union_m)) < 450 or area_c < 220 or area_l < 220:
            return {"rot_deg": 0.0, "hint": "low_contrast_fg"}

        area_ratio = float(area_l) / float(max(1, area_c))
        bg_intrusion = bool(area_ratio > 1.45 or area_ratio < 0.50)

        d_lab = np.sqrt(
            0.25 * (lab_l[:, :, 0] - lab_c[:, :, 0]) ** 2
            + (lab_l[:, :, 1] - lab_c[:, :, 1]) ** 2
            + (lab_l[:, :, 2] - lab_c[:, :, 2]) ** 2
        )
        changed_px = (d_lab > 11.0) | (np.abs(lab_l[:, :, 0] - lab_c[:, :, 0]) > 18.0)
        changed_frac = float(np.mean(changed_px[union_m]))

        mc_eff = mc | (ml & ~changed_px & not_jaw)
        ml_eff = ml | (mc & ~changed_px & not_jaw)
        inter = int(np.sum(mc_eff & ml_eff))
        union = int(np.sum(mc_eff | ml_eff))
        iou = inter / max(1, union)

        r_obj = min(0.042, max(0.012, 0.5 * (float(jaw_mm) / 1000.0)))
        z_surf = max(0.035, float(z_tcp_m) - 0.75 * r_obj)
        lever_m = max(0.026, 0.65 * (float(jaw_mm) / 1000.0))

        klt_yaw_deg = 0.0
        klt_inliers = 0
        core_roi = (yy >= int(0.32 * H)) & (yy <= int(0.95 * H)) & (xx >= int(0.18 * W)) & (xx <= int(0.82 * W))
        pts0 = cv2.goodFeaturesToTrack(
            g_c, maxCorners=120, qualityLevel=0.03, minDistance=6, mask=((mc_eff & core_roi).astype(np.uint8) * 255)
        )
        if pts0 is not None and len(pts0) >= 6:
            pts1, st, _ = cv2.calcOpticalFlowPyrLK(g_c, g_l, pts0, None, winSize=(21, 21), maxLevel=3)
            good = st.reshape(-1) == 1
            if int(np.sum(good)) >= 6:
                p0g, p1g = pts0[good].reshape(-1, 2), pts1[good].reshape(-1, 2)
                ix = np.clip(np.round(p1g[:, 0]).astype(int), 0, W - 1)
                iy = np.clip(np.round(p1g[:, 1]).astype(int), 0, H - 1)
                in_ml = ml_eff[iy, ix]
                if int(np.sum(in_ml)) >= 6:
                    M_aff, inl = cv2.estimateAffinePartial2D(
                        p0g[in_ml], p1g[in_ml], method=cv2.RANSAC, ransacReprojThreshold=3.5
                    )
                    if M_aff is not None:
                        klt_inliers = int(np.sum(inl)) if inl is not None else 0
                        if klt_inliers >= 5:
                            klt_yaw_deg = abs(math.degrees(math.atan2(float(M_aff[1, 0]), float(M_aff[0, 0]))))

        yc, xc = np.where(mc_eff & core_roi)
        yl, xl = np.where(ml_eff & core_roi)
        if len(xc) < 45 or len(xl) < 45:
            return {"rot_deg": 0.0, "hint": "sparse_mask"}
        dcx, dcy = float(xl.mean() - xc.mean()), float(yl.mean() - yc.mean())
        cent_deg = math.degrees(math.atan2(math.hypot(dcx, dcy) * z_surf / max(100.0, float(fx)), lever_m))

        r0, r1 = int(0.38 * H), int(0.88 * H)
        wc_rows = np.sum((mc_eff & core_roi)[r0:r1, :], axis=1).astype(np.float64)
        wl_rows = np.sum((ml_eff & core_roi)[r0:r1, :], axis=1).astype(np.float64)
        active_rows = (wc_rows > 20) | (wl_rows > 20)
        prof_l1 = (
            float(np.sum(np.abs(wl_rows[active_rows] - wc_rows[active_rows])))
            / max(1.0, float(np.sum(np.maximum(wc_rows[active_rows], wl_rows[active_rows]))))
            if int(np.sum(active_rows)) >= 15
            else 0.0
        )

        eff_deform = max(0.0, max(prof_l1, 1.0 - iou, 0.85 * changed_frac) - 0.055)
        profile_rot_deg = math.degrees(math.asin(min(1.0, eff_deform / 0.55)))
        if bg_intrusion:
            # Suppress outer silhouette jump caused by neighboring tabletop solids entering view during lift;
            # retain well-supported RANSAC KLT rigid twist or large core-only centroid swing.
            est_deg = float(klt_yaw_deg) if klt_inliers >= 6 else 0.0
            cent_deg = 0.0
            profile_rot_deg = 0.0
        else:
            est_deg = max(klt_yaw_deg, cent_deg * 1.12, profile_rot_deg)

        if bg_intrusion and est_deg <= 12.0:
            dir_hint = "stable_bg_intrusion_filtered"
        elif abs(dcy) >= abs(dcx) and est_deg > 10.0:
            dir_hint = "pitched_forward_away_from_wrist" if dcy < 0 else "pitched_down_toward_wrist_bottom"
        elif est_deg > 10.0:
            dir_hint = "tilted_right_in_wrist_view" if dcx > 0 else "tilted_left_in_wrist_view"
        elif klt_yaw_deg > 10.0:
            dir_hint = "in_plane_yaw_twist"
        else:
            dir_hint = "stable"

        return {
            "rot_deg": round(float(est_deg), 1),
            "silhouette_iou": round(float(iou), 3),
            "area_ratio": round(float(area_ratio), 3),
            "bg_intrusion_filtered": bg_intrusion,
            "changed_frac": round(float(changed_frac), 3),
            "profile_l1": round(float(prof_l1), 3),
            "in_plane_yaw_deg": round(float(klt_yaw_deg), 1),
            "centroid_swing_deg": round(float(cent_deg), 1),
            "shift_uv_px": [round(dcx, 1), round(dcy, 1)],
            "hint": dir_hint,
        }
    except Exception:
        return {"rot_deg": 0.0, "hint": "unavailable"}


# ---------------------------------------------------------------------------
# Main Controller Exposed as `ctrl` Inside the Persistent Python REPL
# ---------------------------------------------------------------------------

# Reach verification for free (non-guarded) motion. A settled free-space move ends within ~0.2 mm of its
# command, so a residual of several mm means the arm is resting against something.
REACH_TOL_MM = 6.0             # beyond this the result reports `reached=False`
REACH_FAIL_MM = 12.0           # beyond this the move is reported as failed (`ok=False`)
# Carrying limits for a payload held only by pad friction: keep the inertial load well below gravity
# (0.35 g) so that a grasp which holds the object at rest also holds it while the arm accelerates.
LOADED_TCP_ACC_MAX = 3.5       # m/s^2
LOADED_TCP_SPEED_MAX = 0.60    # m/s
LOADED_RETIME_MAX_STRETCH = 3.0
OBSTRUCTION_LAG_MM = 45.0      # command-vs-actual TCP lag that, when sustained, means a hard obstruction
OBSTRUCTION_LAG_STEPS = 3
# A free-space move keeps this much height above geometry the 3D map holds along its way (map sigma is a
# few mm, the arm trails a fast command by about a centimetre) and is only re-routed when it travels at least
# a gripper width sideways (a shorter move is a local adjustment at one site).
# Contact re-check: after one step of holding the command, an arm that still trails it by this share of the
# first reading is being held back (a free arm's first-order tracking removes well over half the gap per step).
CONTACT_RECHECK_KEEP = 0.6
# Jaw-gap change that means a held object moved between the pads (1 mm is the resolution of the gap reading,
# 1.5 mm is within normal pad compliance; the guarded moves use the same value).
IN_HAND_SHIFT_MM = 3.2
RUNAWAY_SEARCH_WALL_S = 240.0      # wall-clock a single code block may spend in IK/clearance queries with no sim step
RUNAWAY_SEARCH_MIN_QUERIES = 4096

# Wrist keyframes kept per camera for motion stereo (a keyframe is a path and two small matrices).
SCENE_KEYFRAMES_PER_WRIST_CAM = 240
# A stored wrist frame is worth a stereo inference only if its camera pose differs from every view already
# fused in its scene epoch: 25 mm of translation is a 10 % baseline at the usual 0.25 m viewing distance,
# and a rotation is converted with that same distance as its lever arm (0.1 rad moves the view by 25 mm).
SCENE_VIEW_NOVELTY_MIN_M = 0.025
SCENE_VIEW_ROTATION_LEVER_M = 0.25
# Frames fused per planner turn by the background worker (bounds the load one episode puts on a shard).
SCENE_BG_FRAMES_PER_TURN = 24
# Jaws that stopped this far short of the commanded gap are closed on something (the gap reading resolves ~1 mm).
JAW_BLOCKED_MARGIN_MM = 1.5
# Half the width of a fingertip pad at the pad centre: the finger hull narrows from 18.3 mm, 15 mm behind
# the tip, to 10 mm at the tip, and the pad centre lies midway between the two (bundled finger hulls).
PAD_HALF_WIDTH_M = 0.007
# An outline seen from above describes what the pads meet only while the fingers come down near the vertical.
OUTLINE_GRASP_MAX_TILT_DEG = 25.0
# Outline test for things that ride with a wrist camera (see `outline_persistence`): share of outline pixels
# that must stay in place to call something attached, share below which an attached object has moved,
# and the fewest outline pixels that make either statement meaningful.
ATTACHED_OUTLINE_SHARE = 0.50
MOVED_OUTLINE_SHARE = 0.40
MIN_OUTLINE_PX = 150


# A stereo depth that lies this far under the table top, on a sight line that enters the table top, cannot
# be measurement noise of the table (its plane residual is 1-2 mm): the stereo match itself is wrong there.
# Such pixels come in strips along the image border and beside occluding edges, where one exposure shows
# what the other does not (a few percent of a frame taken from a moving wrist); they are dropped together
# with a margin around them. When a tenth of a depth map is wrong in that way the pair as a whole failed.
BELOW_TABLE_TOL_M = 0.020
BAD_PAIR_PIXEL_SHARE = 0.10
BAD_DEPTH_MARGIN_PX = 7


def seen_through_table(pts_world: np.ndarray, cam_pos: np.ndarray) -> np.ndarray:
    """Which of `pts_world`, as measured from a camera at `cam_pos`, lie under the table top behind it.

    The table top is opaque. A point reported under it, on a sight line that crosses the table plane inside
    the workspace footprint, is a wrong depth; a point under table height seen past the table edge is not.
    """
    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    below = pts[:, 2] < TABLE_Z - BELOW_TABLE_TOL_M
    if cam[2] <= TABLE_Z or not below.any():
        return np.zeros(len(pts), dtype=bool)
    t = (cam[2] - TABLE_Z) / np.maximum(cam[2] - pts[:, 2], 1e-9)
    hit_xy = cam[None, :2] + t[:, None] * (pts[:, :2] - cam[None, :2])
    on_top = np.all((hit_xy >= WorldSceneModel.WS_MIN[None, :2]) & (hit_xy <= WorldSceneModel.WS_MAX[None, :2]), axis=1)
    return below & on_top


def opened_as_requested(jaw_mm, requested_mm):
    threshold = 76. if requested_mm is None else min(76., .82 * max(0., float(requested_mm)))
    return bool(jaw_mm >= threshold)


def motion_failed(move):
    """Nested free moves may have ok=True even when an obstruction stopped them."""
    return bool(not move.get("ok") or move.get("reach_note") or move.get("payload_dropped"))


def jaws_blocked(jaw_mm: float, g_cmd: float) -> bool:
    """True when the jaws stand open wider than they were commanded to: something is between the pads."""
    cmd_gap = cmd_to_unloaded_jaw_gap_mm(g_cmd) if float(g_cmd) >= 0.185 else 0.0
    return bool(float(jaw_mm) >= 2.65 and float(jaw_mm) - cmd_gap > JAW_BLOCKED_MARGIN_MM)


def outline_edges(gray_u8: np.ndarray) -> np.ndarray:
    """Intensity edges of a wrist image (boolean), after a light blur."""
    return cv2.Canny(cv2.GaussianBlur(gray_u8, (5, 5), 0), 40, 100) > 0


def outline_persistence(edges_a: np.ndarray, edges_b: np.ndarray, zone: np.ndarray) -> Tuple[float, int]:
    """Share of the outline pixels of image A inside `zone` that image B also has at the same place (+-2 px).

    Two wrist images taken from different camera poses show the scene shifted by parallax, so its outlines
    do not coincide; whatever is rigidly attached to the camera (a held object) appears at the same pixels in
    both. Returns `(share, number of outline pixels of A in the zone)`.
    """
    e_a = edges_a & zone
    n_a = int(np.count_nonzero(e_a))
    if n_a == 0:
        return 0.0, 0
    e_b = cv2.dilate(edges_b.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    return float(np.count_nonzero(e_a & e_b)) / float(n_a), n_a


class XingHanController:
    """25 Hz joint-space closed-loop controller exposed to the planner as `ctrl`."""

    def __init__(
        self,
        bridge: ActionStepBridge,
        cal: Step0Calibrator,
        kin: ModeAKinematicsEngine,
        perception: PerceptionClient,
        ledger: EpisodeWorkspaceLedger,
    ):
        self.bridge = bridge
        self.cal = cal
        self.kin = kin
        self.perception = perception
        self.ledger = ledger
        self.frame_history = FrameHistory(max_len=SCENE_KEYFRAMES_PER_WRIST_CAM)
        self.scene_model = WorldSceneModel(save_npz_path=str(self.ledger.root / "scene_cloud.npz"))
        # Fusion of stored wrist frames into the scene model: camera poses already fused (per scene epoch),
        # frames waiting for a stereo partner, and the worker that fuses while the planner is thinking.
        self._fused_view_poses: List[Tuple[int, np.ndarray, np.ndarray]] = []
        self.scene_depth_maps_rejected = 0
        self._scene_pair_retry: Dict[Tuple[str, int], int] = {}
        self._scene_lock = threading.Lock()
        self._bg_fuse_stop = threading.Event()
        self._bg_fuse_thread: Optional[threading.Thread] = None
        self._bg_fuse_inflight: Optional[Tuple[str, int]] = None
        self._bg_fuse_last: Dict[str, Any] = {}
        # (camera, step) of a saved depth map -> steps of the frames it was triangulated against
        self._depth_src_steps: Dict[Tuple[str, int], List[int]] = {}
        # Wrist-camera view of what each gripper holds: {"start_step", "frames": [(step, edges, cam position)],
        # "template": outline pixels of the held object, "low_streak"}; and what was seen after each release.
        self._hold_view: Dict[str, Dict[str, Any]] = {}
        self._in_hand_shift_visual: Dict[str, Tuple[int, float]] = {}
        self._gripper_zone_poly: Dict[str, np.ndarray] = {}
        self._pad_watch = {}
        self._pad_events = {}
        self._release_events: List[Dict[str, Any]] = []
        # step -> (blurred grey head image, robot silhouette) for the scene-at-rest check
        self._head_gray_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        obs0 = bridge.latest_obs()
        self.q0: Dict[str, np.ndarray] = {
            "left": self._read_arm_q(obs0, "left").copy(),
            "right": self._read_arm_q(obs0, "right").copy(),
        }
        self._latched_grip: Dict[str, float] = {
            "left": float(self._read_grip(obs0, "left")),
            "right": float(self._read_grip(obs0, "right")),
        }
        self._holding: Dict[str, Optional[str]] = {"left": None, "right": None}
        # Per-arm state of the current hold: jaw-gap watch [reference gap, closed-reading streak], the last
        # in-hand shift (step, jaw-gap change), the step a payload was lost, and the held-object 3D model.
        self._hold_watch: Dict[str, List[Any]] = {"left": [None, 0], "right": [None, 0]}
        self._in_hand_shift: Dict[str, Tuple[int, float]] = {}
        self._payload_lost_step: Dict[str, int] = {}
        self._held_models: Dict[str, Dict[str, Any]] = {}
        # obj_id -> (lowest flat top, highest top) allowed by its two-view silhouette hull
        self._hull_top_bounds: Dict[str, Tuple[float, float]] = {}
        self._bracing_arm: Optional[str] = None
        self._turn_counter: int = 0
        self._preview_counter: int = 0
        self._mask_seq: int = 0
        self._mask_store: Dict[str, Dict[str, Any]] = {}
        self._last_manip_context: Optional[Dict[str, Any]] = None
        self.pending_images: List[str] = []
        self._step_robot_snapshots: Dict[int, Dict[str, Any]] = {}
        self.last_pick_result: Optional[Dict[str, Any]] = None
        self.last_anomaly: Optional[Dict[str, Any]] = None
        self.last_event_wrist_cam: Optional[str] = None
        self._action_log_depth: int = 0
        # Nesting depth of acting primitives, and what went wrong in the code block now running (see `_before_action`)
        self._acting_depth: int = 0
        self._block_upsets: List[str] = []
        self._acting_name = ""
        self._acting_step0 = 0
        self._carried_in: set = set()
        self._compute_mark_s: float = time.monotonic()
        self._compute_queries: int = 0
        self.kin.compute_guard = self._compute_guard
        # Camera-geometry helpers called without `obs` use the current observation.
        self.cal.default_obs_provider = self.bridge.latest_obs
        self._step0_wrist_rgb: Dict[str, np.ndarray] = {}
        for _wcam in ("cam_left_wrist", "cam_right_wrist"):
            if _wcam in obs0.get("vision", {}) and "color" in obs0["vision"][_wcam]:
                self._step0_wrist_rgb[_wcam] = np.asarray(obs0["vision"][_wcam]["color"], dtype=np.uint8).copy()

        # Record Step-0 observation into workspace and FrameHistory
        self._record_obs(obs0, save_disk=True)

    def help(self, name: Optional[str] = None) -> str:
        """0-step reference lookup: complete signature, defaults and notes of a `ctrl` / `ctrl.kin` / `ctrl.cal` function.

        `ctrl.help()` lists every public function; `ctrl.help("insert")` or `ctrl.help("kin.solve_ik")` returns the
        full argument list (including the optional arguments the short reference omits) plus its reference notes.
        """
        groups = {"queries": QUERIES, "actions": ACTIONS, "plan edits": PLAN_EDITS}
        exposed = QUERIES | ACTIONS | PLAN_EDITS
        for sub in ("kin", "cal"):
            cls = type(getattr(self, sub))
            names = {
                f"{sub}.{k}"
                for k in dir(cls)
                if not k.startswith("_")
                and k != "calibrate_from_step0"
                and callable(getattr(cls, k, None))
            }
            groups[sub] = names
            exposed = exposed | names
        if name is None or not str(name).strip():
            return "\n".join(
                section + " — " + ", ".join(sorted(keys)) for section, keys in groups.items()
            )
        key = str(name).strip().strip("`").removeprefix("ctrl.").split("(")[0].strip()
        if key not in exposed:
            near = difflib.get_close_matches(key, sorted(exposed), n=6, cutoff=0.4)
            return f"Unknown skill {key!r}. Closest matches {near}"
        obj = self
        for part in key.split("."):
            obj = getattr(obj, part)
        if key == "solve_pick_and_orient":
            obj = self._solve_pick_and_orient_impl
        out = [f"ctrl.{key}"]
        if callable(obj):
            try:
                out[0] = f"ctrl.{key}{inspect.signature(obj)}"
            except (TypeError, ValueError):
                pass
            doc = inspect.getdoc(obj)
            if doc:
                out.append(doc)
        else:
            out.append(f"(attribute, value type {type(obj).__name__})")
        ref = FULL_REFERENCE.get(key)
        if ref:
            out.append("Reference notes: " + ref)
        return "\n".join(out)

    def __getattr__(self, name: str) -> Any:
        public_attrs = [a for a in dir(type(self)) if not a.startswith("_")] + [
            "cal", "kin", "ledger", "scene_model", "last_pick_result", "last_anomaly"
        ]
        near = difflib.get_close_matches(name, sorted(set(public_attrs)), n=4, cutoff=0.45)
        hint = f" Did you mean: {', '.join(near)}?" if near else ""
        if name in ("_last_obs", "_get_obs", "get_obs", "obs"):
            hint = " Use `ctrl.latest_obs()` or `ctrl.get_rgb(cam)`."
        raise AttributeError(f"'XingHanController' object has no attribute {name!r}.{hint}")

    @staticmethod
    def _read_arm_q(obs: dict, arm: str) -> np.ndarray:
        return np.asarray(obs["state"][f"{arm}_arm_joint_state"], dtype=np.float64).reshape(-1)[:6]

    @staticmethod
    def _read_grip(obs: dict, arm: str) -> float:
        return float(np.asarray(obs["state"][f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)[0])

    def _build_action(
        self,
        q_left: np.ndarray,
        g_left: float,
        q_right: np.ndarray,
        g_right: float,
    ) -> Dict[str, np.ndarray]:
        ql = np.clip(np.asarray(q_left, dtype=np.float64).reshape(6), SAFE_LO, SAFE_HI)
        qr = np.clip(np.asarray(q_right, dtype=np.float64).reshape(6), SAFE_LO, SAFE_HI)
        return {
            "left_arm_joint_state": ql.astype(np.float32),
            "left_ee_joint_state": np.array([float(np.clip(g_left, 0.0, 1.0))], dtype=np.float32),
            "right_arm_joint_state": qr.astype(np.float32),
            "right_ee_joint_state": np.array([float(np.clip(g_right, 0.0, 1.0))], dtype=np.float32),
        }

    def _record_obs(self, obs: dict, save_disk: bool = False) -> Dict[str, str]:
        step = self.bridge.step_count
        paths: Dict[str, str] = {}
        if save_disk or (step % 4 == 0):
            fk_info = {}
            snap_arms: Dict[str, Any] = {}
            for arm in ("left", "right"):
                q = self._read_arm_q(obs, arm)
                T_tcp = self.cal.get_tcp_T_world(arm, q)
                g_obs = float(self._read_grip(obs, arm))
                g_cmd = float(self._latched_grip[arm])
                jaw_mm = float(estimated_jaw_gap_mm(g_obs, g_cmd=g_cmd))
                hold_id = self._holding[arm]
                # holding something = a registered hold, or jaws that could not close to their commanded gap
                carrying = bool(hold_id is not None or jaws_blocked(jaw_mm, g_cmd))
                fk_info[arm] = {
                    "q": [round(float(x), 4) for x in q],
                    "tcp_m": [round(float(x), 4) for x in T_tcp[:3, 3]],
                    "grip_obs": round(g_obs, 4),
                    "jaw_mm": round(jaw_mm, 2),
                    "grip_cmd": round(g_cmd, 4),
                    "carrying": carrying,
                }
                snap_arms[arm] = {
                    "q": q.copy(),
                    "T_tcp": T_tcp.copy(),
                    "jaw_mm": jaw_mm,
                    "g_cmd": g_cmd,
                    "holding": hold_id,
                    "carrying": carrying,
                }
            self._step_robot_snapshots[int(step)] = snap_arms
            paths = self.ledger.save_step_obs(step, obs, fk_info=fk_info)
            for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                if cam in paths:
                    K, T_w_cv = self.cal.get_camera_matrices(cam, obs)
                    self.frame_history.push(cam, paths[cam], K, T_w_cv, step)
            try:
                self._watch_held_views(obs, int(step))
            except Exception:
                pass
        return paths

    def mark_compute_start(self) -> None:
        """Restart the runaway-search clock (called when a code block starts and at every simulation step)."""
        self._compute_mark_s = time.monotonic()
        self._compute_queries = 0

    def begin_code_block(self) -> None:
        """Called when a planner code block starts: nothing has gone wrong in it yet."""
        self._block_upsets = []
        self._acting_depth = 0
        self.mark_compute_start()

    def _note_payload_lost(self, arm: str, tcp_xy_m: Sequence[float]) -> None:
        """A gripper that was closed on something reads closed on nothing: the object left it without being released.

        An action that set out carrying that object stops right here. What is left of it (the rest of the
        transfer, the descent, the release, the retreat) would only sweep an empty gripper through the scene.
        A grasp the action made itself and then lost is not stopped: the action reports that miss. Neither is
        `finish`, which must reach the terminal posture whatever happens.
        """
        carried_in = arm in self._carried_in
        self._clear_dropped_holding_state(arm, drop_xy_m=tcp_xy_m)
        self.last_event_wrist_cam = f"cam_{arm}_wrist"
        step_now = int(self.bridge.step_count)
        seen_at = self._payload_lost_step.get(arm)
        self._payload_lost_step[arm] = step_now
        if seen_at is None or step_now - int(seen_at) > 3:  # the same loss is noticed by two watchers
            self._block_upsets.append(f"the {arm} gripper lost what it was holding at step {step_now}")
        if self._acting_depth > 0 and carried_in and self._acting_name != "finish" and self._block_upsets:
            self._record_metric(
                self._acting_step0, f"{self._acting_name}(...)", "Complete with the carried object",
                f"Stopped at step {step_now}: the {arm} gripper lost what it was holding", [0, 0, 0], 0.0,
                "STOPPED_PAYLOAD_LOST",
            )
            self._pause_block(f"inside `ctrl.{self._acting_name}(...)`, which was stopped at that step")

    def _pause_block(self, where: str) -> None:
        upsets, self._block_upsets = self._block_upsets, []
        raise ExecutionPause(
            f"[CODE BLOCK STOPPED {where}] In this block: " + "; ".join(upsets) + ". "
            "The remaining statements were not run, because they were written for the case that this had worked. "
            "Nothing else was changed: the robot is where it stopped (see the state below and the attached views). "
            "Re-measure what may have moved and continue from the actual situation."
        )

    def _before_action(self, name: str) -> None:
        """Stop the code block instead of starting `name` when an earlier action of the block went wrong.

        A block is written as one plan: each statement assumes the ones before it did what they were meant to.
        Once a held object has been lost or an action has reported failure, the statements that follow would act
        on a scene that is not the one they were written for (open the jaws somewhere else, carry nothing to a
        target, push on with a blocked arm). The block ends here and the planner gets the actual state back.
        """
        if self._block_upsets:
            self._pause_block(f"before `ctrl.{name}(...)`")

    def _after_action(self, name: str, step0: int, res: Any) -> None:
        """Latch a failed action for the rest of the submitted program."""
        if isinstance(res, dict) and res.get("ok") is False:
            why = res.get("reason") or res.get("stall_reason") or res.get("stage") or res.get("error") or "no reason given"
            self._block_upsets.append(
                f"`{name}` (steps {step0}->{int(self.bridge.step_count)}) ended with ok=False ({str(why)[:160]})"
            )

    def _compute_guard(self) -> None:
        """Bound kinematic searches that neither finish nor advance the simulation.

        Raises inside the offending IK / clearance query once a single code block has issued a very large
        number of them over several minutes of wall-clock with no simulation step in between.
        """
        self._compute_queries += 1
        if self._compute_queries < RUNAWAY_SEARCH_MIN_QUERIES or (self._compute_queries & 0xFF):
            return
        elapsed = time.monotonic() - self._compute_mark_s
        if elapsed > RUNAWAY_SEARCH_WALL_S:
            n_q = self._compute_queries
            self.mark_compute_start()
            raise TimeoutError(
                f"Kinematic search stopped: {n_q} IK/clearance queries over {elapsed:.0f}s of wall-clock without a "
                "simulation step. Reduce the candidate set, or delegate the search to a built-in solver "
                "(solve_pose / solve_pick_and_orient / handover)."
            )

    def _send_step(self, qL: np.ndarray, gL: float, qR: np.ndarray, gR: float, save_disk: bool = False) -> dict:
        self._compute_mark_s = time.monotonic()
        self._compute_queries = 0
        self._latched_grip["left"] = float(np.clip(gL, 0.0, 1.0))
        self._latched_grip["right"] = float(np.clip(gR, 0.0, 1.0))
        act = self._build_action(qL, self._latched_grip["left"], qR, self._latched_grip["right"])
        obs = self.bridge.step(act)
        save_event = self._watch_pads(obs)
        self._record_obs(obs, save_disk=save_disk or save_event)
        self._watch_held_payloads(obs)
        return obs

    def _pad_model(self, arm, obs):
        if arm not in self._pad_watch:
            cam = f"cam_{arm}_wrist"
            mask = self._project_arm_gripper_mask_in_cam(arm, cam, obs, jaw_mm_override=0.0, dilate_px=0)
            tcp = self.cal.get_tcp_T_world(arm, self._read_arm_q(obs, arm))[:3, 3]
            uv = self.cal.project_world_to_pixel(tcp, cam, obs)
            self._pad_watch[arm] = evidence.PadVisibility(mask, uv, self.cal.intr_wrist.K[0, 0] / uv[2])
        return self._pad_watch[arm]

    def _watch_pads(self, obs):
        step = self.bridge.step_count
        save = False
        for arm in motion.ARMS:
            cmd = self._latched_grip[arm]
            img = obs.get("vision", {}).get(f"cam_{arm}_wrist", {}).get("color")
            if cmd > 0.18 or estimated_jaw_gap_mm(self._read_grip(obs, arm), cmd) > 2.65 or img is None:
                if arm in self._pad_watch:
                    self._pad_watch[arm].reset()
                self._pad_events.pop(arm, None)
                continue
            watch = self._pad_model(arm, obs)
            reading = watch.observe(step, np.asarray(img))
            if reading and reading["newly_exposed"]:
                self._pad_events[arm] = reading
                self.last_event_wrist_cam = f"cam_{arm}_wrist"
                save = True
            if watch.streak == 2:
                save = True
        return save

    def pinch_evidence(self, arm, show=False):
        """Measured jaw gap and wrist visibility for a near-zero-gap hold.

        A newly exposed finger surface suggests loss of coverage. It never
        establishes capture or detachment by itself. show adds wrist crops.
        """
        model = self._pad_watch.get(arm)
        current = self.get_tcp_pose(arm)
        event = self._pad_events.get(arm)
        result = dict(
            arm=arm,
            jaw_mm=current["jaw_mm"],
            capture_verified=None,
            visibility=model.latest if model else {},
            last_uncovering=event,
        )
        if show and model:
            u, v = model.uv
            steps = [self.bridge.step_count]
            if event:
                steps = [event["reference_step"], event["step"], *steps]
            elif model.ref_step is not None:
                steps.insert(0, model.ref_step)
            for step in dict.fromkeys(steps):
                saved = max((s for s in self.ledger.step_paths if s <= step), default=None)
                if saved is not None:
                    self.load_crop(
                        saved, f"cam_{arm}_wrist", [u - 100, v - 125, u + 100, v + 75], zoom=1.5
                    )
        return result

    def _uncovering(self, since):
        return {
            arm: e for arm, e in self._pad_events.items() if e["step"] > since and e["since"] <= since
        }

    def _watch_held_payloads(self, obs: dict) -> None:
        """Clear a hold whose jaws have collapsed shut, whichever arm is moving.

        Motion loops only watch the arm they drive; a payload can also leave the other gripper (for example
        right after a transfer). A hold that began with a readable jaw gap and now reads closed for two
        consecutive steps under an unchanged closing command has lost its payload.
        """
        watch = self._hold_watch
        for arm in ("left", "right"):
            ref_and_streak = watch[arm]
            if self._holding.get(arm) is None or self._latched_grip[arm] > 0.18:
                ref_and_streak[0], ref_and_streak[1] = None, 0
                self._in_hand_shift.pop(arm, None)
                if self._holding.get(arm) is None:
                    self._held_models.pop(arm, None)
                continue
            try:
                jaw = float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=self._latched_grip[arm]))
            except Exception:
                continue
            if ref_and_streak[0] is None:
                ref_and_streak[0] = jaw
                continue
            if float(ref_and_streak[0]) >= 3.5 and jaw < 1.2:
                ref_and_streak[1] += 1
                if ref_and_streak[1] >= 2:
                    ref_and_streak[0], ref_and_streak[1] = None, 0
                    self._note_payload_lost(arm, self.cal.get_tcp_T_world(arm, self._read_arm_q(obs, arm))[:2, 3])
            else:
                ref_and_streak[1] = 0

    def latest_obs(self) -> dict:
        """Return latest environment observation dictionary (`state` and `vision`)."""
        return self.bridge.latest_obs()

    def _estimate_finish_steps_needed(self, obs: Optional[dict] = None) -> int:
        cur_obs = obs if obs is not None else self.bridge.latest_obs()
        need_lift = 0
        max_home_dq = 0.0
        for arm in ("left", "right"):
            q = self._read_arm_q(cur_obs, arm)
            tcp_z = float(self.cal.get_tcp_T_world(arm, q)[2, 3])
            if tcp_z < TABLE_Z + 0.16:
                need_lift = max(need_lift, 9)
            max_home_dq = max(max_home_dq, float(np.max(np.abs(q - self.q0[arm]))))
        home_steps = int(math.ceil(max_home_dq / MotionRegime.EMPTY_TRANSIT_HOME)) + 6
        return max(26, 5 + need_lift + home_steps)

    def _retime_for_held_payload(self, arm: str, q_start: np.ndarray, traj: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Retain the joint polyline and slow locally at bends, including departure and arrival.

        Path length is measured in metres of TCP travel or the equivalent time at
        the input stream's peak joint rate, whichever takes longer. A forward and
        backward pass bounds the speed reachable at each knot. Verify the sampled
        commands by FK since even a straight joint segment can bend in world space.
        """
        if len(traj) < 3:
            return list(traj)
        full = np.vstack([q_start, *traj]).astype(np.float64)
        vmax = LOADED_TCP_SPEED_MAX * DT_STEP
        acc = LOADED_TCP_ACC_MAX * DT_STEP ** 2

        def positions(q):
            return np.array([self.cal.get_tcp_T_world(arm, row)[:3, 3] for row in q])

        def required_scale(x):
            v = np.diff(x, axis=0)
            a = np.diff(v, axis=0, prepend=np.zeros((1, 3)), append=np.zeros((1, 3)))
            return max(np.linalg.norm(v, axis=1).max() / vmax,
                       math.sqrt(np.linalg.norm(a, axis=1).max() / acc))

        tcp = positions(full)
        if required_scale(tcp) <= 1.0:
            return list(traj)

        dq = np.abs(np.diff(full, axis=0)).max(axis=1)
        moving = np.flatnonzero(dq > 1e-10)
        if len(moving) < 2 or len(moving) != moving[-1] + 1:
            return list(traj)
        # Preserve any explicit final dwell.
        m = len(moving)
        dp = np.diff(tcp[:m + 1], axis=0)
        ds = np.maximum(np.linalg.norm(dp, axis=1), dq[:m] * (vmax / dq.max()))
        tangent = dp / ds[:, None]
        bend = np.linalg.norm(np.diff(tangent, axis=0), axis=1)
        # At a kink the velocity vector must change within one control period.
        speed = np.zeros(m + 1)
        speed[1:m] = np.minimum(vmax, .85 * acc / np.maximum(bend, 1e-9))
        for i in range(1, m):
            speed[i] = min(speed[i], math.sqrt(speed[i-1]**2 + 1.8 * acc * ds[i-1]))
        for i in range(m-1, 0, -1):
            speed[i] = min(speed[i], math.sqrt(speed[i+1]**2 + 1.8 * acc * ds[i]))

        # Solve a triangular or trapezoidal speed profile within each segment.
        # Two closely spaced bends may both demand a slow entry, yet the middle
        # of a long connecting segment can still be traversed at cruise speed.
        a = .90 * acc
        v0, v1 = speed[:-1], speed[1:]
        peak = np.minimum(vmax, np.sqrt(a * ds + .5 * (v0**2 + v1**2)))
        rise, fall = (peak - v0) / a, (peak - v1) / a
        dt = (ds + .5 * a * (rise**2 + fall**2)) / peak
        times = np.r_[0., dt.cumsum()]
        n = max(m, math.ceil(times[-1]))
        for _ in range(6):
            if n > m * LOADED_RETIME_MAX_STRETCH + 4:
                break
            ticks = np.linspace(0., times[-1], n + 1)[1:]
            idx = np.searchsorted(times[1:], ticks).clip(0, m - 1)
            t = ticks - times[idx]
            dx = peak[idx] * t - .5 * a * (rise[idx]**2 - np.maximum(0., rise[idx]-t)**2
                                            + np.maximum(0., t-dt[idx]+fall[idx])**2)
            alpha = np.clip(dx / ds[idx], 0., 1.)
            samples = full[idx] + alpha[:, None] * (full[idx+1] - full[idx])
            samples[-1] = full[m]
            scale = required_scale(np.vstack([tcp[0], positions(samples)]))
            if scale <= 1.0 + 1e-8:
                return [*samples, *full[m+1:]]
            n = math.ceil(n * scale * 1.01)
        return self._uniform_payload_timing(arm, q_start, traj)

    def _uniform_payload_timing(self, arm: str, q_start: np.ndarray, traj: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Stretch a joint trajectory in time so the TCP stays inside the loaded speed / acceleration limits.

        The path through joint space is unchanged; only its timing is dilated (and smoothed so the dilation
        lowers acceleration quadratically). Trajectories already inside the limits are returned as they are.
        """
        traj = [np.asarray(q, dtype=np.float64).reshape(6) for q in traj]
        if len(traj) < 3:
            return traj
        full = np.vstack([np.asarray(q_start, dtype=np.float64).reshape(1, 6), np.vstack(traj)])
        tcp = np.array([self.cal.get_tcp_T_world(arm, q)[:3, 3] for q in full])
        vel = np.linalg.norm(np.diff(tcp, axis=0), axis=1) / DT_STEP
        acc = np.linalg.norm(np.diff(tcp, n=2, axis=0), axis=1) / (DT_STEP * DT_STEP)
        k = max(
            1.0,
            float(vel.max()) / LOADED_TCP_SPEED_MAX,
            math.sqrt(float(acc.max()) / LOADED_TCP_ACC_MAX) if len(acc) else 1.0,
        )
        k = min(k, LOADED_RETIME_MAX_STRETCH)
        if k < 1.08:
            return traj
        n_new = int(math.ceil(len(traj) * k))
        t = np.minimum((np.arange(n_new) + 1.0) / k, float(len(traj)))
        i0 = np.floor(t).astype(int)
        i1 = np.minimum(i0 + 1, len(traj))
        w = (t - i0)[:, None]
        stretched = (1.0 - w) * full[i0] + w * full[i1]
        win = max(2, int(round(k)) + 1)
        padded = np.vstack([np.repeat(full[:1], win - 1, axis=0), stretched, np.repeat(full[-1:], win - 1, axis=0)])
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smooth = np.vstack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(6)]).T
        out = [smooth[i].copy() for i in range(1, len(smooth))]
        out[-1] = full[-1].copy()
        return out

    def _note_in_hand_shift(self, arm: str, d_jaw_mm: float) -> None:
        """Remember that the object held by `arm` moved between the pads (its pose in the hand is no longer the grasp pose)."""
        self._in_hand_shift[arm] = (int(self.bridge.step_count), float(d_jaw_mm))
        hm = self._held_models.get(arm)
        if hm is not None:
            hm["shifted_step"] = int(self.bridge.step_count)

    # -----------------------------------------------------------------------
    # What the wrist camera shows between the fingers, and where released objects ended up
    # -----------------------------------------------------------------------

    def _gripper_zone(self, arm: str, obs: dict, step_idx: Optional[int] = None, shape_hw: Tuple[int, int] = (480, 640)) -> np.ndarray:
        """Wrist-image region where an object held by `arm` appears (boolean), the robot's own links left out.

        The wrist camera and the fingers sit on the same link, so the volume between and just beyond the pads
        (a box of -20..+60 mm along the fingers, +-25 mm across the pads, +-30 mm in pad height around the
        TCP) always projects to the same image region.
        """
        cam = f"cam_{arm}_wrist"
        K, T_w_cv = self.cal.get_camera_matrices(cam, obs)
        poly = self._gripper_zone_poly.get(arm)
        if poly is None:
            T_tcp = self.cal.get_tcp_T_world(arm, self._read_arm_q(obs, arm))
            box = np.array(
                [[x, y, z] for x in (-0.02, 0.06) for y in (-0.025, 0.025) for z in (-0.03, 0.03)], dtype=np.float64
            )
            p_w = box @ T_tcp[:3, :3].T + T_tcp[:3, 3]
            T_cv_w = inv_T(T_w_cv)
            p_c = p_w @ T_cv_w[:3, :3].T + T_cv_w[:3, 3]
            p_c = p_c[p_c[:, 2] > 0.02]
            px = np.column_stack([K[0, 0] * p_c[:, 0] / p_c[:, 2] + K[0, 2], K[1, 1] * p_c[:, 1] / p_c[:, 2] + K[1, 2]])
            poly = cv2.convexHull(np.clip(px, -2000, 3000).astype(np.int32))
            self._gripper_zone_poly[arm] = poly
        zone = np.zeros(shape_hw, dtype=np.uint8)
        cv2.fillConvexPoly(zone, poly, 1)
        robot = self._robot_self_mask_in_view(K, T_w_cv, shape_hw, obs, step_idx=step_idx, dilate_px=9)
        return (zone > 0) & ~robot

    def _something_rides_with_camera(self, cam_name: str, ref_fr: Dict[str, Any], src_frs: Sequence[Dict[str, Any]]) -> bool:
        """True when the wrist images of a stereo pair show an object fixed between the fingers.

        Needed for grippers that are neither wide open nor known to hold anything: an object carried along
        looks the same in both exposures, would be triangulated at a meaningless range, and must not be fused.
        """
        arm = "left" if "left" in cam_name else "right"
        snap = self._step_robot_snapshots.get(int(ref_fr["step"]))
        if snap is None or arm not in snap or float(snap[arm]["jaw_mm"]) >= 82.0:
            return False  # jaws wide open: nothing can be held
        g_ref = cv2.imread(str(ref_fr["image_path"]), cv2.IMREAD_GRAYSCALE)
        if g_ref is None:
            return True
        obs = self.bridge.latest_obs()
        zone = self._gripper_zone(arm, obs, step_idx=int(ref_fr["step"]), shape_hw=g_ref.shape[:2])
        e_ref = outline_edges(g_ref)
        for s_fr in src_frs:
            g_src = cv2.imread(str(s_fr["image_path"]), cv2.IMREAD_GRAYSCALE)
            if g_src is None or g_src.shape != g_ref.shape:
                return True
            z_pair = zone & self._gripper_zone(arm, obs, step_idx=int(s_fr["step"]), shape_hw=g_ref.shape[:2])
            share, n_px = outline_persistence(e_ref, outline_edges(g_src), z_pair)
            if n_px >= MIN_OUTLINE_PX and share >= ATTACHED_OUTLINE_SHARE:
                return True
        return False

    def _watch_held_views(self, obs: dict, step: int) -> None:
        """Follow, in the wrist image, the object each gripper holds; note when it moves in the hand.

        A held object is fixed in its wrist camera's image while the background slides past. Its outline is
        learned from two views taken after the grasp with the camera at least 20 mm apart (pixels whose
        outline stayed in place), then checked at every saved step: when less than `MOVED_OUTLINE_SHARE` of
        that outline is still in place for three saved steps in a row, the object looks different: it moved in
        the hand, or its own appearance changed (a container emptied, highlights on a glossy surface).
        """
        for arm in ("left", "right"):
            if self._holding.get(arm) is None:
                self._hold_view.pop(arm, None)
                self._in_hand_shift_visual.pop(arm, None)
                continue
            cam = f"cam_{arm}_wrist"
            vis = obs.get("vision", {}).get(cam, {})
            if "color" not in vis:
                continue
            hv = self._hold_view.setdefault(arm, {"start_step": int(step), "frames": [], "template": None, "low_streak": 0})
            gray = cv2.cvtColor(np.asarray(vis["color"], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            edges = outline_edges(gray)
            zone = self._gripper_zone(arm, obs, step_idx=step, shape_hw=gray.shape[:2])
            cam_pos = self.cal.get_camera_matrices(cam, obs)[1][:3, 3].copy()
            if hv["template"] is None:
                for _, e_old, pos_old in hv["frames"]:
                    if float(np.linalg.norm(cam_pos - pos_old)) < 0.020:
                        continue
                    share, n_px = outline_persistence(e_old, edges, zone)
                    kept = e_old & zone & (cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0)
                    if n_px >= MIN_OUTLINE_PX and int(np.count_nonzero(kept)) >= MIN_OUTLINE_PX:
                        hv["template"] = kept
                        hv["frames"] = []
                        break
                if hv["template"] is None:
                    hv["frames"] = (hv["frames"] + [(int(step), edges, cam_pos)])[-6:]
                continue
            share, _ = outline_persistence(hv["template"], edges, hv["template"])
            if share < MOVED_OUTLINE_SHARE:
                hv["low_streak"] += 1
                if hv["low_streak"] >= 3:
                    self._in_hand_shift_visual[arm] = (int(step), float(share))
                    # The image alone cannot tell a shift in the hand from a change of the object's own look
                    # (contents poured out, highlights moving over a glossy surface): it is reported as what
                    # was seen, and the 3D model of the held object is only given up when the jaws moved too.
                    self._attach_visual_residual_to_latest(
                        f"held_by_{arm}",
                        f"held_by_{arm}: looks different in the wrist camera at step {int(step)} "
                        f"({100.0 * float(share):.0f}% of its outline still in place): moved in the gripper, "
                        f"or its appearance changed",
                    )
                    if arm in self._in_hand_shift:
                        hm = self._held_models.get(arm)
                        if hm is not None:
                            hm["shifted_step"] = int(step)
                    self.last_event_wrist_cam = cam
                    # learn the outline again from the new pose in the hand
                    hv["template"], hv["frames"], hv["low_streak"] = None, [(int(step), edges, cam_pos)], 0
            else:
                hv["low_streak"] = 0

    def _evidence_view(self, step, cache):
        if step not in cache:
            path = self.ledger.step_paths.get(step, {}).get("cam_head")
            if not path or step not in self._step_robot_snapshots:
                return None
            image = cv2.imread(path)
            if image is None:
                return None
            K, T = self.cal.get_camera_matrices("cam_head")
            hidden = self._robot_self_mask_in_view(
                K, T, image.shape[:2], self.bridge.latest_obs(), step_idx=step, dilate_px=7, all_links=True
            )
            if len(cache) >= 10:
                cache.pop(next(iter(cache)))
            cache[step] = image, hidden
        return cache[step]

    def _scene_comparison(self, before_step, after_step=None):
        """Compare visible head regions between saved steps. Returns a BGR image or None."""
        end = int(self.bridge.step_count if after_step is None else after_step)
        steps = self.ledger.step_paths
        old = max((i for i in steps if i <= int(before_step)), default=None)
        new = max((i for i in steps if i <= end), default=None)
        if old is None or new is None or old >= new:
            return None
        cache = {}
        return evidence.change_sheet(self._evidence_view(old, cache), self._evidence_view(new, cache), old, new)

    def check_change(self, xyz, before_step, radius_m=.035, after_step=None, annotate=False):
        """Compare the head view near xyz before and after an action at zero step cost.

        Returns actual saved frame numbers, visibility, and a change state. A distinct
        patch can include surface statistics from trusted depth acquired AFTER before_step.
        The patch is evidence of change, not a verified object identity or a goal verdict.
        Use a reference step when the region was clear. No simulation commands are sent.
        """
        end = int(self.bridge.step_count if after_step is None else after_step)
        if end > self.bridge.step_count or not 0 <= int(before_step) < end:
            return {"ok": False, "state": "missing_frames"}
        if end == self.bridge.step_count and end not in self.ledger.step_paths:
            self._record_obs(self.bridge.latest_obs(), save_disk=True)
        steps = self.ledger.step_paths
        old = max((i for i in steps if i <= int(before_step)), default=None)
        new = max((i for i in steps if i <= end), default=None)
        if old is None or new is None or old >= new:
            return {"ok": False, "state": "missing_frames"}
        result, tiles = self._compare_region(xyz, radius_m, old, new, int(before_step), {})
        if annotate and tiles:
            dest = self.ledger.crops_dir / f"change_{old}_{new}_{len(self.pending_images)}.jpg"
            if cv2.imwrite(str(dest), np.hstack(tiles)):
                self.pending_images.append(str(dest))
                result["image"] = str(dest)
        return result

    def _compare_region(self, xyz, radius_m, old, new, since, cache):
        point = np.asarray(xyz, dtype=float).reshape(3)
        radius = float(np.clip(radius_m, .012, .12))
        uvz = self.cal.project_world_to_pixel(point, "cam_head")
        result = {"ok": False, "before_step": int(old), "after_step": int(new), "surface": None}
        if uvz is None:
            return dict(result, state="outside"), []
        K, T = self.cal.get_camera_matrices("cam_head")
        radius_px = max(6, round(radius * K[0, 0] / uvz[2]))
        a, b = self._evidence_view(old, cache), self._evidence_view(new, cache)
        if a is None or b is None or a[0].shape != b[0].shape:
            return dict(result, state="missing_frames"), []
        uv = uvz[:2]
        check = evidence.compare_views(a[0], b[0], a[1] | b[1], uv, radius_px)
        mask = check.pop("mask", None)
        result.update(check)
        if result["state"] == "outside":
            return result, []
        result["ok"] = result["state"] in ("change", "no_distinct_change")
        if mask is not None:
            o, d = self.cal.pixel_ray_world(*check["patch_uv"], "cam_head")
            result["height_if_xy_fixed"]=evidence.height_at_xy(o,d,point[:2])
            result["point_to_ray_mm"] = round(1000.*float(np.linalg.norm(np.cross(point-o, d))), 1)
            result["surface"] = evidence.local_surface(self.scene_model, mask, K, T, point, radius, since, new)
        if result["state"] == "occluded":
            return result, []
        tiles = [evidence.tile(view[0], uv, radius_px, f"head {step}") for view, step in ((a, old), (b, new))]
        return result, tiles

    def refresh_release_checks(self):
        """Show local changes after release, including a view before a later occlusion."""
        now = int(self.bridge.step_count)
        cache, pictures = {}, []
        steps = sorted(self.ledger.step_paths)
        self._release_events = [e for e in self._release_events if not e.get("done") and now-e["step"] <= 400]
        for ev in self._release_events:
            start = ev["step"]
            if now <= start or ev.get("last_check") == now:
                continue
            ev["last_check"] = now
            try:
                # Prefer the latest observation, then look just after the arm withdrew.
                # A later action can obscure the result before the next planner turn.
                after = [i for i in steps if start+3 <= i <= now]
                if not after:
                    continue
                ref = ev["ref_step"]
                # Change the reference only if it is hidden. Stay within this
                # hold and away from the final approach to the release point.
                during = [i for i in steps if ref < i <= (ref+start)//2]
                refs = [ref]
                if during:
                    refs.extend([during[-1], during[len(during)//2]])
                choices = list(dict.fromkeys([after[-1], *after[:12:3][::-1]]))
                result, tiles = None, []
                for new in choices:
                    for old in dict.fromkeys(refs):
                        r, pair = self._compare_region(ev["anchor"], ev["radius"], old, new, start, cache)
                        if result is None or pair:
                            result, tiles = r, pair
                        if pair or r["state"] == "outside":
                            break
                    if tiles or result["state"] == "outside":
                        break
                ev["tries"] = ev.get("tries", 0) + 1
                if not tiles and ev["tries"] < 3:
                    continue
                ev["done"] = True
                old = result["before_step"]
                msg = (f"{ev['arm']} {ev['obj']} at {start}, head {old}->{result['after_step']}: "
                       f"{result['state']} near {np.round(ev['anchor'], 3).tolist()}m")
                if result.get("patch_uv"):
                    msg += f", patch uv={result['patch_uv']}, reference-to-ray={result['point_to_ray_mm']}mm"
                    proj=result.get("height_if_xy_fixed")
                    if proj and proj["transverse_error_mm"]<=.25*ev["radius"]*1000:
                        msg += (f", IF patch centre kept the release xy, z~{proj['z_m']}m "
                                f"(each mm XY drift can bias Z by {proj['dz_per_mm_xy']}mm)")
                    surf = result["surface"]
                    if surf:
                        msg += (f", recent visible surface median={surf['median_xyz_m']}m, "
                                f"z10..90={surf['z_p10_p90_m']}m (n={surf['n']}, last={surf['latest_step']})")
                if tiles:
                    pictures.append(np.hstack(tiles))
                self.ledger.release_checks = (self.ledger.release_checks + [msg])[-4:]
            except Exception as exc:  # Optional evidence must not interrupt planning.
                ev["done"] = True
                self.ledger.release_checks = (self.ledger.release_checks + [f"View unavailable at {start}: {type(exc).__name__}"])[-4:]
        return np.vstack(pictures[-2:]) if pictures else None

    # -----------------------------------------------------------------------
    # Object-level geometry: per-object point sets and the held-object model
    # -----------------------------------------------------------------------

    def _store_second_view_mask(
        self, obj_id: str, cam: str, mask_entry: Dict[str, Any], obs: dict, step: int, plane_z: float
    ) -> None:
        """Keep another camera's silhouette of an already-registered object (never replaces its primary record)."""
        try:
            cam_norm = self._normalize_cam_name(cam)
            H, W = np.asarray(obs["vision"][cam_norm]["color"]).shape[:2]
            bits = mask_entry.get("bits")
            if not bits:
                return
            m_bool = unpack_mask(bits, (H, W))
            if m_bool is None or int(np.count_nonzero(m_bool)) < 12:
                return
            K_c, T_c = self.cal.get_camera_matrices(cam_norm, obs)
            self._mask_store[f"{obj_id}@{cam_norm}"] = {
                "obj_id": str(obj_id), "mask": np.asarray(m_bool, dtype=bool).copy(), "cam": cam_norm,
                "step": int(step), "plane_z": float(plane_z), "mask_path": "",
                "K": np.asarray(K_c, dtype=np.float64).copy(), "T_world_cv": np.asarray(T_c, dtype=np.float64).copy(),
            }
        except Exception:
            return

    def _silhouette_hull_points(self, obj_id: str, voxel_m: float = 0.004, ignore_moved_flag: bool = False) -> Optional[np.ndarray]:
        """Voxel centres consistent with every stored silhouette of `obj_id` (needs two or more cameras).

        A silhouette hull is a conservative outer bound of the object: it contains the object but can be
        larger than it along directions no camera looked across.
        """
        node = self.ledger.objects.get(obj_id)
        if node is None or len(node.center_m) < 3:
            return None
        if bool(getattr(node, "possibly_moved", False)) and not ignore_moved_flag:
            return None
        recs = [
            r for k, r in self._mask_store.items()
            if k.startswith(f"{obj_id}@") and isinstance(r, dict) and r.get("mask") is not None
            and r.get("K") is not None and r.get("T_world_cv") is not None
        ]
        recs = list({str(r.get("cam")): r for r in recs}.values())
        if len(recs) < 2:
            return None
        ext = [float(x) for x in (node.obb_extents_m or [0.06, 0.06, 0.06])]
        half = float(np.clip(0.75 * max(ext[0], ext[1]) + 0.02, 0.04, 0.16))
        cx, cy = float(node.center_m[0]), float(node.center_m[1])
        xs = np.arange(cx - half, cx + half + 1e-9, voxel_m)
        ys = np.arange(cy - half, cy + half + 1e-9, voxel_m)
        zs = np.arange(TABLE_Z + 0.5 * voxel_m, TABLE_Z + 0.32, voxel_m)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        keep = np.ones(len(pts), dtype=bool)
        views = []
        for r in recs:
            m = cv2.dilate(np.asarray(r["mask"], dtype=np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1)
            H, W = m.shape[:2]
            K_r, T_cv_w = np.asarray(r["K"], dtype=np.float64), inv_T(np.asarray(r["T_world_cv"], dtype=np.float64))
            p_cv = pts @ T_cv_w[:3, :3].T + T_cv_w[:3, 3]
            z_ok = p_cv[:, 2] > 0.04
            z_safe = np.where(z_ok, p_cv[:, 2], 1.0)
            u = np.floor(K_r[0, 0] * p_cv[:, 0] / z_safe + K_r[0, 2]).astype(np.int64)
            v = np.floor(K_r[1, 1] * p_cv[:, 1] / z_safe + K_r[1, 2]).astype(np.int64)
            in_im = z_ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            hit = np.zeros(len(pts), dtype=bool)
            hit[in_im] = m[v[in_im], u[in_im]] > 0
            keep &= hit
            if int(np.sum(keep)) < 25:
                return None
            views.append((m, u, v, z_safe, float(K_r[0, 0])))
        # Only space seen inside every silhouette is kept, so a view that cuts the object off at its image
        # border yields just the shared part. Such a partial volume says nothing about the object's extents:
        # accept the hull only when its projection fills nearly the whole silhouette in each camera.
        def _coverage(sel: np.ndarray) -> List[float]:
            cov = []
            for m, u, v, z_cam, fx in views:
                foot = np.zeros(m.shape[:2], dtype=np.uint8)
                foot[v[sel], u[sel]] = 1
                # one voxel's own image footprint, so neighbouring voxels rasterise without gaps
                k_px = 2 * int(math.ceil(0.5 * fx * voxel_m / max(0.05, float(np.median(z_cam[sel]))))) + 1
                foot = cv2.dilate(foot, np.ones((k_px, k_px), dtype=np.uint8), iterations=1)
                cov.append(float(np.count_nonzero(foot & m)) / max(1.0, float(np.count_nonzero(m))))
            return cov

        cov_full = _coverage(keep)
        if min(cov_full) < 0.85:
            return None
        # Two silhouettes leave a wedge of empty space above the object undecided (every point of it hides
        # behind the object in both cameras). Of all solids consistent with the silhouettes, keep the lowest
        # flat-topped one: cut the hull at the smallest height that still explains both silhouettes.
        z_levels = np.unique(pts[keep, 2])
        lo_i, hi_i = 0, len(z_levels) - 1
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            sel = keep & (pts[:, 2] <= z_levels[mid] + 1e-9)
            if int(np.sum(sel)) >= 25 and all(c >= cf - 0.02 for c, cf in zip(_coverage(sel), cov_full)):
                hi_i = mid
            else:
                lo_i = mid + 1
        z_cut = float(z_levels[min(lo_i + 1, len(z_levels) - 1)])
        self._hull_top_bounds[obj_id] = (z_cut + 0.5 * voxel_m, float(z_levels[-1]) + 0.5 * voxel_m)
        return pts[keep & (pts[:, 2] <= z_cut + 1e-9)]

    def _object_points_world(
        self, obj_id: Optional[str], ignore_moved_flag: bool = False
    ) -> Tuple[Optional[np.ndarray], str, float]:
        """Best available world-frame point set of a tracked object: `(points, source, sigma_mm)`.

        Sources in order of preference: stereo surfels fused inside the object's silhouette, the silhouette
        hull of two or more camera views, and finally the box of its tracked belief. An object flagged as
        possibly moved has no trustworthy stored geometry unless the caller can verify it another way.
        """
        obj_id = self.ledger.resolve_object(obj_id)
        if not obj_id or obj_id not in self.ledger.objects:
            return None, "none", 0.0
        node = self.ledger.objects[obj_id]
        if len(node.center_m) < 3 or (bool(getattr(node, "possibly_moved", False)) and not ignore_moved_flag):
            return None, "none", 0.0
        handles = [obj_id] + [alias for alias, target in self.ledger.object_aliases.items() if target == obj_id]
        rec = max((self._mask_store[k] for k in handles if k in self._mask_store),
                  key=lambda m: m.get("step", -1), default=None)
        try:
            pts_all, _, sig_all, _, _ = self.scene_model.export_arrays(above_table_mm=3.5)
        except Exception:
            pts_all, sig_all = np.zeros((0, 3)), np.zeros((0,))
        if rec is not None and len(pts_all) >= 25:
            # the silhouette is a cone along the camera rays: keep only what lies around the object itself
            ext_xy = [float(x) for x in (node.obb_extents_m or [0.06, 0.06])[:2]]
            r_gate = 0.75 * max(ext_xy + [0.03]) + 0.03
            near = np.hypot(pts_all[:, 0] - float(node.center_m[0]), pts_all[:, 1] - float(node.center_m[1])) <= r_gate
            in_m = np.zeros(len(pts_all), dtype=bool)
            if int(np.sum(near)) >= 40:
                in_m[np.nonzero(near)[0]] = WorldSceneModel.select_object_points(
                    pts_all[near], rec["mask"], rec["K"], rec["T_world_cv"], dilate_px=2
                )
            if int(np.sum(in_m)) >= 40:
                return np.asarray(pts_all[in_m], dtype=np.float64), "fused_stereo", float(np.mean(sig_all[in_m]))
        try:
            hull = self._silhouette_hull_points(str(obj_id), ignore_moved_flag=ignore_moved_flag)
        except Exception:
            hull = None
        if hull is not None:
            return hull, "silhouette_hull", 10.0
        if len(node.center_m) >= 3 and node.obb_extents_m is not None and len(node.obb_extents_m) >= 3:
            c = np.asarray(node.center_m, dtype=np.float64)
            e = 0.5 * np.maximum(np.asarray(node.obb_extents_m, dtype=np.float64), 0.004)
            yaw = math.radians(float(node.yaw_deg or 0.0))
            R_z = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
            g = np.linspace(-1.0, 1.0, 5)
            grid = np.array([[a, b, d] for a in g for b in g for d in g], dtype=np.float64) * e
            return c + grid @ R_z.T, "belief_box", float(max(4.0, node.sigma_xyz_mm))
        return None, "none", 0.0

    @staticmethod
    def _object_cloud_brief(pts: np.ndarray, sig: np.ndarray, az: np.ndarray, n_frames: np.ndarray) -> Dict[str, Any]:
        """What the fused 3D map holds for one object, in a few numbers."""
        if len(pts) == 0:
            return {"source": "none", "num_points": 0}
        p64 = np.asarray(pts, dtype=np.float64)
        lo, hi = np.percentile(p64, 2.0, axis=0), np.percentile(p64, 98.0, axis=0)
        return {
            "source": "fused_stereo",
            "num_points": int(len(p64)),
            "frames_median": int(np.median(n_frames)) if len(n_frames) else 1,
            "azimuth_sectors": int(np.max(az)) if len(az) else 0,
            "sigma_mm": round(float(np.mean(sig)), 2) if len(sig) else None,
            "bbox_min_m": [round(float(x), 4) for x in lo],
            "bbox_max_m": [round(float(x), 4) for x in hi],
            "top_z_m": round(float(np.percentile(p64[:, 2], 98.5)), 4),
        }

    def _fill_object_cloud_field(self, objects: Sequence[Dict[str, Any]]) -> None:
        """Give every returned object entry its `cloud` field (0 steps, never raises).

        Entries built outside the main `locate` path (class-agnostic foreground, fallbacks) are measured against
        the fused map through their stored silhouette; an entry the map holds nothing for gets the empty brief.
        """
        pts_all = None
        for obj in objects:
            if not isinstance(obj, dict) or isinstance(obj.get("cloud"), dict):
                continue
            brief: Dict[str, Any] = {"source": "none", "num_points": 0}
            try:
                rec = self._mask_store.get(str(obj.get("obj_id")))
                if rec is not None and self.scene_model.num_voxels >= 40:
                    if pts_all is None:
                        pts_all, _, sig_all, az_all, _ = self.scene_model.export_arrays(above_table_mm=3.5)
                        nfr_all = self.scene_model.export_obs_count(above_table_mm=3.5)
                    if len(pts_all) >= 25:
                        in_m = WorldSceneModel.select_object_points(
                            pts_all, rec["mask"], rec["K"], rec["T_world_cv"], dilate_px=2
                        )
                        if int(np.sum(in_m)) >= 25:
                            brief = self._object_cloud_brief(pts_all[in_m], sig_all[in_m], az_all[in_m], nfr_all[in_m])
            except Exception:
                brief = {"source": "none", "num_points": 0}
            obj["cloud"] = brief

    def refresh_object_cloud_notes(self) -> None:
        """Note on every tracked object how much of it the fused 3D map currently holds (0 steps, never raises)."""
        try:
            pts_all, _, sig_all, az_all, _ = self.scene_model.export_arrays(above_table_mm=3.5)
            n_fr = self.scene_model.export_obs_count(above_table_mm=3.5)
        except Exception:
            return
        for oid, node in self.ledger.objects.items():
            note = ""
            try:
                rec = self._mask_store.get(str(oid))
                held = node.kinematic_state in ("HELD_LEFT", "HELD_RIGHT")
                if rec is not None and not held and not bool(getattr(node, "possibly_moved", False)) and len(node.center_m) >= 3:
                    ext_xy = [float(x) for x in (node.obb_extents_m or [0.06, 0.06])[:2]]
                    r_gate = 0.75 * max(ext_xy + [0.03]) + 0.03
                    near = np.nonzero(
                        np.hypot(pts_all[:, 0] - float(node.center_m[0]), pts_all[:, 1] - float(node.center_m[1])) <= r_gate
                    )[0]
                    n_pts = 0
                    if len(near) >= 25:
                        sel = WorldSceneModel.select_object_points(
                            pts_all[near], rec["mask"], rec["K"], rec["T_world_cv"], dilate_px=2
                        )
                        n_pts = int(np.sum(sel))
                        if n_pts >= 25:
                            rows = near[sel]
                            note = (
                                f"[{n_pts} pts, {int(np.max(az_all[rows]))}/8 view sectors, "
                                f"frames/pt={int(np.median(n_fr[rows]))}, top_z={float(np.percentile(pts_all[rows, 2], 98.5)):.4f}m]"
                            )
                    if not note:
                        note = "none"
            except Exception:
                note = ""
            node.cloud_note = note

    def _head_view_changed_inside(self, rec: Dict[str, Any], obs: dict) -> bool:
        """True when the fixed head camera now shows something else inside a silhouette it stored earlier.

        Things move without the arms moving them, so a stored outline is trusted only while the picture
        inside it is the same. Pixels covered by the robot, then or now, say nothing; when most of the
        silhouette is covered the question cannot be answered and the outline is not rejected on this ground.
        Uses the grey-level difference of `_head_change_mask` (12 of 255 after a 5 px blur).
        """
        st = int(rec.get("step", -1))
        img_p = self.ledger.steps_dir / f"step_{st:04d}" / "cam_head.png"
        bgr = cv2.imread(str(img_p)) if img_p.is_file() else None
        if bgr is None or "cam_head" not in obs.get("vision", {}) or st not in self._step_robot_snapshots:
            return False
        m = np.asarray(rec["mask"], dtype=bool)
        rgb_now = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)
        if rgb_now.shape[:2] != m.shape[:2] or bgr.shape[:2] != m.shape[:2]:
            return False
        g_then = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
        g_now = cv2.GaussianBlur(cv2.cvtColor(rgb_now, cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)
        K_h, T_h = np.asarray(rec["K"], dtype=np.float64), np.asarray(rec["T_world_cv"], dtype=np.float64)
        robot = self._robot_self_mask_in_view(K_h, T_h, m.shape[:2], obs, step_idx=None, dilate_px=15, all_links=True)
        robot |= self._robot_self_mask_in_view(K_h, T_h, m.shape[:2], obs, step_idx=st, dilate_px=15, all_links=True)
        seen = m & ~robot
        n_seen = int(np.count_nonzero(seen))
        if n_seen < 0.5 * float(np.count_nonzero(m)):
            return False
        return float(np.count_nonzero((np.abs(g_now - g_then) > 12.0) & seen)) > 0.25 * n_seen

    def _outline_record_for_grasp(self, p_xyz: np.ndarray, obj_id=None) -> Tuple[Optional[Dict[str, Any]], str]:
        """The sharpest stored silhouette that shows the object at `p_xyz` whole, unobstructed and unmoved.

        Returns `(record, "")`, or `(None, reason)` when no stored silhouette can be used.
        """
        obs = self.bridge.latest_obs()
        now = int(self.bridge.step_count)
        best: Optional[Dict[str, Any]] = None
        best_key = (float("inf"), 0)
        why = "no stored silhouette covers the grasp point"
        for rec in list({id(r): r for r in self._mask_store.values()}.values()):
            if not isinstance(rec, dict) or rec.get("mask") is None or rec.get("K") is None or rec.get("T_world_cv") is None:
                continue
            oid = self.ledger.resolve_object(str(rec.get("obj_id", "")))
            if obj_id in self.ledger.objects and oid != obj_id:
                continue
            node = self.ledger.objects.get(oid)
            if node is None or str(node.kinematic_state).startswith("HELD"):
                continue
            m = np.asarray(rec["mask"], dtype=bool)
            H, W = m.shape[:2]
            K_r, T_r = np.asarray(rec["K"], dtype=np.float64), np.asarray(rec["T_world_cv"], dtype=np.float64)
            p_cv = inv_T(T_r) @ np.array([float(p_xyz[0]), float(p_xyz[1]), float(p_xyz[2]), 1.0])
            if p_cv[2] <= 0.04:
                continue
            u = int(math.floor(K_r[0, 0] * p_cv[0] / p_cv[2] + K_r[0, 2]))
            v = int(math.floor(K_r[1, 1] * p_cv[1] / p_cv[2] + K_r[1, 2]))
            if not (1 <= u < W - 1 and 1 <= v < H - 1) or not bool(m[v - 1:v + 2, u - 1:u + 2].any()):
                continue
            if bool(getattr(node, "possibly_moved", False)):
                why = "the object may have moved since it was outlined"
                continue
            ys, xs = np.nonzero(m)
            if int(xs.min()) <= 1 or int(ys.min()) <= 1 or int(xs.max()) >= W - 2 or int(ys.max()) >= H - 2:
                why = "the image border cuts the object's outline"
                continue
            st = int(rec.get("step", -1))
            if st != now and st not in self._step_robot_snapshots:
                why = "the robot's pose when the object was outlined is not on record"
                continue
            robot = self._robot_self_mask_in_view(
                K_r, T_r, (H, W), obs, step_idx=(None if st == now else st), all_links=True
            )
            if bool((cv2.dilate(m.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0)[robot].any()):
                why = "the robot hid part of the object when it was outlined"
                continue
            if str(rec.get("cam")) == "cam_head" and st != now and self._head_view_changed_inside(rec, obs):
                why = "the head camera shows a change at the object since it was outlined"
                continue
            key = (float(p_cv[2]) / float(K_r[0, 0]), -st)   # metres per pixel at the object, then newest
            if key < best_key:
                best, best_key = rec, key
        return best, ("" if best is not None else why)

    def jaw_closure_check(
        self,
        target_xyz: Sequence[float],
        yaw_deg: float = 90.0,
        obj_id: Optional[str] = None,
        pitch_down_deg: float = 88.0,
        roll_deg: float = 0.0,
    ) -> Dict[str, Any]:
        """0-step check of a grasp from above against the object's outline (see `scene_model.jaw_closure_check`).

        Tells whether pads closing on `target_xyz` at this yaw hold the object as it lies, or push it round
        first / catch it on two points, and which yaw nearby is steady. `obj_id` is not needed: the object is
        the outlined one at `target_xyz`. Never raises; `{"ok": False, "reason": ...}` when it cannot be told.
        """
        try:
            return self._jaw_closure_check(target_xyz, yaw_deg, pitch_down_deg, roll_deg, self.ledger.resolve_object(obj_id))
        except Exception as exc:
            return {"ok": False, "reason": f"closure check failed ({type(exc).__name__}: {exc})"}

    def _jaw_closure_check(
        self, target_xyz: Sequence[float], yaw_deg: float, pitch_down_deg: float, roll_deg: float, obj_id=None
    ) -> Dict[str, Any]:
        p = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        R = self.kin.pyr_to_R(float(pitch_down_deg), float(yaw_deg), float(roll_deg))
        tilt = math.degrees(math.acos(float(np.clip(-R[2, 0], -1.0, 1.0))))
        jaw_xy = np.asarray(R[:2, 1], dtype=np.float64)
        if tilt > OUTLINE_GRASP_MAX_TILT_DEG or float(np.linalg.norm(jaw_xy)) < 0.9:
            return {
                "ok": False,
                "reason": f"applies to grasps from above (fingers within {OUTLINE_GRASP_MAX_TILT_DEG:.0f} deg of vertical, jaws level)",
            }
        # yaw of a level-jawed grasp that closes along the same horizontal axis
        yaw_jaws = math.degrees(math.atan2(float(jaw_xy[1]), float(jaw_xy[0]))) - 90.0
        rec, why = self._outline_record_for_grasp(p, obj_id)
        if rec is None:
            return {"ok": False, "reason": why}
        oid = self.ledger.resolve_object(str(rec["obj_id"]))
        pts, src, sig_mm = self._object_points_world(oid)
        if pts is None or src != "fused_stereo":
            return {
                "ok": False,
                "reason": "the object's height is not measured by stereo yet (a silhouette seen at an angle includes the side walls)",
            }
        z = np.asarray(pts, dtype=np.float64)[:, 2]
        # top face: upper quartile of the object's stereo points (most of them lie on it); the object rests on
        # the table unless its lowest points lie clearly above the 3.5 mm band the scene cloud leaves out
        z_top = float(np.percentile(z, 75.0))
        z_low = float(np.percentile(z, 2.0))
        z_bot = TABLE_Z if (z_low - TABLE_Z) < 0.006 else z_low
        if z_top - z_bot < 0.003:
            return {"ok": False, "reason": "the object is too flat for the pads to close on its outline"}
        K_r, T_r = np.asarray(rec["K"], dtype=np.float64), np.asarray(rec["T_world_cv"], dtype=np.float64)
        # top height uncertainty: twice the stereo sigma of the object's points, at least the cloud's 2 mm cell
        found = silhouette_grasp_check(
            rec["mask"], K_r, T_r, z_top, z_bot, max(0.002, 2.0e-3 * float(sig_mm)), p[:2], yaw_jaws, PAD_HALF_WIDTH_M
        )
        if not found.get("ok"):
            return {"ok": False, "reason": found.get("reason")}
        nom, foot_nom, px_m, ang_res = found["check"], found["footprint_xy"], found["m_per_px"], found["resolved_turn_deg"]
        outline = {
            "obj_id": oid, "cam": str(rec.get("cam")), "step": int(rec.get("step", -1)),
            "z_top_m": round(z_top, 4), "z_bot_m": round(z_bot, 4), "mm_per_px": round(1000.0 * px_m, 2),
        }
        if 1000.0 * nom["jaw_gap_m"] > GRIPPER_MAX_OPEN_MM:
            return {
                "ok": False, "outline": outline,
                "reason": f"at this yaw the outline is {1000.0 * nom['jaw_gap_m']:.0f} mm wide between the pads, wider than the jaws open",
            }
        unsteady = not bool(found["steady"])
        turn = float(found["turn_deg"])
        psi = math.radians(yaw_jaws)
        c_off = (foot_nom.mean(axis=0) - p[:2]) if foot_nom is not None else np.zeros(2)
        # The pads stop with the outline centred between them, so the point aimed at ends up beside the TCP
        # by the distance from it to the middle of the outline between the pads (along the closing axis).
        shift = float(nom["shift_m"])
        return {
            "ok": True,
            "steady": not unsteady,
            "turn_deg": round(turn, 1),
            "steady_yaw_deg": round(float(yaw_deg) + turn, 1),
            "outline_width_mm": round(1000.0 * nom["jaw_gap_m"], 1),
            "narrowing_mm": round(1000.0 * nom["narrowing_m"], 1) if unsteady else 0.0,
            "steady_yaws_deg": [
                round((float(y) + float(yaw_deg) - yaw_jaws + 180.0) % 360.0 - 180.0, 1) for y in nom["steady_yaws_deg"]
            ],
            "centroid_offset_mm": {
                "along_closing_axis": round(1000.0 * float(c_off @ np.array([-math.sin(psi), math.cos(psi)])), 1),
                "across_pads": round(1000.0 * float(c_off @ np.array([math.cos(psi), math.sin(psi)])), 1),
            },
            "target_from_tcp_mm": {
                "along_closing_axis": round(-1000.0 * shift, 1),
                "world_xy": [round(1000.0 * shift * math.sin(psi), 1), round(-1000.0 * shift * math.cos(psi), 1)],
                "resolved": bool(abs(shift) >= px_m),
            },
            "centroid_xy_m": [round(float(x), 4) for x in (p[:2] + c_off)],
            "steady_yaws_at_centroid_deg": [
                round((float(y) + float(yaw_deg) - yaw_jaws + 180.0) % 360.0 - 180.0, 1)
                for y in ((found.get("check_at_centroid") or {}).get("steady_yaws_deg") or [])
            ],
            "resolved_turn_deg": round(ang_res, 1),
            "outline": outline,
        }

    def _capture_held_model(
        self, arm: str, obj_id: Optional[str], obs_close: dict, grasp_xyz: Sequence[float], jaw_mm: Optional[float] = None
    ) -> None:
        """Freeze the grasped object's point set in the gripper frame at the moment the jaws closed on it.

        The stored geometry of the object is accepted only if the jaws confirm it: there must be object points
        between the pads, and their width across the pads must be compatible with the measured jaw gap.
        """
        models = self._held_models
        models.pop(arm, None)
        oid = obj_id if (obj_id and obj_id in self.ledger.objects) else None
        if oid is None:
            g = np.asarray(grasp_xyz, dtype=np.float64).reshape(3)
            best_d = 0.06
            for cand_id, node in self.ledger.objects.items():
                if len(node.center_m) < 3 or node.possibly_moved or node.kinematic_state in ("HELD_LEFT", "HELD_RIGHT"):
                    continue
                if not (float(node.bottom_z_m) - 0.03 <= float(g[2]) <= float(node.top_z_m) + 0.03):
                    continue
                d = float(np.linalg.norm(np.asarray(node.center_m[:2], dtype=np.float64) - g[:2]))
                if d < best_d:
                    best_d, oid = d, cand_id
        pts, source, sigma = self._object_points_world(oid, ignore_moved_flag=True)
        if pts is None or len(pts) < 8:
            return
        T_c = self.cal.get_tcp_T_world(arm, self._read_arm_q(obs_close, arm))
        local = (np.asarray(pts, dtype=np.float64) - T_c[:3, 3]) @ T_c[:3, :3]
        local = local[np.linalg.norm(local, axis=1) <= 0.40]
        if len(local) < 8:
            return
        if len(local) > 4000:
            local = local[np.linspace(0, len(local) - 1, 4000).astype(int)]
        # Gripper-local axes: x along the fingers, y across the pads (closing axis), z along the pad height.
        between = (np.abs(local[:, 0]) <= 0.02) & (np.abs(local[:, 2]) <= 0.02) & (np.abs(local[:, 1]) <= 0.06)
        if int(np.sum(between)) < 5:
            return  # the stored geometry is not where the jaws closed: the object moved since it was observed
        y_lo, y_hi = float(np.min(local[between, 1])), float(np.max(local[between, 1]))
        width_mm = 1000.0 * (y_hi - y_lo)
        if jaw_mm is not None and float(jaw_mm) > 2.65 and source != "belief_box":
            # measured surfels cover at most the object's real width; a silhouette hull at least that width
            if source == "fused_stereo" and width_mm > float(jaw_mm) + 15.0:
                return
            if source == "silhouette_hull" and width_mm < float(jaw_mm) - 10.0:
                return
        # The jaws close symmetrically about the TCP, so the part of the object between the pads ends up
        # centred on the closing axis no matter where it stood before closing.
        y_mid = 0.5 * (y_lo + y_hi)
        jaw_shift = 0.0
        if abs(y_mid) <= 0.03 and width_mm <= 92.0 and source != "fused_stereo":
            jaw_shift = y_mid
            local = local - np.array([0.0, y_mid, 0.0])
        models[arm] = {
            "obj_id": oid, "pts_local": local, "source": source, "sigma_mm": float(sigma),
            "captured_step": int(self.bridge.step_count), "shifted_step": None,
            "jaw_centring_shift_mm": round(1000.0 * jaw_shift, 1),
            "width_between_pads_mm": round(width_mm, 1),
        }

    def aperture_fit(
        self, direction, length_mm, diameter_mm, bore_mm, *, axis=(0, 0, -1),
        pick_pyr=None, release_pyr=None, sigma_mm=1.5,
    ):
        """Check a rounded elongated body against a circular opening along axis.

        Use measured full length, transverse diameter and clear inner diameter.
        direction is the world long axis at release, or at pickup when BOTH
        hand poses (pitch, yaw, roll in degrees) are given for rigid transport.
        sigma_mm reserves space on each side. max_tilt_deg is measured from
        the bore axis, None if too wide even end-on. The centred spheroid
        model excludes motion, slip, fingers, taper and rim contacts.
        """
        if (pick_pyr is None) != (release_pyr is None):
            raise ValueError("Supply both hand poses or neither")
        if pick_pyr is not None:
            start = motion.rotation(self, np.asarray(pick_pyr, float).reshape(3))
            end = motion.rotation(self, np.asarray(release_pyr, float).reshape(3))
            direction = end @ start.T @ grasp.unit(direction)
        return grasp.aperture(direction, length_mm, diameter_mm, bore_mm, axis, sigma_mm)

    def fit_check(
        self, edge, slot, width_mm, thickness_mm, axis=(0, 0, -1), sigma_mm=1.5
    ):
        """Check two measured mid-thickness edge endpoints against a straight opening.

        edge and slot are each two world XYZ points in metres. slot defines the
        centreline at a measured section. axis points inward. width_mm may be
        scalar or a width at each end. thickness_mm is the projected thickness.
        Check horizontal_fit and both signed depths. Repeat for narrowing sections.
        """
        return grasp.fit(edge, slot, width_mm, thickness_mm, axis, sigma_mm)

    def object_progress(
        self, arm, before_step, before_xyz, after_xyz, axis=(0, 0, -1), sigma_mm=2.0
    ):
        """Compare observed point motion to hand motion since a saved step.

        Pass matched, independently measured XYZ landmarks (one or N by 3)
        in world metres. axis points in the intended movement direction.
        A hand-only displacement cannot certify insertion or support.
        """
        snap = self._step_robot_snapshots.get(int(before_step))
        if not snap or int(before_step) >= self.bridge.step_count:
            return dict(ok=False, reason="NEED_SAVED_PREVIOUS_POSE")
        T0 = snap[arm]["T_tcp"]
        T1 = self.cal.get_tcp_T_world(arm, self._read_arm_q(self.latest_obs(), arm))
        return grasp.progress(T0, T1, before_xyz, after_xyz, axis, sigma_mm)

    @_acting_primitive
    def grasp(
        self,
        arm,
        points,
        *,
        direction=None,
        final_pyr=None,
        goal_axis=(0, 0, 1),
        tolerance_deg=10.0,
        sigma_mm=1.5,
        obj_id=None,
        dry_run=False,
    ):
        """Check and close at the current TCP. No approach or lift.

        points are world XYZ vertices of a measured convex solid, including
        both contact faces. direction is a signed world vector on the body
        at pickup. final_pyr is the planned hand (pitch,yaw,roll) in degrees
        at placement for this same grasp. goal_axis is its desired world
        direction. Omit both direction and final_pyr for an intermediate
        grasp. Preview at a proposed pose by including this stage in plan.
        """
        params = locals().copy()
        params.pop("self")
        params.pop("dry_run")
        try:
            _, preview = grasp.compile_grasp(self, motion.State.observe(self), **params)
        except motion.Infeasible as exc:
            return exc.receipt
        if dry_run:
            return preview
        start = self.bridge.step_count
        obs = self.latest_obs()
        qs = [self._read_arm_q(obs, a) for a in motion.ARMS]
        before = grasp.reference(self, points, obs)
        for cmd in grasp.commands(preview):
            grips = dict(self._latched_grip)
            grips[arm] = cmd
            obs = self._send_step(qs[0], grips["left"], qs[1], grips["right"])
            change = grasp.displacement(before, obs)
            if change is not None and change > 3.0:
                self._record_obs(obs, save_disk=True)
                self.frame_history.mark_scene_changed(self.bridge.step_count)
                self._register_grip(arm, obj_id)
                return dict(
                    ok=False,
                    reason="VISIBLE_MOTION_DURING_CLOSURE",
                    steps=self.bridge.step_count - start,
                    shift_px=round(change, 1),
                    jaw_mm=self.get_tcp_pose(arm)["jaw_mm"],
                    capture_verified=None,
                )
        result = self.close_gripper(arm, obj_id=obj_id)
        result.update(
            steps=self.bridge.step_count - start,
            path_id=preview["path_id"],
            capture_verified=None,
            pad=preview["pad"],
            orientation=preview["orientation"],
        )
        result["ok"] = bool(self._holding[arm])
        if not result["ok"]:
            result["reason"] = "NO_MEASURED_GRIP"
        return result

    def bind_payload(
        self, arm, points, frame="world", sigma_mm=5.0, *, observed_step=None
    ):
        """Add measured load geometry to the current grasp without sending a command.

        Supply observed vertices, a cloud or an outer envelope in metres,
        either in the live world frame or in the local pad-centre frame
        (frame='tcp'). The convex envelope is used for subsequent checks.
        Measurements are planner estimates. This cannot establish a hold.
        A change in the grip invalidates the rigid model. After a shift use
        freshly measured points and give the current observed_step.
        """
        oid = self._holding.get(arm)
        if oid is None:
            return dict(ok=False, reason="NO_MEASURED_GRIP")
        prior = self._held_models.get(arm, {})
        if prior.get("shifted_step") is not None or observed_step is not None:
            if observed_step != self.bridge.step_count:
                return dict(
                    ok=False,
                    reason="CURRENT_OBSERVATION_REQUIRED",
                    step=self.bridge.step_count,
                    shifted_step=prior.get("shifted_step"),
                )
        pts = np.asarray(points, float).reshape(-1, 3)
        if (
            not 3 <= len(pts) <= 50000
            or not np.isfinite(pts).all()
            or not 0 <= float(sigma_mm) < 100
        ):
            return dict(ok=False, reason="INVALID_GEOMETRY")
        if frame == "world":
            tcp, R = motion.pose(self, arm, self._read_arm_q(self.latest_obs(), arm))
            pts = (pts - tcp) @ R
        elif frame != "tcp":
            raise ValueError("Use world or tcp")
        extent = np.linalg.norm(pts, axis=1)
        if (
            np.max(extent) > 0.85
            or np.linalg.norm(np.maximum(0, np.maximum(pts.min(0), -pts.max(0))))
            > 0.085
        ):
            return dict(
                ok=False,
                reason="GEOMETRY_REMOTE_FROM_GRIP",
                nearest_vertex_m=float(min(extent)),
            )
        if prior.get("shifted_step") is not None or arm in self._in_hand_shift:
            self._in_hand_shift.pop(arm, None)
            self._in_hand_shift_visual.pop(arm, None)
            self._hold_view.pop(arm, None)
        self._held_models[arm] = dict(
            obj_id=oid,
            pts_local=pts.copy(),
            source="planner_estimate",
            sigma_mm=float(sigma_mm),
            captured_step=self.bridge.step_count,
            stable_since=prior.get("shifted_step") or prior.get("stable_since", 0),
            shifted_step=None,
        )
        return self.held_object(arm)

    def held_object(
        self,
        arm: str,
        axis_dir: Sequence[float] = (0.0, 0.0, -1.0),
        pitch_down_deg: Optional[float] = None,
        yaw_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
    ) -> Dict[str, Any]:
        """0-step geometry of the object currently held by `arm`, expressed relative to the gripper.

        The model is the object's point set recorded in the gripper frame when the jaws closed on it (from fused
        stereo, a silhouette hull, or its tracked box: see `source`, `sigma_mm`). It moves rigidly with the gripper,
        so the result is valid for any later arm pose as long as the object has not moved between the pads
        (`shifted_since_grasp`). `axis_dir` is a world direction: `tip_*` is the part of the object farthest along
        it. By default the current gripper orientation is used; pass `pitch_down_deg`/`yaw_deg`/`roll_deg` to
        evaluate a planned orientation instead (then `tip_offset_local_m` is the `tool_offset_local_m` for it).
        """
        hm = self._held_models.get(arm)
        if hm is None or self._holding.get(arm) is None:
            return {"ok": False, "arm": arm, "reason": "NO_HELD_OBJECT_MODEL",
                    "error": "nothing is held by this arm, or no geometry of the object was known when it was grasped"}
        if hm.get("shifted_step") is not None:
            return dict(ok=False,arm=arm,reason="REMEASURE_SHIFTED_PAYLOAD",
                        shifted_since_grasp=True,shifted_step=hm["shifted_step"],
                        captured_step=hm["captured_step"],source=hm["source"])
        T_now = self.cal.get_tcp_T_world(arm, self._read_arm_q(self.bridge.latest_obs(), arm))
        if pitch_down_deg is not None or yaw_deg is not None or roll_deg is not None:
            cur = self.get_tcp_pose(arm)
            _, R_eval = build_work_flange_pose(
                T_now[:3, 3],
                pitch_down_deg=float(cur["pitch_down_deg"] if pitch_down_deg is None else pitch_down_deg),
                yaw_deg=float(cur["yaw_deg"] if yaw_deg is None else yaw_deg),
                roll_deg=float(cur["roll_deg"] if roll_deg is None else roll_deg),
            )
        else:
            R_eval = T_now[:3, :3]
        a = np.asarray(axis_dir, dtype=np.float64).reshape(3)
        a = a / (float(np.linalg.norm(a)) + 1e-12)
        local = hm["pts_local"]
        rel_w = local @ R_eval.T                      # object points relative to the TCP, world axes
        proj = rel_w @ a
        far = proj >= np.percentile(proj, 97.0)
        tip_rel_w = rel_w[far].mean(axis=0)
        tip_local = tip_rel_w @ R_eval                # same point in the gripper frame
        centred = local - local.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        span = centred @ vt[0]
        low = rel_w[:, 2] <= np.percentile(rel_w[:, 2], 3.0)
        return {
            "ok": True, "arm": arm, "obj_id": hm["obj_id"], "source": hm["source"],
            "sigma_mm": round(float(hm["sigma_mm"]), 2), "num_points": int(len(local)),
            "captured_step": hm["captured_step"],
            "shifted_since_grasp": hm["shifted_step"] is not None,
            "tip_offset_local_m": [round(float(x), 4) for x in tip_local],
            "tool_offset_m": [round(float(x), 4) for x in tip_rel_w],
            "tip_world_m": [round(float(x), 4) for x in (T_now[:3, 3] + tip_rel_w)],
            "extent_beyond_tcp_along_axis_m": round(float(tip_rel_w @ a), 4),
            "lowest_point_below_tcp_m": round(float(-rel_w[low, 2].mean()), 4),
            "centroid_local_m": [round(float(x), 4) for x in local.mean(axis=0)],
            "long_axis_world": [round(float(x), 3) for x in (R_eval @ vt[0])],
            "length_m": round(float(np.percentile(span, 98.0) - np.percentile(span, 2.0)), 4),
        }

    def robot_state_summary(self) -> str:
        obs = self.bridge.latest_obs()
        self.ledger.update_dynamic_finish_reserve(self._estimate_finish_steps_needed(obs))
        parts = []
        for arm in ("left", "right"):
            q = self._read_arm_q(obs, arm)
            tcp = self.cal.get_tcp_T_world(arm, q)[:3, 3]
            g_obs = self._read_grip(obs, arm)
            g_cmd = self._latched_grip[arm]
            gap = estimated_jaw_gap_mm(g_obs, g_cmd=g_cmd)
            h = self._holding[arm] or "empty"
            lost_at = self._payload_lost_step.get(arm)
            if self._holding[arm] is not None:
                self._payload_lost_step.pop(arm, None)
            elif lost_at is not None:
                h = f"empty(payload left the jaws at step {lost_at})"
            if self._holding[arm] is not None and arm in self._held_models:
                try:
                    ho = self.held_object(arm)
                    if ho.get("shifted_since_grasp"):
                        h += "[geometry INVALID after slip. Re-measure both ends before further contact. If supported, unload and verify.]"
                    elif ho.get("ok") and ho["source"] != "belief_box":
                        h = f"{h}[3D model:{ho['source']}, lowest point {1000.0 * ho['lowest_point_below_tcp_m']:.0f}mm below TCP]"
                except Exception:
                    pass
            shift = self._in_hand_shift.get(arm)
            if shift is not None and self._holding[arm] is not None:
                h = (
                    f"{h}(moved between the pads at step {shift[0]}: jaw gap changed {shift[1]:+.1f}mm, "
                    f"so its pose in the gripper differs from the grasp pose)"
                )
            seen = self._in_hand_shift_visual.get(arm)
            if seen is not None and self._holding[arm] is not None:
                h = (
                    f"{h}(wrist camera at step {seen[0]}: only {100.0 * seen[1]:.0f}% of its outline is still where it was "
                    f"after the grasp: "
                    + ("this agrees with the jaw reading" if shift is not None else "it moved in the gripper, or its appearance changed")
                    + ")"
                )
            parts.append(
                f"{arm}: tcp=[{tcp[0]:.3f},{tcp[1]:.3f},{tcp[2]:.3f}]m, "
                f"g_cmd={g_cmd:.2f}/obs={g_obs:.2f}({gap:.1f}mm), hold={h}"
            )
        return " | ".join(parts)

    def get_tcp_pose(self, arm: str) -> Dict[str, Any]:
        obs = self.bridge.latest_obs()
        q = self._read_arm_q(obs, arm)
        T = self.cal.get_tcp_T_world(arm, q)
        g_obs = self._read_grip(obs, arm)
        g_cmd = self._latched_grip[arm]
        pyr = flange_R_to_pyr_deg(T[:3, :3])
        return {
            "arm": arm,
            "tcp_m": [round(float(x), 4) for x in T[:3, 3]],
            "q": [round(float(x), 4) for x in q],
            "pitch_down_deg": round(float(pyr[0]), 2),
            "yaw_deg": round(float(pyr[1]), 2),
            "roll_deg": round(float(pyr[2]), 2),
            "grip_obs": round(g_obs, 4),
            "grip_cmd": round(g_cmd, 4),
            "jaw_mm": round(estimated_jaw_gap_mm(g_obs, g_cmd=g_cmd), 2),
        }

    @staticmethod
    def _normalize_cam_name(cam: Any) -> str:
        c = str(cam or "cam_head").strip().lower()
        aliases = {
            "head": "cam_head",
            "cam_head": "cam_head",
            "left": "cam_left_wrist",
            "left_wrist": "cam_left_wrist",
            "cam_left": "cam_left_wrist",
            "cam_left_wrist": "cam_left_wrist",
            "right": "cam_right_wrist",
            "right_wrist": "cam_right_wrist",
            "cam_right": "cam_right_wrist",
            "cam_right_wrist": "cam_right_wrist",
        }
        if c not in aliases:
            raise ValueError(f"Unknown camera name {cam!r}; expected 'cam_head', 'cam_left_wrist', or 'cam_right_wrist'.")
        return aliases[c]

    def views(self, focus_xyz=None, cam="auto", radius_m=0.04, since_step=0, limit=5, show=False):
        """Rank saved frames by visibility at a world point, scale and freshness, optionally attach crops."""
        return observations.views(self, focus_xyz, cam, radius_m, since_step, limit, show)

    def demo_rotations(self):
        """Reference wrist directions only. For each displayed closure interval, R @ v
        maps a world direction at closure to a world direction before opening.
        up_at_release_from = R.T @ [0,0,1]. For a possible rigid transfer,
        possible_handoff estimates the composed direction at first closure.
        Check physical contact and slip before trusting that hypothesis.
        """
        return (self.ledger.demo_keyframes or {}).get("rotations", [])

    def camera(self, cam="cam_head", step=None):
        """Return K, T_world_cv and capture step for a saved view."""
        return observations.camera(self, cam, self.bridge.step_count if step is None else step)

    def get_rgb(self, cam: Any = "cam_head", step=None) -> np.ndarray:
        """Return latest (H, W, 3) uint8 RGB image array for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')."""
        if step is not None:
            return observations.read(self,cam,step)
        obs = self.bridge.latest_obs()
        if isinstance(cam, dict):
            obs = cam
            cam_key = "cam_head"
        else:
            cam_key = self._normalize_cam_name(cam)
        cam_entry = obs.get("vision", {}).get(cam_key)
        if isinstance(cam_entry, dict):
            for k in ("color", "rgb", "image"):
                if k in cam_entry and cam_entry[k] is not None:
                    return np.asarray(cam_entry[k], dtype=np.uint8).copy()
            raise KeyError(f"Camera {cam_key!r} dict has no RGB array (keys={list(cam_entry.keys())})")
        if cam_entry is None:
            raise KeyError(f"Camera {cam_key!r} not present in latest observation")
        return np.asarray(cam_entry, dtype=np.uint8).copy()

    def _is_arm_carrying_at_step(self, arm: str, step_idx: int) -> bool:
        snap = self._step_robot_snapshots.get(int(step_idx))
        if snap and arm in snap:
            return bool(snap[arm].get("carrying", False))
        return bool(self._holding.get(arm) is not None)

    def _robot_link_aabbs(self, obs: dict, step_idx: Optional[int] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Compute padded world AABBs of historical arm links & carried in-hand payloads for 3D scene exclusion."""
        snap = self._step_robot_snapshots.get(int(step_idx)) if step_idx is not None else None
        aabbs: List[Tuple[np.ndarray, np.ndarray]] = []
        for arm in ("left", "right"):
            if snap and arm in snap:
                q = snap[arm]["q"]
                g_mm = float(snap[arm]["jaw_mm"])
                T_tcp = snap[arm]["T_tcp"]
                carrying = bool(snap[arm]["carrying"])
                hold_id = snap[arm].get("holding")
            else:
                q = self._read_arm_q(obs, arm)
                g_mm = float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=self._latched_grip[arm]))
                T_tcp = self.cal.get_tcp_T_world(arm, q)
                hold_id = self._holding.get(arm)
                carrying = bool(hold_id is not None or jaws_blocked(g_mm, self._latched_grip[arm]))

            finger_m = jaw_gap_mm_to_finger_m(g_mm)
            hulls = self.kin.world_link_hulls(arm, q, finger_m=finger_m)
            # A proximal link visible to the other wrist is still the robot.
            for pts in hulls.values():
                aabbs.append((pts.min(axis=0) - 0.008, pts.max(axis=0) + 0.008))

            if carrying:
                c_pay = T_tcp[:3, 3] + 0.015 * T_tcp[:3, 0]
                half = np.array([0.125, 0.125, 0.145], dtype=np.float64)
                if hold_id and hold_id in self.ledger.objects:
                    ext = np.asarray(self.ledger.objects[hold_id].obb_extents_m, dtype=np.float64)
                    half = np.maximum(0.5 * ext + 0.035, np.array([0.11, 0.11, 0.13], dtype=np.float64))
                lo = c_pay - half
                hi = c_pay + half
                lo[2] = max(float(lo[2]), TABLE_Z + 0.014)
                if hi[2] > lo[2]:
                    aabbs.append((lo, hi))
        return aabbs

    def _robot_self_mask_in_view(
        self,
        K: np.ndarray,
        T_world_cv: np.ndarray,
        shape_hw: Tuple[int, int],
        obs: dict,
        step_idx: Optional[int] = None,
        dilate_px: int = 9,
        all_links: bool = False,
    ) -> np.ndarray:
        """Image-space silhouette of both arms' distal links (FK convex hulls) seen from an arbitrary view.

        `all_links=True` also covers the base and the two proximal links (the whole robot).

        The 3D link AABB test alone cannot reject depth pixels that fall ON the robot but were triangulated
        at a wrong range (close-range gripper pixels, flying pixels on the finger/background boundary): those
        land outside every link box and would be fused as scene geometry floating above the workspace.
        """
        H, W = int(shape_hw[0]), int(shape_hw[1])
        mask_u8 = np.zeros((H, W), dtype=np.uint8)
        snap = self._step_robot_snapshots.get(int(step_idx)) if step_idx is not None else None
        T_cv_w = inv_T(np.asarray(T_world_cv, dtype=np.float64))
        Kf = np.asarray(K, dtype=np.float64)
        for arm in ("left", "right"):
            try:
                if snap and arm in snap:
                    q = snap[arm]["q"]
                    g_mm = float(snap[arm]["jaw_mm"])
                else:
                    q = self._read_arm_q(obs, arm)
                    g_mm = float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=self._latched_grip[arm]))
                hulls = self.kin.world_link_hulls(arm, q, finger_m=jaw_gap_mm_to_finger_m(g_mm))
                for lname, pts_w in hulls.items():
                    if lname in ("base_link", "link1", "link2") and not all_links:
                        continue
                    pts_c = (pts_w @ T_cv_w[:3, :3].T) + T_cv_w[:3, 3]
                    vis = pts_c[:, 2] > 0.025
                    if int(np.sum(vis)) < 3:
                        continue
                    px_u = np.round(Kf[0, 0] * (pts_c[vis, 0] / pts_c[vis, 2]) + Kf[0, 2] - 0.5)
                    px_v = np.round(Kf[1, 1] * (pts_c[vis, 1] / pts_c[vis, 2]) + Kf[1, 2] - 0.5)
                    px = np.column_stack([np.clip(px_u, -4 * W, 5 * W), np.clip(px_v, -4 * H, 5 * H)]).astype(np.int32)
                    cv2.fillConvexPoly(mask_u8, cv2.convexHull(px), 255)
            except Exception:
                continue
        if dilate_px > 0 and mask_u8.any():
            k = 2 * int(dilate_px) + 1
            mask_u8 = cv2.dilate(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return mask_u8 > 0

    def _integrate_npz_into_scene(
        self,
        npz_path: Optional[str],
        img_path: str,
        K: np.ndarray,
        T_world_cv: np.ndarray,
        cam_name: str,
        step_idx: int,
        obs: Optional[dict] = None,
        persist: bool = True,
        src_steps: Optional[Sequence[int]] = None,
        passive: bool = False,
    ) -> Dict[str, Any]:
        """Fuse one saved stereo depth map.

        `src_steps`: the steps of the frames it was triangulated against. `passive`: the frame comes from the
        stored history, not from a scan requested by the planner (see `_pair_taken_at_rest`).
        """
        if not npz_path or not os.path.isfile(npz_path) or not os.path.isfile(img_path):
            return {"added_pts": 0, "total_voxels": self.scene_model.num_voxels}
        try:
            with np.load(npz_path) as data:
                z_d = data["z_depth"]
                s_z = data["sigma_z"]
            bgr = cv2.imread(img_path)
            if bgr is None:
                return {"added_pts": 0, "total_voxels": self.scene_model.num_voxels}
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cur_obs = obs if obs is not None else self.bridge.latest_obs()
            # Invalidate depth on the robot's own image-space silhouette before fusing (see `_robot_self_mask_in_view`)
            self_mask = self._robot_self_mask_in_view(K, T_world_cv, z_d.shape[:2], cur_obs, step_idx=step_idx, all_links=True)
            if self_mask.any():
                z_d = np.array(z_d, dtype=np.float32, copy=True)
                z_d[self_mask] = np.nan
            # Depth under the table top: wrong matches, which would carve true surfaces away along their
            # sight lines. They are dropped with a margin; too many of them condemn the whole depth map.
            T_cam = np.asarray(T_world_cv, dtype=np.float64)
            vs_i, us_i = np.nonzero(np.isfinite(z_d) & (z_d > 0.0))
            if len(us_i):
                zs_i = z_d[vs_i, us_i].astype(np.float64)
                pts_cam = np.stack(
                    [(us_i + 0.5 - K[0, 2]) / K[0, 0] * zs_i, (vs_i + 0.5 - K[1, 2]) / K[1, 1] * zs_i, zs_i], axis=1
                )
                wrong = seen_through_table(pts_cam @ T_cam[:3, :3].T + T_cam[:3, 3], T_cam[:3, 3])
                if wrong.any():
                    if float(np.count_nonzero(wrong)) > BAD_PAIR_PIXEL_SHARE * float(len(us_i)):
                        self.scene_depth_maps_rejected += 1
                        return {"added_pts": 0, "total_voxels": self.scene_model.num_voxels, "rejected": "depth_under_table_top"}
                    bad = np.zeros(z_d.shape[:2], dtype=np.uint8)
                    bad[vs_i[wrong], us_i[wrong]] = 1
                    k_m = 2 * BAD_DEPTH_MARGIN_PX + 1
                    bad = cv2.dilate(bad, np.ones((k_m, k_m), dtype=np.uint8)) > 0
                    z_d = np.array(z_d, dtype=np.float32, copy=True)
                    z_d[bad] = np.nan
            at_rest = self._pair_taken_at_rest(cam_name, step_idx, src_steps, passive=passive)
            motion_view = None
            if at_rest and src_steps:
                changed = self._head_change_mask(int(step_idx), src_steps)
                if changed is None:
                    at_rest = False
                elif changed.any():
                    K_h, T_h = self.cal.get_camera_matrices("cam_head", None)
                    motion_view = (changed, K_h, T_h)
            res = self.scene_model.integrate_depth_frame(
                z_depth=z_d,
                sigma_z=s_z,
                rgb=rgb,
                K=K,
                T_world_cv=T_world_cv,
                cam_name=cam_name,
                step_idx=step_idx,
                robot_link_aabbs=self._robot_link_aabbs(cur_obs, step_idx=step_idx),
                persist=persist,
                pair_at_rest=at_rest,
                motion_view=motion_view,
            )
            T_ref = np.asarray(T_world_cv, dtype=np.float64)
            self._fused_view_poses.append(
                (self.frame_history.epoch_of(int(step_idx)), T_ref[:3, 3].copy(), T_ref[:3, 2].copy())
            )
            if persist:
                self._refresh_scene_map_summary()
            return res
        except Exception:
            return {"added_pts": 0, "total_voxels": self.scene_model.num_voxels}

    def _pair_taken_at_rest(
        self, cam_name: str, ref_step: int, src_steps: Optional[Sequence[int]], passive: bool = False
    ) -> bool:
        """True when a frame and its stereo partners show one and the same resting scene.

        Stereo matches two exposures taken at different times; whatever moved in between (the other arm,
        an object it carries, a jaw) is triangulated at a wrong place. 3 mrad of joint motion displaces the
        far end of an arm by less than 2 mm, 1 mm of jaw travel is the resolution of the gap reading.
        Scene changes that happen with the arms at rest are handled per point by `_head_change_mask`.
        For a `passive` frame (picked from the stored history rather than taken by a scan the planner asked
        for) an object held up by the other arm also counts against it: it is in the air only for now.
        """
        if src_steps is None:
            return True
        if len(src_steps) == 0:
            return False  # partners unknown: nothing can be said about the pair
        snap_r = self._step_robot_snapshots.get(int(ref_step))
        if snap_r is None:
            return False
        cam_arm = "left" if "left" in cam_name else ("right" if "right" in cam_name else None)
        for arm in ("left", "right"):
            if arm not in snap_r or (passive and arm != cam_arm and bool(snap_r[arm].get("carrying", False))):
                return False
        for st in src_steps:
            snap_s = self._step_robot_snapshots.get(int(st))
            if snap_s is None:
                return False
            for arm in ("left", "right"):
                if arm not in snap_s:
                    return False
                if abs(float(snap_r[arm]["jaw_mm"]) - float(snap_s[arm]["jaw_mm"])) > 1.0:
                    return False
                if arm != cam_arm and float(np.max(np.abs(snap_r[arm]["q"] - snap_s[arm]["q"]))) > 0.003:
                    return False
        return True

    def _head_change_mask(self, ref_step: int, src_steps: Sequence[int]) -> Optional[np.ndarray]:
        """Where the fixed head camera saw the scene change between a frame and its stereo partners.

        The scene can change with both arms at rest (something rolling, settling, pouring, being conveyed).
        The head camera does not move, so it shows any such change directly: the saved head images of the
        steps are compared outside the robot's silhouette. A change is a connected patch of at least 60 px
        that differs by more than 12 of 255 grey levels after a 5 px blur (about 1 cm^2 of tabletop at the
        head camera's distance, well above rendering noise); the mask is grown by 6 px around it.
        Returns a boolean image, or None when it cannot be told (an image or a robot pose is missing).
        """
        views = []
        for st in [int(ref_step)] + [int(x) for x in src_steps]:
            ent = self._head_gray_cache.get(st)
            if ent is None:
                img_p = self.ledger.steps_dir / f"step_{st:04d}" / "cam_head.png"
                bgr = cv2.imread(str(img_p)) if img_p.is_file() else None
                if bgr is None or st not in self._step_robot_snapshots:
                    return None
                gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
                K_h, T_h = self.cal.get_camera_matrices("cam_head", None)
                robot = self._robot_self_mask_in_view(
                    K_h, T_h, gray.shape[:2], self.bridge.latest_obs(), step_idx=st, dilate_px=15, all_links=True
                )
                ent = (gray, robot)
                if len(self._head_gray_cache) >= 24:
                    self._head_gray_cache.pop(next(iter(self._head_gray_cache)))
                self._head_gray_cache[st] = ent
            views.append(ent)
        g_ref, m_ref = views[0]
        changed = np.zeros(g_ref.shape[:2], dtype=np.uint8)
        for g_s, m_s in views[1:]:
            diff = ((np.abs(g_ref - g_s) > 12.0) & ~(m_ref | m_s)).astype(np.uint8)
            if int(diff.sum()) < 60:
                continue
            n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
            big = np.nonzero(stats[1:, cv2.CC_STAT_AREA] >= 60)[0] + 1
            if len(big):
                changed |= np.isin(lab, big).astype(np.uint8)
        if changed.any():
            changed = cv2.dilate(changed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        return changed > 0

    def _refresh_scene_map_summary(self) -> None:
        pts_all, _, _, _, _ = self.scene_model.export_arrays(above_table_mm=0.0)
        _, _, sig_all, az_all, _ = self.scene_model.export_arrays(above_table_mm=3.5)
        msig = round(float(np.mean(sig_all)), 2) if len(sig_all) else 0.0
        mviews = int(az_all.max()) if len(az_all) else 0
        waiting = self.scene_model.count_untrusted(above_table_mm=3.5)
        self.ledger.scene_map_summary = (
            f"{len(pts_all)} surfels ({len(sig_all)} above table, "
            f"frames_fused={self.scene_model.frames_fused}, max_sectors={mviews}, mean_sig={msig}mm, "
            f"{waiting} more above table seen once while something moved and held back until confirmed, "
            f"file=WORK_DIR/scene_cloud.npz)"
        )

    # -----------------------------------------------------------------------
    # Fusion of stored wrist frames into the scene model
    # -----------------------------------------------------------------------

    def _next_scene_frame(
        self, cams: Sequence[str], skip: Optional[set] = None
    ) -> Optional[Tuple[str, Dict[str, Any], int, float]]:
        """The stored wrist frame whose fusion adds most to the scene model: `(cam, frame, epoch, novelty_m)`.

        Frames of the current scene epoch come first, then earlier epochs from the latest backwards; within
        an epoch the frame whose camera pose is farthest from every view already fused in that epoch.
        """
        fh = self.frame_history
        by_epoch: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for ep in {e for e, _, _ in self._fused_view_poses}:
            sel = [(p_v, z_v) for e, p_v, z_v in self._fused_view_poses if e == ep]
            by_epoch[ep] = (np.array([p_v for p_v, _ in sel]), np.array([z_v for _, z_v in sel]))
        best: Optional[Tuple[str, Dict[str, Any], int, float]] = None
        for raw_cam in cams:
            cam_name = self._normalize_cam_name(raw_cam)
            cam_arm = "left" if "left" in cam_name else ("right" if "right" in cam_name else None)
            dq = fh.frames.get(cam_name)
            if not dq or cam_arm is None:
                continue
            newest_step = int(dq[-1]["step"])
            for fr in dq:
                st = int(fr["step"])
                key = (cam_name, st)
                if key in self.scene_model.fused_frame_signatures or (skip and key in skip):
                    continue
                if key == self._bg_fuse_inflight or self._scene_pair_retry.get(key, -1) >= newest_step:
                    continue
                if self._is_arm_carrying_at_step(cam_arm, st):
                    continue
                ep = fh.epoch_of(st)
                T_f = fr["T_world_cv"]
                if ep in by_epoch:
                    pos_f, z_f = by_epoch[ep]
                    ang = np.arccos(np.clip(z_f @ T_f[:3, 2], -1.0, 1.0))
                    nov = float(np.min(np.linalg.norm(pos_f - T_f[:3, 3], axis=1) + SCENE_VIEW_ROTATION_LEVER_M * ang))
                    if nov < SCENE_VIEW_NOVELTY_MIN_M:
                        continue
                else:
                    nov = float("inf")
                if best is None or (ep, nov) > (best[2], best[3]):
                    best = (cam_name, fr, ep, nov)
        return best

    def _fuse_scene_frame(
        self,
        cam_name: str,
        ref_fr: Dict[str, Any],
        perception: Optional[PerceptionClient] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Optional[bool]:
        """Stereo depth of one stored wrist frame against partners of its own epoch, fused into the scene model.

        True when the frame was fused, False when it was skipped, None when the perception service failed.
        With a `stop_event` (background worker) nothing shared is written once the event is set.
        """
        fh = self.frame_history
        cam_arm = "left" if "left" in cam_name else "right"
        st_idx = int(ref_fr["step"])
        key = (cam_name, st_idx)

        def _stopped() -> bool:
            return stop_event is not None and stop_event.is_set()

        sdir = self.ledger.steps_dir / f"step_{st_idx:04d}"
        npz_p = str(sdir / f"depth_{cam_name}.npz")
        if not os.path.isfile(npz_p):
            srcs = [
                s_fr for s_fr in fh.select_stereo_sources(
                    cam_name, ref_fr["T_world_cv"], approx_depth_m=0.25, max_srcs=3, ref_step=st_idx
                )
                if s_fr["step"] != st_idx and not self._is_arm_carrying_at_step(cam_arm, int(s_fr["step"]))
            ]
            if not srcs:
                with self._scene_lock:
                    if _stopped():
                        return False
                    if fh.epoch_of(st_idx) < fh.epoch_of(fh.cut_step):
                        # its epoch is over: no partner will ever come
                        self.scene_model.fused_frame_signatures.add(key)
                    else:
                        # the camera may still move on within this epoch: look again once it has new frames
                        self._scene_pair_retry[key] = int(fh.frames[cam_name][-1]["step"])
                return False
            if self._something_rides_with_camera(cam_name, ref_fr, srcs):
                with self._scene_lock:
                    if not _stopped():
                        self.scene_model.fused_frame_signatures.add(key)
                return False
            sdir.mkdir(parents=True, exist_ok=True)
            with self._scene_lock:
                if _stopped():
                    return False
                # which frames the depth map on disk will have been triangulated against
                self._depth_src_steps[key] = [int(s_fr["step"]) for s_fr in srcs]
            try:
                st_out = (perception or self.perception).stereo_locate(
                    ref={"image_path": ref_fr["image_path"], "K": ref_fr["K"], "T_world_cv": ref_fr["T_world_cv"]},
                    srcs=srcs,
                    prompt=None,
                    save_npz_path=npz_p,
                    table_z=TABLE_Z,
                )
            except Exception:
                return None  # perception service unreachable: the frame stays pending, the pass ends
            with self._scene_lock:
                if _stopped():
                    return False  # stopped during the request: the depth map on disk is fused by the next pass
                if (st_out.get("stereo_info") or {}).get("pairs", 0) <= 0:
                    self.scene_model.fused_frame_signatures.add(key)
                    return False
        with self._scene_lock:
            if _stopped():
                return False
            self._integrate_npz_into_scene(
                npz_p, ref_fr["image_path"], ref_fr["K"], ref_fr["T_world_cv"], cam_name, st_idx,
                obs=self.bridge.latest_obs(), persist=False,
                src_steps=self._depth_src_steps.get(key, []), passive=True,
            )
            # a depth map that could not be read is not offered again
            self.scene_model.fused_frame_signatures.add(key)
        return True

    def _fuse_pending_scene_frames(
        self,
        cams: Sequence[str],
        max_frames: int,
        max_per_cam: Optional[int] = None,
        wall_budget_s: Optional[float] = None,
        perception: Optional[PerceptionClient] = None,
        stop_event: Optional[threading.Event] = None,
        progress: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Fuse stored wrist frames, most informative first, until a limit is reached or nothing new is left."""
        t0 = time.time()
        fused = 0
        tried: set = set()
        per_cam: Dict[str, int] = {}
        try:
            while fused < int(max_frames):
                if (stop_event is not None and stop_event.is_set()) or getattr(self.bridge, "_cancelled", False):
                    break
                if wall_budget_s is not None and time.time() - t0 > float(wall_budget_s):
                    break
                open_cams = [
                    c for c in cams
                    if max_per_cam is None or per_cam.get(self._normalize_cam_name(c), 0) < int(max_per_cam)
                ]
                nxt = self._next_scene_frame(open_cams, skip=tried) if open_cams else None
                if nxt is None:
                    break
                cam_name, ref_fr = nxt[0], nxt[1]
                tried.add((cam_name, int(ref_fr["step"])))
                if stop_event is not None:
                    with self._scene_lock:
                        if stop_event.is_set():
                            break
                        # the frame whose depth map the service is about to write: nobody else touches it
                        self._bg_fuse_inflight = (cam_name, int(ref_fr["step"]))
                done = self._fuse_scene_frame(cam_name, ref_fr, perception=perception, stop_event=stop_event)
                if done is None:
                    break
                if done:
                    fused += 1
                    per_cam[cam_name] = per_cam.get(cam_name, 0) + 1
                    if progress is not None:
                        progress["frames"] = fused
        finally:
            if stop_event is not None:
                # the only write a stopped worker still makes: its request has ended, the file is complete
                self._bg_fuse_inflight = None
            if fused:
                with self._scene_lock:
                    if stop_event is None or not stop_event.is_set():
                        self.scene_model.flush()
                        self._refresh_scene_map_summary()
        return fused

    def start_background_fusion(self) -> bool:
        """Fuse stored wrist frames on a worker thread while the planner is thinking (no simulation steps).

        The controller is otherwise idle during that time. `stop_background_fusion()` must be called before
        the controller is used again; after it returns the worker no longer changes the scene model, the
        frame bookkeeping or the ledger (an unfinished request to the perception service is left to end).
        """
        prev = self._bg_fuse_thread
        if prev is not None and prev.is_alive():
            prev.join(timeout=0.2)
            if prev.is_alive():
                return False  # still waiting on the perception service from the previous turn
        if self._next_scene_frame(("cam_left_wrist", "cam_right_wrist")) is None:
            return False
        stop = threading.Event()
        self._bg_fuse_stop = stop
        base_url = getattr(self.perception, "base_url", None)
        progress: Dict[str, Any] = {"frames": 0, "error": "", "t0": time.time()}
        self._bg_fuse_last = progress

        def _work() -> None:
            client = None
            try:
                client = PerceptionClient(base_url=base_url) if base_url else self.perception
                self._fuse_pending_scene_frames(
                    ("cam_left_wrist", "cam_right_wrist"), max_frames=SCENE_BG_FRAMES_PER_TURN,
                    perception=client, stop_event=stop, progress=progress,
                )
            except Exception as e:
                progress["error"] = f"{type(e).__name__}: {e}"
            finally:
                if client is not None and client is not self.perception:
                    try:
                        client.close()
                    except Exception:
                        pass

        self._bg_fuse_thread = threading.Thread(target=_work, name="xinghan-scene-fusion", daemon=True)
        self._bg_fuse_thread.start()
        return True

    def stop_background_fusion(self) -> Dict[str, Any]:
        """Stop the fusion worker; on return the scene model is consistent and owned by the caller again."""
        th = self._bg_fuse_thread
        if th is None:
            return {}
        self._bg_fuse_stop.set()
        with self._scene_lock:
            # a fusion step in progress has finished; none starts after the stop flag
            prog = self._bg_fuse_last
            out = {
                "frames": int(prog.get("frames", 0)),
                "wall_s": round(time.time() - float(prog.get("t0", time.time())), 1),
                "error": str(prog.get("error", "")),
            }
            self.scene_model.flush()
            if self.scene_model.frames_fused:
                self._refresh_scene_map_summary()
        th.join(timeout=0.2)
        if not th.is_alive():
            self._bg_fuse_thread = None
        return out

    def _project_arm_gripper_mask_in_cam(
        self,
        arm: str,
        cam_name: str,
        obs: dict,
        q_override: Optional[np.ndarray] = None,
        jaw_mm_override: Optional[float] = None,
        dilate_px: int = 5,
    ) -> np.ndarray:
        """Project 3D URDF link6/link7/link8 convex hulls into `cam_name` image space (<0.4 ms) for exact FK jaw masking."""
        H, W = np.asarray(obs["vision"][cam_name]["color"]).shape[:2]
        mask_u8 = np.zeros((H, W), dtype=np.uint8)
        try:
            q = np.asarray(q_override, dtype=np.float64).reshape(6) if q_override is not None else self._read_arm_q(obs, arm)
            g_mm = (
                float(jaw_mm_override)
                if jaw_mm_override is not None
                else float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=self._latched_grip[arm]))
            )
            K, T_w_cv = self.cal.get_camera_matrices(cam_name, obs)
            T_cv_w = inv_T(T_w_cv)
            hulls = self.kin.world_link_hulls(arm, q, finger_m=jaw_gap_mm_to_finger_m(g_mm))
            for lname in ("link6", "link7", "link8"):
                pts_w = hulls.get(lname)
                if pts_w is None:
                    continue
                pts_c = (pts_w @ T_cv_w[:3, :3].T) + T_cv_w[:3, 3]
                vis = pts_c[:, 2] > 0.025
                if int(np.sum(vis)) >= 3:
                    px_u = np.round(K[0, 0] * (pts_c[vis, 0] / pts_c[vis, 2]) + K[0, 2] - 0.5).astype(np.int32)
                    px_v = np.round(K[1, 1] * (pts_c[vis, 1] / pts_c[vis, 2]) + K[1, 2] - 0.5).astype(np.int32)
                    hull_2d = cv2.convexHull(np.column_stack([px_u, px_v]))
                    cv2.fillConvexPoly(mask_u8, hull_2d, 255)
            if dilate_px > 0:
                k = 2 * int(dilate_px) + 1
                mask_u8 = cv2.dilate(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        except Exception:
            pass
        return mask_u8 > 0

    def _execute_arm_trajectory(
        self,
        arm: str,
        q_goal: np.ndarray,
        max_step_rad: float = MotionRegime.EMPTY_TRANSIT_HOME,
        ramp_steps: int = 3,
        settle_steps: int = 1,
        guard_contact: bool = False,
        tau0_mm: float = 2.2,
        abort_on_drop: bool = False,
        guard_in_hand_slip: bool = False,
        lag_abort_mm: Optional[float] = None,
        precision_path: Optional[List[np.ndarray]] = None,
        yield_on_load: bool = False,
    ) -> Dict[str, Any]:
        obs = self.bridge.latest_obs()
        q_start = self._read_arm_q(obs, arm)
        other = "right" if arm == "left" else "left"
        q_other = self._read_arm_q(obs, other)
        gL, gR = self._latched_grip["left"], self._latched_grip["right"]
        g_cmd_arm = gL if arm == "left" else gR
        jaw_init_mm = float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=g_cmd_arm))
        started_holding = bool(g_cmd_arm <= 0.18 and jaw_init_mm >= 3.5)
        high_lag_streak = 0

        traj = precision_path or self.kin.cosine_ramp_trajectory(
            q_start, q_goal, max_step_rad=max_step_rad, ramp_steps=ramp_steps, settle_steps=settle_steps
        )
        if started_holding and ramp_steps > 0:  # un-ramped trajectories are deliberate impulses
            traj = self._retime_for_held_payload(arm, q_start, traj)
        peak_lag_mm = 0.0
        stalled = False
        stall_step = None
        stall_reason: Optional[str] = None
        payload_dropped = False
        in_hand_slip_detected = False
        max_delta_jaw_mm = 0.0
        drop_streak = 0
        slip_streak = 0
        prev_tcp = self.cal.get_tcp_T_world(arm, q_start)[:3, 3]
        extra_steps = 0  # steps spent re-checking a contact reading, on top of the trajectory's own

        motion_start=self.bridge.step_count
        for idx, q_cmd in enumerate(traj):
            if arm == "left":
                obs = self._send_step(q_cmd, gL, q_other, gR, save_disk=(idx == len(traj) - 1))
            else:
                obs = self._send_step(q_other, gL, q_cmd, gR, save_disk=(idx == len(traj) - 1))

            q_act = self._read_arm_q(obs, arm)
            tcp_cmd = self.cal.get_tcp_T_world(arm, q_cmd)[:3, 3]
            tcp_act = self.cal.get_tcp_T_world(arm, q_act)[:3, 3]
            lag_mm = float(np.linalg.norm(tcp_cmd - tcp_act)) * 1000.0
            ee_speed = float(np.linalg.norm(tcp_act - prev_tcp)) / DT_STEP
            prev_tcp = tcp_act
            if lag_mm > peak_lag_mm:
                peak_lag_mm = lag_mm

            jaw_now_mm = float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=g_cmd_arm))
            if guard_in_hand_slip and arm in self._uncovering(motion_start):
                stalled=True
                stall_reason="CHECK_PINCH"
                stall_step=idx+1+extra_steps
                self.pinch_evidence(arm,show=True)
                break
            if started_holding:
                d_jaw = jaw_now_mm - jaw_init_mm
                if abs(d_jaw) > abs(max_delta_jaw_mm):
                    max_delta_jaw_mm = d_jaw
                if jaw_now_mm < 1.2:
                    drop_streak += 1
                    if drop_streak >= 2:
                        if not payload_dropped:
                            payload_dropped = True
                            self._note_payload_lost(arm, tcp_act[:2])
                        if abort_on_drop:
                            stalled = True
                            stall_step = idx + 1 + extra_steps
                            stall_reason = "PAYLOAD_DROPPED_IN_TRANSIT"
                            if arm == "left":
                                self._send_step(q_act, gL, q_other, gR, save_disk=True)
                            else:
                                self._send_step(q_other, gL, q_act, gR, save_disk=True)
                            break
                else:
                    drop_streak = 0
                # Same absolute threshold as `follow_path` (a 1.5 mm reading change is within normal pad compliance)
                if jaw_now_mm >= 1.2 and abs(d_jaw) >= 3.2 and abs(d_jaw) / max(1.0, jaw_init_mm) >= 0.18:
                    slip_streak += 1
                    if slip_streak >= 2:
                        in_hand_slip_detected = True
                        self.last_event_wrist_cam = f"cam_{arm}_wrist"
                        self._note_in_hand_shift(arm, d_jaw)
                        # In a contact-guarded move the held object sliding between the pads IS the contact:
                        # the object met something and gave way in the grip before the arm itself lagged.
                        if guard_in_hand_slip or guard_contact:
                            stalled = True
                            stall_step = idx + 1 + extra_steps
                            stall_reason = "IN_HAND_AXIAL_SLIP" if guard_in_hand_slip else "HELD_OBJECT_SHIFTED_ON_CONTACT"
                            if arm == "left":
                                self._send_step(q_act, gL, q_other, gR, save_disk=True)
                            else:
                                self._send_step(q_other, gL, q_act, gR, save_disk=True)
                            break
                else:
                    slip_streak = 0

            if guard_contact and idx >= 1:
                tau = adaptive_tau_lag_mm(ee_speed, tau0_mm=tau0_mm)
                in_contact = lag_mm >= tau
                if in_contact and not yield_on_load:
                    # An arm that is still picking up speed, or turning its wrist about a point far behind the
                    # TCP, trails its command without touching anything. Repeating the same command for one
                    # step tells the two apart: a free arm closes most of the gap, a blocked one cannot.
                    lag_first = lag_mm
                    if arm == "left":
                        obs = self._send_step(q_cmd, gL, q_other, gR)
                    else:
                        obs = self._send_step(q_other, gL, q_cmd, gR)
                    extra_steps += 1
                    q_act = self._read_arm_q(obs, arm)
                    tcp_act = self.cal.get_tcp_T_world(arm, q_act)[:3, 3]
                    prev_tcp = tcp_act
                    lag_mm = float(np.linalg.norm(tcp_cmd - tcp_act)) * 1000.0
                    in_contact = lag_mm >= float(tau0_mm) and lag_mm >= CONTACT_RECHECK_KEEP * lag_first
                if in_contact:
                    stalled = True
                    stall_step = idx + 1 + extra_steps
                    stall_reason = "GUARDED_CONTACT_LAG"
                    self.last_event_wrist_cam = f"cam_{arm}_wrist"
                    if yield_on_load:
                        self._record_obs(obs,save_disk=True)
                        break
                    # Hold current actual pose 1 step to release contact stress cleanly
                    if arm == "left":
                        self._send_step(q_act, gL, q_other, gR, save_disk=True)
                    else:
                        self._send_step(q_other, gL, q_act, gR, save_disk=True)
                    break

            # A free move whose command runs far ahead of the arm for several steps is shoving a rigid
            # obstacle: stop and hold instead of pushing through it.
            if lag_abort_mm is not None and lag_mm >= float(lag_abort_mm):
                high_lag_streak += 1
                if high_lag_streak >= OBSTRUCTION_LAG_STEPS:
                    stalled = True
                    stall_step = idx + 1 + extra_steps
                    stall_reason = "OBSTRUCTED_HIGH_LAG"
                    self.last_event_wrist_cam = f"cam_{arm}_wrist"
                    if arm == "left":
                        self._send_step(q_act, gL, q_other, gR, save_disk=True)
                    else:
                        self._send_step(q_other, gL, q_act, gR, save_disk=True)
                    break
            else:
                high_lag_streak = 0

        if peak_lag_mm >= 18.0:
            self.last_event_wrist_cam = f"cam_{arm}_wrist"

        q_fin = self._read_arm_q(self.bridge.latest_obs(), arm)
        tcp_des = self.cal.get_tcp_T_world(arm, q_goal)[:3, 3]
        tcp_fin = self.cal.get_tcp_T_world(arm, q_fin)[:3, 3]
        err_mm = (tcp_fin - tcp_des) * 1000.0
        res_out: Dict[str, Any] = {
            "samples_sent": idx+1, "rechecks": extra_steps,
            "steps": stall_step if stall_step is not None else len(traj) + extra_steps,
            "stalled": stalled,
            "stall_step": stall_step,
            "stall_reason": stall_reason,
            "peak_lag_mm": round(peak_lag_mm, 2),
            "residual_norm_mm": round(float(np.linalg.norm(err_mm)), 2),
            "tcp_err_mm": [round(float(x), 2) for x in err_mm],
            "tcp_m": [round(float(x), 4) for x in tcp_fin],
            "payload_dropped": bool(payload_dropped),
            "in_hand_slip_detected": bool(in_hand_slip_detected),
        }
        if in_hand_slip_detected:
            res_out["in_hand_delta_jaw_mm"] = round(float(max_delta_jaw_mm), 2)
        return res_out

    @staticmethod
    def _apply_reach_verdict(
        res: Dict[str, Any],
        guard_contact: bool,
        is_strike: bool,
        strict_reach: bool,
        top_level: bool = True,
    ) -> str:
        """Fill `reached` / `ok` / `reason` of a motion result from what the arm actually did; return the ledger tag.

        A guarded contact stop stays `ok=True` (stopping on contact is that mode's expected outcome) unless
        `strict_reach` is set. A free move that ends far from its command, or that was aborted while shoving an
        obstacle, is reported as failed so that code chained after it does not act on a pose that was never reached.
        Sub-moves issued from inside a composite primitive (`top_level=False`) keep `ok=True` so the composite's own
        contact handling is unchanged; they still carry `reached` and `reach_note`.
        """
        stalled = bool(res.get("stalled"))
        residual = float(res.get("residual_norm_mm", 0.0))
        peak_lag = float(res.get("peak_lag_mm", 0.0))
        obstructed = res.get("stall_reason") == "OBSTRUCTED_HIGH_LAG"
        res["reached"] = bool(not stalled and (is_strike or residual <= REACH_TOL_MM))
        res["ok"] = True
        res["object_motion_verified"] = None
        if guard_contact:
            # Tracking lag is a proxy. A sliding grasp may produce almost none.
            res["guard_triggered"] = stalled
            res["contact_detected"] = bool(stalled and not obstructed and not res.get("in_hand_slip_detected"))
        if obstructed or (not stalled and not is_strike and residual > REACH_FAIL_MM):
            res["reach_note"] = "OBSTRUCTED_TARGET_NOT_REACHED"
            if top_level or strict_reach:
                res["ok"] = False
                res["reason"] = "OBSTRUCTED_TARGET_NOT_REACHED"
        elif strict_reach and (stalled or residual > 15.0):
            res["ok"] = False
            res["reason"] = res.get("stall_reason") or "UNEXPECTED_EARLY_CONTACT_STOP"
        if res.get("payload_dropped"):
            return "WARN_PAYLOAD_DROPPED"
        if res.get("in_hand_slip_detected"):
            return "WARN_IN_HAND_SLIP"
        if obstructed:
            return "WARN_OBSTRUCTED_ABORT"
        if stalled:
            return "GUARDED_CONTACT_STOP"
        if not is_strike and residual > REACH_TOL_MM:
            return "WARN_TARGET_NOT_REACHED"
        if not guard_contact and not is_strike and peak_lag >= 18.0:
            return "WARN_HIGH_LAG_OBSTRUCTION"
        if guard_contact:
            return "GUARD_NOT_TRIGGERED"
        return "PASS"

    def _clear_dropped_holding_state(
        self,
        arm: str,
        drop_xy_m: Optional[Sequence[float]] = None,
    ) -> None:
        held_oid = self._holding.get(arm)
        self._holding[arm] = None
        self._carried_in.discard(arm)
        self._in_hand_shift.pop(arm,None)
        if held_oid is not None:
            try:
                hv = self._hold_view.get(arm) or {}
                obs_now = self.bridge.latest_obs()
                other = "right" if arm == "left" else "left"
                tcp_self = self.cal.get_tcp_T_world(arm, self._read_arm_q(obs_now, arm))[:3, 3]
                tcp_other = self.cal.get_tcp_T_world(other, self._read_arm_q(obs_now, other))[:3, 3]
                # let go next to the other, closed gripper: a transfer between the hands, nothing came to rest
                handed_over = bool(
                    float(np.linalg.norm(tcp_self - tcp_other)) < 0.15
                    and (self._holding.get(other) is not None or self._latched_grip[other] < 0.75)
                )
                if handed_over:
                    raise RuntimeError("transfer between the hands")
                anchor, radius = tcp_self, .035
                model = self._held_models.get(arm)
                if (model and model.get("source") != "belief_box" and model.get("shifted_step") is None
                        and arm not in self._in_hand_shift_visual and drop_xy_m is None):
                    T = self.cal.get_tcp_T_world(arm, self._read_arm_q(obs_now, arm))
                    points = model["pts_local"] @ T[:3, :3].T + tcp_self
                    lo, hi = np.percentile(points, [5, 95], axis=0)
                    anchor = .5 * (hi + lo)
                    radius = float(np.clip(.6 * max(hi[:2]-lo[:2]), .02, .10))
                self._release_events.append({
                    "anchor": anchor, "radius": radius,
                    "arm": arm, "obj": str(held_oid), "step": int(self.bridge.step_count),
                    "ref_step": int(hv.get("start_step", 0)),
                })
                self._release_events = self._release_events[-6:]
            except Exception:
                pass
        tag = f"HELD_{arm.upper()}"
        for oid, node in self.ledger.objects.items():
            if oid == held_oid or node.kinematic_state == tag:
                node.kinematic_state = "STATIC"
                node.possibly_moved = True
                node.measured_top_z_m = None
                node.measured_bottom_z_m = None
                if drop_xy_m is not None:
                    hz = 0.5 * float(node.obb_extents_m[2]) if len(node.obb_extents_m) >= 3 else 0.015
                    node.center_m = [
                        round(float(drop_xy_m[0]), 4),
                        round(float(drop_xy_m[1]), 4),
                        round(float(TABLE_Z + max(0.010, hz)), 4),
                    ]
                    node.sigma_xyz_mm = max(float(node.sigma_xyz_mm), 35.0)

    @_acting_primitive
    def open_gripper(
        self,
        arm: str,
        steps: int = ACTUATOR_GRIP_SETTLE_STEPS,
        skip_if_open: bool = False,
        target_gap_mm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Fully open gripper (u=1.0, ~88.8 mm) or open to controlled `target_gap_mm`."""
        obs = self.bridge.latest_obs()
        arms_chk = ("left", "right") if arm == "both" else (arm,)
        eff_cmd = 1.0 if target_gap_mm is None else jaw_gap_mm_to_cmd(float(target_gap_mm))
        if (
            target_gap_mm is None
            and skip_if_open
            and all(
                self._latched_grip[a] >= 0.99 and self._read_grip(obs, a) >= 0.985 and self._holding[a] is None
                for a in arms_chk
            )
        ):
            return {
                "arm": arm,
                "left_jaw_mm": round(estimated_jaw_gap_mm(self._read_grip(obs, "left"), g_cmd=self._latched_grip["left"]), 2),
                "right_jaw_mm": round(estimated_jaw_gap_mm(self._read_grip(obs, "right"), g_cmd=self._latched_grip["right"]), 2),
                "steps": 0,
                "skipped_already_open": True,
            }
        qL = self._read_arm_q(obs, "left")
        qR = self._read_arm_q(obs, "right")
        gL = eff_cmd if arm in ("left", "both") else self._latched_grip["left"]
        gR = eff_cmd if arm in ("right", "both") else self._latched_grip["right"]
        prev_obs = {a: self._read_grip(obs, a) for a in arms_chk}
        min_hold = max(ACTUATOR_GRIP_SETTLE_STEPS, int(steps))
        max_hold = max(min_hold, 8 if target_gap_mm is None else 10)
        dg_tol = 1.2e-3 if target_gap_mm is None else 1.5e-3
        steps_ran = 0
        still_cnt = 0
        for k in range(max_hold):
            obs = self._send_step(qL, gL, qR, gR, save_disk=(k == min_hold - 1))
            steps_ran += 1
            cur_obs = {a: self._read_grip(obs, a) for a in arms_chk}
            max_dg = max(abs(cur_obs[a] - prev_obs[a]) for a in arms_chk)
            prev_obs = cur_obs
            if max_dg < dg_tol:
                still_cnt += 1
            else:
                still_cnt = 0
            if target_gap_mm is None:
                if steps_ran >= min_hold and (still_cnt >= 1 or all(cur_obs[a] >= 0.992 for a in arms_chk)):
                    break
            else:
                if steps_ran >= min_hold and (still_cnt >= 2 or all(abs(cur_obs[a] - eff_cmd) <= 1.5e-3 for a in arms_chk)):
                    break
        self._record_obs(obs, save_disk=True)
        if target_gap_mm is None or float(target_gap_mm) > 2.0:
            for side in arms_chk:
                gap = estimated_jaw_gap_mm(self._read_grip(obs, side), g_cmd=self._latched_grip[side])
                if opened_as_requested(gap, target_gap_mm):
                    self._clear_dropped_holding_state(side)
        self.frame_history.mark_scene_changed(self.bridge.step_count)
        out_op: Dict[str, Any] = {
            "arm": arm,
            "left_jaw_mm": round(estimated_jaw_gap_mm(self._read_grip(obs, "left"), g_cmd=self._latched_grip["left"]), 2),
            "right_jaw_mm": round(estimated_jaw_gap_mm(self._read_grip(obs, "right"), g_cmd=self._latched_grip["right"]), 2),
            "steps": steps_ran,
        }
        if target_gap_mm is not None:
            out_op["target_gap_mm"] = round(float(target_gap_mm), 2)
            out_op["converged"] = bool(still_cnt >= 1 or all(abs(self._read_grip(obs, a) - eff_cmd) <= 2e-3 for a in arms_chk))
        return out_op

    def _register_grip(self, arm, obj_id=None):
        """Update a grip from measured aperture without deleting neighbouring obstacles."""
        obs = self.latest_obs()
        cmd = self._latched_grip[arm]
        gap = estimated_jaw_gap_mm(self._read_grip(obs, arm), cmd)
        if not jaws_blocked(gap, cmd):
            if cmd >= 0.185 and opened_as_requested(gap, cmd_to_unloaded_jaw_gap_mm(cmd)):
                self._clear_dropped_holding_state(arm)
            # A closed jaw alone neither proves nor rules out capture of a thin surface.
            return
        if self._holding.get(arm) is not None:
            return
        pose = self.cal.get_tcp_T_world(arm, self._read_arm_q(obs, arm))
        obj_id = self.ledger.resolve_object(obj_id)
        self._capture_held_model(arm, obj_id, obs, pose[:3, 3], jaw_mm=gap)
        model = self._held_models.get(arm, {})
        oid = model.get("obj_id") or obj_id or "object"
        self._holding[arm] = oid
        if oid in self.ledger.objects:
            self.ledger.objects[oid].kinematic_state = f"HELD_{arm.upper()}"
        surface = None
        if model.get("source") == "fused_stereo":
            surface = model["pts_local"] @ pose[:3, :3].T + pose[:3, 3]
        self.scene_model.invalidate(Region.grasp(pose, gap, surface), self.bridge.step_count)

    @_acting_primitive
    def close_gripper(
        self,
        arm: str,
        target: float = 0.0,
        steps: int = ACTUATOR_GRIP_SETTLE_STEPS,
        target_gap_mm: Optional[float] = None,
        max_settle_steps: int = 10,
        obj_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Close gripper (or servo to exact physical `target_gap_mm`) until physical jaw motion converges."""
        eff_target = jaw_gap_mm_to_cmd(float(target_gap_mm)) if target_gap_mm is not None else float(np.clip(float(target), 0.0, 1.0))
        obs = self.bridge.latest_obs()
        arms_chk = ("left", "right") if arm == "both" else (arm,)
        qL = self._read_arm_q(obs, "left")
        qR = self._read_arm_q(obs, "right")
        gL = eff_target if arm in ("left", "both") else self._latched_grip["left"]
        gR = eff_target if arm in ("right", "both") else self._latched_grip["right"]

        prev_obs = {a: self._read_grip(obs, a) for a in arms_chk}
        min_hold = max(ACTUATOR_GRIP_SETTLE_STEPS, int(steps))
        max_hold = max(min_hold, int(max_settle_steps))
        steps_ran = 0
        still_cnt = 0
        for k in range(max_hold):
            obs = self._send_step(qL, gL, qR, gR, save_disk=(k == min_hold - 1))
            steps_ran += 1
            cur_obs = {a: self._read_grip(obs, a) for a in arms_chk}
            max_dg = max(abs(cur_obs[a] - prev_obs[a]) for a in arms_chk)
            prev_obs = cur_obs
            if max_dg < 1.5e-3:
                still_cnt += 1
            else:
                still_cnt = 0
            if steps_ran >= min_hold and still_cnt >= 2:
                break
        self._record_obs(obs, save_disk=True)

        for side in arms_chk:
            self._register_grip(side, obj_id if arm!="both" else None)
        self.frame_history.mark_scene_changed(self.bridge.step_count)
        ref_arm = "left" if arm != "right" else "right"
        g_obs = self._read_grip(obs, ref_arm)
        g_cmd_ref = self._latched_grip[ref_arm]
        out_cg: Dict[str, Any] = {
            "arm": arm,
            "grip_cmd": round(g_cmd_ref, 4),
            "grip_obs": round(g_obs, 4),
            "jaw_mm": round(estimated_jaw_gap_mm(g_obs, g_cmd=g_cmd_ref), 2),
            "steps": steps_ran,
            "converged": bool(still_cnt >= 1),
        }
        if target_gap_mm is not None:
            out_cg["target_gap_mm"] = round(float(target_gap_mm), 2)
        return out_cg

    # -----------------------------------------------------------------------
    # Primitive 1: ctrl.locate() — SAM 3 + FoundationStereo (0-Step Motion Stereo + Head/Wrist)
    # -----------------------------------------------------------------------

    def locate(
        self,
        prompt: str,
        cam: str = "cam_head",
        box_xyxy: Optional[Sequence[float]] = None,
        points: Optional[List[Dict[str, Any]]] = None,
        mode: str = "full",
        threshold: float = 0.30,
        table_z_fallback: float = TABLE_Z + 0.015,
        obj_id_prefix: Optional[str] = None,
        annotate: bool = True,
        explicit_srcs: Optional[List[Dict[str, Any]]] = None,
        known_height_m: Optional[float] = None,
        fallback_prompts: Optional[Sequence[str]] = None,
        fallback_foreground: bool = False,
        step=None, focus_xyz=None, radius_m=.04, since_step=0,
    ) -> Dict[str, Any]:
        """Localize on live RGB or ask for a saved step or the best unoccluded observation.

        Use step="best" with focus_xyz, or cam="auto". Saved results are historical
        priors. They cannot replace live masks, beliefs or current robot state.
        """
        now=self.bridge.step_count
        norm_locate_pts: Optional[List[Dict[str, Any]]] = None
        if points:
            norm_locate_pts = []
            for pt_item in points:
                if isinstance(pt_item, dict):
                    if "uv" in pt_item:
                        norm_locate_pts.append({"uv": [float(pt_item["uv"][0]), float(pt_item["uv"][1])], "label": int(pt_item.get("label", 1))})
                    elif "x" in pt_item and "y" in pt_item:
                        norm_locate_pts.append({"uv": [float(pt_item["x"]), float(pt_item["y"])], "label": int(pt_item.get("label", 1))})
                elif isinstance(pt_item, (list, tuple, np.ndarray)) and len(pt_item) >= 2:
                    norm_locate_pts.append({"uv": [float(pt_item[0]), float(pt_item[1])], "label": int(pt_item[2]) if len(pt_item) >= 3 else 1})

        if step=="best" or cam=="auto":
            if cam=="auto" and (box_xyxy is not None or points):
                raise ValueError("A pixel prompt requires one specific camera")
            if (points or box_xyxy is not None) and cam not in ("head","cam_head"):
                raise ValueError("Moving-camera pixels require an exact step")
            if explicit_srcs is not None:
                raise ValueError("Explicit stereo partners require a fixed, live reference camera")
            if focus_xyz is None and box_xyxy is not None:
                box=np.asarray(box_xyxy).reshape(2,2)
                focus_xyz=self.cal.intersect_pixel_with_plane_z(*box.mean(0),table_z_fallback,"cam_head")
            choices=observations.views(self,focus_xyz,cam,radius_m,since_step,limit=5,
                                       exact_step=None if step in ("best",None) else int(step))
            for frame in choices:
                # A miss in one current camera must not suppress other current or historical views.
                result=self.locate(prompt,cam=frame["cam"],step=frame["step"],box_xyxy=box_xyxy,
                                  points=norm_locate_pts,mode=mode,threshold=threshold,
                                  table_z_fallback=table_z_fallback,obj_id_prefix=obj_id_prefix,
                                  annotate=annotate,known_height_m=known_height_m,
                                  fallback_prompts=fallback_prompts)
                if result["count"]:
                    result["view"]=frame
                    return result
            if fallback_foreground and cam in ("auto","head","cam_head") and step in (None,"best",now):
                result=self.detect_table_foreground(roi_xyxy=box_xyxy,annotate=annotate)
                return dict(result,measured_step=now,historical=False,fallback_used="table_foreground_segmentation")
            return dict(ok=False,count=0,objects=[],views=choices,
                        reason="NO_DETECTION_IN_RANKED_VIEWS" if choices else "NO_VIEW_OF_REGION")
        cam=self._normalize_cam_name(cam)
        if step is not None and int(step)!=now:
            if explicit_srcs is not None:
                raise ValueError("A saved observation uses its own epoch's stereo partners")
            return observations.historical_locate(self,prompt,dict(cam=cam,step=int(step)),
                                                  box_xyxy,norm_locate_pts,mode,threshold,table_z_fallback,annotate)
        if explicit_srcs is not None:
            allowed={str(Path(p).resolve()) for frame in self.ledger.step_paths.values() for p in frame.values()}
            if any(str(Path(src["image_path"]).resolve()) not in allowed for src in explicit_srcs):
                raise ValueError("Stereo sources must be episode camera frames")
        if explicit_srcs is None:
            self.update_scene(max_pairs_per_cam=1)
        obs = self.bridge.latest_obs()
        paths = self._record_obs(obs, save_disk=True)
        img_path = paths[cam]
        K_ref, T_ref = self.cal.get_camera_matrices(cam, obs)
        ref_spec = {"image_path": img_path, "K": K_ref, "T_world_cv": T_ref}

        approx_depth = 0.65 if cam == "cam_head" else 0.22
        if explicit_srcs is not None:
            srcs = explicit_srcs
        else:
            srcs = self.frame_history.select_stereo_sources(cam, T_ref, approx_depth_m=approx_depth, max_srcs=3)

        step = self.bridge.step_count
        npz_path = str(self.ledger.steps_dir / f"step_{step:04d}" / f"depth_{cam}.npz") if srcs else None
        used_prompt = prompt
        used_threshold = float(threshold)
        res = self.perception.stereo_locate(
            ref=ref_spec,
            srcs=srcs,
            prompt=used_prompt,
            box_xyxy=box_xyxy,
            points=norm_locate_pts,
            mode=mode,
            threshold=used_threshold,
            save_npz_path=npz_path,
            table_z=TABLE_Z,
            plane_z=float(table_z_fallback),
        )
        objects = res.get("objects", [])
        stereo_info = res.get("stereo_info", {})

        # 0-detection fallback cascade: (1) lower threshold to 0.14 -> (2) synonym fallback_prompts -> (3) class-agnostic tabletop foreground
        if not objects and used_threshold > 0.15:
            used_threshold = 0.14
            res_lo = self.perception.stereo_locate(
                ref=ref_spec,
                srcs=srcs,
                prompt=used_prompt,
                box_xyxy=box_xyxy,
                points=norm_locate_pts,
                mode=mode,
                threshold=used_threshold,
                save_npz_path=npz_path,
                table_z=TABLE_Z,
                plane_z=float(table_z_fallback),
            )
            objects = res_lo.get("objects", [])
            if (res_lo.get("stereo_info") or {}).get("pairs", 0) > stereo_info.get("pairs", 0):
                stereo_info = res_lo.get("stereo_info", stereo_info)
        if not objects and fallback_prompts:
            for alt_p in fallback_prompts:
                alt_s = str(alt_p or "").strip()
                if not alt_s:
                    continue
                alt_thr = min(0.18, float(threshold))
                res_alt = self.perception.stereo_locate(
                    ref=ref_spec,
                    srcs=srcs,
                    prompt=alt_s,
                    box_xyxy=box_xyxy,
                    points=norm_locate_pts,
                    mode=mode,
                    threshold=alt_thr,
                    save_npz_path=npz_path,
                    table_z=TABLE_Z,
                    plane_z=float(table_z_fallback),
                )
                if res_alt.get("objects"):
                    objects = res_alt["objects"]
                    used_prompt = alt_s
                    used_threshold = alt_thr
                    if (res_alt.get("stereo_info") or {}).get("pairs", 0) > stereo_info.get("pairs", 0):
                        stereo_info = res_alt.get("stereo_info", stereo_info)
                    break

        if npz_path and stereo_info.get("pairs", 0) > 0:
            self._depth_src_steps[(cam, int(step))] = [int(s_v["step"]) for s_v in srcs if "step" in s_v]
            self._integrate_npz_into_scene(
                npz_path, img_path, K_ref, T_ref, cam, step, obs=obs,
                src_steps=self._depth_src_steps[(cam, int(step))],
            )
        img_shape = np.asarray(obs["vision"][cam]["color"]).shape[:2]

        if not objects and fallback_foreground and cam == "cam_head":
            fg_res = self.detect_table_foreground(
                roi_xyxy=box_xyxy,
                obj_id_prefix=obj_id_prefix or (prompt.lower().replace(" ", "_")[:18] or "fg"),
                annotate=annotate,
            )
            fg_res["prompt"] = prompt
            fg_res["used_prompt"] = used_prompt
            fg_res.setdefault("cam", cam)
            fg_res.setdefault("stereo_info", stereo_info)
            fg_res.setdefault("annotated_image", None)
            fg_res["fallback_used"] = "table_foreground_segmentation"
            return fg_res

        # Seamless fallback if a running perception shard has not been restarted with mask_bits pass-through:
        # hits SegmenterAdapter.result_cache in <1 ms with zero GPU re-inference!
        cached_seg_masks: List[Dict[str, Any]] = []
        if objects and any("mask_bits" not in o or not o.get("mask_bits") for o in objects):
            try:
                seg_fb = self.perception.segment(
                    image_path=img_path,
                    prompt=used_prompt,
                    box_xyxy=box_xyxy,
                    points=norm_locate_pts,
                    mode=mode,
                    threshold=used_threshold,
                    max_masks=5,
                )
                cached_seg_masks = seg_fb.get("masks") or []
                if not cached_seg_masks and float(used_threshold) > 0.16:
                    seg_fb_lo = self.perception.segment(
                        image_path=img_path,
                        prompt=used_prompt,
                        box_xyxy=box_xyxy,
                        points=norm_locate_pts,
                        mode=mode,
                        threshold=0.14,
                        max_masks=5,
                    )
                    cached_seg_masks = seg_fb_lo.get("masks") or []
            except Exception:
                cached_seg_masks = []

        prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", obj_id_prefix or prompt.lower()[:18])[:40]
        for idx, obj in enumerate(objects):
            bits_b64 = obj.pop("mask_bits", None)
            if not bits_b64 and cached_seg_masks:
                if idx < len(cached_seg_masks):
                    bits_b64 = cached_seg_masks[idx].get("bits")
                elif obj.get("centroid_uv") is not None:
                    cu, cv_y = obj["centroid_uv"]
                    nearest = min(
                        cached_seg_masks,
                        key=lambda m: math.hypot(m.get("centroid_uv", [0, 0])[0] - cu, m.get("centroid_uv", [0, 0])[1] - cv_y),
                    )
                    bits_b64 = nearest.get("bits")

            mask_bool: Optional[np.ndarray] = unpack_mask(bits_b64, img_shape) if bits_b64 else None

            obb = obj.get("obb_3d")
            if (
                obb is not None
                and not obb.get("ray_plane_fallback", False)
                and bool(seen_through_table(np.asarray(obb["center_m"], dtype=np.float64), T_ref[:3, 3])[0])
            ):
                # stereo put the object under the table top: a wrong match, not a measurement
                obj["stereo_rejected"] = "depth_under_table_top"
                obb = None
            if obb is None and obj.get("centroid_uv") is not None:
                u, v = obj["centroid_uv"]
                pt = self.cal.intersect_pixel_with_plane_z(u, v, table_z_fallback, cam, obs)
                if pt is None:
                    orig, d_w = self.cal.pixel_ray_world(u, v, cam, obs)
                    pt = orig + 0.40 * d_w
                obb = {
                    "center_m": [round(float(c), 5) for c in pt],
                    "top_z_m": round(float(pt[2] + 0.015), 5),
                    "bottom_z_m": round(float(TABLE_Z), 5),
                    "obb_extents_m": [0.030, 0.030, 0.030],
                    "yaw_deg": 0.0,
                    "polarity_vec_xy": [1.0, 0.0],
                    "polarity_confidence": 0.0,
                    "sigma_xyz_mm": 35.0,
                    "n_valid_pts": 0,
                    "ray_plane_fallback": True,
                    "depth_source": "ray_plane_fallback",
                }
                obj["obb_3d"] = obb
            if obb is not None:
                oid = f"{prefix}_{idx}"
                obj["obj_id"] = oid
                obj["center_m"] = obb["center_m"]
                obj["top_z_m"] = obb["top_z_m"]
                obj["bottom_z_m"] = obb["bottom_z_m"]
                obj["obb_extents_m"] = obb["obb_extents_m"]
                obj["yaw_deg"] = obb["yaw_deg"]
                obj["sigma_xyz_mm"] = obb["sigma_xyz_mm"]
                obj["depth_source"] = obb.get("depth_source", "foundation_stereo")
                obj["ray_plane_fallback"] = bool(obb.get("ray_plane_fallback", False))

                if mask_bool is not None:
                    if self.scene_model.num_voxels >= 40:
                        pts_all, _, sig_all, az_all, _ = self.scene_model.export_arrays(above_table_mm=3.5)
                        if len(pts_all) >= 25:
                            in_m = WorldSceneModel.select_object_points(pts_all, mask_bool, K_ref, T_ref, dilate_px=2)
                            if int(np.sum(in_m)) >= 25:
                                pts_obj = pts_all[in_m]
                                sig_obj = sig_all[in_m]
                                az_obj = az_all[in_m]
                                obj["cloud"] = self._object_cloud_brief(
                                    pts_obj, sig_obj, az_obj,
                                    self.scene_model.export_obs_count(above_table_mm=3.5)[in_m],
                                )

                                head_rec = None
                                if cam == "cam_head":
                                    head_rec = (mask_bool, K_ref, T_ref)
                                else:
                                    # Match against cached unobstructed overhead cam_head silhouette so single-sided
                                    # wrist stereo (e.g. inspect_close) eliminates R/2 front-surface bias too.
                                    best_overlap = 0.45
                                    seen_recs = list({id(r): r for r in self._mask_store.values()}.values())
                                    for rec in reversed(seen_recs):
                                        if rec.get("cam") != "cam_head":
                                            continue
                                        ov = WorldSceneModel.filter_points_by_camera_mask(
                                            pts_obj, rec["mask"], rec["K"], rec["T_world_cv"], dilate_px=3
                                        )
                                        frac = float(np.mean(ov)) if len(ov) else 0.0
                                        if frac >= best_overlap and int(np.sum(ov)) >= 20:
                                            best_overlap = frac
                                            head_rec = (rec["mask"], rec["K"], rec["T_world_cv"])
                                            pts_obj, sig_obj, az_obj = pts_obj[ov], sig_obj[ov], az_obj[ov]
                                            break

                                z_bot_st = float(np.percentile(pts_obj[:, 2], 2.0))
                                z_top_st = float(np.percentile(pts_obj[:, 2], 98.5))
                                is_tabletop_or_thick_solid = bool(z_bot_st <= TABLE_Z + 0.025 or (z_top_st - z_bot_st) >= 0.025)
                                head_vol_xy = (
                                    _estimate_3d_silhouette_volumetric_xy(
                                        # Base plane = table: the lowest fused point only bounds what the
                                        # scan happened to see, not where the solid actually ends.
                                        head_rec[0], head_rec[1], head_rec[2], TABLE_Z, z_top_st
                                    )
                                    if (head_rec is not None and is_tabletop_or_thick_solid)
                                    else None
                                )
                                cloud_sum = WorldSceneModel.summarize_object_cloud(
                                    pts_obj, sig_obj, az_obj, head_volumetric_xy=head_vol_xy
                                )
                                if cloud_sum.get("ok"):
                                    obj["surface_center_m"] = list(obb["center_m"])
                                    obj["volumetric_center_m"] = cloud_sum["volumetric_center_m"]
                                    obj["debias_method"] = cloud_sum["debias_method"]
                                    if "top_rim_circle_xy_r_m" in cloud_sum:
                                        obj["top_rim_circle_xy_r_m"] = cloud_sum["top_rim_circle_xy_r_m"]
                                    if obj["ray_plane_fallback"]:
                                        obb["center_m"] = cloud_sum["volumetric_center_m"] if is_tabletop_or_thick_solid else cloud_sum["surface_centroid_m"]
                                        obb["top_z_m"] = cloud_sum["top_z_m"]
                                        obb["bottom_z_m"] = cloud_sum["bottom_z_m"]
                                        obb["obb_extents_m"] = cloud_sum["pca_extents_m"]
                                        if len(obb["obb_extents_m"]) >= 3:
                                            obb["obb_extents_m"][2] = round(max(float(obb["obb_extents_m"][2]), float(obb["top_z_m"]) - float(obb["bottom_z_m"])), 4)
                                        obb["sigma_xyz_mm"] = cloud_sum["mean_sigma_mm"]
                                        obb["ray_plane_fallback"] = False
                                        obb["depth_source"] = "fused_world_scene_cloud"
                                        obj["center_m"] = obb["center_m"]
                                        obj["top_z_m"] = obb["top_z_m"]
                                        obj["bottom_z_m"] = obb["bottom_z_m"]
                                        obj["obb_extents_m"] = obb["obb_extents_m"]
                                        obj["sigma_xyz_mm"] = obb["sigma_xyz_mm"]
                                        obj["ray_plane_fallback"] = False
                                        obj["depth_source"] = "fused_world_scene_cloud"
                                    elif is_tabletop_or_thick_solid and cloud_sum.get("debias_method") != "surface_median":
                                        # Upgrade single-view wrist stereo surface median to true 3D volumetric center on solid bodies
                                        vc_xy = cloud_sum["volumetric_center_m"]
                                        if math.hypot(vc_xy[0] - obb["center_m"][0], vc_xy[1] - obb["center_m"][1]) <= 0.085:
                                            obb["center_m"] = [vc_xy[0], vc_xy[1], obb["center_m"][2]]
                                            obj["center_m"] = list(obb["center_m"])

                    wrist_view_pending: Optional[Tuple[str, Dict[str, Any]]] = None
                    if obj["ray_plane_fallback"] and cam == "cam_head" and obj.get("centroid_uv") is not None:
                        tri_hw = self._try_step0_head_wrist_triangulation(
                            head_uv=obj["centroid_uv"],
                            head_mask=mask_bool,
                            approx_xyz=obb["center_m"],
                            prompt=used_prompt,
                            paths=paths,
                            obs=obs,
                        )
                        if tri_hw is not None:
                            if tri_hw.get("wrist_mask_entry") is not None:
                                wrist_view_pending = (str(tri_hw["wrist_cam"]), tri_hw["wrist_mask_entry"])
                            obj["surface_center_m"] = list(obb["center_m"])
                            obj["volumetric_center_m"] = tri_hw["center_m"]
                            obj["debias_method"] = tri_hw["debias_method"]
                            obb["center_m"] = tri_hw["center_m"]
                            obb["top_z_m"] = tri_hw["top_z_m"]
                            obb["bottom_z_m"] = tri_hw["bottom_z_m"]
                            ext_hw = list(obb.get("obb_extents_m") or [0.030, 0.030, 0.030])
                            if len(ext_hw) >= 3:
                                ext_hw[2] = round(max(0.010, float(tri_hw["top_z_m"]) - float(tri_hw["bottom_z_m"])), 4)
                            obb["obb_extents_m"] = ext_hw
                            obb["sigma_xyz_mm"] = tri_hw["sigma_xyz_mm"]
                            obb["ray_plane_fallback"] = False
                            obb["depth_source"] = "head_wrist_wide_baseline"
                            obj["center_m"] = obb["center_m"]
                            obj["top_z_m"] = obb["top_z_m"]
                            obj["bottom_z_m"] = obb["bottom_z_m"]
                            obj["obb_extents_m"] = list(ext_hw)
                            obj["sigma_xyz_mm"] = obb["sigma_xyz_mm"]
                            obj["ray_plane_fallback"] = False
                            obj["depth_source"] = "head_wrist_wide_baseline"

                    if obj["ray_plane_fallback"] and known_height_m is not None and float(known_height_m) > 0.004:
                        h_known = float(known_height_m)
                        z_top_k = float(TABLE_Z + h_known)
                        vol_xy_k = _estimate_3d_silhouette_volumetric_xy(mask_bool, K_ref, T_ref, TABLE_Z, z_top_k)
                        if vol_xy_k is not None:
                            v_ctr = [
                                round(float(vol_xy_k[0]), 5),
                                round(float(vol_xy_k[1]), 5),
                                round(float(TABLE_Z + 0.5 * h_known), 5),
                            ]
                            obj["surface_center_m"] = list(obb["center_m"])
                            obj["volumetric_center_m"] = v_ctr
                            obj["debias_method"] = "known_height_3d_silhouette"
                            obb["center_m"] = v_ctr
                            obb["top_z_m"] = round(z_top_k, 5)
                            obb["bottom_z_m"] = round(float(TABLE_Z), 5)
                            ext_kh = list(obb.get("obb_extents_m") or [0.030, 0.030, h_known])
                            if len(ext_kh) >= 3:
                                ext_kh[2] = round(h_known, 4)
                            obb["obb_extents_m"] = ext_kh
                            obb["sigma_xyz_mm"] = min(float(obb.get("sigma_xyz_mm", 35.0)), 6.0)
                            obb["ray_plane_fallback"] = False
                            obb["depth_source"] = "known_height_silhouette"
                            obj["center_m"] = v_ctr
                            obj["top_z_m"] = obb["top_z_m"]
                            obj["bottom_z_m"] = obb["bottom_z_m"]
                            obj["obb_extents_m"] = list(ext_kh)
                            obj["sigma_xyz_mm"] = obb["sigma_xyz_mm"]
                            obj["ray_plane_fallback"] = False
                            obj["depth_source"] = "known_height_silhouette"

                    obj.setdefault("cloud", {"source": "none", "num_points": 0})
                    z_surf = float(obb["center_m"][2]) if obj["ray_plane_fallback"] else float(obb["top_z_m"])
                    mask_path = self._store_mask_record(oid, mask_bool, cam, step, z_surf, K_ref, T_ref)
                    if wrist_view_pending is not None:
                        self._store_second_view_mask(oid, wrist_view_pending[0], wrist_view_pending[1], obs, step, z_surf)
                    obj["contour_xy_m"] = self._extract_world_contour_polygon(mask_bool, cam, obs, z_surf)
                    obj["mask_path"] = mask_path

                obj["center_xyz_m"] = list(obb["center_m"])
                prev_belief = self.ledger.objects.get(oid)
                self._auto_backfill_locate_visual_residual(
                    oid=oid,
                    label=prompt,
                    new_center_m=obb["center_m"],
                    new_yaw_deg=float(obb["yaw_deg"]),
                    prev_belief=prev_belief,
                    step_idx=step,
                )

                self.ledger.update_object(
                    obj_id=oid,
                    label=prompt,
                    center_m=obb["center_m"],
                    obb_extents_m=obb["obb_extents_m"],
                    yaw_deg=obb["yaw_deg"],
                    sigma_xyz_mm=obb["sigma_xyz_mm"],
                    step_idx=step,
                    top_z_m=obb["top_z_m"],
                    bottom_z_m=obb["bottom_z_m"],
                    depth_source=obj.get("depth_source", ""),
                )

        annot_path = None
        if annotate and objects:
            rgb = np.asarray(obs["vision"][cam]["color"], dtype=np.uint8)
            annot_path = str(self.ledger.crops_dir / f"locate_{step:04d}_{cam}_{prefix}.png")
            render_annotated_objects(rgb, objects, out_path=annot_path)
            self.pending_images.append(annot_path)

        self._fill_object_cloud_field(objects)
        out_dict: Dict[str, Any] = {
            "prompt": prompt,
            "used_prompt": used_prompt,
            "cam": cam,
            "stereo_info": stereo_info,
            "count": len(objects),
            "objects": objects,
            "annotated_image": annot_path,
        }
        out_dict.update(measured_step=step,historical=False)
        for item in objects:
            item.update(measured_step=step,historical=False)
        if not objects:
            out_dict["hint"] = (
                "Open-vocabulary segmentation returned 0 masks for this text label. "
                "Pass `fallback_foreground=True` (or call `ctrl.detect_table_foreground(...)`) "
                "or pass pixel `points=[{'uv': [u, v], 'label': 1}]` / `fallback_prompts=[...]`."
            )
        return out_dict

    def _try_step0_head_wrist_triangulation(
        self,
        head_uv: Sequence[float],
        head_mask: Optional[np.ndarray],
        approx_xyz: Sequence[float],
        prompt: str,
        paths: Dict[str, str],
        obs: dict,
    ) -> Optional[Dict[str, Any]]:
        """0-step wide-baseline ray-ray 3D triangulation between overhead `cam_head` and static wrist cameras."""
        if not hasattr(self, "_wrist_seg_cache"):
            self._wrist_seg_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        px = float(approx_xyz[0])
        cand_arms = ["left", "right"] if px <= 0.0 else ["right", "left"]
        best_match: Optional[Dict[str, Any]] = None
        best_skew = 22.0  # mm threshold for epipolar ray consistency

        for w_arm in cand_arms:
            if self._holding.get(w_arm) is not None:
                continue
            w_cam = f"cam_{w_arm}_wrist"
            w_path = paths.get(w_cam)
            if not w_path:
                continue
            proj = self.cal.project_world_to_pixel(approx_xyz, w_cam, obs)
            if proj is not None and not (-40.0 <= proj[0] <= 680.0 and -40.0 <= proj[1] <= 520.0):
                continue
            cache_key = (w_path, str(prompt))
            if cache_key not in self._wrist_seg_cache:
                try:
                    seg_w = self.perception.segment(
                        image_path=w_path,
                        prompt=prompt,
                        mode="full",
                        threshold=0.16,
                        max_masks=8,
                    )
                    self._wrist_seg_cache[cache_key] = seg_w.get("masks") or []
                except Exception:
                    self._wrist_seg_cache[cache_key] = []
            w_masks = self._wrist_seg_cache[cache_key]
            for wm in w_masks:
                w_uv = wm.get("centroid_uv")
                if not w_uv or len(w_uv) < 2:
                    continue
                tri = self.cal.triangulate_two_rays_world("cam_head", head_uv, w_cam, w_uv, obs=obs, max_skew_m=0.022)
                if not tri.get("ok"):
                    continue
                pt_m = tri["point_m"]
                if not (-0.48 <= pt_m[0] <= 0.48 and -0.35 <= pt_m[1] <= 0.42 and TABLE_Z - 0.010 <= pt_m[2] <= TABLE_Z + 0.42):
                    continue
                sk = float(tri["skew_mm"])
                if sk < best_skew:
                    z_c = max(TABLE_Z + 0.006, float(pt_m[2]))
                    z_top = max(z_c + 0.006, TABLE_Z + 2.0 * (z_c - TABLE_Z))
                    c_xy = [float(pt_m[0]), float(pt_m[1])]
                    debias = "head_wrist_ray_triangulation"
                    sil_consistent = True
                    if head_mask is not None:
                        v_xy = self.cal.volumetric_xy_from_mask(head_mask, "cam_head", z_top_m=z_top, obs=obs, z_bot_m=TABLE_Z)
                        if v_xy is not None:
                            if math.hypot(float(v_xy[0]) - c_xy[0], float(v_xy[1]) - c_xy[1]) <= 0.055:
                                c_xy = [float(v_xy[0]), float(v_xy[1])]
                                debias = "head_wrist_triangulated_silhouette"
                            else:
                                sil_consistent = False
                    # Reject multi-instance epipolar mid-air ghost crossings when silhouette footprint disagrees
                    if (len(w_masks) > 1 or float(pt_m[2]) > TABLE_Z + 0.07) and not sil_consistent:
                        continue
                    best_skew = sk
                    best_match = {
                        "center_m": [round(c_xy[0], 5), round(c_xy[1], 5), round(0.5 * (TABLE_Z + z_top), 5)],
                        "top_z_m": round(z_top, 5),
                        "bottom_z_m": round(float(TABLE_Z), 5),
                        "sigma_xyz_mm": round(max(3.5, sk * 0.85), 2),
                        "debias_method": debias,
                        "wrist_cam": w_cam,
                        "wrist_mask_entry": wm,
                    }
        return best_match

    def detect_table_foreground(
        self,
        roi_xyxy: Optional[Sequence[float]] = None,
        world_xy_bounds: Tuple[float, float, float, float] = (-0.42, 0.42, -0.27, 0.32),
        min_area_px: int = 120,
        max_objects: int = 24,
        plane_z: float = TABLE_Z + 0.015,
        obj_id_prefix: str = "fg_obj",
        annotate: bool = True,
    ) -> Dict[str, Any]:
        """0-step class-agnostic tabletop object detector via calibrated workspace footprint + FK arm masking + LAB background MAD."""
        obj_id_prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", str(obj_id_prefix))[:40]
        obs = self.bridge.latest_obs()
        step = self.bridge.step_count
        self._record_obs(obs, save_disk=True)
        rgb = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)
        H, W = rgb.shape[:2]

        # 1) Build tabletop world-bounds mask in cam_head pixel space
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        K_h, T_h = self.cal.get_camera_matrices("cam_head", obs)
        dc_x = (uu + 0.5 - K_h[0, 2]) / K_h[0, 0]
        dc_y = (vv + 0.5 - K_h[1, 2]) / K_h[1, 1]
        R_h = T_h[:3, :3]
        o_h = T_h[:3, 3]
        dw_x = R_h[0, 0] * dc_x + R_h[0, 1] * dc_y + R_h[0, 2]
        dw_y = R_h[1, 0] * dc_x + R_h[1, 1] * dc_y + R_h[1, 2]
        dw_z = R_h[2, 0] * dc_x + R_h[2, 1] * dc_y + R_h[2, 2]
        t_tbl = np.where(dw_z < -1e-4, (TABLE_Z - float(o_h[2])) / np.minimum(dw_z, -1e-4), -1.0)
        wx = float(o_h[0]) + t_tbl * dw_x
        wy = float(o_h[1]) + t_tbl * dw_y
        x_lo, x_hi, y_lo, y_hi = [float(v) for v in world_xy_bounds]
        ws_mask = (t_tbl > 0.1) & (wx >= x_lo) & (wx <= x_hi) & (wy >= y_lo) & (wy <= y_hi)

        if roi_xyxy is not None and len(roi_xyxy) == 4:
            x0, y0, x1, y1 = [int(round(float(v))) for v in roi_xyxy]
            roi_m = np.zeros((H, W), dtype=bool)
            roi_m[max(0, y0) : min(H, y1), max(0, x0) : min(W, x1)] = True
            ws_mask &= roi_m

        # 2) Mask out projected 3D robot arm link hulls so grippers/links are never mistaken for tabletop props
        arm_mask = np.zeros((H, W), dtype=np.uint8)
        T_cv_w = inv_T(T_h)
        for arm in ("left", "right"):
            q = self._read_arm_q(obs, arm)
            g_mm = float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=self._latched_grip[arm]))
            hulls = self.kin.world_link_hulls(arm, q, finger_m=jaw_gap_mm_to_finger_m(g_mm))
            for pts_w in hulls.values():
                pts_c = (pts_w @ T_cv_w[:3, :3].T) + T_cv_w[:3, 3]
                vis = pts_c[:, 2] > 0.05
                if int(np.sum(vis)) >= 3:
                    px_u = np.round(K_h[0, 0] * (pts_c[vis, 0] / pts_c[vis, 2]) + K_h[0, 2] - 0.5).astype(np.int32)
                    px_v = np.round(K_h[1, 1] * (pts_c[vis, 1] / pts_c[vis, 2]) + K_h[1, 2] - 0.5).astype(np.int32)
                    hull_2d = cv2.convexHull(np.column_stack([px_u, px_v]))
                    cv2.fillConvexPoly(arm_mask, hull_2d, 255)
        arm_mask = cv2.dilate(arm_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        valid_tbl = ws_mask & (~arm_mask)
        if int(np.sum(valid_tbl)) < 400:
            return {"ok": False, "count": 0, "objects": [], "error": "Insufficient unobstructed tabletop pixels"}

        # 3) Robust LAB tabletop background statistics & MAD chrominance/luminance foreground segmentation
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg_samples = lab[valid_tbl]
        bg_med = np.median(bg_samples, axis=0)
        bg_mad = np.maximum(np.array([4.5, 2.2, 2.2], dtype=np.float32), np.median(np.abs(bg_samples - bg_med), axis=0) * 1.4826)
        z_dist = np.sqrt(
            0.45 * ((lab[:, :, 0] - bg_med[0]) / bg_mad[0]) ** 2
            + ((lab[:, :, 1] - bg_med[1]) / bg_mad[1]) ** 2
            + ((lab[:, :, 2] - bg_med[2]) / bg_mad[2]) ** 2
        )
        fg_raw = ((z_dist > 3.35) & valid_tbl).astype(np.uint8)
        fg_clean = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        nl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_clean)
        cand_ids = [cid for cid in range(1, nl) if int(stats[cid, cv2.CC_STAT_AREA]) >= int(min_area_px)]
        cand_ids.sort(key=lambda c: int(stats[c, cv2.CC_STAT_AREA]), reverse=True)

        objects: List[Dict[str, Any]] = []
        for idx, cid in enumerate(cand_ids[: int(max_objects)]):
            comp = lbl == cid
            ys, xs = np.nonzero(comp)
            cu, cv_y = float(np.mean(xs)), float(np.mean(ys))
            pt = self.cal.intersect_pixel_with_plane_z(cu, cv_y, float(plane_z), "cam_head", obs)
            if pt is None:
                continue
            pts_xy = np.column_stack([wx[comp], wy[comp]])
            yaw_deg = 0.0
            ext_x, ext_y = 0.030, 0.030
            if len(pts_xy) >= 12:
                rect = cv2.minAreaRect(pts_xy.astype(np.float32))
                (rw, rh) = rect[1]
                ang = float(rect[2])
                if rw < rh:
                    rw, rh = rh, rw
                    ang += 90.0
                yaw_deg = round(((ang + 180.0) % 360.0) - 180.0, 2)
                ext_x, ext_y = max(0.012, float(rw)), max(0.012, float(rh))

            oid = f"{obj_id_prefix}_{idx}"
            mean_col = [int(round(float(v))) for v in np.mean(rgb[comp], axis=0)]
            obb_d = {
                "center_m": [round(float(pt[0]), 5), round(float(pt[1]), 5), round(float(pt[2]), 5)],
                "top_z_m": round(float(pt[2] + 0.015), 5),
                "bottom_z_m": round(float(TABLE_Z), 5),
                "obb_extents_m": [round(ext_x, 4), round(ext_y, 4), 0.030],
                "yaw_deg": yaw_deg,
                "sigma_xyz_mm": 22.0,
                "ray_plane_fallback": True,
                "depth_source": "table_foreground_segmentation",
            }
            mpath = self._store_mask_record(oid, comp, "cam_head", step, float(plane_z), K_h, T_h)
            obj_entry = {
                "obj_id": oid,
                "score": 0.85,
                "area_px": int(len(xs)),
                "mean_rgb": mean_col,
                "centroid_uv": [round(cu, 2), round(cv_y, 2)],
                "box_xyxy": [
                    int(stats[cid, cv2.CC_STAT_LEFT]),
                    int(stats[cid, cv2.CC_STAT_TOP]),
                    int(stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH]),
                    int(stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT]),
                ],
                "center_m": obb_d["center_m"],
                "center_xyz_m": list(obb_d["center_m"]),
                "top_z_m": obb_d["top_z_m"],
                "bottom_z_m": obb_d["bottom_z_m"],
                "obb_extents_m": obb_d["obb_extents_m"],
                "yaw_deg": yaw_deg,
                "sigma_xyz_mm": obb_d["sigma_xyz_mm"],
                "depth_source": obb_d["depth_source"],
                "ray_plane_fallback": True,
                "obb_3d": obb_d,
                "mask_path": mpath,
                "contour_xy_m": self._extract_world_contour_polygon(comp, "cam_head", obs, float(plane_z)),
            }
            objects.append(obj_entry)
            self.ledger.update_object(
                obj_id=oid,
                label=obj_id_prefix,
                center_m=obb_d["center_m"],
                obb_extents_m=obb_d["obb_extents_m"],
                yaw_deg=yaw_deg,
                sigma_xyz_mm=obb_d["sigma_xyz_mm"],
                depth_source=obb_d["depth_source"],
                step_idx=step,
            )

        annot_path = None
        if annotate and objects:
            annot_path = str(self.ledger.crops_dir / f"locate_{step:04d}_{obj_id_prefix}.png")
            render_annotated_objects(rgb, objects, out_path=annot_path)
            self.pending_images.append(annot_path)

        self._fill_object_cloud_field(objects)
        return {
            "ok": True,
            "cam": "cam_head",
            "count": len(objects),
            "objects": objects,
            "annotated_image": annot_path,
        }

    # -----------------------------------------------------------------------
    # Pixel-Level SAM 3 Mask Pass-Through, World Contour & SE(2) Registration
    # -----------------------------------------------------------------------

    def _store_mask_record(
        self,
        obj_id: str,
        mask_bool: np.ndarray,
        cam: str,
        step: int,
        plane_z: float,
        K: np.ndarray,
        T_world_cv: np.ndarray,
    ) -> str:
        cam_norm = self._normalize_cam_name(cam)
        sdir = self.ledger.steps_dir / f"step_{step:04d}"
        sdir.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(obj_id))[:40]
        mpath = sdir / f"mask_{safe_id}_{cam_norm}.png"
        cv2.imwrite(str(mpath), mask_bool.astype(np.uint8) * 255)
        rec = {
            "obj_id": str(obj_id),
            "mask": mask_bool.astype(bool).copy(),
            "cam": cam_norm,
            "step": int(step),
            "plane_z": float(plane_z),
            "mask_path": str(mpath),
            "K": np.asarray(K, dtype=np.float64).copy(),
            "T_world_cv": np.asarray(T_world_cv, dtype=np.float64).copy(),
        }
        # Camera-isolated entry `(obj_id@cam)` keeps one mask per camera; the bare `obj_id` key always
        # points at the NEWEST observation of the object (each record carries its own cam / K / T_world_cv),
        # so consumers that resolve an object by id never fall back to a stale silhouette at an old pose.
        self._mask_store[f"{obj_id}@{cam_norm}"] = rec
        self._mask_store[str(obj_id)] = rec
        return str(mpath)

    def _known_object_mask_in_cam(self, obj_id: str, cam: str) -> Optional[np.ndarray]:
        """Mask of an already-tracked object in camera `cam` (cached per camera, else re-segmented there).

        When the object has only been segmented in another camera, re-segment it in `cam` with its stored
        label plus a positive point at the projection of its tracked 3D center, instead of treating the id
        string as an open-vocabulary text prompt. Returns None if the object is unknown.
        """
        oid = str(obj_id)
        rec_cam = self._mask_store.get(f"{oid}@{cam}")
        now=self.bridge.step_count
        if rec_cam is not None and rec_cam["step"]==now:
            return rec_cam["mask"].copy()
        rec_any = self._mask_store.get(oid)
        if rec_any is None:
            return None
        if rec_any.get("cam") == cam and rec_any["step"]==now:
            return rec_any["mask"].copy()
        node = self.ledger.objects.get(oid)
        if node is not None and len(node.center_m) >= 3 and str(getattr(node, "label", "") or "").strip():
            obs = self.bridge.latest_obs()
            uvz = self.cal.project_world_to_pixel(node.center_m, cam, obs)
            if uvz is not None and cam in obs.get("vision", {}):
                H, W = np.asarray(obs["vision"][cam]["color"]).shape[:2]
                if 2.0 <= uvz[0] <= W - 3.0 and 2.0 <= uvz[1] <= H - 3.0:
                    m_new = self.get_mask(
                        str(node.label), cam=cam, points=[{"uv": [float(uvz[0]), float(uvz[1])], "label": 1}]
                    )
                    if m_new is not None and int(np.count_nonzero(m_new)) >= 12:
                        K_c, T_c = self.cal.get_camera_matrices(cam, obs)
                        self._mask_store[f"{oid}@{cam}"] = {
                            "obj_id": oid,
                            "mask": m_new.astype(bool).copy(),
                            "cam": cam,
                            "step": int(self.bridge.step_count),
                            "plane_z": float(rec_any.get("plane_z", TABLE_Z)),
                            "mask_path": str(rec_any.get("mask_path", "")),
                            "K": np.asarray(K_c, dtype=np.float64).copy(),
                            "T_world_cv": np.asarray(T_c, dtype=np.float64).copy(),
                        }
                        return m_new.astype(bool).copy()
        # Another camera's mask, or a past mask at this camera, is not a
        # current observation. Do not return pixels in the wrong image.
        return np.zeros_like(rec_any["mask"],dtype=bool)

    def _extract_world_contour_polygon(
        self,
        mask_bool: np.ndarray,
        cam: str,
        obs: dict,
        plane_z: float,
        min_verts: int = 8,
        max_verts: int = 20,
    ) -> List[List[float]]:
        """Extract 8..20 key boundary vertices (corners/concavities/extrema) projected into world [x, y, z] meters."""
        cnts, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return []
        cnt = max(cnts, key=cv2.contourArea)
        peri = float(cv2.arcLength(cnt, True))
        if peri < 4.0:
            return []

        best_poly = cv2.approxPolyDP(cnt, 0.012 * peri, True)
        for frac in (0.012, 0.008, 0.005, 0.003, 0.018, 0.025, 0.035):
            cand = cv2.approxPolyDP(cnt, frac * peri, True)
            if min_verts <= len(cand) <= max_verts:
                best_poly = cand
                break
            if len(best_poly) < min_verts and len(cand) > len(best_poly) and len(cand) <= max_verts:
                best_poly = cand
            elif len(best_poly) > max_verts and len(cand) < len(best_poly) and len(cand) >= min_verts:
                best_poly = cand

        pts_2d = best_poly.reshape(-1, 2)
        if len(pts_2d) > max_verts:
            idxs = np.linspace(0, len(pts_2d) - 1, max_verts, dtype=int)
            pts_2d = pts_2d[idxs]

        world_poly: List[List[float]] = []
        for u_px, v_px in pts_2d:
            pw = self.cal.intersect_pixel_with_plane_z(float(u_px), float(v_px), float(plane_z), cam, obs)
            if pw is not None:
                world_poly.append([round(float(pw[0]), 4), round(float(pw[1]), 4), round(float(pw[2]), 4)])
        return world_poly

    def get_mask(
        self,
        target: Any,
        cam: str = "cam_head",
        box_xyxy: Optional[Sequence[float]] = None,
        points: Optional[Sequence[Any]] = None,
        mode: str = "full",
        threshold: float = 0.25,
        step: Optional[int] = None,
    ) -> np.ndarray:
        """Retrieve a cached (H, W) boolean mask by `obj_id` (or object dict), OR run SAM 3 directly with
        text + geometric prompts (`box_xyxy`, `points=[{"uv":[u,v],"label":1}]`, `mode="crop"|"box"|"full"`).
        """
        cam = self._normalize_cam_name(cam)
        historical = step is not None and int(step)!=self.bridge.step_count
        if historical:
            view=observations.camera(self,cam,step)
            if isinstance(target, dict):
                target = target.get("label") or target.get("prompt") or target.get("obj_id")
            if isinstance(target,str) and target in self.ledger.objects:
                target=self.ledger.objects[target].label
        if isinstance(target, np.ndarray):
            return target.astype(bool).copy()
        if isinstance(target, dict) and "obj_id" in target:
            m_known = self._known_object_mask_in_cam(str(target["obj_id"]), cam)
            if m_known is not None:
                return m_known
            # Unknown id: segment by the object's label, never by the dict repr
            target = str(target.get("label") or target.get("prompt") or target["obj_id"])
        if isinstance(target, str) and box_xyxy is None and points is None and not historical:
            m_known = self._known_object_mask_in_cam(target, cam)
            if m_known is not None:
                return m_known

        obs = self.bridge.latest_obs()
        img_path = view["image_path"] if historical else self._record_obs(obs,save_disk=True)[cam]
        H, W = np.asarray(obs["vision"][cam]["color"]).shape[:2]

        norm_pts: Optional[List[Dict[str, Any]]] = None
        pos_uvs: List[Tuple[float, float]] = []
        neg_uvs: List[Tuple[float, float]] = []
        if points:
            norm_pts = []
            for p in points:
                if isinstance(p, dict) and "uv" in p:
                    uv = [float(p["uv"][0]), float(p["uv"][1])]
                    lbl = int(p.get("label", 1))
                elif isinstance(p, dict) and "x" in p and "y" in p:
                    uv = [float(p["x"]), float(p["y"])]
                    lbl = int(p.get("label", 1))
                elif isinstance(p, (list, tuple, np.ndarray)) and len(p) >= 2:
                    uv = [float(p[0]), float(p[1])]
                    lbl = int(p[2]) if len(p) >= 3 else 1
                else:
                    continue
                norm_pts.append({"uv": uv, "label": lbl})
                if lbl == 1:
                    pos_uvs.append((uv[0], uv[1]))
                else:
                    neg_uvs.append((uv[0], uv[1]))

        prompt_str = str(target).strip() if (target is not None and str(target).strip()) else "object"
        req_box: Optional[List[float]] = [float(v) for v in box_xyxy] if box_xyxy is not None else None
        if req_box is None and pos_uvs:
            us_p = [p[0] for p in pos_uvs]
            vs_p = [p[1] for p in pos_uvs]
            pad_uv = 85.0
            req_box = [
                max(0.0, min(us_p) - pad_uv),
                max(0.0, min(vs_p) - pad_uv),
                min(float(W), max(us_p) + pad_uv),
                min(float(H), max(vs_p) + pad_uv),
            ]

        # Run high-resolution SAM 3 crop/full segmentation first without tiny 12px point-box clipping,
        # then rank masks by positive/negative point hits and box containment; fall back to geometric box prompt if needed.
        primary_mode = "crop" if (mode in ("crop", "box") or req_box is not None) else "full"
        candidates: List[Dict[str, Any]] = []
        for try_mode, try_pts, try_box, try_thr in (
            (primary_mode, None, req_box, float(threshold)),
            (primary_mode, None, req_box, min(0.12, float(threshold))),
            ("full", None, None, min(0.15, float(threshold))),
            ("box", norm_pts if not req_box else None, req_box, min(0.15, float(threshold))),
        ):
            if try_mode in ("crop", "box") and try_box is None and not try_pts:
                continue
            seg_out = self.perception.segment(
                image_path=img_path,
                prompt=prompt_str,
                box_xyxy=try_box,
                points=try_pts,
                mode=try_mode,
                threshold=try_thr,
                max_masks=5,
            )
            ms = seg_out.get("masks") or []
            if ms:
                candidates.extend(ms)
                # Stop early if at least one candidate cleanly satisfies spatial box/point constraints
                valid_hit = False
                for m in ms:
                    mb = unpack_mask(m["bits"], (H, W))
                    if pos_uvs and not any(
                        0 <= int(round(v)) < H and 0 <= int(round(u)) < W and mb[int(round(v)), int(round(u))]
                        for (u, v) in pos_uvs
                    ):
                        continue
                    if box_xyxy is not None:
                        bx0, by0, bx1, by1 = [int(round(v)) for v in box_xyxy]
                        in_box = mb[max(0, by0):min(H, by1), max(0, bx0):min(W, bx1)].sum()
                        if in_box < 0.65 * max(1, mb.sum()):
                            continue
                    valid_hit = True
                    break
                if valid_hit:
                    break

        if not candidates:
            return np.zeros((H, W), dtype=bool)

        best_mask_bool = None
        best_rank = -1e9
        for m in candidates:
            mb = unpack_mask(m["bits"], (H, W))
            area = int(mb.sum())
            if area < 6:
                continue
            pos_hits = sum(
                1 for (u, v) in pos_uvs
                if 0 <= int(round(v)) < H and 0 <= int(round(u)) < W and mb[int(round(v)), int(round(u))]
            )
            neg_hits = sum(
                1 for (u, v) in neg_uvs
                if 0 <= int(round(v)) < H and 0 <= int(round(u)) < W and mb[int(round(v)), int(round(u))]
            )
            box_pen = 0.0
            if box_xyxy is not None:
                bx0, by0, bx1, by1 = [int(round(v)) for v in box_xyxy]
                box_area = max(1, (bx1 - bx0) * (by1 - by0))
                in_box = int(mb[max(0, by0):min(H, by1), max(0, bx0):min(W, bx1)].sum())
                inside_frac = float(in_box) / float(area)
                fill_frac = float(in_box) / float(box_area)
                if inside_frac < 0.60:
                    box_pen -= 8.0 * (1.0 - inside_frac)
                # Penalize background slabs that fill >92% of a padded query box
                if fill_frac > 0.92:
                    box_pen -= 6.0
            dist_pen = 0.0
            if pos_uvs:
                c_uv = m.get("centroid_uv", [W * 0.5, H * 0.5])
                dist_pen = 0.003 * min(math.hypot(c_uv[0] - u, c_uv[1] - v) for (u, v) in pos_uvs)
            rank = 12.0 * pos_hits - 10.0 * neg_hits + box_pen + float(m.get("score", 0.0)) - dist_pen
            if rank > best_rank:
                best_rank = rank
                best_mask_bool = mb

        if best_mask_bool is None:
            return np.zeros((H, W), dtype=bool)

        if historical:
            return best_mask_bool
        K_ref, T_ref = self.cal.get_camera_matrices(cam, obs)
        self._mask_seq += 1
        oid = f"mask_{prompt_str.lower().replace(' ', '_')[:14]}_{self._mask_seq}"
        self._store_mask_record(oid, best_mask_bool, cam, self.bridge.step_count, TABLE_Z, K_ref, T_ref)
        return best_mask_bool

    def align_planar_masks(
        self,
        src_mask_or_id: Any,
        dst_mask_or_id: Any,
        cam: str = "cam_head",
        plane_z: Optional[float] = None,
        src_plane_z: Optional[float] = None,
        dst_plane_z: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Back-project `src` and `dst` masks onto a perspective-free 1.0 mm/px orthographic world plane
        and solve global 0..360 deg + sub-degree/sub-mm SE(2) maximum-IoU registration (<50 ms).

        Returns:
            {"ok": True, "iou": float, "src_center_xy_m": [x, y], "dst_center_xy_m": [x, y],
             "delta_xy_m": [dx, dy], "delta_yaw_deg": dtheta}
        where rotating `src` around `src_center_xy_m` by `delta_yaw_deg` (CCW in world XY)
        and translating by `delta_xy_m` maximally aligns `src` onto `dst`.
        """
        obs = self.bridge.latest_obs()
        cam_norm = self._normalize_cam_name(cam)
        K_cur, T_cur = self.cal.get_camera_matrices(cam_norm, obs)

        def _resolve_entry(item: Any, explicit_z: Optional[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            z_override = explicit_z if explicit_z is not None else plane_z
            if isinstance(item, dict) and "obj_id" in item:
                item = str(item["obj_id"])
            if isinstance(item, str):
                key_cam = f"{item}@{cam_norm}"
                if key_cam in self._mask_store:
                    rec = self._mask_store[key_cam]
                    z_est = float(z_override) if z_override is not None else float(rec.get("plane_z", TABLE_Z))
                    return rec["mask"], rec["K"], rec["T_world_cv"], z_est
                if item in self._mask_store:
                    rec = self._mask_store[item]
                    z_est = float(z_override) if z_override is not None else float(rec.get("plane_z", TABLE_Z))
                    return rec["mask"], rec["K"], rec["T_world_cv"], z_est
            if isinstance(item, np.ndarray):
                z_est = float(z_override) if z_override is not None else float(TABLE_Z)
                return item.astype(bool), K_cur, T_cur, z_est
            if isinstance(item, str):
                m = self.get_mask(item, cam=cam)
                z_est = float(z_override) if z_override is not None else float(TABLE_Z)
                return m, K_cur, T_cur, z_est
            raise ValueError(f"Unsupported mask specification: {type(item)}")

        src_m, K_s, T_s, z_s = _resolve_entry(src_mask_or_id, src_plane_z)
        dst_m, K_d, T_d, z_d = _resolve_entry(dst_mask_or_id, dst_plane_z)
        reg_res = align_planar_masks_se2(src_m, dst_m, K_s, T_s, K_d, T_d, z_s, z_d, res_m=0.001)
        if reg_res.get("ok") and self.ledger.history:
            if isinstance(src_mask_or_id, dict) and "obj_id" in src_mask_or_id:
                src_lbl = str(src_mask_or_id["obj_id"])
            elif isinstance(src_mask_or_id, str):
                src_lbl = src_mask_or_id[:28]
            else:
                src_lbl = "planar_body"
            dxy_mm = [round(float(reg_res["delta_xy_m"][0]) * 1000.0, 1), round(float(reg_res["delta_xy_m"][1]) * 1000.0, 1)]
            err_mm = round(math.hypot(dxy_mm[0], dxy_mm[1]), 1)
            dyaw = float(reg_res["delta_yaw_deg"])
            iou_v = float(reg_res["iou"])
            self._attach_visual_residual_to_latest(
                key=f"align:{src_lbl}",
                summary=f"{src_lbl}: to_target_dXY_mm={dxy_mm} (|err|={err_mm}mm), dYaw={dyaw:+.2f}deg, IoU={iou_v:.3f}",
            )
        return reg_res

    # -----------------------------------------------------------------------
    # Active Close-Range Inspection (30.002-deg Wrist Optical-Axis Centered + 6cm Motion Stereo)
    # -----------------------------------------------------------------------

    def _collect_silhouette_height_pillars(self) -> List[Tuple[np.ndarray, float, float]]:
        """Estimate 3D vertical keep-out cylinders `(center_xy_m, radius_m, z_top_m)` for standing
        workspace solids using cached overhead `cam_head` silhouettes (even prior to stereo),
        tracked MRSL beliefs, and fused 3D surfels so close-range inspection never sideswipes tall bodies.
        """
        pillars: List[Tuple[np.ndarray, float, float]] = []

        # 1) Monocular projective height bound from cached unobstructed cam_head 2D masks
        seen_centers: List[np.ndarray] = []
        unique_mask_recs = list({id(r): r for r in self._mask_store.values()}.values())
        for rec in reversed(unique_mask_recs):
            if rec.get("cam") != "cam_head":
                continue
            m = rec.get("mask")
            K = rec.get("K")
            T_wc = rec.get("T_world_cv")
            if m is None or K is None or T_wc is None:
                continue
            ys, xs = np.nonzero(m)
            if len(xs) < 25:
                continue
            dc_x = (xs.astype(np.float64) + 0.5 - K[0, 2]) / K[0, 0]
            dc_y = (ys.astype(np.float64) + 0.5 - K[1, 2]) / K[1, 1]
            dc = np.column_stack([dc_x, dc_y, np.ones_like(dc_x)])
            dw = dc @ T_wc[:3, :3].T
            orig = T_wc[:3, 3]
            valid = dw[:, 2] < -1e-4
            if int(np.sum(valid)) < 25:
                continue
            dw = dw[valid]
            t_bot = (TABLE_Z - float(orig[2])) / dw[:, 2]
            ok = (t_bot > 0.15) & (t_bot < 2.6)
            if int(np.sum(ok)) < 25:
                continue
            dw = dw[ok]
            d_bot = t_bot[ok, None] * dw[:, :2]
            med = np.median(d_bot, axis=0)
            rn = float(np.linalg.norm(med))
            if rn < 1e-4:
                continue
            v_hat = med / rn
            u_hat = np.array([-v_hat[1], v_hat[0]], dtype=np.float64)

            rad_proj = d_bot @ v_hat
            r_near = float(np.percentile(rad_proj, 2.0))
            r_far_plane = float(np.percentile(rad_proj, 98.5))
            r_span = max(0.01, r_far_plane - r_near)
            base_band = rad_proj <= (r_near + 0.45 * r_span)
            u_vals = (d_bot[base_band] if int(np.sum(base_band)) >= 12 else d_bot) @ u_hat
            u_lo, u_hi = float(np.percentile(u_vals, 2.5)), float(np.percentile(u_vals, 97.5))
            w_perp = float(np.clip(u_hi - u_lo, 0.026, 0.26))
            r_base_c = r_near + 0.5 * w_perp
            c_xy = orig[:2] + r_base_c * v_hat + 0.5 * (u_lo + u_hi) * u_hat

            if any(float(np.linalg.norm(c_xy - sc)) < 0.035 for sc in seen_centers):
                continue
            seen_centers.append(c_xy)

            top_band = rad_proj >= np.percentile(rad_proj, 95.0)
            dw_top = dw[top_band] if int(np.sum(top_band)) >= 3 else dw
            r_dir = dw_top[:, :2] @ v_hat
            pos_r = r_dir > 0.04
            if not np.any(pos_r):
                continue
            s_axis = r_base_c / r_dir[pos_r]
            z_top_est = float(np.percentile(float(orig[2]) + s_axis * dw_top[pos_r, 2], 90.0))
            z_top_est = float(np.clip(z_top_est, TABLE_Z + 0.020, TABLE_Z + 0.440))
            pillars.append((c_xy, max(0.028, 0.5 * w_perp), z_top_est))

        # 2) Tracked 3D stereo beliefs in MRSL ledger
        for oid, node in self.ledger.objects.items():
            if node.kinematic_state in ("HELD_LEFT", "HELD_RIGHT"):
                continue
            c_xy = np.asarray(node.center_m[:2], dtype=np.float64)
            r_ob = max(0.026, 0.5 * max(float(node.obb_extents_m[0]), float(node.obb_extents_m[1])))
            node_top = float(node.center_m[2]) + 0.5 * float(node.obb_extents_m[2])
            z_t = float(max(node_top, float(getattr(node, "top_z_m", node_top)), TABLE_Z + 0.020))
            pillars.append((c_xy, r_ob, z_t))

        # 3) Fused 3D world surfel cloud local peaks
        if self.scene_model.num_voxels >= 40:
            pts_all, _, _, _, _ = self.scene_model.export_arrays(above_table_mm=15.0)
            if len(pts_all) >= 20:
                for idx_p, (c_xy, r_p, z_p) in enumerate(list(pillars)):
                    near_p = np.hypot(pts_all[:, 0] - c_xy[0], pts_all[:, 1] - c_xy[1]) <= (r_p + 0.045)
                    if int(np.sum(near_p)) >= 15:
                        z_st = float(np.percentile(pts_all[near_p, 2], 98.5))
                        pillars[idx_p] = (c_xy, r_p, max(z_p, z_st))

        return pillars

    @_acting_primitive
    def inspect_close(
        self,
        target_xyz: Sequence[float],
        arm: str = "auto",
        standoff_m: float = 0.20,
        prompt: Optional[str] = None,
        look_dir: Optional[Sequence[float]] = None,
        baseline_m: float = 0.060,
        close_empty_gripper: bool = False,
    ) -> Dict[str, Any]:
        """Point the 30.002-deg wrist camera's true optical axis directly at target_xyz, then execute
        a 4-5 step, 6 cm pure-translation lateral micro-baseline (0-deg rotation) to guarantee
        sub-millimeter two-view FoundationStereo 3D coordinates in one call without colliding with tall solids.
        """
        t_raw = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        step0_ic = self.bridge.step_count
        self._action_log_depth += 1
        try:
            return self._inspect_close_impl(
                t_raw=t_raw,
                step0_ic=step0_ic,
                arm=arm,
                standoff_m=standoff_m,
                prompt=prompt,
                look_dir=look_dir,
                baseline_m=baseline_m,
                close_empty_gripper=close_empty_gripper,
            )
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

    def _inspect_close_impl(
        self,
        t_raw: np.ndarray,
        step0_ic: int,
        arm: str = "auto",
        standoff_m: float = 0.20,
        prompt: Optional[str] = None,
        look_dir: Optional[Sequence[float]] = None,
        baseline_m: float = 0.060,
        close_empty_gripper: bool = False,
    ) -> Dict[str, Any]:
        obs = self.bridge.latest_obs()
        if arm == "auto":
            arm = "left" if t_raw[0] <= 0.0 else "right"
        other = "right" if arm == "left" else "left"

        pillars = self._collect_silhouette_height_pillars()
        t = t_raw.copy()
        local_top_z = float(t[2]) + 0.015
        local_rad = 0.032
        best_p_dist = 1e9
        matched_c_xy: Optional[np.ndarray] = None
        for c_xy, r_p, z_p in pillars:
            dist_xy = float(np.linalg.norm(c_xy - t_raw[:2]))
            # Match either direct XY proximity or ray-plane parallax shadow along cam_head radial ray
            if dist_xy <= max(0.115, r_p + 0.070):
                if z_p > local_top_z:
                    local_top_z = z_p
                    local_rad = max(local_rad, r_p)
                if dist_xy < best_p_dist:
                    best_p_dist = dist_xy
                    matched_c_xy = c_xy

        # If caller passed a low ray-plane fallback Z on a tall standing solid (>8.5 cm above table),
        # aim optical axis at the solid's de-parallaxes base XY and true mid-elevation!
        if matched_c_xy is not None and float(t_raw[2]) <= TABLE_Z + 0.035 and local_top_z > TABLE_Z + 0.085:
            t[0] = float(matched_c_xy[0])
            t[1] = float(matched_c_xy[1])
            t[2] = float(TABLE_Z + 0.48 * (local_top_z - TABLE_Z))

        use_cross_observer = self._holding[arm] is not None and self._holding[other] is None
        d = max(WRIST_MIN_STANDOFF_M + 0.025, float(standoff_m))
        B = float(np.clip(baseline_m, 0.035, 0.090))
        is_tall_target = (local_top_z - TABLE_Z) > 0.095

        if use_cross_observer:
            arm = other
            other = "right" if arm == "left" else "left"
            self.close_gripper(arm, target=0.0, steps=ACTUATOR_GRIP_SETTLE_STEPS)
            sgn = 1.0 if arm == "right" else -1.0
            offsets = [
                (sgn * 0.22, -0.05, +0.10),
                (sgn * 0.24, -0.08, +0.10),
                (sgn * 0.20, +0.02, +0.12),
                (sgn * 0.18, -0.04, +0.15),
            ]
            min_dual = 40.0
            finger_open_m = 0.008
        else:
            if self._holding[arm] is None:
                if close_empty_gripper:
                    if self._latched_grip[arm] > 0.15:
                        self.close_gripper(arm, target=0.0, steps=ACTUATOR_GRIP_SETTLE_STEPS)
                    finger_open_m = 0.010
                else:
                    if self._latched_grip[arm] < 0.85:
                        self.open_gripper(arm, steps=ACTUATOR_GRIP_SETTLE_STEPS)
                    finger_open_m = 0.044
            else:
                finger_open_m = 0.032
            sgn = -1.0 if arm == "left" else 1.0
            high_z_fb = max(1.08 * d, (local_top_z - float(t[2])) + 0.155)
            if look_dir is not None:
                u_look = np.asarray(look_dir, dtype=np.float64).reshape(3)
                u_look /= np.linalg.norm(u_look) + 1e-12
                z_boost = max(0.0, (local_top_z + 0.06) - float(t[2] - d * u_look[2])) if is_tall_target else 0.0
                offsets = [
                    tuple(-d * u_look),
                    tuple(-d * u_look + np.array([0.0, -0.04, max(0.045, z_boost)])),
                    tuple(-d * u_look + np.array([sgn * 0.05, -0.06, max(0.065, z_boost + 0.03)])),
                    (0.0, -0.30 * d, high_z_fb),
                ]
            elif is_tall_target:
                # Tall-solid collision-free vantage priority: oblique front/lateral standoffs outside footprint
                # or elevated high overhead well clear of `local_top_z` (open fingertips protrude ~9 cm below wrist lens!)
                dz_over = max(0.95 * d, (local_top_z - float(t[2])) + 0.135)
                r_stand = local_rad + 0.82 * d
                offsets = [
                    (0.0, -r_stand, 0.58 * d),
                    (sgn * 0.48 * d, -0.85 * r_stand, 0.60 * d),
                    (0.0, -0.24 * d, dz_over),
                    (-sgn * 0.42 * d, -0.88 * r_stand, 0.62 * d),
                    (sgn * (local_rad + 0.85 * d), -0.35 * d, 0.58 * d),
                    (0.0, -0.42 * d, dz_over - 0.02),
                    (0.0, -0.28 * d, high_z_fb),
                ]
            else:
                offsets = [
                    (0.0, -0.20 * d, 0.98 * d),
                    (0.0, 0.0, 1.00 * d),
                    (sgn * 0.18 * d, -0.22 * d, 0.96 * d),
                    (0.0, +0.16 * d, 0.98 * d),
                    (0.0, -0.38 * d, 0.92 * d),
                    (0.0, -0.75 * d, 0.70 * d),
                    (0.0, -0.28 * d, high_z_fb),
                ]
            min_dual = 25.0

        obs = self.bridge.latest_obs()
        q_cur = self._read_arm_q(obs, arm)
        q_other = self._read_arm_q(obs, other)

        def _arm_clears_pillars(q_test: np.ndarray, m_xy: float = 0.028, m_z: float = 0.026) -> bool:
            if not pillars:
                return True
            hulls = self.kin.world_link_hulls(arm, q_test, finger_m=finger_open_m)
            for lname, pts in hulls.items():
                if lname in ("base_link", "link1", "link2"):
                    continue
                for c_xy, r_p, z_p in pillars:
                    if z_p <= TABLE_Z + 0.040:
                        continue
                    below = pts[:, 2] < (z_p + m_z)
                    if not np.any(below):
                        continue
                    pts_b = pts[below]
                    d_xy = np.hypot(pts_b[:, 0] - c_xy[0], pts_b[:, 1] - c_xy[1])
                    if float(np.min(d_xy)) < (r_p + m_xy):
                        return False
            return True

        sol_a = None
        sol_b = None
        cam_a = None
        cam_b = None

        for margin_scale in (1.0, 0.45, 0.15):
            m_xy = 0.028 * margin_scale
            m_z = 0.026 * margin_scale
            for off in offsets:
                cam_mid = t + np.asarray(off, dtype=np.float64)
                cam_mid[2] = max(TABLE_Z + 0.12, float(cam_mid[2]))
                p_f_mid, R_f = build_wrist_cam_lookat_flange(self.kin.rig, cam_mid, t)
                cand_mid = self.kin.solve_ik_flange(
                    arm, p_f_mid, R_f, q_cur=q_cur, lateral_look=use_cross_observer,
                    other_arm_q=q_other, min_dual_clear_mm=min_dual, min_table_mm=10.0,
                    finger_m=finger_open_m,
                )
                if cand_mid is None or not _arm_clears_pillars(cand_mid.q, m_xy, m_z):
                    continue

                T_w_l6 = np.eye(4, dtype=np.float64)
                T_w_l6[:3, :3] = R_f
                T_w_l6[:3, 3] = p_f_mid
                T_w_cv_mid = T_w_l6 @ self.kin.rig.T_link6_wrist_cv
                x_cv_w = T_w_cv_mid[:3, 0]
                y_cv_w = T_w_cv_mid[:3, 1]

                pair_shifts = [
                    (-0.5 * B * x_cv_w, +0.5 * B * x_cv_w),
                    (np.zeros(3), +B * x_cv_w),
                    (np.zeros(3), -B * x_cv_w),
                    (-0.5 * B * y_cv_w, +0.5 * B * y_cv_w),
                    (np.zeros(3), +B * y_cv_w),
                    (np.zeros(3), -B * y_cv_w),
                ]
                for da, db in pair_shifts:
                    p_fa = p_f_mid + da
                    p_fb = p_f_mid + db
                    ca = self.kin.solve_ik_flange(
                        arm, p_fa, R_f, q_cur=cand_mid.q, lateral_look=use_cross_observer,
                        other_arm_q=q_other, min_dual_clear_mm=min_dual, min_table_mm=10.0,
                        finger_m=finger_open_m,
                    )
                    if ca is None:
                        continue
                    cb = self.kin.solve_ik_flange(
                        arm, p_fb, R_f, q_cur=ca.q, lateral_look=use_cross_observer,
                        other_arm_q=q_other, min_dual_clear_mm=min_dual, min_table_mm=10.0,
                        finger_m=finger_open_m,
                    )
                    if cb is None or float(np.max(np.abs(cb.q - ca.q))) >= 0.45:
                        continue
                    q_mid_ab = 0.5 * (ca.q + cb.q)
                    if not (_arm_clears_pillars(ca.q, m_xy, m_z) and _arm_clears_pillars(cb.q, m_xy, m_z) and _arm_clears_pillars(q_mid_ab, m_xy, m_z)):
                        continue
                    sol_a, sol_b = ca, cb
                    cam_a = cam_mid + da
                    cam_b = cam_mid + db
                    break
                if sol_a is not None and sol_b is not None:
                    break
                if sol_a is None:
                    sol_a = cand_mid
                    cam_a = cam_mid
            if sol_a is not None and sol_b is not None:
                break

        if sol_a is None:
            return {"ok": False, "error": "No collision-free IK solution for close wrist inspection"}

        cam_name = f"cam_{arm}_wrist"
        # Safe transit to View A: if direct joint interpolation grazes any tall silhouette pillar, lift high/front first!
        direct_safe = True
        for alpha in (0.2, 0.4, 0.6, 0.8):
            if not _arm_clears_pillars((1.0 - alpha) * q_cur + alpha * sol_a.q, m_xy=0.020, m_z=0.020):
                direct_safe = False
                break
        if not direct_safe:
            cur_tcp = self.cal.get_tcp_T_world(arm, q_cur)[:3, 3]
            end_tcp = self.cal.get_tcp_T_world(arm, sol_a.q)[:3, 3]
            safe_z = min(1.07, max(float(cur_tcp[2]), float(end_tcp[2]), local_top_z + 0.085))
            safe_y = min(float(cur_tcp[1]), float(end_tcp[1]), float(t[1]) - local_rad - 0.095)
            sol_via = self.kin.solve_ik_tcp(
                arm, [0.5 * (float(cur_tcp[0]) + float(end_tcp[0])), safe_y, safe_z],
                pitch_down_deg=35.0, yaw_deg=90.0, roll_deg=0.0, q_cur=q_cur, other_arm_q=q_other,
            )
            if sol_via is not None and _arm_clears_pillars(sol_via.q, m_xy=0.015, m_z=0.015):
                self._execute_arm_trajectory(
                    arm, sol_via.q, max_step_rad=MotionRegime.EMPTY_TRANSIT_HOME, ramp_steps=2, settle_steps=0
                )

        # 1. Move to View A (optical axis aligned with target)
        mv_a = self._execute_arm_trajectory(
            arm, sol_a.q, max_step_rad=MotionRegime.EMPTY_TRANSIT_HOME, ramp_steps=3, settle_steps=1
        )
        obs_a = self.bridge.latest_obs()
        paths_a = self._record_obs(obs_a, save_disk=True)
        K_a, T_a = self.cal.get_camera_matrices(cam_name, obs_a)
        src_view_a = {"image_path": paths_a[cam_name], "K": K_a, "T_world_cv": T_a, "step": int(self.bridge.step_count)}

        mv_b = None
        explicit_srcs: Optional[List[Dict[str, Any]]] = None
        chosen_cam = cam_a
        if sol_b is not None:
            # 2. Execute 4-5 step, 6 cm pure-translation lateral shift keeping exact same orientation R_f
            dq_max = float(np.max(np.abs(sol_b.q - self._read_arm_q(obs_a, arm))))
            step_cap = min(MotionRegime.EMPTY_TRANSIT_HOME, max(0.035, dq_max / 4.0))
            mv_b = self._execute_arm_trajectory(
                arm, sol_b.q, max_step_rad=step_cap, ramp_steps=1, settle_steps=1
            )
            chosen_cam = cam_b
            explicit_srcs = [src_view_a]

        obs_fin = self.bridge.latest_obs()
        paths_fin = self._record_obs(obs_fin, save_disk=True)
        self.pending_images.append(paths_fin[cam_name])

        loc = None
        if prompt:
            loc = self.locate(
                prompt,
                cam=cam_name,
                threshold=0.25,
                table_z_fallback=float(t[2]),
                explicit_srcs=explicit_srcs,
            )
        elif explicit_srcs:
            step_fin = self.bridge.step_count
            K_fin, T_fin = self.cal.get_camera_matrices(cam_name, obs_fin)
            npz_fin = str(self.ledger.steps_dir / f"step_{step_fin:04d}" / f"depth_{cam_name}.npz")
            st_res = self.perception.stereo_locate(
                ref={"image_path": paths_fin[cam_name], "K": K_fin, "T_world_cv": T_fin},
                srcs=explicit_srcs,
                prompt=None,
                save_npz_path=npz_fin,
                table_z=TABLE_Z,
            )
            if (st_res.get("stereo_info") or {}).get("pairs", 0) > 0:
                self._depth_src_steps[(cam_name, int(step_fin))] = [int(s_v["step"]) for s_v in explicit_srcs if "step" in s_v]
                self._integrate_npz_into_scene(
                    npz_fin, paths_fin[cam_name], K_fin, T_fin, cam_name, step_fin, obs=obs_fin,
                    src_steps=self._depth_src_steps[(cam_name, int(step_fin))],
                )

        actual_b_mm = 0.0
        if explicit_srcs:
            _, T_b = self.cal.get_camera_matrices(cam_name, obs_fin)
            actual_b_mm = round(float(np.linalg.norm(T_b[:3, 3] - T_a[:3, 3])) * 1000.0, 2)

        if self.bridge.step_count > step0_ic:
            self._record_metric(
                step0_ic,
                f"inspect_close(arm={arm}, target={[round(float(x),3) for x in t_raw]}, prompt={prompt!r})",
                f"2-view wrist stereo scan (baseline={baseline_m*1000:.0f}mm)",
                f"Completed {self.bridge.step_count - step0_ic} steps; baseline={actual_b_mm:.1f}mm, count={loc['count'] if loc else 0}",
                [0.0, 0.0, 0.0],
                float((mv_a or {}).get("peak_lag_mm", 0.0)),
                "PASS",
            )

        return {
            "ok": True,
            "arm": arm,
            "cam": cam_name,
            "cam_pos_m": [round(float(x), 4) for x in chosen_cam],
            "stereo_baseline_mm": actual_b_mm,
            "steps_used": self.bridge.step_count - step0_ic,
            "move": mv_a,
            "stereo_shift": mv_b,
            "locate": loc,
            "count": loc["count"] if loc else 0,
            "objects": loc["objects"] if loc else [],
        }

    # -----------------------------------------------------------------------
    # Primitive 2: ctrl.preview() — <15ms Dual-View 3D Gripper Crossbar Preview
    # -----------------------------------------------------------------------

    def geometry_view(self, center_xyz, span_m, since_step=None, marks_xyz=None):
        """Attach top, front and side views of trusted stereo points (0 steps).

        center_xyz and the full side length span_m specify a cube in metres.
        The axes are world coordinates in mm. marks_xyz is a sequence of
        proposed points in world metres, numbered from zero in all panels.
        Use since_step to exclude old geometry. Missing surfaces remain
        unknown and a projected overlap need not indicate physical contact.
        """
        center = np.asarray(center_xyz, float).reshape(3)
        span = float(span_m)
        marks = np.asarray([] if marks_xyz is None else marks_xyz, float).reshape(-1,3)
        if not np.isfinite(span) or span <= 0 or not np.isfinite(center).all():
            raise ValueError("Use a finite center and positive span_m")
        if not np.all(np.abs(marks-center) <= span/2):
            raise ValueError("marks_xyz must be inside the requested cube")
        pts, rgb, sigma, _, steps = self.scene_model.export_arrays(above_table_mm=0., trusted_only=True)
        keep = np.all(np.abs(pts-center) <= span/2, axis=1)
        if since_step is not None:
            keep &= steps >= int(since_step)
        if not keep.any():
            return {"ok": False, "reason": "NO_OBSERVED_SURFACES", "count": 0}
        times = steps[keep]
        img = metric_views(pts[keep], rgb[keep], times, center, span, marks, self.scene_model.voxel_m)
        path = self.show_image(img, label=f"geometry_mm_{self.bridge.step_count}")
        return {"ok": True, "count": len(times), "image": path,
                "observed_steps": [int(times.min()), int(times.max())],
                "median_sigma_mm": round(float(np.median(sigma[keep])), 2)}

    def preview(
        self,
        target_xyz: Sequence[float],
        arm: str = "left",
        pitch_down_deg: float = 60.0,
        yaw_deg: float = 90.0,
        roll_deg: float = 0.0,
        jaw_width_m: float = 0.060,
        polarity_vec_xy: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Render dual-view (cam_head + cam_<arm>_wrist) 3D gripper crossbar pre-check image."""
        self._preview_counter += 1
        obs = self.bridge.latest_obs()
        out_path = str(self.ledger.previews_dir / f"preview_{self._preview_counter:04d}.png")
        render_pose_preview(
            self.cal,
            obs,
            target_tcp=target_xyz,
            pitch_down_deg=pitch_down_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            jaw_width_m=jaw_width_m,
            arm=arm,
            polarity_vec_xy=polarity_vec_xy,
            out_path=out_path,
        )
        self.pending_images.append(out_path)
        # Also verify IK feasibility right now so the planner knows before moving!
        other = "right" if arm == "left" else "left"
        sol = self.kin.solve_ik_tcp(
            arm,
            target_xyz,
            pitch_down_deg=pitch_down_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            q_cur=self._read_arm_q(obs, arm),
            other_arm_q=self._read_arm_q(obs, other),
        )
        return {
            "preview_path": out_path,
            "ik_feasible": sol is not None,
            "ik_pos_err_mm": round(sol.pos_err_mm, 2) if sol else None,
            "table_clear_mm": round(sol.table_clear_mm, 1) if sol else None,
        }

    def load_crop(self, step: int, cam: str, box_xyxy: Sequence[float], zoom: float = 3.0) -> str:
        """Load a saved lossless PNG from /dev/shm workspace, crop & zoom, and attach to next turn."""
        cam = self._normalize_cam_name(cam)
        p = self.ledger.steps_dir / f"step_{int(step):04d}" / f"{cam}.png"
        if not p.is_file():
            raise ValueError(f"Frame {step} is not saved. Use ctrl.views() to find available captures.")
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out_path = str(self.ledger.crops_dir / f"crop_s{int(step):04d}_{cam}_{len(self.pending_images)}.png")
        crop_and_zoom(rgb, box_xyxy, zoom=zoom, out_path=out_path)
        self.pending_images.append(out_path)
        return out_path

    def show_image(self, img_or_path: Any, label: str = "scratch") -> str:
        """Save an (H, W, 3) RGB numpy array or workspace image path to scratch/ and attach it to the next turn."""
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label or "scratch"))[:32]
        out_path = str(self.ledger.scratch_dir / f"{safe}_{len(self.pending_images)}.png")
        if isinstance(img_or_path, (str, Path)):
            cand = Path(img_or_path)
            if not cand.is_absolute():
                cand = self.ledger.root / cand
            real_cand = Path(os.path.realpath(str(cand)))
            real_root = Path(os.path.realpath(str(self.ledger.root)))
            if real_cand != real_root and real_root not in real_cand.parents:
                raise PermissionError(f"Path outside episode workspace: {img_or_path}")
            shutil.copyfile(str(real_cand), out_path)
        else:
            arr = np.asarray(img_or_path, dtype=np.uint8)
            cv2.imwrite(out_path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        self.pending_images.append(out_path)
        return out_path

    # -----------------------------------------------------------------------
    # Persistent 3-Camera + Moving-Wrist Multi-View 3D World Scene Modeling APIs
    # -----------------------------------------------------------------------

    def update_scene(
        self,
        cams: Sequence[str] = ("cam_left_wrist", "cam_right_wrist"),
        max_pairs_per_cam: int = 2,
        refresh_beliefs: bool = False,
    ) -> Dict[str, Any]:
        """0-step harvest of un-fused passive motion-stereo pairs from FrameHistory into WorldSceneModel.

        Fuses up to `max_pairs_per_cam` stored frames per camera, choosing the camera poses that differ most
        from the views already fused. The same fusion runs on its own after every code block that moved an
        arm and while the planner is thinking, so an explicit call is only needed to force more frames in.
        `refresh_beliefs=True` additionally re-estimates, from the fused surfels inside their cam_head
        silhouette, the tracked objects whose belief is at least three times coarser than the map there
        (single-view estimates). It is opt-in because the stored silhouette may predate a motion of the
        object; a plain harvest never rewrites object beliefs.
        """
        harvested = self._fuse_pending_scene_frames(
            cams, max_frames=int(max_pairs_per_cam) * max(1, len(cams)), max_per_cam=int(max_pairs_per_cam)
        )

        pts, _, sig, az, _ = self.scene_model.export_arrays(above_table_mm=3.5)
        refreshed_beliefs = 0
        if refresh_beliefs and len(pts) >= 25:
            for oid, node in self.ledger.objects.items():
                if node.kinematic_state in ("HELD_LEFT", "HELD_RIGHT"):
                    continue
                if bool(getattr(node, "possibly_moved", False)):
                    continue
                rec = self._mask_store.get(f"{oid}@cam_head") or self._mask_store.get(oid)
                if rec is None or rec.get("cam") != "cam_head":
                    continue
                in_m = WorldSceneModel.select_object_points(
                    pts, rec["mask"], rec["K"], rec["T_world_cv"], dilate_px=2
                )
                # only where the map is clearly the better measurement (3x finer than the belief it replaces)
                if int(np.sum(in_m)) >= 25 and float(node.sigma_xyz_mm) >= 3.0 * float(np.mean(sig[in_m])):
                    pts_m = pts[in_m]
                    z_bot_m = float(np.percentile(pts_m[:, 2], 2.0))
                    z_top_m = float(np.percentile(pts_m[:, 2], 98.5))
                    is_tabletop_or_thick_solid = bool(z_bot_m <= TABLE_Z + 0.025 or (z_top_m - z_bot_m) >= 0.025)
                    hv_xy = (
                        _estimate_3d_silhouette_volumetric_xy(
                            rec["mask"], rec["K"], rec["T_world_cv"], TABLE_Z, z_top_m
                        )
                        if is_tabletop_or_thick_solid
                        else None
                    )
                    summ_m = WorldSceneModel.summarize_object_cloud(pts_m, sig[in_m], az[in_m], head_volumetric_xy=hv_xy)
                    c_new = summ_m.get("volumetric_center_m") if is_tabletop_or_thick_solid else summ_m.get("surface_centroid_m")
                    ext_new = summ_m.get("pca_extents_m")
                    if summ_m.get("ok") and c_new is not None and ext_new is not None:
                        node.center_m = [round(float(x), 4) for x in c_new]
                        obb_ext = [round(max(0.015, float(x)), 4) for x in ext_new]
                        if summ_m.get("top_z_m") is not None:
                            node.measured_top_z_m = round(float(summ_m["top_z_m"]), 4)
                        if summ_m.get("bottom_z_m") is not None:
                            node.measured_bottom_z_m = round(float(summ_m["bottom_z_m"]), 4)
                        if len(obb_ext) >= 3 and node.measured_top_z_m is not None and node.measured_bottom_z_m is not None:
                            obb_ext[2] = round(max(0.010, float(node.measured_top_z_m) - float(node.measured_bottom_z_m)), 4)
                        node.obb_extents_m = obb_ext
                        node.sigma_xyz_mm = round(min(12.0, float(summ_m.get("mean_sigma_mm") or 8.0)), 2)
                        refreshed_beliefs += 1

        return {
            "ok": True,
            "newly_harvested_frames": harvested,
            "refreshed_fallback_beliefs": refreshed_beliefs,
            "frames_fused": self.scene_model.frames_fused,
            "total_voxels": self.scene_model.num_voxels,
            "above_table_voxels": int(len(pts)),
            "carved_voxels_total": self.scene_model.carved_voxels_total,
            "mean_sigma_mm": round(float(np.mean(sig)), 2) if len(sig) else None,
            "max_azimuth_sectors": int(az.max()) if len(az) else 0,
            "npz_path": str(self.scene_model.save_npz_path),
        }

    def auto_fuse_scene(self, wall_budget_s: float = 8.0) -> Dict[str, Any]:
        """Fuse wrist-camera motion-stereo pairs gathered by whatever the arms just did (0 steps, never raises).

        Called by the episode runner after every executed block that advanced the simulation, so the 3D map
        grows from ordinary motion instead of only from explicit scans. Frames it leaves behind are fused by
        the background worker during the planner's next turn.
        """
        t0 = time.time()
        fused = 0
        try:
            fused = self._fuse_pending_scene_frames(
                ("cam_left_wrist", "cam_right_wrist"), max_frames=2, max_per_cam=1, wall_budget_s=wall_budget_s
            )
        except Exception as e:
            return {"ok": False, "newly_harvested_frames": fused, "error": f"{type(e).__name__}: {e}"}
        return {"ok": True, "newly_harvested_frames": fused, "wall_s": round(time.time() - t0, 2)}

    def get_pointcloud(
        self,
        target: Any = None,
        cam: str = "cam_head",
        bbox_xyz: Optional[Sequence[Any]] = None,
        above_table_mm: float = 3.5,
        use_visual_hull: bool = True,
        max_points: int = 8000,
        include_unconfirmed: bool = False,
    ) -> Dict[str, Any]:
        """0-step query of the persistent multi-view fused 3D world point cloud & de-biased volumetric geometry.

        `source` in the result tells where the points came from: `fused_stereo` (measured surfels),
        `silhouette_hull` (a tracked object without surfels yet: the volume consistent with its silhouettes
        in two or more cameras, an outer bound of the object), or `none`.
        With a `target`, the points are those of the object itself: of everything inside its silhouette only
        the cluster the camera actually sees there is returned, not what stands behind it.
        By default only trusted surfels are returned: seen by two frames, or by one frame triangulated while
        the scene was at rest. `include_unconfirmed=True` adds those seen once while something was moving
        (`unconfirmed_points_excluded` tells how many the default left out of this query). `frame_count` is
        the number of frames that confirmed each returned point.
        """
        cam_name = self._normalize_cam_name(cam)
        self.update_scene(max_pairs_per_cam=2)
        obs = self.bridge.latest_obs()
        trusted_only = not bool(include_unconfirmed)
        pts, rgb, sig, az, st = self.scene_model.export_arrays(
            above_table_mm=float(above_table_mm), trusted_only=trusted_only
        )
        nf = self.scene_model.export_obs_count(above_table_mm=float(above_table_mm), trusted_only=trusted_only)
        n_unconfirmed_all = self.scene_model.count_untrusted(above_table_mm=float(above_table_mm)) if trusted_only else 0
        query_box: Optional[Tuple[np.ndarray, np.ndarray]] = None

        if bbox_xyz is not None:
            b_arr = np.asarray(bbox_xyz, dtype=np.float64)
            if b_arr.shape == (2, 3):
                lo, hi = np.minimum(b_arr[0], b_arr[1]), np.maximum(b_arr[0], b_arr[1])
            elif b_arr.shape == (3, 2):
                lo, hi = np.minimum(b_arr[:, 0], b_arr[:, 1]), np.maximum(b_arr[:, 0], b_arr[:, 1])
            else:
                b_flat = b_arr.reshape(-1)
                if b_flat.size != 6:
                    raise ValueError(f"bbox_xyz must have 6 values ((2,3), [x0,y0,z0,x1,y1,z1], or [x0,x1,y0,y1,z0,z1]); got shape {b_arr.shape}")
                # Auto-detect axis-grouped `[x0, x1, y0, y1, z0, z1]` vs corner-grouped `[x0, y0, z0, x1, y1, z1]`
                if (
                    min(float(b_flat[4]), float(b_flat[5])) >= 0.65
                    and float(b_flat[2]) < 0.65
                    and max(abs(float(b_flat[0])), abs(float(b_flat[1])), abs(float(b_flat[2])), abs(float(b_flat[3]))) <= 0.64
                ):
                    p_a = np.array([b_flat[0], b_flat[2], b_flat[4]], dtype=np.float64)
                    p_b = np.array([b_flat[1], b_flat[3], b_flat[5]], dtype=np.float64)
                else:
                    p_a, p_b = b_flat[:3], b_flat[3:6]
                lo, hi = np.minimum(p_a, p_b), np.maximum(p_a, p_b)
            query_box = (lo, hi)
            in_box = np.all((pts >= lo) & (pts <= hi), axis=1)
            pts, rgb, sig, az, st, nf = pts[in_box], rgb[in_box], sig[in_box], az[in_box], st[in_box], nf[in_box]

        mask_ref: Optional[np.ndarray] = None
        K_m, T_m = self.cal.get_camera_matrices(cam_name, obs)
        prompt_str: Optional[str] = None
        tracked_oid: Optional[str] = None
        cloud_source = "fused_stereo"
        hull_top_bounds: Optional[Tuple[float, float]] = None

        if target is not None:
            if isinstance(target, np.ndarray) and target.ndim == 2:
                mask_ref = target.astype(bool)
            elif isinstance(target, dict) and "obj_id" in target:
                oid_t = str(target["obj_id"])
                tracked_oid = oid_t
                rec = self._mask_store.get(f"{oid_t}@{cam_name}") if cam_name != "cam_head" else None
                if rec is None:
                    rec = self._mask_store.get(oid_t)
                if rec is not None:
                    mask_ref = rec["mask"]
                    K_m, T_m = rec["K"], rec["T_world_cv"]
                    cam_name = rec["cam"]
            elif isinstance(target, str) and (f"{target}@{cam_name}" in self._mask_store or target in self._mask_store):
                tracked_oid = target
                rec = self._mask_store.get(f"{target}@{cam_name}") if cam_name != "cam_head" else None
                if rec is None:
                    rec = self._mask_store.get(target) or self._mask_store[f"{target}@{cam_name}"]
                mask_ref = rec["mask"]
                K_m, T_m = rec["K"], rec["T_world_cv"]
                cam_name = rec["cam"]
            elif isinstance(target, str):
                prompt_str = target
                mask_ref = self.get_mask(target, cam=cam_name)

            if mask_ref is not None and len(pts) > 0:
                keep_m = WorldSceneModel.select_object_points(pts, mask_ref, K_m, T_m, dilate_px=3)
                pts, rgb, sig, az, st, nf = pts[keep_m], rgb[keep_m], sig[keep_m], az[keep_m], st[keep_m], nf[keep_m]

            if tracked_oid is not None and len(pts) < 25:
                # No stereo surfels on this object yet (no wrist camera has moved past it): answer with the
                # volume consistent with its silhouettes in two or more cameras instead of an empty cloud.
                try:
                    hull = self._silhouette_hull_points(tracked_oid)
                except Exception:
                    hull = None
                if hull is not None:
                    if bbox_xyz is not None:
                        hull = hull[np.all((hull >= lo) & (hull <= hi), axis=1)]
                    hull = hull[hull[:, 2] >= float(TABLE_Z + above_table_mm * 1e-3)]
                    if len(hull) >= 25:
                        pts = hull.astype(np.float32)
                        rgb = np.zeros((len(pts), 3), dtype=np.uint8)
                        sig = np.full(len(pts), 10.0, dtype=np.float32)
                        az = np.full(len(pts), 2, dtype=np.uint8)
                        st = np.full(len(pts), int(self.bridge.step_count), dtype=np.int32)
                        nf = np.zeros(len(pts), dtype=np.uint16)
                        cloud_source = "silhouette_hull"
                        hull_top_bounds = self._hull_top_bounds.get(tracked_oid)

        head_vol_xy: Optional[Tuple[float, float]] = None
        head_mask: Optional[np.ndarray] = None
        K_h, T_h = self.cal.get_camera_matrices("cam_head", obs)
        if cam_name == "cam_head" and mask_ref is not None:
            head_mask = mask_ref
            K_h, T_h = K_m, T_m
        elif use_visual_hull and len(pts) > 0:
            if prompt_str:
                hm = self.get_mask(prompt_str, cam="cam_head")
                if hm is not None and int(hm.sum()) >= 20:
                    head_mask = hm
            else:
                unique_recs = list({id(r): r for r in self._mask_store.values()}.values())
                for rec in reversed(unique_recs):
                    if rec.get("cam") != "cam_head":
                        continue
                    ov = WorldSceneModel.filter_points_by_camera_mask(
                        pts, rec["mask"], rec["K"], rec["T_world_cv"], dilate_px=3
                    )
                    if len(ov) and float(np.mean(ov)) >= 0.45 and int(np.sum(ov)) >= 15:
                        head_mask = rec["mask"]
                        K_h, T_h = rec["K"], rec["T_world_cv"]
                        break
            if head_mask is not None:
                in_vh = WorldSceneModel.filter_points_by_camera_mask(pts, head_mask, K_h, T_h, dilate_px=4)
                if int(np.sum(in_vh)) >= 15:
                    pts, rgb, sig, az, st, nf = pts[in_vh], rgb[in_vh], sig[in_vh], az[in_vh], st[in_vh], nf[in_vh]

        if head_mask is not None and len(pts) >= 12:
            z_top_est = float(np.percentile(pts[:, 2], 98.5))
            head_vol_xy = _estimate_3d_silhouette_volumetric_xy(head_mask, K_h, T_h, TABLE_Z, z_top_est)

        summary = WorldSceneModel.summarize_object_cloud(pts, sig, az, head_volumetric_xy=head_vol_xy)
        # Every documented geometry field is always present: None when the points do not support it
        # (no points at all, or too few top points for a rim circle).
        for geo_key in (
            "volumetric_center_m", "surface_centroid_m", "top_z_m", "bottom_z_m", "height_m",
            "top_rim_circle_xy_r_m", "top_rim_arc_coverage_deg", "top_rim_fit_rms_mm",
            "pca_axes_rows_xyz", "pca_extents_m", "max_azimuth_sectors", "frames_median", "multi_frame_fraction",
        ):
            summary.setdefault(geo_key, None)
        summary.setdefault("unconfirmed_points_excluded", 0)
        vol_c = summary.get("volumetric_center_m")
        summary["center_m"] = list(vol_c) if vol_c is not None else None
        summary["center_xyz_m"] = list(vol_c) if vol_c is not None else None

        protrusion_vec_xy: Optional[List[float]] = None
        protrusion_az_deg: Optional[float] = None
        if vol_c is not None and len(pts) >= 20:
            dxy_p = pts[:, :2] - np.asarray(vol_c[:2], dtype=np.float64)
            radii_p = np.hypot(dxy_p[:, 0], dxy_p[:, 1])
            r_med = float(np.median(radii_p))
            r_p96 = float(np.percentile(radii_p, 96.0))
            if r_p96 > max(0.015, 1.22 * r_med):
                far_sel = radii_p >= r_p96
                v_far = np.mean(dxy_p[far_sel], axis=0)
                vn = float(np.linalg.norm(v_far))
                if vn > 0.008:
                    protrusion_vec_xy = [round(float(v_far[0]), 4), round(float(v_far[1]), 4)]
                    protrusion_az_deg = round(math.degrees(math.atan2(float(v_far[1]), float(v_far[0]))), 1)
        summary["protrusion_vector_xy_m"] = protrusion_vec_xy
        summary["protrusion_azimuth_deg"] = protrusion_az_deg

        if max_points and len(pts) > int(max_points):
            sel = np.argpartition(sig, int(max_points))[: int(max_points)]
            pts, rgb, sig, az, st, nf = pts[sel], rgb[sel], sig[sel], az[sel], st[sel], nf[sel]

        if not len(pts):
            summary["reason"] = "NO_3D_POINTS"
            summary["error"] = (
                "no fused stereo surfels in this region and no two-camera silhouette hull of this target: "
                "every geometry field of this result is None"
            )
        if hull_top_bounds is not None:
            # lowest flat top that explains both silhouettes .. highest point the silhouettes allow
            summary["top_z_bounds_m"] = [round(float(hull_top_bounds[0]), 4), round(float(hull_top_bounds[1]), 4)]
        if len(pts) and cloud_source == "fused_stereo":
            summary["frames_median"] = int(np.median(nf))
            summary["multi_frame_fraction"] = round(float(np.mean(nf >= 2)), 2)
        if trusted_only and n_unconfirmed_all:
            # how many held-back surfels fall into this very query (box and silhouette cone)
            p_u = self.scene_model.export_untrusted_points(above_table_mm=float(above_table_mm))
            keep_u = np.ones(len(p_u), dtype=bool)
            if query_box is not None:
                keep_u &= np.all((p_u >= query_box[0]) & (p_u <= query_box[1]), axis=1)
            if mask_ref is not None and np.any(keep_u):
                keep_u &= WorldSceneModel.filter_points_by_camera_mask(p_u, mask_ref, K_m, T_m, dilate_px=3)
                if len(pts) and cloud_source == "fused_stereo":
                    # the silhouette is a cone: count only what lies around the points that were returned
                    box_lo, box_hi = pts.min(axis=0) - 0.02, pts.max(axis=0) + 0.02
                    keep_u &= np.all((p_u >= box_lo) & (p_u <= box_hi), axis=1)
            summary["unconfirmed_points_excluded"] = int(np.sum(keep_u))
        summary.update({
            "source": cloud_source if len(pts) else "none",
            "pts_world_m": pts,
            "rgb": rgb,
            "sigma_mm": sig,
            "azimuth_sectors": az,
            "last_step": st,
            "frame_count": nf,
            "total_scene_voxels": self.scene_model.num_voxels,
            "npz_path": str(self.scene_model.save_npz_path),
        })
        return summary

    @_acting_primitive
    def sweep_views(
        self,
        target_xyz: Sequence[float],
        arm: str = "auto",
        num_views: int = 2,
        arc_deg: float = 35.0,
        standoff_m: float = 0.21,
        prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Active multi-azimuth wrist stereo sweep fusing 2..3 distinct viewing angles into WorldSceneModel."""
        t = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        if arm == "auto":
            arm = "left" if t[0] <= 0.0 else "right"
        n_v = int(np.clip(num_views, 2, 3))
        half = 0.5 * float(arc_deg)
        angs = np.linspace(-half, +half, n_v)
        sgn = -1.0 if arm == "left" else 1.0
        views_done = 0
        last_res: Optional[Dict[str, Any]] = None
        for a_deg in angs:
            rad = math.radians(float(a_deg))
            look = np.array(
                [sgn * 0.35 * math.cos(rad) - 0.45 * math.sin(rad), 0.55 * math.cos(rad) + sgn * 0.25 * math.sin(rad), -0.76],
                dtype=np.float64,
            )
            look /= np.linalg.norm(look) + 1e-12
            r_ic = self.inspect_close(
                t,
                arm=arm,
                standoff_m=standoff_m,
                prompt=prompt if views_done == n_v - 1 else None,
                look_dir=look.tolist(),
                baseline_m=0.055,
            )
            if r_ic.get("ok"):
                views_done += 1
                last_res = r_ic

        cloud = self.get_pointcloud(target=prompt if prompt else None, cam=f"cam_{arm}_wrist" if not prompt else "cam_head")
        return {
            "ok": views_done > 0,
            "arm": arm,
            "views_completed": views_done,
            "locate": last_res.get("locate") if last_res else None,
            "objects": last_res.get("objects", []) if last_res else [],
            "pointcloud": {k: v for k, v in cloud.items() if not isinstance(v, np.ndarray)},
            "num_points": cloud.get("num_points", 0),
        }

    # -----------------------------------------------------------------------
    # Scene-Object 3D OBB GJK Collision Helpers & Dual-Endpoint SE(3) Grasp/Orient Solver
    # -----------------------------------------------------------------------

    # -----------------------------------------------------------------------
    def _collect_obstacle_hulls(self, arm=None, ignore_obj_ids=None, use_scene_cloud=False):
        ignore = {self.ledger.resolve_object(k) for k in (ignore_obj_ids or ())}
        ignore.update(self._holding.values())
        shapes = {
            oid: obb_to_world_vertices(node.center_m, node.obb_extents_m, node.yaw_deg)
            for oid, node in self.ledger.objects.items()
            if oid not in ignore
            and not node.possibly_moved
            and not node.kinematic_state.startswith("HELD_")
        }
        if use_scene_cloud:
            # Only an optional coarse filter in the pose search. Every
            # compiled path is checked directly against measured surfaces.
            for j, v in enumerate(self.scene_model.extract_obstacle_hulls()):
                shapes[f"scene_cloud_{j}"] = v
        return list(shapes), list(shapes.values())

    def check_obstacle_clearance(self, arm, q6=None, ignore_obj_ids=None, use_scene_cloud_obstacles=True):
        """Scene clearance at a single pose, using the motion checker's actual aperture and load.

        Returns the smallest conservative signed half-space gap to sampled surfaces,
        or the GJK clearance to tracked hulls, in millimetres. Negative values
        indicate possible overlap. None means no usable scene geometry.
        Table, other arm and travel are checked separately in a motion preview.
        """
        state = motion.State.observe(self)
        q = state.q[arm] if q6 is None else np.asarray(q6, float).reshape(6)
        return motion.Sweep(self, state, arm, 0.0, ignore_obj_ids, use_scene_cloud_obstacles).clearance(q)

    def solve_pick_and_orient(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Coupled grasp-and-reorient solver (see `_solve_pick_and_orient_impl` for the arguments).

        Returns a `SolutionSet`: a dict (`ok`, `count`, `best`, `solutions`, `error`, ...) that can also be indexed,
        sliced, iterated and `len()`-ed as the ranked list of solutions. When the search fails and the caller had
        narrowed it (`target_pitches_deg`, `grasp_pitches_deg`, `grasp_yaws_deg`, `grasp_rolls_deg`,
        `max_jaw_axis_dot`), it is repeated once with those left at their defaults and any solutions found are
        reported under `relaxed_search` (`ok` stays False: they do not satisfy the narrowed request).
        """
        import inspect

        res = SolutionSet(self._solve_pick_and_orient_impl(*args, **kwargs))
        res["scope"]="Pose candidates only. Check continuous transport, load and departure with plan()."
        if res.get("ok"):
            return res
        try:
            bound = inspect.signature(self._solve_pick_and_orient_impl).bind(*args, **kwargs)
        except TypeError:
            return res
        narrowed = [
            k for k in ("target_pitches_deg", "grasp_pitches_deg", "grasp_yaws_deg", "grasp_rolls_deg", "max_jaw_axis_dot")
            if bound.arguments.get(k) is not None
        ]
        if not narrowed:
            return res
        relaxed_args = dict(bound.arguments)
        for k in narrowed:
            relaxed_args[k] = None
        try:
            relaxed = self._solve_pick_and_orient_impl(**relaxed_args)
        except Exception:
            return res
        res["relaxed_search"] = {
            "dropped_constraints": narrowed,
            "count": int(relaxed.get("count", 0)),
            "best": relaxed.get("best"),
            "solutions": relaxed.get("solutions", []),
        }
        if relaxed.get("ok"):
            res["error"] = (
                f"No solution inside the supplied {', '.join(narrowed)}; {int(relaxed.get('count', 0))} solution(s) exist "
                "with those left at their defaults (see `relaxed_search`)"
            )
        else:
            res["stage_feasibility"] = relaxed.get("stage_feasibility", res.get("stage_feasibility"))
            res["error"] = f"{relaxed.get('error')} (also with {', '.join(narrowed)} left at their defaults)"
        return res

    def _solve_pick_and_orient_impl(
        self,
        arm: str,
        grasp_xyz: Sequence[float],
        target_xyz: Sequence[float],
        body_axis_init: Sequence[float] = (0.0, 0.0, 1.0),
        body_axis_goal: Sequence[float] = (0.0, 0.0, 1.0),
        body_secondary_init: Optional[Sequence[float]] = None,
        body_secondary_goal: Optional[Sequence[float]] = None,
        body_ref_init_xyz: Optional[Sequence[float]] = None,
        hover_dz: float = 0.085,
        target_pre_offset_m: Optional[Sequence[float]] = None,
        target_pitches_deg: Optional[Sequence[float]] = None,
        rcm_tilt_deg: Optional[float] = None,
        rcm_axis_world: Optional[Sequence[float]] = None,
        max_jaw_axis_dot: Optional[float] = None,
        grasp_pitches_deg: Optional[Sequence[float]] = None,
        grasp_yaws_deg: Optional[Sequence[float]] = None,
        grasp_rolls_deg: Optional[Sequence[float]] = None,
        avoid_tracked_objects: bool = False,
        obstacle_clearance_m: float = 0.010,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        top_k: int = 5,
        min_table_mm: float = -16.0,
        support_z_m: Optional[float] = None,
        pre_open_gap_mm: Optional[float] = None,
        check_release_open: bool = False,
        use_scene_cloud_obstacles: bool = False,
    ) -> Dict[str, Any]:
        """0-step analytical SE(3) coupled grasp-and-reorient + optional RCM circular-arc IK solver.

        Jointly solves for a reachable, collision-free grasp orientation `(grasp_pitch_deg, grasp_yaw_deg, grasp_roll_deg)`
        at `grasp_xyz` AND its exact rigid-body-coupled target flange pose `(target_pitch_deg, target_yaw_deg, target_roll_deg)`
        + `target_tcp_xyz_m` placing `body_ref_init_xyz` (defaults to `grasp_xyz`) at `target_xyz` while mapping
        `body_axis_init -> body_axis_goal` (and optional `body_secondary_init -> body_secondary_goal`) across the full
        target flange pitch domain `[-35, +90]` deg (or explicit `target_pitches_deg`), including a closed-form `atan2`
        target-roll inverse analytical branch (Pass B) and optional `0 -> rcm_tilt_deg` RCM arc verification.
        """
        t0 = time.perf_counter()
        p_g = np.asarray(grasp_xyz, dtype=np.float64).reshape(3).copy()
        p_t = np.asarray(target_xyz, dtype=np.float64).reshape(3).copy()
        p_ref0 = (
            np.asarray(body_ref_init_xyz, dtype=np.float64).reshape(3).copy()
            if body_ref_init_xyz is not None
            else p_g.copy()
        )
        d_ref0 = p_ref0 - p_g

        def _wrap_deg(a: float) -> float:
            return ((float(a) + 180.0) % 360.0) - 180.0

        u0 = np.asarray(body_axis_init, dtype=np.float64).reshape(3)
        n0 = float(np.linalg.norm(u0))
        if (body_secondary_init is None)!=(body_secondary_goal is None):
            return dict(ok=False,solutions=[],error="Supply both secondary directions")
        u1 = np.asarray(body_axis_goal, dtype=np.float64).reshape(3)
        n1 = float(np.linalg.norm(u1))
        if min(n0,n1)<1e-9 or not np.isfinite([n0,n1,hover_dz]).all() or hover_dz<0:
            return dict(ok=False,solutions=[],error="Nonzero axes and a nonnegative hover are required")
        u0,u1=u0/n0,u1/n1

        if body_secondary_init is not None and body_secondary_goal is not None:
            v0 = np.asarray(body_secondary_init, dtype=np.float64).reshape(3)
            v0 = v0 - float(np.dot(u0, v0)) * u0
            if float(np.linalg.norm(v0)) < 1e-8:
                return dict(ok=False,solutions=[],error="Initial axes must be independent")
            v0 /= float(np.linalg.norm(v0)) + 1e-12
            B0 = np.column_stack([u0, v0, np.cross(u0, v0)])

            v1 = np.asarray(body_secondary_goal, dtype=np.float64).reshape(3)
            v1 = v1 - float(np.dot(u1, v1)) * u1
            if float(np.linalg.norm(v1)) < 1e-8:
                return dict(ok=False,solutions=[],error="Goal axes must be independent")
            v1 /= float(np.linalg.norm(v1)) + 1e-12
            B1 = np.column_stack([u1, v1, np.cross(u1, v1)])
            R_base = B1 @ B0.T
            psi_list = [0.0]
        else:
            c_dot = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
            if c_dot > 1.0 - 1e-9:
                R_base = np.eye(3, dtype=np.float64)
            elif c_dot < -1.0 + 1e-9:
                orth = np.array([1.0, 0.0, 0.0]) if abs(float(u0[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
                w = orth - float(np.dot(u0, orth)) * u0
                w /= float(np.linalg.norm(w)) + 1e-12
                R_base = axis_angle_to_R(w, 180.0)
            else:
                w = np.cross(u0, u1)
                w /= float(np.linalg.norm(w)) + 1e-12
                R_base = axis_angle_to_R(w, math.degrees(math.acos(c_dot)))
            psi_list = [0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0]

        R_body_by_psi = [(psi, axis_angle_to_R(u1, psi) @ R_base) for psi in psi_list]

        if target_pitches_deg is not None:
            tp_user = [float(x) for x in target_pitches_deg]
            if tp_user:
                tp_lo = min(tp_user) - 8.0
                tp_hi = max(tp_user) + 8.0
                inv_target_pitches = tp_user
            else:
                tp_lo, tp_hi = -35.0, 90.0
                inv_target_pitches = [84.0, 72.0, 58.0, 35.0, 15.0, 0.0, -12.0, -25.0, -35.0]
        else:
            tp_lo, tp_hi = -35.0, 90.0
            inv_target_pitches = [84.0, 72.0, 58.0, 35.0, 15.0, 0.0, -12.0, -25.0, -35.0]

        pitches = [float(x) for x in grasp_pitches_deg] if grasp_pitches_deg is not None else [60.0, 75.0, 45.0, 86.0, 28.0, 8.0]
        gp_lo = (min(pitches) - 8.0) if grasp_pitches_deg is not None and pitches else -15.0
        gp_hi = (max(pitches) + 8.0) if grasp_pitches_deg is not None and pitches else 89.5

        if grasp_yaws_deg is not None:
            yaws = [float(x) for x in grasp_yaws_deg]
        else:
            raw_yaws: List[float] = []
            if math.hypot(float(u0[0]), float(u0[1])) > 0.12:
                th0 = math.degrees(math.atan2(float(u0[1]), float(u0[0])))
                for dy_u0 in (0.0, 180.0, 90.0, -90.0):
                    raw_yaws.append(_wrap_deg(th0 + dy_u0))
            raw_yaws.extend([90.0, 0.0, 180.0, 45.0, 135.0, -90.0])
            yaws = []
            for yc in raw_yaws:
                if not any(abs(_wrap_deg(yc - ye)) < 5.0 for ye in yaws):
                    yaws.append(yc)

        rolls = [float(x) for x in grasp_rolls_deg] if grasp_rolls_deg is not None else [0.0, 90.0, -90.0, 180.0]

        obs = self.bridge.latest_obs()
        other = "right" if arm == "left" else "left"
        q_cur = self._read_arm_q(obs, arm)
        q_other = self._read_arm_q(obs, other)
        Tb = self.cal.T_world_base[arm]

        z_sup = float(support_z_m) if support_z_m is not None else float(TABLE_Z)
        loc_sup_z: Optional[float] = z_sup if z_sup > float(TABLE_Z) + 1e-4 else None
        eff_min_tbl_grasp = float(min_table_mm)
        eff_min_tbl_hover = max(-12.0, float(min_table_mm))
        eff_min_tbl_target = min(-18.0, float(min_table_mm))
        target_finger_m = 0.044 if check_release_open else 0.010

        def _grasp_open_finger_m(roll_d: float) -> float:
            if pre_open_gap_mm is not None:
                return jaw_gap_mm_to_finger_m(float(pre_open_gap_mm))
            # When wrist roll tilts the jaw opening plane toward vertical (|sin(roll)| > 0.25),
            # check the real pre-close open finger excursion (0.044 m) so the lower finger never dives into the support plane.
            return 0.044 if abs(math.sin(math.radians(float(roll_d)))) > 0.25 else 0.010

        obs_verts: Optional[List[np.ndarray]] = None
        req_obs_mm = 0.0
        if avoid_tracked_objects or use_scene_cloud_obstacles:
            _, obs_verts = self._collect_obstacle_hulls(
                arm,
                ignore_obj_ids=ignore_obj_ids,
                use_scene_cloud=use_scene_cloud_obstacles,
            )
            req_obs_mm = max(0.0, float(obstacle_clearance_m) * 1000.0)

        h_dz = float(hover_dz)
        p_hover = p_g + np.array([0.0, 0.0, h_dz], dtype=np.float64)
        pre_off = (
            np.asarray(target_pre_offset_m, dtype=np.float64).reshape(3)
            if target_pre_offset_m is not None
            else None
        )
        rcm_ax = None
        if rcm_axis_world is not None:
            ra = np.asarray(rcm_axis_world, dtype=np.float64).reshape(3)
            rn = float(np.linalg.norm(ra))
            if rn > 1e-9:
                rcm_ax = ra / rn

        grasp_hover_cache: Dict[Tuple[float, float], Tuple[Optional[Any], Optional[Any]]] = {}
        target_ik0_cache: Dict[Tuple[float, float, float, float, float], Optional[Any]] = {}
        seen_quads: set = set()
        k_keep = max(1, int(top_k))
        out_solutions: List[Dict[str, Any]] = []
        total_raw_candidates = 0
        valid_total = 0

        def _solve_grasp_hover_ik0(gp_d: float, gy_d: float) -> Tuple[Optional[Any], Optional[Any]]:
            gkey = (round(float(gp_d), 1), round(_wrap_deg(gy_d), 1))
            if gkey in grasp_hover_cache:
                return grasp_hover_cache[gkey]
            sg0 = self.kin.solve_ik_tcp(
                arm, p_g, pitch_down_deg=gp_d, yaw_deg=gy_d, roll_deg=0.0,
                q_cur=q_cur, other_arm_q=q_other, min_table_mm=eff_min_tbl_grasp,
                obstacles_verts=obs_verts, min_obstacle_clear_mm=req_obs_mm,
                local_support_z_m=loc_sup_z, local_support_min_mm=eff_min_tbl_grasp,
            )
            if sg0 is None:
                grasp_hover_cache[gkey] = (None, None)
                return (None, None)
            sh0 = self.kin.solve_ik_tcp(
                arm, p_hover, pitch_down_deg=gp_d, yaw_deg=gy_d, roll_deg=0.0,
                q_cur=sg0.q, other_arm_q=q_other, min_table_mm=eff_min_tbl_hover,
                obstacles_verts=obs_verts, min_obstacle_clear_mm=req_obs_mm,
                local_support_z_m=loc_sup_z, local_support_min_mm=eff_min_tbl_hover,
            )
            if sh0 is None:
                grasp_hover_cache[gkey] = (None, None)
                return (None, None)
            grasp_hover_cache[gkey] = (sg0, sh0)
            return (sg0, sh0)

        def _solve_target_ik0(pt_xyz: np.ndarray, tp_d: float, ty_d: float, q_seed: np.ndarray, min_tbl: float) -> Optional[Any]:
            key = (
                round(float(pt_xyz[0]), 4),
                round(float(pt_xyz[1]), 4),
                round(float(pt_xyz[2]), 4),
                round(float(tp_d), 1),
                round(_wrap_deg(ty_d), 1),
            )
            if key in target_ik0_cache:
                return target_ik0_cache[key]
            s0 = self.kin.solve_ik_tcp(
                arm, pt_xyz, pitch_down_deg=tp_d, yaw_deg=ty_d, roll_deg=0.0,
                q_cur=q_seed, other_arm_q=q_other, min_table_mm=min_tbl,
                obstacles_verts=obs_verts, min_obstacle_clear_mm=req_obs_mm,
                finger_m=target_finger_m,
            )
            target_ik0_cache[key] = s0
            return s0

        def _solve_target_with_j6_roll(
            pt_xyz: np.ndarray,
            tp_d: float,
            ty_d: float,
            tr_d: float,
            q_seed: np.ndarray,
            min_tbl: float,
        ) -> Optional[Any]:
            s0 = _solve_target_ik0(pt_xyz, tp_d, ty_d, q_seed, min_tbl)
            if s0 is None:
                return None
            q6_r = float(s0.q[5]) + math.radians(tr_d)
            opts = [
                v for v in (q6_r, q6_r - 2.0 * math.pi, q6_r + 2.0 * math.pi)
                if float(SAFE_LO[5]) <= v <= float(SAFE_HI[5])
            ]
            if not opts:
                return None
            q6_sel = min(opts, key=lambda v: abs(v - float(q_seed[5])))
            qt = s0.q.copy()
            qt[5] = q6_sel
            t_clr = self.kin.min_table_clearance_mm(arm, qt, finger_m=target_finger_m)
            if t_clr < min_tbl:
                return None
            if obs_verts and req_obs_mm > 0.0:
                d_o, _, _ = self.kin.arm_obstacles_clearance_mm(arm, qt, obs_verts, finger_m=target_finger_m)
                if d_o < req_obs_mm:
                    return None
            return type(s0)(q=qt, pos_err_mm=s0.pos_err_mm, ori_err_deg=s0.ori_err_deg, table_clear_mm=t_clr)

        def _build_candidate_record(
            gp: float,
            gy: float,
            gr_eff: float,
            q_g: np.ndarray,
            q_h: np.ndarray,
            sol_g0: Any,
            R_fg: np.ndarray,
            jaw_dot: float,
            psi: float,
            R_ft: np.ndarray,
            tp: float,
            ty: float,
            tr: float,
            p_tcp_t: np.ndarray,
            sol_t: Any,
        ) -> Tuple[float, Dict[str, Any]]:
            r_local = R_fg.T @ d_ref0
            m_g = float(np.min(np.minimum(q_g - SAFE_LO, SAFE_HI - q_g)))
            m_t = float(np.min(np.minimum(sol_t.q - SAFE_LO, SAFE_HI - sol_t.q)))
            min_margin = min(m_g, m_t)
            excursion = float(np.linalg.norm(q_g - q_cur) + np.linalg.norm(sol_t.q - q_h))
            u_achieved = R_ft @ (R_fg.T @ u0)
            axis_err_deg = math.degrees(math.acos(float(np.clip(np.dot(u_achieved, u1), -1.0, 1.0))))
            cost = (
                excursion
                - 1.25 * min(0.50, min_margin)
                + 0.35 * jaw_dot
                + 0.05 * (sol_g0.pos_err_mm + sol_t.pos_err_mm)
                + 0.08 * (abs(_wrap_deg(gr_eff)) / 90.0)
                + (0.12 if gp < 18.0 else 0.0)
            )
            return (
                cost,
                {
                    "arm": arm,
                    "grasp_xyz_m": [round(float(x), 4) for x in p_g],
                    "lift_before_orient_xyz_m": [round(float(p_g[0]), 4), round(float(p_g[1]), 4), round(float(p_g[2] + h_dz), 4)],
                    "grasp_pitch_deg": round(float(gp), 2),
                    "grasp_yaw_deg": round(float(_wrap_deg(gy)), 2),
                    "grasp_roll_deg": round(float(gr_eff), 2),
                    "target_ref_xyz_m": [round(float(x), 4) for x in p_t],
                    "target_tcp_xyz_m": [round(float(x), 4) for x in p_tcp_t],
                    "target_pre_tcp_xyz_m": None,
                    "target_pitch_deg": round(float(tp), 2),
                    "target_yaw_deg": round(float(_wrap_deg(ty)), 2),
                    "target_roll_deg": round(float(_wrap_deg(tr)), 2),
                    "goal_spin_psi_deg": round(float(psi), 2),
                    "ref_offset_local_m": [round(float(x), 5) for x in r_local],
                    "jaw_axis_dot": round(float(jaw_dot), 3),
                    "min_joint_margin_deg": round(math.degrees(min_margin), 1),
                    "joint_excursion_rad": round(float(excursion), 3),
                    "axis_align_err_deg": round(float(axis_err_deg), 4),
                    "_R_ft": R_ft,
                    "_r_local": r_local,
                    "_q_h": q_h,
                    "_q_t": sol_t.q,
                    "_min_margin": min_margin,
                },
            )

        def _finalize_batch(batch: List[Tuple[float, Dict[str, Any]]]) -> None:
            nonlocal valid_total, total_raw_candidates
            total_raw_candidates += len(batch)
            batch.sort(key=lambda x: x[0])
            for _, cand in batch:
                if len(out_solutions) >= k_keep:
                    break
                R_ft_c = cand.pop("_R_ft")
                r_loc_c = cand.pop("_r_local")
                q_h_c = cand.pop("_q_h")
                q_t_c = cand.pop("_q_t")
                min_m_c = cand.pop("_min_margin")
                tp_c, ty_c, tr_c = cand["target_pitch_deg"], cand["target_yaw_deg"], cand["target_roll_deg"]
                p_tcp_c = np.asarray(cand["target_tcp_xyz_m"], dtype=np.float64)

                if pre_off is not None:
                    p_pre_t = p_tcp_c + pre_off
                    if float(p_pre_t[2]) < TABLE_Z + 0.004:
                        continue
                    sol_pre = _solve_target_with_j6_roll(p_pre_t, tp_c, ty_c, tr_c, q_h_c, -16.0)
                    if sol_pre is None:
                        continue
                    cand["target_pre_tcp_xyz_m"] = [round(float(x), 4) for x in p_pre_t]

                if rcm_tilt_deg is not None and abs(float(rcm_tilt_deg)) > 1e-3:
                    rcm_ok = True
                    q_prev_arc = q_t_c
                    for k_arc in range(1, 5):
                        ang_k = (k_arc / 4.0) * float(rcm_tilt_deg)
                        if rcm_ax is not None:
                            R_fk = axis_angle_to_R(rcm_ax, ang_k) @ R_ft_c
                            pk, yk, rk = flange_R_to_pyr_deg(R_fk, default_yaw_deg=ty_c)
                        else:
                            pk, yk, rk = tp_c, ty_c, tr_c + ang_k
                            _, R_fk = build_work_flange_pose(p_t, pitch_down_deg=pk, yaw_deg=yk, roll_deg=rk)
                        pt_k = p_t - (R_fk @ r_loc_c)
                        if float(pt_k[2]) < TABLE_Z + 0.004:
                            rcm_ok = False
                            break
                        sol_arc = _solve_target_with_j6_roll(pt_k, pk, yk, rk, q_prev_arc, -16.0)
                        if sol_arc is None or float(np.max(np.abs(sol_arc.q - q_prev_arc))) > 0.90:
                            rcm_ok = False
                            break
                        q_prev_arc = sol_arc.q
                        m_arc = float(np.min(np.minimum(sol_arc.q - SAFE_LO, SAFE_HI - sol_arc.q)))
                        min_m_c = min(min_m_c, m_arc)
                    if not rcm_ok:
                        continue
                    cand["min_joint_margin_deg"] = round(math.degrees(min_m_c), 1)
                    n_rcm = max(6, int(math.ceil(abs(float(rcm_tilt_deg)) / 12.0)))
                    rcm_wps = []
                    for k_w in range(0, n_rcm + 1):
                        ang_w = (k_w / float(n_rcm)) * float(rcm_tilt_deg)
                        if rcm_ax is not None:
                            R_fw = axis_angle_to_R(rcm_ax, ang_w) @ R_ft_c
                            pw, yw, rw = flange_R_to_pyr_deg(R_fw, default_yaw_deg=ty_c)
                        else:
                            pw, yw, rw = tp_c, ty_c, tr_c + ang_w
                            _, R_fw = build_work_flange_pose(p_t, pitch_down_deg=pw, yaw_deg=yw, roll_deg=rw)
                        pt_w = p_t - (R_fw @ r_loc_c)
                        rcm_wps.append(([round(float(v), 5) for v in pt_w], round(float(pw), 2), round(float(yw), 2), round(float(rw), 2)))
                    cand["rcm_waypoints"] = rcm_wps
                else:
                    cand["rcm_waypoints"] = None

                valid_total += 1
                out_solutions.append(cand)

        # Pass A: Forward SE(3) coupled search (grasp -> target) across target pitch domain [tp_lo, tp_hi]
        pass_a_candidates: List[Tuple[float, Dict[str, Any]]] = []
        for gp in pitches:
            for gy in yaws:
                sol_g0, sol_h0 = _solve_grasp_hover_ik0(gp, gy)
                if sol_g0 is None or sol_h0 is None:
                    continue

                for gr in rolls:
                    _, R_fg = build_work_flange_pose(p_g, pitch_down_deg=gp, yaw_deg=gy, roll_deg=gr)
                    gf_m_est = _grasp_open_finger_m(gr)
                    if float(p_g[2]) - (0.012 + gf_m_est) * abs(float(R_fg[2, 1])) < z_sup + 0.001 * float(min_table_mm) - 0.004:
                        continue
                    jaw_dot = abs(float(np.dot(R_fg[:, 1], u0)))
                    if max_jaw_axis_dot is not None and jaw_dot > float(max_jaw_axis_dot) + 1e-3:
                        continue

                    # Exact J6 roll shift: Roll = +gr <=> dq6 = +radians(gr) (mod 2*pi inside SAFE_LO/SAFE_HI)
                    q6_raw = float(sol_g0.q[5]) + math.radians(gr)
                    q6_opts = [
                        v for v in (q6_raw, q6_raw - 2.0 * math.pi, q6_raw + 2.0 * math.pi)
                        if float(SAFE_LO[5]) <= v <= float(SAFE_HI[5])
                    ]
                    if not q6_opts:
                        continue
                    q6_best = min(q6_opts, key=lambda v: abs(v - float(q_cur[5])))
                    dq6_shift = q6_best - float(sol_g0.q[5])
                    q6_h = float(sol_h0.q[5]) + dq6_shift
                    if not (float(SAFE_LO[5]) <= q6_h <= float(SAFE_HI[5])):
                        continue

                    q_g = sol_g0.q.copy()
                    q_g[5] = q6_best
                    q_h = sol_h0.q.copy()
                    q_h[5] = q6_h
                    gr_eff = math.degrees(dq6_shift)
                    gf_m = _grasp_open_finger_m(gr_eff)

                    if self.kin.min_table_clearance_mm(arm, q_g, finger_m=gf_m) < eff_min_tbl_grasp:
                        continue
                    if loc_sup_z is not None and (
                        self.kin.min_table_clearance_mm(arm, q_g, finger_m=gf_m, support_z_m=loc_sup_z, distal_only=True)
                        < eff_min_tbl_grasp
                    ):
                        continue
                    if obs_verts and req_obs_mm > 0.0:
                        d_obs, _, _ = self.kin.arm_obstacles_clearance_mm(arm, q_g, obs_verts, finger_m=gf_m)
                        if d_obs < req_obs_mm:
                            continue

                    for psi, R_body in R_body_by_psi:
                        qkey = (round(float(gp), 1), round(_wrap_deg(gy), 1), round(_wrap_deg(gr_eff), 1), round(float(psi), 1))
                        if qkey in seen_quads:
                            continue
                        R_ft = R_body @ R_fg
                        tp, ty, tr = flange_R_to_pyr_deg(R_ft, default_yaw_deg=gy)
                        if tp < tp_lo or tp > tp_hi:
                            continue
                        p_tcp_t = p_t - (R_body @ d_ref0)
                        if float(p_tcp_t[2]) < TABLE_Z + 0.004:
                            continue

                        sol_t = _solve_target_with_j6_roll(p_tcp_t, tp, ty, tr, q_h, eff_min_tbl_target)
                        if sol_t is None:
                            continue

                        seen_quads.add(qkey)
                        pass_a_candidates.append(
                            _build_candidate_record(
                                gp, gy, gr_eff, q_g, q_h, sol_g0, R_fg, jaw_dot, psi, R_ft, tp, ty, tr, p_tcp_t, sol_t
                            )
                        )

        _finalize_batch(pass_a_candidates)

        # Pass B: Closed-form `atan2` target-roll inverse analytical branch (target -> grasp)
        # Covers negative/horizontal target pitches [-35, +90] deg (or explicit `target_pitches_deg`) and
        # cross-midline/far-reach target azimuths where forward discrete grasp grids fail target IK.
        if len(out_solutions) < k_keep:
            ty_aim = math.degrees(math.atan2(float(p_t[1] - Tb[1, 3]), float(p_t[0] - Tb[0, 3])))
            inv_target_yaws = [_wrap_deg(ty_aim + dy) for dy in (0.0, -22.0, 22.0, -45.0, 45.0)]
            pass_b_candidates: List[Tuple[float, Dict[str, Any]]] = []

            for tp_inv in inv_target_pitches:
                if tp_inv < -45.0 or tp_inv > 90.0:
                    continue
                for ty_inv in inv_target_yaws:
                    _, R_ft0 = build_work_flange_pose(p_t, pitch_down_deg=tp_inv, yaw_deg=ty_inv, roll_deg=0.0)
                    y0_u1 = float(np.dot(R_ft0[:, 1], u1))
                    z0_u1 = float(np.dot(R_ft0[:, 2], u1))
                    if math.hypot(y0_u1, z0_u1) > 1e-6:
                        # Exact closed-form jaw-orthogonality solution: <Y(tr), u1> = cos(tr)<Y0,u1> + sin(tr)<Z0,u1> = 0
                        tr_opt = math.degrees(math.atan2(-y0_u1, z0_u1))
                        raw_trs = [tr_opt, _wrap_deg(tr_opt + 180.0)]
                        if max_jaw_axis_dot is None or float(max_jaw_axis_dot) >= 0.95:
                            raw_trs.extend([0.0, 90.0, -90.0])
                    else:
                        raw_trs = [0.0, 90.0, -90.0, 180.0]

                    tr_candidates: List[float] = []
                    for tr_c in raw_trs:
                        if not any(abs(_wrap_deg(tr_c - te)) < 5.0 for te in tr_candidates):
                            tr_candidates.append(_wrap_deg(tr_c))

                    for psi, R_body in R_body_by_psi:
                        p_tcp_t = p_t - (R_body @ d_ref0)
                        if float(p_tcp_t[2]) < TABLE_Z + 0.004:
                            continue

                        # Filter pure-SO(3) algebraic constraints (0.003 ms) BEFORE running 10-seed solve_ik_tcp
                        valid_tr_specs: List[Tuple[float, np.ndarray, np.ndarray, float, float, float, float, Tuple[float, float, float, float]]] = []
                        for tr_inv in tr_candidates:
                            _, R_ft = build_work_flange_pose(p_tcp_t, pitch_down_deg=tp_inv, yaw_deg=ty_inv, roll_deg=tr_inv)
                            R_fg = R_body.T @ R_ft
                            gp, gy, gr = flange_R_to_pyr_deg(R_fg, default_yaw_deg=ty_inv)
                            if gp < gp_lo or gp > gp_hi:
                                continue
                            if grasp_rolls_deg is not None and rolls and not any(abs(_wrap_deg(gr - ra)) <= 12.0 for ra in rolls):
                                continue
                            if grasp_yaws_deg is not None and yaws and not any(abs(_wrap_deg(gy - ya)) <= 12.0 for ya in yaws):
                                continue
                            gf_m_inv = _grasp_open_finger_m(gr)
                            if float(p_g[2]) - (0.012 + gf_m_inv) * abs(float(R_fg[2, 1])) < z_sup + 0.001 * float(min_table_mm) - 0.004:
                                continue
                            jaw_dot = abs(float(np.dot(R_fg[:, 1], u0)))
                            if max_jaw_axis_dot is not None and jaw_dot > float(max_jaw_axis_dot) + 1e-3:
                                continue
                            qkey = (round(float(gp), 1), round(_wrap_deg(gy), 1), round(_wrap_deg(gr), 1), round(float(psi), 1))
                            if qkey in seen_quads:
                                continue
                            valid_tr_specs.append((tr_inv, R_ft, R_fg, gp, gy, gr, jaw_dot, qkey))

                        if not valid_tr_specs:
                            continue
                        if _solve_target_ik0(p_tcp_t, tp_inv, ty_inv, q_cur, eff_min_tbl_target) is None:
                            continue

                        for tr_inv, R_ft, R_fg, gp, gy, gr, jaw_dot, qkey in valid_tr_specs:
                            if qkey in seen_quads:
                                continue
                            sol_g0, sol_h0 = _solve_grasp_hover_ik0(gp, gy)
                            if sol_g0 is None or sol_h0 is None:
                                continue

                            q6_raw = float(sol_g0.q[5]) + math.radians(gr)
                            q6_opts = [
                                v for v in (q6_raw, q6_raw - 2.0 * math.pi, q6_raw + 2.0 * math.pi)
                                if float(SAFE_LO[5]) <= v <= float(SAFE_HI[5])
                            ]
                            if not q6_opts:
                                continue
                            q6_best = min(q6_opts, key=lambda v: abs(v - float(q_cur[5])))
                            dq6_shift = q6_best - float(sol_g0.q[5])
                            q6_h = float(sol_h0.q[5]) + dq6_shift
                            if not (float(SAFE_LO[5]) <= q6_h <= float(SAFE_HI[5])):
                                continue

                            q_g = sol_g0.q.copy()
                            q_g[5] = q6_best
                            q_h = sol_h0.q.copy()
                            q_h[5] = q6_h
                            gr_eff = math.degrees(dq6_shift)
                            gf_m = _grasp_open_finger_m(gr_eff)

                            if self.kin.min_table_clearance_mm(arm, q_g, finger_m=gf_m) < eff_min_tbl_grasp:
                                continue
                            if loc_sup_z is not None and (
                                self.kin.min_table_clearance_mm(arm, q_g, finger_m=gf_m, support_z_m=loc_sup_z, distal_only=True)
                                < eff_min_tbl_grasp
                            ):
                                continue
                            if obs_verts and req_obs_mm > 0.0:
                                d_obs, _, _ = self.kin.arm_obstacles_clearance_mm(arm, q_g, obs_verts, finger_m=gf_m)
                                if d_obs < req_obs_mm:
                                    continue

                            sol_t = _solve_target_with_j6_roll(p_tcp_t, tp_inv, ty_inv, tr_inv, q_h, eff_min_tbl_target)
                            if sol_t is None:
                                continue

                            seen_quads.add(qkey)
                            pass_b_candidates.append(
                                _build_candidate_record(
                                    gp, gy, gr_eff, q_g, q_h, sol_g0, R_fg, jaw_dot, psi, R_ft, tp_inv, ty_inv, tr_inv, p_tcp_t, sol_t
                                )
                            )

                if len(pass_b_candidates) >= max(8, 2 * k_keep):
                    _finalize_batch(pass_b_candidates)
                    pass_b_candidates = []
                    if len(out_solutions) >= k_keep:
                        break

            if pass_b_candidates:
                _finalize_batch(pass_b_candidates)

        # Which stage limits the search: reaching the grasp, reaching the target, or linking the two.
        n_g_ok = sum(1 for v in grasp_hover_cache.values() if v[0] is not None)
        n_t_ok = sum(1 for v in target_ik0_cache.values() if v is not None)
        stage_info = {
            "grasp_poses_tried": len(grasp_hover_cache),
            "grasp_poses_reachable": n_g_ok,
            "target_poses_tried": len(target_ik0_cache),
            "target_poses_reachable": n_t_ok,
        }
        err_msg: Optional[str] = None
        if not out_solutions:
            if n_g_ok == 0:
                stage_info["limiting_stage"] = "GRASP_UNREACHABLE"
                why = "this arm reaches the grasp point (and its hover) at none of the tested wrist orientations"
            elif n_t_ok == 0:
                stage_info["limiting_stage"] = "TARGET_UNREACHABLE"
                why = "the grasp is reachable but this arm reaches the target point at none of the tested wrist orientations"
            else:
                stage_info["limiting_stage"] = "NO_COMPATIBLE_PAIR"
                why = (
                    "grasp and target are each reachable, but no reachable grasp orientation maps onto a reachable "
                    "target orientation for the requested body-axis change (or the pairs fail table/collision clearance)"
                )
            err_msg = f"No coupled grasp-and-orient IK pair found: {why}"
        return {
            "ok": len(out_solutions) > 0,
            "count": len(out_solutions),
            "total_feasible": max(valid_total, total_raw_candidates) if out_solutions else 0,
            "best": out_solutions[0] if out_solutions else None,
            "solutions": out_solutions,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stage_feasibility": stage_info,
            "error": err_msg,
        }

    # -----------------------------------------------------------------------
    # Generic Pose Move & Bimanual Synchronized Move
    # -----------------------------------------------------------------------

    @staticmethod
    def _resolve_motion_speed(
        speed: str,
        guard_contact: bool = False,
        allow_strike: bool = True,
    ) -> float:
        s_key = str(speed or "").strip().lower()
        vel_map = {
            "transit": MotionRegime.EMPTY_TRANSIT_HOME,
            "fast": MotionRegime.EMPTY_TRANSIT_HOME,
            "loaded": MotionRegime.LOADED_CLOSED_RIGID,
            "medium": MotionRegime.LOADED_CLOSED_RIGID,
            "open_container": MotionRegime.OPEN_CONTAINER_CARRY,
            "careful_carry": MotionRegime.OPEN_CONTAINER_CARRY,
            "approach": MotionRegime.GUARDED_APPROACH,
            "careful": MotionRegime.GUARDED_APPROACH,
            "spiral": MotionRegime.SPIRAL_CONTACT_DESCENT,
            "fine": MotionRegime.SPIRAL_CONTACT_DESCENT,
            "slow": MotionRegime.SPIRAL_CONTACT_DESCENT,
        }
        if allow_strike:
            vel_map["strike"] = MotionRegime.STRIKE_IMPULSE
        if s_key not in vel_map:
            valid = sorted(vel_map.keys())
            raise ValueError(f"Unknown speed regime {speed!r}; valid speeds: {valid}")
        vmax = float(vel_map[s_key])
        if guard_contact and s_key != "strike":
            vmax = min(vmax, float(MotionRegime.GUARDED_APPROACH))
        return vmax

    def plan(self, actions, include_paths=False, show=False):
        """Compile a static chain from current q, aperture and payload without moving.

        Each entry is a dict with skill (move_to, follow_path, pick, place, grasp or
        open_gripper for an empty hand) and its
        named arguments. Inspect each prediction and the first blocking sample.
        show projects compiled paths on current RGB and a front view of the map.
        Jaw convergence, slip, contact, moving objects and future sensing are
        not simulated. Unknown payloads are reported explicitly.
        """
        from .overlay_renderer import plan_preview

        if not isinstance(actions, (list, tuple)) or not actions:
            return dict(ok=False, steps=0, reason="EMPTY_PLAN")
        state = motion.State.observe(self)
        report = dict(
            ok=True,
            steps=0,
            dry_run=True,
            at_step=self.bridge.step_count,
            estimated_steps=0,
            stages=[],
            initial=state.brief(self),
            actions=actions,
            closure_coverage="none, motion alone cannot verify a future grasp",
        )
        segments = []
        for index, item in enumerate(actions):
            try:
                p = dict(item)
                skill = p.pop("skill", None)
                if skill not in (
                    "pick",
                    "place",
                    "move_to",
                    "follow_path",
                    "grasp",
                    "open_gripper",
                ):
                    raise motion.Infeasible("UNSUPPORTED_PLAN_SKILL")
                args = inspect.signature(getattr(self, skill)).bind(**p)
                args.apply_defaults()
                params = dict(args.arguments)
                if (
                    params.get("target_vel_m_per_step") is not None
                    and np.linalg.norm(params["target_vel_m_per_step"]) > 1e-8
                ):
                    raise motion.Infeasible("MOVING_TARGET_REQUIRES_LIVE_INTERCEPT")
                if skill in ("grasp", "open_gripper"):
                    params.pop("dry_run", None)
                    if skill == "grasp":
                        state, summary = grasp.compile_grasp(self, state, **params)
                        report["closure_coverage"] = (
                            "solid geometry, capture needs observation"
                        )
                    else:
                        arm = params["arm"]
                        if (
                            arm not in state.q
                            or state.held[arm]
                            or arm in state.tentative
                        ):
                            raise motion.Infeasible("PREOPEN_REQUIRES_EMPTY_HAND")
                        width = params["target_gap_mm"]
                        width = GRIPPER_MAX_OPEN_MM if width is None else float(width)
                        if not 0.82 <= width <= GRIPPER_MAX_OPEN_MM:
                            raise motion.Infeasible("INVALID_OPENING")
                        state = state.grip(arm, width)
                        summary = dict(
                            ok=True,
                            arm=arm,
                            opening_mm=width,
                            estimated_steps=max(
                                ACTUATOR_GRIP_SETTLE_STEPS, int(params["steps"])
                            ),
                            path_id=motion.digest([width]),
                            sweep_checked=False,
                        )
                    report["stages"].append(
                        dict(skill=skill, after=state.brief(self), **summary)
                    )
                    report["estimated_steps"] += summary["estimated_steps"]
                    continue
                if skill == "pick":
                    report["closure_coverage"] = (
                        "pick, inspect outline and width estimates"
                    )
                    cmd, closure, _, yaw = self._forecast_pick(state, params)
                    state = cmd.state
                elif skill == "follow_path":
                    if params["gripper"] is not None:
                        raise motion.Infeasible("EXPLICIT_GRIP_REQUIRES_SINGLE_PREVIEW")
                    poses = self._normalize_pose_waypoints(params["waypoints"])
                    cmd = self._forecast_follow(state, poses, params)
                    state = state.after(cmd.arm, cmd.path[-1])
                    yaw = poses[-1][2]
                else:
                    cmd, state = motion.forecast(self, state, skill, params)
                    yaw = params["yaw_deg"]
                summary = cmd.summary(include_paths)
                summary["used_yaw_deg"] = yaw
                if skill == "pick":
                    summary["closure"] = closure
                if isinstance(cmd, motion.Transfer):
                    segments.extend(
                        m for m in (cmd.transit, cmd.descent, cmd.retreat) if m
                    )
                else:
                    segments.append(cmd)
                report["stages"].append(
                    dict(skill=skill, after=state.brief(self), **summary)
                )
                report["estimated_steps"] += summary["estimated_steps"]
            except motion.Infeasible as exc:
                report.update(exc.receipt, failed_index=index)
                break
            except (TypeError, ValueError, KeyError) as exc:
                report.update(ok=False, failed_index=index, reason=str(exc))
                break
        report["final"] = state.brief(self)
        report["conditional_on"] = (
            "static geometry, successful captures and rigid holds"
        )
        import hashlib

        trajectory = motion.digest([q for cmd in segments for q in cmd.path])
        changes = [
            (i, s["arm"], s["path_id"])
            for i, s in enumerate(report["stages"])
            if s["skill"] in ("open_gripper", "grasp")
        ]
        report["path_id"] = (
            hashlib.sha256((trajectory + repr(changes)).encode()).hexdigest()[:16]
            if changes
            else trajectory
        )
        if show:
            self.show_image(
                plan_preview(self, segments, report.get("first_conflict")),
                label="preview",
            )
        return report

    def execute_plan(self, plan):
        """Require an unchanged starting plan, recheck after every physical action, stop on unexpected contact."""
        start = self.bridge.step_count
        if not plan.get("ok") or plan.get("at_step") != start:
            return dict(ok=False, reason="STALE_OR_BLOCKED_PLAN", steps=0)
        checked = self.plan(plan["actions"])
        if not checked["ok"]:
            return checked
        if checked["path_id"] != plan.get("path_id"):
            return dict(
                ok=False, reason="PATH_CHANGED", steps=0, new_path_id=checked["path_id"]
            )
        results = []
        for item, stage in zip(checked["actions"], checked["stages"]):
            params = dict(item)
            skill = params.pop("skill")
            if skill != "open_gripper":
                params["dry_run"] = False
            if results and skill not in ("grasp", "open_gripper"):
                refreshed = self.plan([item])
                if not refreshed["ok"]:
                    return dict(
                        ok=False,
                        reason="OBSERVATION_BLOCKS_PLAN",
                        recheck=refreshed,
                        completed=len(results),
                        steps=self.bridge.step_count - start,
                        results=results,
                    )
                current = refreshed["stages"][0]

                def entry(stage):
                    return stage.get("segments", {}).get("transit", stage)

                new_path, old_path = entry(current)["path"], entry(stage)["path"]
                if (
                    old_path["mode"] != new_path["mode"]
                    or old_path["via_m"] != new_path["via_m"]
                    or abs(current["used_pitch_deg"] - stage["used_pitch_deg"]) > 0.01
                    or abs(current["used_yaw_deg"] - stage["used_yaw_deg"]) > 0.01
                ):
                    return dict(
                        ok=False,
                        reason="ROUTE_CHANGED",
                        recheck=refreshed,
                        completed=len(results),
                        steps=self.bridge.step_count - start,
                        results=results,
                    )
            value = getattr(self, skill)(**params)
            if skill == "open_gripper":
                gap = value[stage["arm"] + "_jaw_mm"]
                value.update(
                    ok=abs(gap - stage["opening_mm"]) < 2.0, path_id=stage["path_id"]
                )
            results.append(value)
            if skill == "grasp" and len(results) < len(checked["stages"]):
                return dict(
                    ok=False,
                    reason="VERIFY_CAPTURE_BEFORE_CARRY"
                    if value.get("ok")
                    else value.get("reason"),
                    steps=self.bridge.step_count - start,
                    results=results,
                )
            planned = stage["segments"]["transit"] if "segments" in stage else stage
            value["matches_planned_entry"] = planned["path_id"] == value.get(
                "transit_path_id", value.get("path_id")
            )
            contact = value.get("descend") or value
            if (
                not value.get("ok")
                or contact.get("in_hand_slip_detected")
                or contact.get("stalled")
                or value.get("rot_exceeded")
                or value.get("reached") is False
            ):
                return dict(
                    ok=False,
                    reason="OBSERVATION_CHANGED_PLAN",
                    completed=len(results) - 1,
                    steps=self.bridge.step_count - start,
                    results=results,
                )
        return dict(
            ok=True,
            completed=len(results),
            steps=self.bridge.step_count - start,
            results=results,
        )

    def _stream_motion(
        self,
        cmd,
        *,
        guard=False,
        tau=2.2,
        strict=False,
        abort_on_drop=False,
        guard_slip=False,
        strike=False,
        name="move_to",
        yield_on_load=False,
    ):
        start = self.bridge.step_count
        try:
            cmd.validate(self)
        except motion.Infeasible as exc:
            return exc.receipt
        result = self._execute_arm_trajectory(
            cmd.arm,
            cmd.path[-1],
            ramp_steps=0,
            precision_path=cmd.path,
            yield_on_load=yield_on_load,
            guard_contact=guard,
            tau0_mm=tau,
            guard_in_hand_slip=guard_slip,
            abort_on_drop=abort_on_drop,
            lag_abort_mm=None if strike else OBSTRUCTION_LAG_MM,
        )
        result.update(
            used_pitch_deg=cmd.pitch,
            steps=self.bridge.step_count - start,
            path_id=motion.digest(cmd.path),
            nominal_steps=len(cmd.path),
            path=cmd.route,
            checks=cmd.checks,
        )
        if cmd.route["via_m"]:
            result["scene_route"] = cmd.route
        verdict = self._apply_reach_verdict(result, guard, strike, strict, top_level=True)
        if result.get("stall_reason") == "CHECK_PINCH":
            result.update(ok=False, reason="CHECK_PINCH", contact_detected=False)
            verdict = "CHECK_PINCH"
        if result.get("payload_dropped") or (guard_slip and result.get("in_hand_slip_detected")):
            result.update(ok=False, reason=result.get("stall_reason") or "PAYLOAD_CHANGED")
        if self._action_log_depth == 0:
            xyz = self.cal.get_tcp_T_world(cmd.arm, cmd.path[-1])[:3, 3].round(4).tolist()
            self._record_metric(
                start,
                f"{name}(arm={cmd.arm}, xyz={xyz}, pitch={cmd.pitch:.1f})",
                f"{cmd.route['mode']} move, {len(cmd.path)} planned steps",
                f"{result['steps']} steps, residual {result['residual_norm_mm']} mm, "
                f"guard_triggered={result.get('guard_triggered')}, object motion unverified, route={cmd.route['via_m']}",
                result["tcp_err_mm"],
                result["peak_lag_mm"],
                verdict,
            )
        return result

    @_acting_primitive
    def move_to(
        self,
        arm: str,
        target_xyz: Sequence[float],
        pitch_down_deg: float = 60.0,
        yaw_deg: float = 90.0,
        roll_deg: float = 0.0,
        speed: str = "transit",
        guard_contact: bool = False,
        min_table_mm: float = -12.0,
        avoid_tracked_objects: Optional[bool] = None,
        obstacle_clearance_m: float = 0.008,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        dry_run: bool = False,
        use_scene_cloud_obstacles: Optional[bool] = None,
        via_xyz: Optional[Sequence[Any]] = None,
        strict_reach: bool = False,
        tau0_mm: float = 2.2,
        abort_on_drop: bool = True,
        guard_in_hand_slip: bool = True,
        route_over_scene: Optional[bool] = None,
        cartesian: Optional[bool] = None,
        allow_pitch_relax: bool = False,
        include_path: bool = False,
    ) -> Dict[str, Any]:
        """Compile and check the exact command stream. Free transit checks the measured scene by default.

        cartesian=True requests a strict Cartesian line, False a joint chord. Auto tries
        Cartesian first and discloses any joint fallback and TCP deviation. Guarded or
        contact strokes only check robot geometry unless scene checks are requested.
        """
        try:
            cmd, _ = motion.forecast(self, motion.State.observe(self), "move_to", locals())
        except motion.Infeasible as exc:
            return exc.receipt
        if dry_run:
            return cmd.summary(include_path)
        return self._stream_motion(
            cmd,
            guard=guard_contact,
            tau=tau0_mm,
            strict=strict_reach,
            abort_on_drop=abort_on_drop,
            guard_slip=guard_in_hand_slip,
            strike=speed == "strike",
        )

    @staticmethod
    def _parse_gripper_spec(spec: Any, default_val: float) -> Optional[float]:
        if spec is None:
            return None
        if isinstance(spec, str):
            s = spec.strip().lower()
            if s in ("open", "release", "full_open"):
                return 1.0
            if s in ("close", "closed", "grip"):
                return 0.0
        return float(np.clip(float(spec), 0.0, 1.0))

    @staticmethod
    def _normalize_pose_waypoints(
        waypoints: Sequence[Any],
        default_pyr: Tuple[float, float, float] = (60.0, 90.0, 0.0),
    ) -> List[Tuple[np.ndarray, float, float, float]]:
        """Accept flexible waypoint formats: `([x,y,z], pitch, yaw, roll)`, `([x,y,z], pitch, yaw)`,
        `[x, y, z, pitch, yaw, roll]`, `[x, y, z, pitch, yaw]`, `[x, y, z]`, or `{"xyz": ..., "pitch": ..., "yaw": ..., "roll": ...}`.
        """
        cur_p, cur_y, cur_r = float(default_pyr[0]), float(default_pyr[1]), float(default_pyr[2])
        out: List[Tuple[np.ndarray, float, float, float]] = []
        for idx, wp in enumerate(waypoints):
            if isinstance(wp, dict):
                xyz = np.asarray(wp["xyz"], dtype=np.float64).reshape(3).copy()
                p = float(wp.get("pitch", wp.get("pitch_down_deg", cur_p)))
                y = float(wp.get("yaw", wp.get("yaw_deg", cur_y)))
                r = float(wp.get("roll", wp.get("roll_deg", cur_r)))
            elif (
                isinstance(wp, (list, tuple))
                and 2 <= len(wp) <= 4
                and hasattr(wp[0], "__len__")
                and not isinstance(wp[0], (str, bytes))
                and len(wp[0]) == 3
            ):
                xyz = np.asarray(wp[0], dtype=np.float64).reshape(3).copy()
                p = float(wp[1]) if len(wp) >= 2 else cur_p
                y = float(wp[2]) if len(wp) >= 3 else cur_y
                r = float(wp[3]) if len(wp) >= 4 else cur_r
            else:
                arr = np.asarray(wp, dtype=np.float64).reshape(-1)
                if arr.size == 6:
                    xyz, p, y, r = arr[:3].copy(), float(arr[3]), float(arr[4]), float(arr[5])
                elif arr.size == 5:
                    xyz, p, y, r = arr[:3].copy(), float(arr[3]), float(arr[4]), cur_r
                elif arr.size == 3:
                    xyz, p, y, r = arr[:3].copy(), cur_p, cur_y, cur_r
                else:
                    raise ValueError(f"Unsupported waypoint format at index {idx}: {wp!r}")
            cur_p, cur_y, cur_r = p, y, r
            out.append((xyz, p, y, r))
        return out

    def _planned_grips(self, changes):
        state = motion.State.observe(self)
        targets = {}
        for arm, value in changes.items():
            cmd = self._parse_gripper_spec(value, self._latched_grip[arm])
            if cmd is None or abs(cmd - self._latched_grip[arm]) < 1e-4:
                continue
            gap = cmd_to_unloaded_jaw_gap_mm(cmd)
            targets[arm] = cmd
            if state.held[arm] and gap <= state.gap[arm]:
                continue
            state = state.grip(arm, gap)
        return state, targets

    def _set_grips(self, targets):
        obs = self.latest_obs()
        ql, qr = (self._read_arm_q(obs, arm) for arm in motion.ARMS)
        gl, gr = (targets.get(arm, self._latched_grip[arm]) for arm in motion.ARMS)
        for k in range(ACTUATOR_GRIP_SETTLE_STEPS):
            self._send_step(ql, gl, qr, gr, save_disk=k == ACTUATOR_GRIP_SETTLE_STEPS - 1)
        self.frame_history.mark_scene_changed(self.bridge.step_count)
        for side in targets:
            self._register_grip(side)

    def _forecast_follow(self, state, poses, params):
        if not poses:
            raise motion.Infeasible("EMPTY_PATH")
        goal, *angles = poses[-1]
        guard = params["guard_contact"]
        speed = params["speed"]
        free = not guard and speed != "strike"
        scene = params["use_scene_cloud_obstacles"]
        tracked = params["avoid_tracked_objects"]
        return motion.compile_motion(
            self,
            state,
            params["arm"],
            goal,
            angles,
            vmax=self._resolve_motion_speed(speed, guard_contact=guard),
            via=poses[:-1],
            min_table_mm=params["min_table_mm"],
            cartesian=params["cartesian"],
            allow_relax=params["allow_pitch_relax"],
            max_joint_jump_rad=params["max_joint_jump_rad"],
            margin=params["obstacle_clearance_m"],
            ignore=params["ignore_obj_ids"],
            scene=free if scene is None else scene,
            tracked=free if tracked is None else tracked,
            terminal_contact=guard,
            ramp=0 if speed == "strike" else 2,
        )

    @_acting_primitive
    def follow_path(
        self,
        arm: str,
        waypoints: Sequence[Any],
        gripper: Any = None,
        speed: str = "approach",
        guard_contact: bool = False,
        min_table_mm: float = -16.0,
        avoid_tracked_objects: Optional[bool] = None,
        obstacle_clearance_m: float = 0.008,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        use_scene_cloud_obstacles: Optional[bool] = None,
        allow_pitch_relax: bool = False,
        max_joint_jump_rad: float = 2.4,
        abort_on_drop: bool = True,
        guard_in_hand_slip: bool = True,
        strict_reach: bool = False,
        tau0_mm: float = 2.4,
        dry_run: bool = False,
        *,
        cartesian=None,
        include_path=False,
    ) -> Dict[str, Any]:
        """One stream through ordered poses. No automatic detours.

        The first segment gets the same check as subsequent ones. Set
        cartesian=True to reject joint-space fallback. An explicit gripper
        command is applied at the start only after the trajectory is checked.
        """
        step0 = self.bridge.step_count
        poses = self._normalize_pose_waypoints(waypoints)
        if not poses:
            return dict(ok=False, steps=0, error="Empty path")
        state, grips = self._planned_grips({arm: gripper})
        params = locals().copy()
        goal = poses[-1][0]
        try:
            cmd = self._forecast_follow(state, poses, params)
            if dry_run:
                out = cmd.summary(include_path)
                out["estimated_steps"] += ACTUATOR_GRIP_SETTLE_STEPS if grips else 0
                return dict(out, waypoints=len(poses))
            if grips:
                self._set_grips(grips)
                cmd = self._forecast_follow(motion.State.observe(self), poses, params)
        except motion.Infeasible as exc:
            return dict(exc.receipt, steps=self.bridge.step_count - step0)
        out = self._stream_motion(
            cmd,
            guard=guard_contact,
            tau=tau0_mm,
            strict=strict_reach,
            abort_on_drop=abort_on_drop,
            guard_slip=guard_in_hand_slip,
            strike=speed == "strike",
            name="follow_path",
        )
        if guard_contact:
            for xyz, *_ in poses:
                self.ledger.mark_nearby_possibly_moved(xyz, radius_m=0.04)
        self._last_manip_context = dict(
            kind="follow_path",
            obj_id=self._holding.get(arm),
            target_xyz=goal.tolist(),
            step=self.bridge.step_count,
        )
        return dict(
            out,
            steps=self.bridge.step_count - step0,
            arm=arm,
            waypoints=len(poses),
            max_pitch_relax_deg=cmd.adjusted_deg,
        )

    @_acting_primitive
    def bimanual_follow(
        self,
        left_waypoints,
        right_waypoints,
        left_grip=None,
        right_grip=None,
        speed="loaded",
        guard_contact=False,
        min_dual_clear_mm=3.0,
        min_table_mm=-16.0,
        avoid_tracked_objects=None,
        obstacle_clearance_m=0.008,
        ignore_obj_ids=None,
        *,
        dry_run=False,
        flexible_timing=False,
        allow_pitch_relax=False,
        cartesian=None,
        use_scene_cloud_obstacles=None,
        include_path=False,
        guard_in_hand_slip=True,
    ):
        """Time-synchronized poses. Equal-length paths pair by waypoint by default.

        Known rigid payloads participate in collision checks. Unknown or
        shifted geometry is reported. flexible_timing may change relative
        timing and is only appropriate for independent actions.
        """
        step0 = self.bridge.step_count
        goals = {
            a: [] if path is None else self._normalize_pose_waypoints(path)
            for a, path in zip(motion.ARMS, (left_waypoints, right_waypoints))
        }
        if not any(goals.values()):
            return dict(ok=False, steps=0, error="Empty paths")
        state, grips = self._planned_grips(dict(left=left_grip, right=right_grip))
        vmax = self._resolve_motion_speed(speed, guard_contact=guard_contact, allow_strike=False)

        def compile_path(start):
            return coordination.compile_pair(
                self,
                start,
                goals,
                vmax=vmax,
                min_dual_clear_mm=min_dual_clear_mm,
                flexible_timing=flexible_timing and all(goals.values()),
                min_table_mm=min_table_mm,
                cartesian=cartesian,
                allow_relax=allow_pitch_relax,
                margin=obstacle_clearance_m,
                ignore=ignore_obj_ids,
                terminal_contact=guard_contact,
                scene=not guard_contact
                if use_scene_cloud_obstacles is None
                else use_scene_cloud_obstacles,
                tracked=not guard_contact if avoid_tracked_objects is None else avoid_tracked_objects,
            )

        try:
            commands, report = compile_path(state)
            if dry_run:
                if include_path:
                    report["joint_path"] = np.array(commands)
                return dict(
                    report,
                    ok=True,
                    dry_run=True,
                    steps=0,
                    estimated_steps=len(commands) + (ACTUATOR_GRIP_SETTLE_STEPS if grips else 0),
                )
            if grips:
                self._set_grips(grips)
                state = motion.State.observe(self)
                commands, report = compile_path(state)
        except motion.Infeasible as exc:
            return dict(exc.receipt, steps=self.bridge.step_count - step0)
        traj_L, traj_R = zip(*commands)
        qL_start, qR_start = state.q["left"], state.q["right"]
        min_clear_mm = report["min_dual_clear_mm"]
        norm_L, norm_R = goals.values()
        gL, gR = self._latched_grip["left"], self._latched_grip["right"]
        peak_lag_mm = 0.0
        stalled = False
        obstructed = False
        high_lag_streak = 0
        prev_tcp_L = self.cal.get_tcp_T_world("left", qL_start)[:3, 3]
        prev_tcp_R = self.cal.get_tcp_T_world("right", qR_start)[:3, 3]

        pinch_start = self.bridge.step_count
        uncovered = {}
        shifted = {}
        streak = dict.fromkeys(motion.ARMS, 0)
        for idx, (qL_cmd, qR_cmd) in enumerate(zip(traj_L, traj_R)):
            is_last = idx == len(traj_L) - 1
            obs = self._send_step(qL_cmd, gL, qR_cmd, gR, save_disk=is_last)
            qL_act, qR_act = self._read_arm_q(obs, "left"), self._read_arm_q(obs, "right")
            tcpL_act = self.cal.get_tcp_T_world("left", qL_act)[:3, 3]
            tcpR_act = self.cal.get_tcp_T_world("right", qR_act)[:3, 3]
            lagL = (
                float(np.linalg.norm(self.cal.get_tcp_T_world("left", qL_cmd)[:3, 3] - tcpL_act)) * 1000.0
            )
            lagR = (
                float(np.linalg.norm(self.cal.get_tcp_T_world("right", qR_cmd)[:3, 3] - tcpR_act))
                * 1000.0
            )
            lag_mm = max(lagL, lagR)
            v_max = (
                max(
                    float(np.linalg.norm(tcpL_act - prev_tcp_L)),
                    float(np.linalg.norm(tcpR_act - prev_tcp_R)),
                )
                / DT_STEP
            )
            prev_tcp_L, prev_tcp_R = tcpL_act, tcpR_act
            if lag_mm > peak_lag_mm:
                peak_lag_mm = lag_mm
            for side in motion.ARMS:
                if not state.held[side]:
                    continue
                gap = estimated_jaw_gap_mm(self._read_grip(obs, side), self._latched_grip[side])
                delta = gap - state.gap[side]
                large = abs(delta) >= max(3.2, 0.18 * state.gap[side])
                streak[side] = streak[side] + 1 if large else 0
                if streak[side] >= 2:
                    shifted[side] = round(delta, 2)
                    self._note_in_hand_shift(side, delta)
            uncovered = self._uncovering(pinch_start)
            if (shifted or uncovered) and guard_in_hand_slip:
                stalled = True
                break
            if guard_contact and idx >= 1 and lag_mm >= adaptive_tau_lag_mm(v_max, tau0_mm=2.5):
                stalled = True
                self._send_step(qL_act, gL, qR_act, gR, save_disk=True)
                break
            if lag_mm >= OBSTRUCTION_LAG_MM:
                high_lag_streak += 1
                if high_lag_streak >= OBSTRUCTION_LAG_STEPS:
                    stalled = True
                    obstructed = True
                    self._send_step(qL_act, gL, qR_act, gR, save_disk=True)
                    break
            else:
                high_lag_streak = 0

        fin_L = self.get_tcp_pose("left")["tcp_m"]
        fin_R = self.get_tcp_pose("right")["tcp_m"]
        steps_used = self.bridge.step_count - step0
        # Per-arm residual between where each arm ended and the end of its commanded stream.
        resid_mm: Dict[str, float] = {}
        for _arm_b, _traj_b, _fin_b in (("left", traj_L, fin_L), ("right", traj_R, fin_R)):
            _goal_b = self.cal.get_tcp_T_world(_arm_b, _traj_b[-1])[:3, 3]
            resid_mm[_arm_b] = round(
                float(np.linalg.norm(np.asarray(_fin_b, dtype=np.float64) - _goal_b)) * 1000.0, 2
            )
        worst_resid = max(resid_mm.values())
        reached_bf = bool(not stalled and worst_resid <= REACH_TOL_MM)
        ok_bf = not (
            obstructed
            or (not stalled and worst_resid > REACH_FAIL_MM)
            or (guard_in_hand_slip and (shifted or uncovered))
        )
        tag_bf = (
            "CHECK_PINCH"
            if uncovered
            else "WARN_IN_HAND_SLIP"
            if shifted
            else "WARN_OBSTRUCTED_ABORT"
            if obstructed
            else (
                "GUARDED_CONTACT_STOP"
                if stalled
                else (
                    "WARN_TARGET_NOT_REACHED"
                    if worst_resid > REACH_TOL_MM
                    else (
                        "WARN_HIGH_LAG_OBSTRUCTION"
                        if (not guard_contact and peak_lag_mm >= 18.0)
                        else ("GUARD_NOT_TRIGGERED" if guard_contact else "PASS")
                    )
                )
            )
        )
        if self._action_log_depth == 0 and steps_used > 0:
            self._record_metric(
                step0,
                f"bimanual_follow(L_wps={len(norm_L)}, R_wps={len(norm_R)}, speed={speed})",
                f"Synchronized dual-arm trajectory ({len(traj_L)} steps, GJK_min={min_clear_mm:.1f}mm)",
                f"Completed {steps_used} steps (stalled={stalled}), L={fin_L}, R={fin_R}, "
                f"end_residual_mm L={resid_mm['left']} R={resid_mm['right']}",
                [0.0, 0.0, 0.0],
                peak_lag_mm,
                tag_bf,
            )
        out_bf: Dict[str, Any] = {
            "ok": bool(ok_bf),
            "reached": reached_bf,
            **report,
            "in_hand_slip_detected": bool(shifted),
            "gap_change_mm": shifted,
            "pads_uncovered": uncovered,
            "object_motion_verified": None,
            "steps": steps_used,
            "stalled": stalled,
            "min_dual_clear_mm": round(min_clear_mm, 1),
            "peak_lag_mm": round(peak_lag_mm, 2),
            "left_tcp_m": fin_L,
            "right_tcp_m": fin_R,
            "left_residual_mm": resid_mm["left"],
            "right_residual_mm": resid_mm["right"],
        }
        if not ok_bf:
            out_bf["reason"] = "REMEASURE_SHIFTED_PAYLOAD" if shifted else "OBSTRUCTED_TARGET_NOT_REACHED"
        if uncovered and guard_in_hand_slip:
            out_bf["reason"] = "CHECK_PINCH"
            for arm in uncovered:
                self.pinch_evidence(arm, show=True)
        if guard_contact:
            out_bf["guard_triggered"] = bool(stalled)
            out_bf["contact_detected"] = bool(
                stalled and not obstructed and not shifted and not uncovered
            )
        return out_bf

    @staticmethod
    def _wrap_single_or_seq_target(target_spec: Any) -> Optional[List[Any]]:
        """Normalize a single pose (`[x,y,z]` or `(xyz, pitch, yaw, roll)`) or waypoint list for `bimanual_move`."""
        if target_spec is None:
            return None
        if isinstance(target_spec, dict):
            return [target_spec]
        if (
            isinstance(target_spec, (list, tuple))
            and 2 <= len(target_spec) <= 4
            and hasattr(target_spec[0], "__len__")
            and not isinstance(target_spec[0], (str, bytes))
            and len(target_spec[0]) == 3
            and isinstance(target_spec[1], (int, float, np.number))
        ):
            return [target_spec]
        try:
            arr = np.asarray(target_spec, dtype=np.float64)
            if arr.ndim == 1 and arr.size in (3, 5, 6):
                return [target_spec]
        except Exception:
            pass
        return list(target_spec)

    @_acting_primitive
    def bimanual_move(
        self,
        left_target: Any = None,
        right_target: Any = None,
        left_gripper: Any = None,
        right_gripper: Any = None,
        speed: str = "transit",
        guard_contact: bool = False,
        min_dual_clear_mm: float = 3.0,
        min_table_mm: float = -16.0,
        avoid_tracked_objects: Optional[bool] = None,
        obstacle_clearance_m: float = 0.008,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        *,
        dry_run: bool = False,
        flexible_timing: bool = False,
        allow_pitch_relax: bool = False,
        cartesian=None,
        use_scene_cloud_obstacles=None,
        include_path=False,
        guard_in_hand_slip=True,
    ) -> Dict[str, Any]:
        """Parallel dual-arm single-pose (or multi-pose) move under a shared 25Hz clock with 132-pair GJK collision guard.

        `left_target` / `right_target` each accept `[x, y, z]`, `([x, y, z], pitch, yaw, roll)`,
        `([x, y, z], pitch, yaw)`, `[x, y, z, pitch, yaw, roll]`, or `None` (arm holds current posture).
        """
        l_wps = self._wrap_single_or_seq_target(left_target)
        r_wps = self._wrap_single_or_seq_target(right_target)
        return self.bimanual_follow(
            left_waypoints=l_wps,
            right_waypoints=r_wps,
            left_grip=left_gripper,
            right_grip=right_gripper,
            speed=speed,
            guard_contact=guard_contact,
            min_dual_clear_mm=min_dual_clear_mm,
            min_table_mm=min_table_mm,
            avoid_tracked_objects=avoid_tracked_objects,
            obstacle_clearance_m=obstacle_clearance_m,
            ignore_obj_ids=ignore_obj_ids,
            cartesian=cartesian,
            use_scene_cloud_obstacles=use_scene_cloud_obstacles,
            include_path=include_path,
            guard_in_hand_slip=guard_in_hand_slip,
            dry_run=dry_run,
            flexible_timing=flexible_timing,
            allow_pitch_relax=allow_pitch_relax,
        )

    def solve_pose(
        self,
        target_xyz: Sequence[float],
        arm: str = "auto",
        pitch_down_deg: float = 60.0,
        yaw_deg: float = 90.0,
        roll_deg: float = 0.0,
        pitch_tol_deg: float = 18.0,
        yaw_tol_deg: float = 0.0,
        free_yaw: bool = False,
        antipodal_yaw: bool = True,
        roll_candidates: Sequence[float] = (0.0,),
        min_table_mm: float = -16.0,
        avoid_tracked_objects: bool = False,
        obstacle_clearance_m: float = 0.010,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        dest_xyz: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """0-step constrained pose & arm solver with structured IK diagnostics and automatic handover detection."""
        obs = self.bridge.latest_obs()
        q_map = {"left": self._read_arm_q(obs, "left"), "right": self._read_arm_q(obs, "right")}
        obs_map: Optional[Dict[str, Sequence[np.ndarray]]] = None
        req_obs_mm = 0.0
        if avoid_tracked_objects:
            obs_map = {
                "left": self._collect_obstacle_hulls("left", ignore_obj_ids=ignore_obj_ids)[1],
                "right": self._collect_obstacle_hulls("right", ignore_obj_ids=ignore_obj_ids)[1],
            }
            req_obs_mm = max(0.0, float(obstacle_clearance_m) * 1000.0)

        src_res = self.kin.solve_constrained_pose(
            target_xyz=target_xyz,
            arm=arm,
            pitch_down_deg=pitch_down_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            pitch_tol_deg=pitch_tol_deg,
            yaw_tol_deg=yaw_tol_deg,
            free_yaw=free_yaw,
            antipodal_yaw=antipodal_yaw,
            roll_candidates=roll_candidates,
            q_cur_map=q_map,
            min_table_mm=min_table_mm,
            obstacles_map=obs_map,
            min_obstacle_clear_mm=req_obs_mm,
        )
        out = dict(src_res)
        out.pop("solution", None)
        if out.get("ok"):
            out["needs_handover"] = False
            out["dest_reachable_same_arm"] = True
        if dest_xyz is not None and out.get("ok"):
            chosen_arm = str(out["arm"])
            dst_same = self.kin.solve_constrained_pose(
                target_xyz=dest_xyz,
                arm=chosen_arm,
                pitch_down_deg=pitch_down_deg,
                yaw_deg=yaw_deg,
                roll_deg=roll_deg,
                pitch_tol_deg=max(20.0, pitch_tol_deg),
                free_yaw=True,
                q_cur_map=q_map,
                min_table_mm=min_table_mm,
            )
            if not dst_same.get("ok") and arm == "auto":
                alt_arm = "right" if chosen_arm == "left" else "left"
                alt_src = self.kin.solve_constrained_pose(
                    target_xyz=target_xyz,
                    arm=alt_arm,
                    pitch_down_deg=pitch_down_deg,
                    yaw_deg=yaw_deg,
                    roll_deg=roll_deg,
                    pitch_tol_deg=pitch_tol_deg,
                    yaw_tol_deg=yaw_tol_deg,
                    free_yaw=free_yaw,
                    antipodal_yaw=antipodal_yaw,
                    roll_candidates=roll_candidates,
                    q_cur_map=q_map,
                    min_table_mm=min_table_mm,
                    obstacles_map=obs_map,
                    min_obstacle_clear_mm=req_obs_mm,
                )
                if alt_src.get("ok"):
                    alt_dst = self.kin.solve_constrained_pose(
                        target_xyz=dest_xyz,
                        arm=alt_arm,
                        pitch_down_deg=pitch_down_deg,
                        yaw_deg=yaw_deg,
                        roll_deg=roll_deg,
                        pitch_tol_deg=max(20.0, pitch_tol_deg),
                        free_yaw=True,
                        q_cur_map=q_map,
                        min_table_mm=min_table_mm,
                    )
                    if alt_dst.get("ok"):
                        alt_src.pop("solution", None)
                        out = dict(alt_src)
                        out["dest_reachable_same_arm"] = True
                        out["needs_handover"] = False
                        return out
            out["dest_reachable_same_arm"] = bool(dst_same.get("ok"))
            out["needs_handover"] = not bool(dst_same.get("ok"))
            if out["needs_handover"]:
                out["recommended_receiver_arm"] = "right" if chosen_arm == "left" else "left"
        return out

    @_acting_primitive
    def handover(
        self,
        from_arm: str,
        to_arm: Optional[str] = None,
        rendezvous_xyz: Optional[Sequence[float]] = None,
        grip_offset_m: float = 0.024,
        receiver_close_target: float = 0.0,
        release_source: bool = True,
        retract_source: bool = True,
        min_dual_clear_mm: float = 10.0,
        dry_run: bool = False,
        jaw_mode: str = "auto",
        preserve_payload_orientation: bool = False,
        receiver_local_offset_m: Optional[Sequence[float]] = None,
        allow_horizontal_receiver: bool = False,
        interlock_guard: bool = True,
    ) -> Dict[str, Any]:
        """First-class collision-free bimanual handover primitive (orthogonal or coplanar-opposing jaw planes).

        Deterministically searches central workspace rendezvous poses satisfying >= `min_dual_clear_mm`
        132-pair full-mesh GJK clearance across both receiver-open approach and donor-open release transitions,
        executes synchronized bimanual approach, verifies receiver capture + zero jaw interlock BEFORE releasing
        donor, and transfers `self._holding` + MRSL belief ownership cleanly.
        """
        step0_ho = self.bridge.step_count
        donor = str(from_arm).strip().lower()
        if donor not in ("left", "right"):
            raise ValueError(f"from_arm must be 'left' or 'right', got {from_arm!r}")
        receiver = str(to_arm).strip().lower() if to_arm else ("right" if donor == "left" else "left")
        if receiver == donor:
            return {"ok": False, "error": "from_arm and to_arm must be opposite arms"}

        jmode = str(jaw_mode or "auto").strip().lower()
        if jmode not in ("auto", "orthogonal", "coplanar_opposing"):
            raise ValueError(f"jaw_mode must be 'auto', 'orthogonal', or 'coplanar_opposing'; got {jaw_mode!r}")
        if preserve_payload_orientation and jmode == "auto":
            jmode = "coplanar_opposing"

        obs = self.bridge.latest_obs()
        donor_init_jaw_mm = float(estimated_jaw_gap_mm(self._read_grip(obs, donor), g_cmd=self._latched_grip[donor]))
        if self._holding.get(receiver):
            return dict(ok=False,steps=0,reason="RECEIVER_OCCUPIED")
        if not dry_run and self._holding.get(donor) is None and not jaws_blocked(donor_init_jaw_mm,self._latched_grip[donor]):
            return {
                "ok": False,
                "reason": "DONOR_NOT_HOLDING_PAYLOAD",
                "error": f"Cannot handover from {donor}: arm is not holding any object (jaw_mm={donor_init_jaw_mm:.1f})",
            }
        q_d0 = self._read_arm_q(obs, donor)
        q_r0 = self._read_arm_q(obs, receiver)
        f_donor_closed = max(0.008, jaw_gap_mm_to_finger_m(donor_init_jaw_mm if donor_init_jaw_mm > 2.4 else 16.0))
        f_full_open = 0.044

        if rendezvous_xyz is not None:
            rv_cands = [np.asarray(rendezvous_xyz, dtype=np.float64).reshape(3)]
        else:
            rv_cands = [
                np.array([0.00, -0.15, TABLE_Z + 0.19], dtype=np.float64),
                np.array([0.00, -0.19, TABLE_Z + 0.20], dtype=np.float64),
                np.array([-0.03 if donor == "left" else 0.03, -0.16, TABLE_Z + 0.21], dtype=np.float64),
                np.array([0.00, -0.12, TABLE_Z + 0.18], dtype=np.float64),
                np.array([0.00, -0.22, TABLE_Z + 0.22], dtype=np.float64),
            ]

        d_yaws = [0.0, 25.0, -25.0, 45.0] if donor == "left" else [180.0, 155.0, -155.0, 135.0]
        d_pitches = [10.0, 25.0, 0.0, 38.0]
        d_rolls = [0.0, 90.0]
        if jmode == "coplanar_opposing":
            r_pitches = [15.0, 25.0, 38.0, 52.0]
        elif allow_horizontal_receiver:
            r_pitches = [68.0, 55.0, 42.0, 25.0, 12.0, 80.0]
        else:
            r_pitches = [68.0, 55.0, 80.0, 42.0]
        r_rolls_default = [0.0, 90.0]

        loc_off_override = (
            np.asarray(receiver_local_offset_m, dtype=np.float64).reshape(3)
            if receiver_local_offset_m is not None
            else None
        )

        best_pair: Optional[Dict[str, Any]] = None
        best_cost = 1e18
        valid_found = 0
        search_done = False

        for p_rv in rv_cands:
            if search_done:
                break
            for dy in d_yaws:
                if search_done:
                    break
                for dp in d_pitches:
                    if search_done:
                        break
                    for dr in d_rolls:
                        if search_done:
                            break
                        sol_d = self.kin.solve_ik_tcp(
                            donor, p_rv, pitch_down_deg=dp, yaw_deg=dy, roll_deg=dr,
                            q_cur=q_d0, other_arm_q=None, min_table_mm=15.0,
                        )
                        if sol_d is None:
                            continue
                        T_d_tcp = self.cal.get_tcp_T_world(donor, sol_d.q)
                        is_coplanar_mode = (jmode == "coplanar_opposing")
                        if loc_off_override is not None:
                            p_recv = p_rv + (T_d_tcp[:3, :3] @ loc_off_override)
                        else:
                            eff_off = max(float(grip_offset_m), 0.044) if is_coplanar_mode else float(grip_offset_m)
                            p_recv = p_rv + T_d_tcp[:3, 0] * eff_off
                        p_recv_pre = p_recv + np.array([0.0, 0.0, 0.055], dtype=np.float64)

                        opp_yaw = ((dy + 180.0 + 180.0) % 360.0) - 180.0
                        if is_coplanar_mode:
                            raw_ry = [opp_yaw, opp_yaw + 20.0, opp_yaw - 20.0]
                            r_rolls = [dr] if preserve_payload_orientation else r_rolls_default
                        else:
                            raw_ry = [
                                90.0,
                                -90.0,
                                180.0 if receiver == "right" else 0.0,
                                ((dy + 90.0 + 180.0) % 360.0) - 180.0,
                                ((dy - 90.0 + 180.0) % 360.0) - 180.0,
                            ]
                            r_rolls = r_rolls_default

                        r_yaws: List[float] = []
                        for y_cand in raw_ry:
                            yn = ((y_cand + 180.0) % 360.0) - 180.0
                            if all(abs(((yn - y_ex + 180.0) % 360.0) - 180.0) > 1.5 for y_ex in r_yaws):
                                r_yaws.append(yn)

                        for ry in r_yaws:
                            if search_done:
                                break
                            for rp in r_pitches:
                                if search_done:
                                    break
                                for rr in r_rolls:
                                    sol_r = self.kin.solve_ik_tcp(
                                        receiver, p_recv, pitch_down_deg=rp, yaw_deg=ry, roll_deg=rr,
                                        q_cur=q_r0, other_arm_q=None, min_table_mm=15.0,
                                    )
                                    if sol_r is None:
                                        continue
                                    qL_chk = sol_d.q if donor == "left" else sol_r.q
                                    qR_chk = sol_r.q if donor == "left" else sol_d.q
                                    if interlock_guard:
                                        fL_app = f_donor_closed if donor == "left" else f_full_open
                                        fR_app = f_full_open if donor == "left" else f_donor_closed
                                        clr_app, _, _ = self.kin.dual_arm_clearance_mm(
                                            qL_chk, qR_chk, finger_left_m=fL_app, finger_right_m=fR_app
                                        )
                                        if clr_app < float(min_dual_clear_mm):
                                            continue
                                        fL_rel = f_full_open if donor == "left" else f_donor_closed
                                        fR_rel = f_donor_closed if donor == "left" else f_full_open
                                        clr_rel, _, _ = self.kin.dual_arm_clearance_mm(
                                            qL_chk, qR_chk, finger_left_m=fL_rel, finger_right_m=fR_rel
                                        )
                                        clr_mm = min(float(clr_app), float(clr_rel))
                                    else:
                                        clr_mm, _, _ = self.kin.dual_arm_clearance_mm(qL_chk, qR_chk)
                                    if clr_mm < float(min_dual_clear_mm):
                                        continue

                                    sol_r_pre = self.kin.solve_ik_tcp(
                                        receiver, p_recv_pre, pitch_down_deg=rp, yaw_deg=ry, roll_deg=rr,
                                        q_cur=q_r0, other_arm_q=None, min_table_mm=15.0,
                                    )
                                    if sol_r_pre is None:
                                        continue
                                    qL_pre = sol_d.q if donor == "left" else sol_r_pre.q
                                    qR_pre = sol_r_pre.q if donor == "left" else sol_d.q
                                    fL_p = f_donor_closed if donor == "left" else f_full_open
                                    fR_p = f_full_open if donor == "left" else f_donor_closed
                                    clr_pre_mm, _, _ = self.kin.dual_arm_clearance_mm(
                                        qL_pre, qR_pre,
                                        finger_left_m=(fL_p if interlock_guard else 0.018),
                                        finger_right_m=(fR_p if interlock_guard else 0.018),
                                    )
                                    if clr_pre_mm < float(min_dual_clear_mm):
                                        continue

                                    eff_clr = min(float(clr_mm), float(clr_pre_mm))
                                    valid_found += 1
                                    travel = float(np.linalg.norm(sol_d.q - q_d0) + np.linalg.norm(sol_r.q - q_r0))
                                    cost = travel - 0.025 * min(eff_clr, 45.0)
                                    if cost < best_cost:
                                        best_cost = cost
                                        best_pair = {
                                            "donor_pose": (p_rv.copy(), dp, dy, dr),
                                            "recv_pre_pose": (p_recv_pre.copy(), rp, ry, rr),
                                            "recv_pose": (p_recv.copy(), rp, ry, rr),
                                            "q_donor": sol_d.q.copy(),
                                            "q_recv_pre": sol_r_pre.q.copy(),
                                            "q_recv": sol_r.q.copy(),
                                            "dual_clear_mm": round(eff_clr, 2),
                                            "is_coplanar": is_coplanar_mode,
                                        }
                                    if valid_found >= 6 or (valid_found >= 3 and best_pair is not None and best_pair["dual_clear_mm"] >= 15.0):
                                        search_done = True
                                        break

        if best_pair is None:
            return {
                "ok": False,
                "reason": "NO_COLLISION_FREE_HANDOVER_POSE",
                "error": f"No bimanual handover rendezvous satisfied GJK >= {min_dual_clear_mm:.1f} mm",
            }

        goals = {donor:best_pair["donor_pose"], receiver:best_pair["recv_pre_pose"]}
        sync=dict(left_target=goals["left"], right_target=goals["right"], speed="loaded",
                  min_dual_clear_mm=float(min_dual_clear_mm), flexible_timing=True)
        sync[receiver+"_gripper"]=1.
        check=self.bimanual_move(**sync,dry_run=True)
        if not check.get("ok"):
            return dict(check,stage="bimanual_rendezvous")
        dq_stage2 = float(np.max(np.abs(best_pair["q_recv"] - best_pair["q_recv_pre"])))
        est_steps = (
            check["estimated_steps"]
            + int(math.ceil(dq_stage2 / MotionRegime.GUARDED_APPROACH))
            + 2 * ACTUATOR_GRIP_SETTLE_STEPS
            + (8 if retract_source else 0)
            + 6
        )
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "from_arm": donor,
                "to_arm": receiver,
                "jaw_mode": jmode,
                "rendezvous_xyz_m": [round(float(x), 4) for x in best_pair["donor_pose"][0]],
                "receiver_grasp_xyz_m": [round(float(x), 4) for x in best_pair["recv_pose"][0]],
                "dual_clear_mm": best_pair["dual_clear_mm"],
                "estimated_steps": est_steps,
                "steps": 0, "transit": check,
                "scope": "Checked rendezvous path and contact poses. Capture, release and donor retreat are conditional.",
            }

        post_release_jaw_mm: Optional[float] = None
        in_hand_realigned = False
        self._action_log_depth += 1
        try:
            # Recheck the actual receiver opening before the synchronized approach.
            d_xyz, dp, dy, dr = best_pair["donor_pose"]
            rg_xyz, rgp, rgy, rgr = best_pair["recv_pose"]
            mv_sync = self.bimanual_move(**sync)
            if not mv_sync.get("ok"):
                return {"ok": False, "stage": "bimanual_rendezvous", "detail": mv_sync}

            # 3. Guarded approach of receiver onto exposed payload segment
            mv_grasp = self._execute_arm_trajectory(
                receiver, best_pair["q_recv"], max_step_rad=MotionRegime.GUARDED_APPROACH, ramp_steps=2, settle_steps=1
            )
            obs_pre_close = self.bridge.latest_obs()
            donor_jaw_before_mm = float(estimated_jaw_gap_mm(self._read_grip(obs_pre_close, donor), g_cmd=self._latched_grip[donor]))

            if mv_grasp["residual_norm_mm"]>REACH_TOL_MM or mv_grasp["stalled"]:
                return dict(ok=False,stage="receiver_approach",detail=mv_grasp,donor_still_holding=True)
            self.close_gripper(receiver, target=float(receiver_close_target))
            obs_chk = self.bridge.latest_obs()
            recv_jaw_mm = float(estimated_jaw_gap_mm(self._read_grip(obs_chk, receiver), g_cmd=self._latched_grip[receiver]))

            held_oid = self._holding.get(donor)
            donor_jaw_mm = float(estimated_jaw_gap_mm(self._read_grip(obs_chk, donor), g_cmd=self._latched_grip[donor]))

            donor_pried_open = bool(interlock_guard and (donor_jaw_mm - donor_jaw_before_mm > 3.2))
            coplanar_outer_clamp = bool(
                interlock_guard
                and best_pair.get("is_coplanar", False)
                and donor_jaw_before_mm > 2.5
                and recv_jaw_mm > donor_jaw_before_mm + 8.5
            )
            if donor_pried_open or coplanar_outer_clamp:
                self.open_gripper(receiver)
                self._execute_arm_trajectory(
                    receiver, best_pair["q_recv_pre"], max_step_rad=MotionRegime.EMPTY_TRANSIT_HOME, ramp_steps=2, settle_steps=1
                )
                self._record_metric(
                    step0_ho,
                    f"handover({donor}->{receiver})",
                    f"Transfer payload at {[round(float(x),3) for x in rg_xyz]}",
                    f"Interlock guard triggered (recv_jaw={recv_jaw_mm:.1f}mm, donor_jaw={donor_jaw_before_mm:.1f}->{donor_jaw_mm:.1f}mm); donor kept hold",
                    [0.0, 0.0, 0.0],
                    float(mv_grasp.get("peak_lag_mm", 0.0)),
                    "HANDOVER_INTERLOCK_ABORT",
                )
                return {
                    "ok": False,
                    "stage": "interlock_guard_triggered",
                    "receiver_jaw_mm": round(recv_jaw_mm, 2),
                    "donor_jaw_before_mm": round(donor_jaw_before_mm, 2),
                    "donor_jaw_mm": round(donor_jaw_mm, 2),
                    "donor_still_holding": True,
                }

            captured = jaws_blocked(recv_jaw_mm,self._latched_grip[receiver])
            if not captured:
                # Abort release so donor never drops the payload!
                self.open_gripper(receiver)
                self._execute_arm_trajectory(
                    receiver, best_pair["q_recv_pre"], max_step_rad=MotionRegime.EMPTY_TRANSIT_HOME, ramp_steps=2, settle_steps=1
                )
                self._record_metric(
                    step0_ho,
                    f"handover({donor}->{receiver})",
                    f"Transfer payload at {[round(float(x),3) for x in rg_xyz]}",
                    f"Receiver grasp missed (recv_jaw={recv_jaw_mm:.1f}mm vs donor_jaw={donor_jaw_mm:.1f}mm); donor kept hold",
                    [0.0, 0.0, 0.0],
                    float(mv_grasp.get("peak_lag_mm", 0.0)),
                    "HANDOVER_RECV_MISS",
                )
                return {
                    "ok": False,
                    "stage": "receiver_capture_verify",
                    "receiver_jaw_mm": round(recv_jaw_mm, 2),
                    "donor_jaw_mm": round(donor_jaw_mm, 2),
                    "donor_still_holding": True,
                }

            def receiver_loss(stage):
                # Require a change in the evidence, so an initially unreadable
                # thin grasp is not reclassified from an absolute gap alone.
                obs_now = self.bridge.latest_obs()
                cmd = self._latched_grip[receiver]
                gap = estimated_jaw_gap_mm(self._read_grip(obs_now, receiver), g_cmd=cmd)
                lost = self._payload_lost_step.get(receiver, -1) > obs_chk_step
                if not lost and (not initially_blocked or jaws_blocked(gap, cmd)):
                    return None
                if not lost:
                    self._note_payload_lost(receiver, self.get_tcp_pose(receiver)["tcp_m"][:2])
                self._held_models.pop(receiver, None)
                self.last_event_wrist_cam = f"cam_{receiver}_wrist"
                self._record_metric(
                    step0_ho, f"handover({donor}->{receiver})", "Maintain receiver capture",
                    f"Grip lost at {stage}, receiver gap {recv_jaw_mm:.1f} -> {gap:.1f}mm",
                    mv_grasp.get("tcp_err_mm", [0., 0., 0.]), float(mv_grasp.get("peak_lag_mm", 0.)),
                    "HANDOVER_RECEIVER_LOST",
                )
                return {"ok": False, "stage": stage, "reason": "RECEIVER_GRIP_LOST",
                        "from_arm": donor, "to_arm": receiver, "donor_still_holding": False,
                        "receiver_jaw_mm": round(recv_jaw_mm, 2), "post_release_jaw_mm": round(post_release_jaw_mm, 2),
                        "final_receiver_jaw_mm": round(gap, 2), "steps_used": self.bridge.step_count - step0_ho}

            obs_chk_step = self.bridge.step_count
            initially_blocked = jaws_blocked(recv_jaw_mm, self._latched_grip[receiver])
            if release_source:
                self.open_gripper(donor, steps=ACTUATOR_GRIP_SETTLE_STEPS)
                obs_post_rel = self.bridge.latest_obs()
                donor_opening = estimated_jaw_gap_mm(self._read_grip(obs_post_rel, donor), self._latched_grip[donor])
                if not opened_as_requested(donor_opening, None):
                    return {"ok": False, "stage": "donor_release", "reason": "JAW_OPENING_INCOMPLETE",
                            "donor_jaw_mm": round(donor_opening, 2), "receiver_jaw_mm": round(recv_jaw_mm, 2)}
                post_release_jaw_mm = float(
                    estimated_jaw_gap_mm(self._read_grip(obs_post_rel, receiver), g_cmd=self._latched_grip[receiver])
                )
                loss = receiver_loss("donor_release")
                if loss:
                    return loss
                in_hand_realigned = bool(abs(post_release_jaw_mm - recv_jaw_mm) > 3.0)
            self._holding[receiver] = held_oid or "object"
            hm_d = self._held_models.get(donor)
            if release_source:
                self._held_models.pop(donor,None)
            if hm_d is not None:
                try:
                    obs_ho = self.bridge.latest_obs()
                    T_d = self.cal.get_tcp_T_world(donor, self._read_arm_q(obs_ho, donor))
                    T_r = self.cal.get_tcp_T_world(receiver, self._read_arm_q(obs_ho, receiver))
                    pts_w = hm_d["pts_local"] @ T_d[:3, :3].T + T_d[:3, 3]
                    hm_d = dict(hm_d, pts_local=(pts_w - T_r[:3, 3]) @ T_r[:3, :3], captured_step=int(self.bridge.step_count))
                    if in_hand_realigned if release_source else False:
                        hm_d["shifted_step"] = int(self.bridge.step_count)
                    self._held_models[receiver] = hm_d
                except Exception:
                    pass
            if held_oid and held_oid in self.ledger.objects:
                self.ledger.objects[held_oid].kinematic_state = f"HELD_{receiver.upper()}"

            if release_source and retract_source:
                # Back donor away by 7 cm along its negative tool axis before returning toward home side
                T_d_now = self.cal.get_tcp_T_world(donor, self._read_arm_q(self.bridge.latest_obs(), donor))
                p_back = T_d_now[:3, 3] - T_d_now[:3, 0] * 0.065 + np.array([0.0, 0.0, 0.03], dtype=np.float64)
                sol_bk = self.kin.solve_ik_tcp(
                    donor, p_back, pitch_down_deg=dp, yaw_deg=dy, roll_deg=dr,
                    q_cur=self._read_arm_q(self.bridge.latest_obs(), donor),
                    other_arm_q=self._read_arm_q(self.bridge.latest_obs(), receiver),
                    min_table_mm=10.0, min_dual_clear_mm=4.0,
                )
                if sol_bk is not None:
                    self._execute_arm_trajectory(
                        donor, sol_bk.q, max_step_rad=MotionRegime.EMPTY_TRANSIT_HOME, ramp_steps=2, settle_steps=1
                    )
                loss = receiver_loss("donor_retreat")
                if loss:
                    return loss
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

        self.last_event_wrist_cam = f"cam_{receiver}_wrist"
        self._record_metric(
            step0_ho,
            f"handover({donor}->{receiver}, xyz={[round(float(x),3) for x in rg_xyz]})",
            f"Collision-free bimanual transfer (GJK={best_pair['dual_clear_mm']:.1f}mm)",
            f"Transferred to {receiver} (recv_jaw={recv_jaw_mm:.1f}mm) in {self.bridge.step_count - step0_ho} steps",
            mv_grasp.get("tcp_err_mm", [0.0, 0.0, 0.0]),
            float(mv_grasp.get("peak_lag_mm", 0.0)),
            "PASS",
        )
        return {
            "ok": True,
            "from_arm": donor,
            "to_arm": receiver,
            "jaw_mode": jmode,
            "rendezvous_xyz_m": [round(float(x), 4) for x in d_xyz],
            "receiver_grasp_xyz_m": [round(float(x), 4) for x in rg_xyz],
            "receiver_pose_pyr_deg": [round(float(rgp), 1), round(float(rgy), 1), round(float(rgr), 1)],
            "receiver_jaw_mm": round(recv_jaw_mm, 2),
            "post_release_jaw_mm": round(post_release_jaw_mm, 2) if post_release_jaw_mm is not None else round(recv_jaw_mm, 2),
            "in_hand_realigned": in_hand_realigned,
            "dual_clear_mm": best_pair["dual_clear_mm"],
            "steps_used": self.bridge.step_count - step0_ho,
        }

    # -----------------------------------------------------------------------
    # Primitive 3: ctrl.pick() — Hover -> Open 6 Steps -> Guarded Descend -> Close -> Lift + Verify
    # -----------------------------------------------------------------------

    @_acting_primitive
    def pick(
        self,
        arm: str,
        target_xyz: Sequence[float],
        yaw_deg: float = 90.0,
        pitch_down_deg: float = 60.0,
        roll_deg: float = 0.0,
        hover_dz: float = 0.085,
        lift_dz: float = 0.095,
        obj_id: Optional[str] = None,
        close_target: float = 0.0,
        open_container: bool = False,
        ref_step: Optional[int] = None,
        target_vel_m_per_step: Optional[Sequence[float]] = None,
        max_grasp_rot_deg: Optional[float] = 38.0,
        pause_on_rot_anomaly: bool = True,
        dry_run: bool = False,
        pre_open_gap_mm: Optional[float] = None,
        pre_open_grip: Optional[float] = None,
        approach_dir: Optional[Sequence[float]] = None,
        guard_descent: bool = True,
        descend_tau_mm: float = 2.2,
        guard_full_descent: bool = False,
        abort_on_descend_stall: bool = True,
        avoid_tracked_objects: Optional[bool] = None,
        obstacle_clearance_m: float = 0.010,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        settle_yaw: bool = False,
        allow_pitch_relax: bool = True,
        use_scene_cloud_obstacles: Optional[bool] = None,
        expected_gap_mm: Optional[float] = None,
        include_path: bool = False,
    ) -> Dict[str, Any]:
        """Grasp via a checked hover, guarded descent, physical jaw-gap and thin-body
        optical-flow lift verification, optional controlled pre-open width, optional 3D approach axis,
        and optional 1st-order moving-target velocity feedforward.

        A grasp from above is first checked against the object's outline (`jaw_closure_check`, 0 steps); the
        finding is returned as `closure`. It changes nothing unless `settle_yaw=True`, which turns `yaw_deg`
        to the nearest yaw at which the closing pads hold the outline as it lies (`target_xyz` is kept).
        """
        params = locals().copy()
        step0 = self.bridge.step_count
        p0 = np.asarray(target_xyz, dtype=np.float64).reshape(3).copy()
        h_dz = float(hover_dz)
        l_dz = float(lift_dz)
        carry_speed = "open_container" if open_container else "loaded"

        obj_id = self.ledger.resolve_object(obj_id)
        ig_ids = list(ignore_obj_ids) if ignore_obj_ids is not None else []
        if obj_id and obj_id not in ig_ids:
            ig_ids.append(obj_id)

        try:
            transfer,closure,closure_note,yaw_deg=self._forecast_pick(motion.State.observe(self),params)
        except motion.Infeasible as exc:
            return exc.receipt
        if dry_run:
            if transfer is None:
                return dict(ok=False,steps=0,reason="MOVING_TARGET_REQUIRES_LIVE_INTERCEPT")
            return dict(transfer.summary(include_path),closure=closure,used_yaw_deg=yaw_deg)

        self._action_log_depth += 1
        try:
            res_pick = self._pick_impl(
                transfer=transfer,
                step0=step0,
                arm=arm,
                p0=p0,
                yaw_deg=yaw_deg,
                pitch_down_deg=pitch_down_deg,
                roll_deg=roll_deg,
                h_dz=h_dz,
                l_dz=l_dz,
                carry_speed=carry_speed,
                obj_id=obj_id,
                close_target=close_target,
                ref_step=ref_step,
                target_vel_m_per_step=target_vel_m_per_step,
                max_grasp_rot_deg=max_grasp_rot_deg,
                pause_on_rot_anomaly=pause_on_rot_anomaly,
                pre_open_gap_mm=pre_open_gap_mm,
                pre_open_grip=pre_open_grip,
                guard_descent=guard_descent,
                descend_tau_mm=descend_tau_mm,
                guard_full_descent=guard_full_descent or guard_descent,
                abort_on_descend_stall=abort_on_descend_stall,
                avoid_tracked_objects=avoid_tracked_objects,
                obstacle_clearance_m=obstacle_clearance_m,
                ignore_obj_ids=ig_ids,
                use_scene_cloud_obstacles=use_scene_cloud_obstacles,
                closure=closure,
                closure_note=closure_note,
            )
            if closure is not None and isinstance(res_pick, dict):
                res_pick.setdefault("closure", closure)
                res_pick.setdefault("used_yaw_deg", round(float(yaw_deg), 1))
            if transfer is not None:
                res_pick["transit_path_id"]=motion.digest(transfer.transit.path)
                if transfer.transit.route["via_m"]:
                    res_pick["scene_route"]=transfer.transit.route
            return res_pick
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

    def _forecast_pick(self, state, params):
        p0 = params["target_xyz"]
        arm = params["arm"]
        pitch_down_deg, yaw_deg, roll_deg = (params[k] for k in ("pitch_down_deg", "yaw_deg", "roll_deg"))
        obj_id = self.ledger.resolve_object(params["obj_id"])
        approach_dir = params["approach_dir"]
        settle_yaw = params["settle_yaw"]
        target_vel_m_per_step = params["target_vel_m_per_step"]
        if arm not in motion.ARMS:
            raise motion.Infeasible("INVALID_ARM")
        if state.held[arm]:
            raise motion.Infeasible("GRIPPER_OCCUPIED", arm=arm, held=state.held[arm])

        def _reach_check(yaw_try):
            try:
                transfer, _ = motion.forecast(self, state, "pick", dict(params, yaw_deg=yaw_try))
                return transfer.summary()
            except motion.Infeasible as exc:
                return exc.receipt

        # Outline check of a grasp from above (0 steps). Information only, unless `settle_yaw` asks for the
        # steady yaw: the jaws are symmetric, so that yaw and the one half a turn away are the same grasp.
        closure: Optional[Dict[str, Any]] = None
        closure_note = ""
        if approach_dir is None and target_vel_m_per_step is None:
            closure = self.jaw_closure_check(
                p0, yaw_deg=yaw_deg, obj_id=obj_id, pitch_down_deg=pitch_down_deg, roll_deg=roll_deg
            )
            if closure.get("ok") and not closure.get("steady"):
                closure["applied"] = False
                steady_yaw = float(closure["steady_yaw_deg"])
                if settle_yaw:
                    for yaw_try in (
                        steady_yaw,
                        steady_yaw - 180.0 if steady_yaw > 0.0 else steady_yaw + 180.0,
                    ):
                        if _reach_check(yaw_try).get("ok"):
                            closure_note = (
                                f"; settle_yaw: yaw {float(yaw_deg):.0f} -> {yaw_try:.0f}deg, where the closing pads "
                                f"hold the object's outline as it lies"
                            )
                            yaw_requested = float(yaw_deg)
                            yaw_deg = float(yaw_try)
                            again = self.jaw_closure_check(
                                p0,
                                yaw_deg=yaw_deg,
                                obj_id=obj_id,
                                pitch_down_deg=pitch_down_deg,
                                roll_deg=roll_deg,
                            )
                            if again.get("ok"):
                                closure = again
                            closure["applied"] = True
                            closure["requested_yaw_deg"] = round(yaw_requested, 1)
                            break
                    else:
                        closure["not_applied_reason"] = (
                            "the steady yaw is out of the arm's reach at this point"
                        )
                if not closure.get("applied"):
                    closure_note = (
                        f"; outline check: at yaw {float(yaw_deg):.0f}deg the closing pads turn the object or catch "
                        f"it on two points (steady after a {float(closure['turn_deg']):+.0f}deg turn, at yaw {steady_yaw:.0f}deg)"
                    )
            elif settle_yaw and not closure.get("ok"):
                closure_note = f"; settle_yaw had nothing to go on ({closure.get('reason')}): yaw kept"
            off = closure.get("target_from_tcp_mm") if closure.get("ok") else None
            if off and off.get("resolved"):
                closure_note += (
                    f"; the pads centre the outline between them: the point aimed at ends up "
                    f"{off['world_xy']} mm (world xy at this yaw) from the TCP"
                )

        transfer = None
        if target_vel_m_per_step is None or np.linalg.norm(target_vel_m_per_step) < 1e-8:
            try:
                transfer, _ = motion.forecast(self, state, "pick", dict(params, yaw_deg=yaw_deg))
            except motion.Infeasible as exc:
                exc.receipt["closure"] = closure
                raise
        elif approach_dir is not None:
            raise motion.Infeasible("MOVING_TARGET_REQUIRES_VERTICAL_APPROACH")
        return transfer, closure, closure_note, yaw_deg

    def _pick_impl(
        self,
        transfer,
        step0: int,
        arm: str,
        p0: np.ndarray,
        yaw_deg: float,
        pitch_down_deg: float,
        roll_deg: float,
        h_dz: float,
        l_dz: float,
        carry_speed: str,
        obj_id: Optional[str],
        close_target: float,
        ref_step: Optional[int],
        target_vel_m_per_step: Optional[Sequence[float]],
        max_grasp_rot_deg: Optional[float],
        pause_on_rot_anomaly: bool,
        pre_open_gap_mm: Optional[float] = None,
        pre_open_grip: Optional[float] = None,
        guard_descent: bool = True,
        descend_tau_mm: float = 2.2,
        guard_full_descent: bool = False,
        abort_on_descend_stall: bool = False,
        avoid_tracked_objects: bool = False,
        obstacle_clearance_m: float = 0.010,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        use_scene_cloud_obstacles: Optional[bool] = None,
        closure: Optional[Dict[str, Any]] = None,
        closure_note: str = "",
    ) -> Dict[str, Any]:
        v_vec = (
            np.asarray(target_vel_m_per_step, dtype=np.float64).reshape(3)
            if target_vel_m_per_step is not None
            else np.zeros(3, dtype=np.float64)
        )
        is_moving = float(np.linalg.norm(v_vec)) > 1e-8
        t_ref = int(ref_step) if ref_step is not None else step0

        def _target_at(step_val: float) -> np.ndarray:
            pt = p0 + v_vec * (float(step_val) - float(t_ref))
            pt[2] = max(TABLE_Z + 0.005, float(pt[2]))
            return pt

        # 1. Pre-open gripper (full open by default, or controlled narrow opening when requested for cluttered gaps)
        if pre_open_gap_mm is not None:
            self.open_gripper(arm, target_gap_mm=float(pre_open_gap_mm))
        elif pre_open_grip is not None:
            self.close_gripper(arm, target=float(np.clip(float(pre_open_grip), 0.0, 1.0)))
        else:
            self.open_gripper(arm, skip_if_open=True)
        pre_contact_dz = 0.030  # Fast continuous glide through hover down to +3.0 cm, then slow guarded approach

        if not is_moving:
            used_pitch = transfer.transit.pitch
            mv_hv=self._stream_motion(transfer.transit,strict=True)
            if not mv_hv["ok"]:
                return dict(ok=False,stage="hover",detail=mv_hv)
            mv_d=self._stream_motion(transfer.descent,guard=guard_descent,tau=descend_tau_mm)
            if not mv_d["ok"]:
                return dict(ok=False,stage="descend",detail=mv_d)
            # A stopped approach does not license closing several pad lengths away.
            if abort_on_descend_stall and mv_d["residual_norm_mm"]>REACH_FAIL_MM:
                return dict(ok=False,stage="descend",reason="EARLY_CONTACT_NO_CLOSURE",
                            residual_norm_mm=mv_d["residual_norm_mm"],detail=mv_d)
            # 3. Close gripper and inspect jaw opening
            obs_before_lift = self.bridge.latest_obs()
            rgb_w_before = np.asarray(obs_before_lift["vision"][f"cam_{arm}_wrist"]["color"], dtype=np.uint8).copy()
            self.close_gripper(arm, target=close_target, obj_id=obj_id)
            obs_after_close = self.bridge.latest_obs()
            rgb_w_after_close = np.asarray(obs_after_close["vision"][f"cam_{arm}_wrist"]["color"], dtype=np.uint8).copy()
            t_grasp = p0.copy()
        else:
            # 1st-order moving-target velocity feedforward: p(t) = p0 + v * (bridge.step_count - t_ref)
            other = "right" if arm == "left" else "left"
            used_pitch = float(pitch_down_deg)
            gL, gR = self._latched_grip["left"], self._latched_grip["right"]
            hover_reached = False
            hover_steps = 0

            # Continuous lead-intercept hover tracking
            for _ in range(90):
                obs_cur = self.bridge.latest_obs()
                q_cur = self._read_arm_q(obs_cur, arm)
                q_other = self._read_arm_q(obs_cur, other)
                tcp_cur = self.cal.get_tcp_T_world(arm, q_cur)[:3, 3]
                p_hover_now = _target_at(self.bridge.step_count) + np.array([0.0, 0.0, h_dz])
                if float(np.linalg.norm(tcp_cur - p_hover_now)) <= 0.006:
                    hover_reached = True
                    break

                # Fixed-point lead-time prediction s_lead = step_now + n_rem
                s_est = float(self.bridge.step_count + 1)
                sol_h = None
                for _ in range(2):
                    p_lead = _target_at(s_est) + np.array([0.0, 0.0, h_dz])
                    sol_h = self.kin.solve_ik_tcp(
                        arm, p_lead, pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
                        q_cur=q_cur, other_arm_q=q_other, min_table_mm=-12.0,
                    )
                    if sol_h is None:
                        for dp_try in (-6.0, 6.0, -12.0, 12.0):
                            p_try = float(used_pitch+dp_try)
                            sol_h = self.kin.solve_ik_tcp(
                                arm, p_lead, pitch_down_deg=p_try, yaw_deg=yaw_deg, roll_deg=roll_deg,
                                q_cur=q_cur, other_arm_q=q_other, min_table_mm=-12.0,
                            )
                            if sol_h is not None:
                                used_pitch = p_try
                                break
                    if sol_h is None:
                        break
                    n_rem = int(math.ceil(float(np.max(np.abs(sol_h.q - q_cur))) / MotionRegime.EMPTY_TRANSIT_HOME))
                    s_est = float(self.bridge.step_count + max(1, n_rem))
                if sol_h is None:
                    return {"ok": False, "stage": "hover_feedforward", "error": "Moving target outside reachable workspace"}

                dq = np.clip(sol_h.q - q_cur, -MotionRegime.EMPTY_TRANSIT_HOME, MotionRegime.EMPTY_TRANSIT_HOME)
                q_cmd = q_cur + dq
                if arm == "left":
                    self._send_step(q_cmd, gL, q_other, gR, save_disk=False)
                else:
                    self._send_step(q_other, gL, q_cmd, gR, save_disk=False)
                hover_steps += 1

            # Stage 2a: Fast feedforward transit drop from h_dz down to +3.0 cm pre-contact height
            obs_cur = self.bridge.latest_obs()
            q_cur = self._read_arm_q(obs_cur, arm)
            q_other = self._read_arm_q(obs_cur, other)
            slow_start_dz = min(h_dz, pre_contact_dz)
            fast_steps_used = 0
            if guard_full_descent:
                slow_start_dz=h_dz
            elif h_dz > pre_contact_dz + 0.005:
                sol_pre_est = self.kin.solve_ik_tcp(
                    arm, _target_at(self.bridge.step_count + 4) + np.array([0.0, 0.0, pre_contact_dz]),
                    pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
                    q_cur=q_cur, other_arm_q=q_other, min_table_mm=-12.0,
                )
                if sol_pre_est is not None:
                    n_fast = max(
                        2,
                        int(math.ceil(float(np.max(np.abs(sol_pre_est.q - q_cur))) / MotionRegime.EMPTY_TRANSIT_HOME)),
                    )
                    for kf in range(1, n_fast + 1):
                        s_next = float(self.bridge.step_count + 1)
                        dz_f = h_dz - (h_dz - pre_contact_dz) * (kf / float(n_fast))
                        p_fast_k = _target_at(s_next) + np.array([0.0, 0.0, dz_f])
                        sol_fk = self.kin.solve_ik_tcp(
                            arm, p_fast_k, pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
                            q_cur=q_cur, other_arm_q=q_other, min_table_mm=-12.0,
                        )
                        if sol_fk is None:
                            break
                        dq = np.clip(sol_fk.q - q_cur, -MotionRegime.EMPTY_TRANSIT_HOME, MotionRegime.EMPTY_TRANSIT_HOME)
                        q_cmd = q_cur + dq
                        if arm == "left":
                            obs_cur = self._send_step(q_cmd, gL, q_other, gR, save_disk=False)
                        else:
                            obs_cur = self._send_step(q_other, gL, q_cmd, gR, save_disk=False)
                        q_cur = self._read_arm_q(obs_cur, arm)
                        fast_steps_used += 1

            # Stage 2b: Guarded feedforward approach ONLY across the final 3.0 cm
            sol_g_est = self.kin.solve_ik_tcp(
                arm, _target_at(self.bridge.step_count + 5),
                pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
                q_cur=q_cur, other_arm_q=q_other, min_table_mm=-18.0,
            )
            if sol_g_est is None:
                return {"ok": False, "stage": "descend_feedforward", "error": "Moving descent IK infeasible"}
            n_desc = max(
                3,
                int(math.ceil(float(np.max(np.abs(sol_g_est.q - q_cur))) / MotionRegime.GUARDED_APPROACH)),
            )

            peak_lag_mm = 0.0
            stalled = False
            stall_step = None
            prev_tcp = self.cal.get_tcp_T_world(arm, q_cur)[:3, 3]
            z_hold_offset = 0.0

            for k in range(1, n_desc + 1):
                s_next = float(self.bridge.step_count + 1)
                dz_k = slow_start_dz * (1.0 - k / float(n_desc))
                p_des_k = _target_at(s_next) + np.array([0.0, 0.0, dz_k])
                sol_k = self.kin.solve_ik_tcp(
                    arm, p_des_k, pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
                    q_cur=q_cur, other_arm_q=q_other, min_table_mm=-18.0,
                )
                if sol_k is None:
                    break
                dq = np.clip(sol_k.q - q_cur, -MotionRegime.GUARDED_APPROACH, MotionRegime.GUARDED_APPROACH)
                q_cmd = q_cur + dq
                if arm == "left":
                    obs_cur = self._send_step(q_cmd, gL, q_other, gR, save_disk=(k == n_desc))
                else:
                    obs_cur = self._send_step(q_other, gL, q_cmd, gR, save_disk=(k == n_desc))
                q_cur = self._read_arm_q(obs_cur, arm)
                tcp_cmd = self.cal.get_tcp_T_world(arm, q_cmd)[:3, 3]
                tcp_act = self.cal.get_tcp_T_world(arm, q_cur)[:3, 3]
                lag_mm = float(np.linalg.norm(tcp_cmd - tcp_act)) * 1000.0
                ee_speed = float(np.linalg.norm(tcp_act - prev_tcp)) / DT_STEP
                prev_tcp = tcp_act
                if lag_mm > peak_lag_mm:
                    peak_lag_mm = lag_mm
                if k >= 2 and lag_mm >= adaptive_tau_lag_mm(ee_speed, tau0_mm=2.2):
                    stalled = True
                    stall_step = k
                    z_hold_offset = max(0.0, float(tcp_act[2] - _target_at(self.bridge.step_count)[2]))
                    break

            obs_before_lift = self.bridge.latest_obs()
            rgb_w_before = np.asarray(obs_before_lift["vision"][f"cam_{arm}_wrist"]["color"], dtype=np.uint8).copy()

            # Co-moving 6-step jaw closure (zero relative velocity between jaws and translating body)
            for k in range(ACTUATOR_GRIP_SETTLE_STEPS):
                s_next = float(self.bridge.step_count + 1)
                p_close_k = _target_at(s_next) + np.array([0.0, 0.0, z_hold_offset])
                sol_c = self.kin.solve_ik_tcp(
                    arm, p_close_k, pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
                    q_cur=q_cur, other_arm_q=q_other, min_table_mm=-18.0,
                )
                q_cmd = (
                    q_cur + np.clip(sol_c.q - q_cur, -MotionRegime.LOADED_CLOSED_RIGID, MotionRegime.LOADED_CLOSED_RIGID)
                    if sol_c is not None
                    else q_cur
                )
                if arm == "left":
                    obs_cur = self._send_step(q_cmd, float(close_target), q_other, gR, save_disk=(k == ACTUATOR_GRIP_SETTLE_STEPS - 1))
                else:
                    obs_cur = self._send_step(q_other, gL, q_cmd, float(close_target), save_disk=(k == ACTUATOR_GRIP_SETTLE_STEPS - 1))
                q_cur = self._read_arm_q(obs_cur, arm)
            self.frame_history.mark_scene_changed(self.bridge.step_count)
            obs_after_close = self.bridge.latest_obs()
            rgb_w_after_close = np.asarray(obs_after_close["vision"][f"cam_{arm}_wrist"]["color"], dtype=np.uint8).copy()

            t_grasp = _target_at(self.bridge.step_count)
            tcp_fin = self.cal.get_tcp_T_world(arm, q_cur)[:3, 3]
            mv_d = {
                "ok": True,
                "steps": fast_steps_used + (stall_step if stall_step is not None else n_desc),
                "hover_steps": hover_steps,
                "hover_converged": hover_reached,
                "stalled": stalled,
                "stall_step": stall_step,
                "peak_lag_mm": round(peak_lag_mm, 2),
                "tcp_err_mm": [round(float((tcp_fin[i] - t_grasp[i]) * 1000.0), 2) for i in range(3)],
                "tcp_m": [round(float(x), 4) for x in tcp_fin],
            }

        # 4. Lift & physical capture verification (with gentle initial breakaway on thin <=5.2 mm grasps)
        lift = t_grasp + np.array([0.0, 0.0, l_dz])
        g_cmd_pick = self._latched_grip[arm]
        jaw_close_mm = estimated_jaw_gap_mm(self._read_grip(obs_after_close, arm), g_cmd=g_cmd_pick)

        def _safe_lift_to(dst_xyz: np.ndarray, spd: str) -> Dict[str, Any]:
            if transfer is not None and transfer.retreat is not None and np.allclose(dst_xyz,lift):
                q=self._read_arm_q(self.latest_obs(),arm)
                # Keep the compiled stream unless contact or a probe changed the starting pose.
                if np.max(abs(q-transfer.retreat.start))<.012:
                    return self._stream_motion(transfer.retreat,guard_slip=True)
            return self.move_to(arm,dst_xyz,used_pitch,yaw_deg,roll_deg,speed=spd,cartesian=True,
                                avoid_tracked_objects=avoid_tracked_objects,
                                use_scene_cloud_obstacles=use_scene_cloud_obstacles,
                                obstacle_clearance_m=min(.003,obstacle_clearance_m),ignore_obj_ids=ignore_obj_ids)

        if jaw_close_mm > 2.8:
            mv_l = _safe_lift_to(lift, carry_speed) if l_dz>0 else dict(ok=True,steps=0)
            obs_after_lift = self.bridge.latest_obs()
            rgb_w_after_lift = np.asarray(obs_after_lift["vision"][f"cam_{arm}_wrist"]["color"], dtype=np.uint8).copy()
            jaw_after_mm = estimated_jaw_gap_mm(self._read_grip(obs_after_lift, arm), g_cmd=g_cmd_pick)
            holding_state = "HOLDING_STABLE" if jaw_after_mm > 2.4 else "EMPTY_OR_SLIPPED"
        else:
            # Observe along the prechecked lift itself. The old separate
            # probe could overshoot short requested lifts, then return down.
            mv_l = _safe_lift_to(lift,carry_speed) if l_dz>0 else dict(ok=True,steps=0)
            obs_mid = self.bridge.latest_obs()
            rgb_w_mid = np.asarray(obs_mid["vision"][f"cam_{arm}_wrist"]["color"], dtype=np.uint8)
            jaw_mid_mm = estimated_jaw_gap_mm(self._read_grip(obs_mid, arm), g_cmd=g_cmd_pick)
            if jaw_mid_mm > 2.5:
                holding_state = "HOLDING_STABLE"
            else:
                H, W = rgb_w_mid.shape[:2]
                w_flow, _, _ = measure_optical_flow_shift_px(
                    rgb_w_before, rgb_w_mid, box_xyxy=[int(0.32 * W), int(0.45 * H), int(0.68 * W), int(0.88 * H)]
                )
                holding_state = "HOLDING_THIN_CANDIDATE" if w_flow < 6.0 else "EMPTY_OR_SLIPPED"
            obs_after_lift=obs_mid
            rgb_w_after_lift=rgb_w_mid.copy()
            jaw_after_mm=jaw_mid_mm

        fx_w = float(self.cal.intr_wrist.K[0, 0])
        z_tcp_w = float(
            (np.linalg.inv(self.cal.rig.T_link6_wrist_cv) @ np.array([PAD_CENTER_X, 0.0, 0.0, 1.0], dtype=np.float64))[2]
        )
        # Fully closed jaws measure nothing between the pads: only something thinner than their dead-band could be
        # in them, and nothing here can tell that from a miss. Such a grasp is reported, not counted as a hold.
        hold_unverified = holding_state == "HOLDING_THIN_CANDIDATE"
        is_holding = holding_state == "HOLDING_STABLE"
        w_cam_name = f"cam_{arm}_wrist"
        self.last_event_wrist_cam = w_cam_name
        if is_holding and jaw_after_mm > 2.5:
            fk_close = self._project_arm_gripper_mask_in_cam(arm, w_cam_name, obs_after_close, jaw_mm_override=jaw_close_mm)
            fk_lift = self._project_arm_gripper_mask_in_cam(arm, w_cam_name, obs_after_lift, jaw_mm_override=jaw_after_mm)
            tcp_lift_w = self.cal.get_tcp_T_world(arm, self._read_arm_q(obs_after_lift, arm))[:3, 3]
            uv_tcp_w = self.cal.project_world_to_pixel(tcp_lift_w, w_cam_name, obs_after_lift)
            rot_info = estimate_in_hand_grasp_rotation_rgb(
                rgb_w_after_close,
                rgb_w_after_lift,
                step0_wrist_rgb=self._step0_wrist_rgb.get(w_cam_name),
                jaw_mm=jaw_after_mm,
                fx=fx_w,
                z_tcp_m=max(0.05, z_tcp_w),
                fk_jaw_mask_close=fk_close,
                fk_jaw_mask_lift=fk_lift,
                tcp_uv=uv_tcp_w,
            )
        else:
            rot_info = {"rot_deg": 0.0, "hint": "not_holding"}
        in_hand_rot_deg = float(rot_info.get("rot_deg", 0.0))

        rot_exceeded = bool(
            is_holding
            and max_grasp_rot_deg is not None
            and in_hand_rot_deg > float(max_grasp_rot_deg)
        )

        if is_holding:
            if arm not in self._held_models:
                # jaws that read fully closed (thin object) were not registered by close_gripper
                try:
                    self._capture_held_model(arm, obj_id, obs_after_close, t_grasp)
                except Exception:
                    self._held_models.pop(arm, None)
            model_id = self._held_models.get(arm, {}).get("obj_id")
            self._holding[arm] = model_id or obj_id or self._holding.get(arm) or "object"
            if obj_id and obj_id in self.ledger.objects:
                self.ledger.objects[obj_id].kinematic_state = f"HELD_{arm.upper()}"
        else:
            self._holding[arm] = None
            if obj_id and obj_id in self.ledger.objects and self.ledger.objects[obj_id].kinematic_state == f"HELD_{arm.upper()}":
                self.ledger.objects[obj_id].kinematic_state = "STATIC"
        self.ledger.mark_nearby_possibly_moved(t_grasp, radius_m=0.08, exclude_id=obj_id)

        if rot_exceeded:
            holding_state = "HOLDING_ROTATED_ANOMALY"

        lift_ok = bool(mv_l.get("ok", True) and not mv_l.get("reach_note"))
        status_tag = (
            "PAUSED_ROT_ANOMALY"
            if (rot_exceeded and pause_on_rot_anomaly)
            else (
                "WARN_LIFT_IK_FAIL"
                if (is_holding and not lift_ok)
                else ("WARN_ROT_ANOMALY" if rot_exceeded else ("PASS" if is_holding else "GRASP_SLIP_OR_MISS"))
            )
        )
        if hold_unverified:
            status_tag = "WARN_HOLD_UNVERIFIED_JAWS_FULLY_CLOSED"
        self._record_metric(
            step0,
            f"pick(arm={arm}, xyz={[round(float(x),3) for x in t_grasp]}, yaw={yaw_deg:.0f}, ff={is_moving})",
            f"Grasp at {[round(float(x),3) for x in t_grasp]} and lift to z={lift[2]:.3f}",
            f"Finished lift ({self.bridge.step_count - step0} steps); jaw={jaw_after_mm:.1f}mm, in_hand_rot={in_hand_rot_deg:.1f}deg ({holding_state})"
            + (
                "; the jaws closed completely, so a hold is possible only for something thinner than ~2.5mm and is not confirmed"
                if hold_unverified else ""
            )
            + closure_note,
            mv_d.get("tcp_err_mm", [0, 0, 0]),
            float(mv_d.get("peak_lag_mm", 0.0)),
            status_tag,
        )
        self._last_manip_context = {
            "kind": "pick",
            "obj_id": obj_id,
            "target_xyz": [float(x) for x in t_grasp],
            "step": self.bridge.step_count,
        }
        res_out: Dict[str, Any] = {
            "ok": bool(is_holding and lift_ok and (not rot_exceeded or not pause_on_rot_anomaly)),
            "arm": arm,
            "steps_used": self.bridge.step_count - step0,
            "intercept_xyz_m": [round(float(x), 4) for x in t_grasp],
            "used_pitch_deg": round(float(used_pitch), 2),
            "jaw_mm": round(jaw_after_mm, 2),
            "holding_state": holding_state,
            "hold_verified": bool(is_holding),
            "rot_exceeded": rot_exceeded,
            "in_hand_rot_deg": round(in_hand_rot_deg, 1),
            "in_hand_rot_detail": rot_info,
            "descend": mv_d,
            "lift": mv_l,
        }
        if closure is not None:
            res_out["closure"] = closure
            res_out["used_yaw_deg"] = round(float(yaw_deg), 1)
        if is_holding and not lift_ok:
            res_out["stage"] = "lift"
        if hold_unverified:
            res_out["reason"] = "JAWS_FULLY_CLOSED_NO_HOLD_MEASURED"
        if rot_exceeded:
            res_out["anomaly"] = "UNEXPECTED_IN_HAND_ROTATION"
            res_out["max_grasp_rot_deg"] = round(float(max_grasp_rot_deg), 1)
            self.last_anomaly = res_out
            try:
                rgb_h_lift = np.asarray(obs_after_lift["vision"]["cam_head"]["color"], dtype=np.uint8)
                t1 = cv2.resize(rgb_w_after_close, (320, 240))
                t2 = cv2.resize(rgb_w_after_lift, (320, 240))
                t3 = cv2.resize(rgb_h_lift, (320, 240))
                strip = np.zeros((268, 960, 3), dtype=np.uint8)
                strip[28:, :320] = t1
                strip[28:, 320:640] = t2
                strip[28:, 640:] = t3
                cv2.putText(
                    strip,
                    f"ROT ANOMALY {in_hand_rot_deg:.1f}deg > {float(max_grasp_rot_deg):.1f}deg | 1:wrist_pre_lift  2:wrist_post_lift  3:cam_head_now",
                    (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 235, 60),
                    1,
                )
                self.show_image(strip, label=f"pick_{arm}_rot_anomaly_{int(round(in_hand_rot_deg))}deg")
            except Exception:
                pass

        self.last_pick_result = res_out
        if rot_exceeded and pause_on_rot_anomaly:
            cur_tcp = self.get_tcp_pose(arm)["tcp_m"]
            pause_msg = (
                f"[PAUSED FOR LLM DECISION — UNEXPECTED IN-HAND PAYLOAD ROTATION]\n"
                f"ctrl.pick(arm={arm!r}, target_xyz={[round(float(x),4) for x in t_grasp]}) detected "
                f"in_hand_rot_deg={in_hand_rot_deg:.1f} deg > max_grasp_rot_deg={float(max_grasp_rot_deg):.1f} deg "
                f"(direction_hint={rot_info.get('hint')!r}, detail={rot_info}).\n"
                f"Payload is STILL SECURELY HELD aloft at tcp={cur_tcp} (jaw_mm={jaw_after_mm:.1f}, pitch={used_pitch:.1f} deg, yaw={yaw_deg:.1f} deg); "
                f"full dict saved in `ctrl.last_pick_result`.\n"
                f"Remaining statements in this code block were paused before placing so you can inspect the attached "
                f"`[wrist_pre_lift | wrist_post_lift | cam_head_now]` image and choose a corrective action on the next turn "
                f"(e.g., adjust wrist pitch/roll to level the tilted payload upright before placing, or gently set it back down and re-grasp through its true 3D volumetric center)."
            )
            raise GraspRotationPauseException(res_out, pause_msg)

        return res_out

    # -----------------------------------------------------------------------
    # Primitive 4: ctrl.place() — Hover -> Guarded Descend -> 6-Step Full Open -> Retract
    # -----------------------------------------------------------------------

    @_acting_primitive
    def place(
        self,
        arm: str,
        target_xyz: Sequence[float],
        yaw_deg: float = 90.0,
        pitch_down_deg: float = 60.0,
        roll_deg: float = 0.0,
        hover_dz: float = 0.085,
        retract_dz: float = 0.090,
        release: bool = True,
        open_container: bool = False,
        guard_contact: bool = True,
        dry_run: bool = False,
        release_gap_mm: Optional[float] = None,
        via_xyz: Optional[Sequence[Any]] = None,
        avoid_tracked_objects: Optional[bool] = None,
        use_scene_cloud_obstacles: Optional[bool] = None,
        obstacle_clearance_m: float = 0.010,
        ignore_obj_ids: Optional[Sequence[str]] = None,
        descend_tau_mm: float = 2.2,
        abort_on_early_stall_mm: Optional[float] = REACH_FAIL_MM,
        allow_pitch_relax: bool = True,
        retract_while_holding: bool = False,
        include_path: bool = False,
    ) -> Dict[str, Any]:
        """Carry to hover, descend with optional guard, optionally release, and check the departure."""
        try:
            transfer,_=motion.forecast(self,motion.State.observe(self),"place",locals())
        except motion.Infeasible as exc:
            return exc.receipt
        if dry_run:
            return transfer.summary(include_path)
        step0=self.bridge.step_count
        t=np.asarray(target_xyz,float)
        used_pitch=transfer.transit.pitch
        scene_route_pl=transfer.summary().get("scene_route")
        self._action_log_depth+=1
        try:
            transit=self._stream_motion(transfer.transit,strict=True,abort_on_drop=True,guard_slip=True)
            if not transit.get("ok"):
                return dict(ok=False,stage="transit",detail=transit,release_commanded=False)
            transit_dropped=bool(transit.get("payload_dropped"))
            if transit.get("in_hand_slip_detected"):
                return dict(ok=False,stage="transit",reason="REMEASURE_SHIFTED_PAYLOAD",
                            detail=transit,release_commanded=False)
            mv_d=self._stream_motion(transfer.descent,guard=guard_contact,tau=descend_tau_mm)
            if release and mv_d.get("in_hand_slip_detected"):
                return dict(ok=False, stage="descend", reason="REMEASURE_SHIFTED_PAYLOAD",
                            detail=mv_d, release_commanded=False)
            if not mv_d.get("ok") or mv_d.get("reach_note") == "OBSTRUCTED_TARGET_NOT_REACHED":
                self._record_metric(
                    step0,
                    f"place(arm={arm}, xyz={[round(float(x),3) for x in t]}, release={release})",
                    f"Place at {[round(float(x),3) for x in t]}",
                    f"Descent failed: {mv_d.get('error') or mv_d.get('reason') or 'infeasible'}",
                    [0.0, 0.0, 0.0],
                    0.0,
                    "PLACE_DESCEND_FAIL",
                )
                return {"ok": False, "stage": "descend", "detail": mv_d, "release_commanded": False}

            if (
                abort_on_early_stall_mm is not None
                and mv_d.get("stalled")
                and float(mv_d.get("residual_norm_mm", 0.0)) > float(abort_on_early_stall_mm)
            ):
                self._record_metric(
                    step0,
                    f"place(arm={arm}, xyz={[round(float(x),3) for x in t]}, release={release})",
                    f"Place at {[round(float(x),3) for x in t]}",
                    f"Aborted release on early stall (residual={mv_d.get('residual_norm_mm')}mm > {float(abort_on_early_stall_mm):.1f}mm); payload kept",
                    mv_d.get("tcp_err_mm", [0.0, 0.0, 0.0]),
                    float(mv_d.get("peak_lag_mm", 0.0)),
                    "PLACE_EARLY_STALL_ABORT",
                )
                return {
                    "ok": False,
                    "stage": "early_contact_stall_before_target",
                    "reason": "EARLY_CONTACT_NO_RELEASE",
                    "release_commanded": False,
                    "payload_still_held": self._holding.get(arm) is not None,
                    "residual_norm_mm": mv_d.get("residual_norm_mm"),
                    "detail": mv_d,
                }

            tcp_at_release = np.asarray(mv_d.get("tcp_m", t), dtype=np.float64)
            release_xy_err_mm = round(float(np.linalg.norm((tcp_at_release[:2] - t[:2]) * 1000.0)), 2)

            # A support can legitimately stop descent along its axis. It
            # cannot explain missing the requested position in the other
            # two axes. Use the controller's normal reach contract here.
            if release and mv_d.get("stalled") and release_xy_err_mm > REACH_FAIL_MM:
                self.last_event_wrist_cam = f"cam_{arm}_wrist"
                self._record_metric(
                    step0, f"place(arm={arm})", "Reach the release line",
                    f"Off-axis residual {release_xy_err_mm:.2f} mm. No release commanded",
                    mv_d.get("tcp_err_mm", [0., 0., 0.]), float(mv_d.get("peak_lag_mm", 0.)),
                    "CONTACT_OFF_AXIS",
                )
                return {"ok": False, "stage": "descend", "reason": "CONTACT_OFF_AXIS",
                        "steps_used": self.bridge.step_count - step0, "release_commanded": False,
                        "release_verified": False, "placement_verified": None,
                        "release_xy_err_mm": release_xy_err_mm, "descend": mv_d,
                        "payload_still_held": self._holding.get(arm) is not None}
            placed_oid = self._holding.get(arm)
            before_gap = estimated_jaw_gap_mm(self._read_grip(self.bridge.latest_obs(), arm),
                                              g_cmd=self._latched_grip[arm])
            grip_evidence = jaws_blocked(before_gap, self._latched_grip[arm])
            op = None
            if release:
                if release_gap_mm is not None and grip_evidence and release_gap_mm <= before_gap:
                    return dict(ok=False,reason="OPENING_TOO_SMALL",release_commanded=False,
                                jaw_mm=before_gap,requested_gap_mm=release_gap_mm)
                op = self.open_gripper(arm, steps=ACTUATOR_GRIP_SETTLE_STEPS, target_gap_mm=release_gap_mm)
                if placed_oid and placed_oid in self.ledger.objects and self._holding.get(arm) is None:
                    node_pl = self.ledger.objects[placed_oid]
                    node_pl.center_m = [round(float(x), 4) for x in tcp_at_release]
                    node_pl.measured_top_z_m = None
                    node_pl.measured_bottom_z_m = None
                    node_pl.last_step = self.bridge.step_count
                    node_pl.possibly_moved = True
            release_verified = opened_as_requested(op[f"{arm}_jaw_mm"], release_gap_mm) if release else None
            mv_r = None
            if release_verified is not False and transfer.retreat:
                q=self._read_arm_q(self.latest_obs(),arm)
                if np.max(abs(q-transfer.retreat.start))<.012:
                    mv_r=self._stream_motion(transfer.retreat)
                else:
                    mv_r=self.move_to(arm,tcp_at_release+[0,0,retract_dz],used_pitch,yaw_deg,roll_deg,
                                      cartesian=True,avoid_tracked_objects=avoid_tracked_objects,
                                      use_scene_cloud_obstacles=use_scene_cloud_obstacles,
                                      obstacle_clearance_m=min(.003,obstacle_clearance_m),ignore_obj_ids=ignore_obj_ids)
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

        self.ledger.mark_nearby_possibly_moved(t, radius_m=0.08)
        jaw_now_mm = estimated_jaw_gap_mm(self._read_grip(self.bridge.latest_obs(), arm), g_cmd=self._latched_grip[arm])
        failure = None
        if release and not release_verified:
            failure = "JAW_OPENING_INCOMPLETE"
        elif mv_r is not None and motion_failed(mv_r):
            failure = "RETRACT_FAILED"
        verdict = (
            "WARN_PAYLOAD_DROPPED"
            if (transit_dropped or mv_d.get("payload_dropped"))
            else failure or ("PASS" if release_xy_err_mm <= 18.0 and (not release or grip_evidence) else "WARN_VERIFY_PLACEMENT")
        )

        self._record_metric(
            step0,
            f"place(arm={arm}, xyz={[round(float(x),3) for x in t]}, release={release})",
            f"Place at {[round(float(x),3) for x in t]} and retract",
            (
                f"Payload left the jaws before the release point (during {'transport' if transit_dropped else 'descent'}); "
                f"the gripper arrived empty, nothing was placed at the target ({self.bridge.step_count - step0} steps)"
                if (transit_dropped or mv_d.get("payload_dropped"))
                else f"Motion in {self.bridge.step_count - step0} steps (stalled={mv_d.get('stalled')}, release_xy_err={release_xy_err_mm:.1f}mm, jaw={jaw_now_mm:.1f}mm)"
            ),
            mv_d.get("tcp_err_mm", [0, 0, 0]),
            float(mv_d.get("peak_lag_mm", 0.0)),
            verdict,
        )
        self._last_manip_context = {
            "kind": "place",
            "obj_id": placed_oid if placed_oid != "object" else None,
            "target_xyz": [float(x) for x in t],
            "step": self.bridge.step_count,
        }
        out_pl: Dict[str, Any] = {
            "ok": True,
            "steps_used": self.bridge.step_count - step0,
            "release_tcp_m": [round(float(x), 4) for x in tcp_at_release],
            "release_xy_err_mm": release_xy_err_mm,
            "release_verified": release_verified,
            "release_commanded": bool(release),
            "jaw_blocked_before_release": grip_evidence,
            "jaw_before_release_mm": round(before_gap, 2),
            "placement_verified": None,
            "transit_path_id": motion.digest(transfer.transit.path),
            "release_height_error_mm": round(1000.*float(tcp_at_release[2] - t[2]), 2),
            "descend": mv_d,
            "open": op,
            "retract": mv_r,
        }
        if failure:
            out_pl.update(ok=False, reason=failure)
        if scene_route_pl is not None:
            out_pl["scene_route"] = scene_route_pl
        if transit_dropped or mv_d.get("payload_dropped"):
            out_pl["payload_dropped"] = True
            out_pl["ok"] = False
            out_pl["reason"] = "PAYLOAD_DROPPED_BEFORE_RELEASE"
            out_pl["dropped_during"] = "transport" if transit_dropped else "descent"
        return out_pl

    # -----------------------------------------------------------------------
    # Primitive 5: Generalized 3D Arbitrary-Axis & Tool-Tip-Offset ctrl.insert()
    # -----------------------------------------------------------------------

    def triangulate_feature(self, observations, held_by=None, tolerance_mm=8.):
        """Locate a feature from 2..16 saved (step, camera, u, v) observations.

        Use the same physical feature in every view. For a static point omit
        held_by. For a feature rigidly attached to a gripper, set held_by to
        its arm and use only frames from one uninterrupted, stable hold.
        The returned world position uses the current pose in that case.
        A dict of named observation lists measures several landmarks together.
        Compare heights of corresponding features, or use pairwise differences
        to measure a signed axis. Inconsistent or unobserved points are omitted
        from the comparison, and remain visible in the individual results.
        """
        if isinstance(observations,dict):
            if not 1<=len(observations)<=20 or any(isinstance(v,dict) for v in observations.values()):
                return dict(ok=False,reason="INVALID_LANDMARKS")
            results={k:self.triangulate_feature(v,held_by,tolerance_mm) for k,v in observations.items()}
            points={k:np.asarray(v["point_m"]) for k,v in results.items() if v["ok"]}
            if not points:
                return dict(ok=False,features=results)
            first=next(iter(points))
            z=np.array([p[2] for p in points.values()])
            return dict(ok=len(points)==len(results),features=results,origin=first,
                        offset_mm={k:np.round((p-points[first])*1000,2).tolist() for k,p in points.items()},
                        height_span_mm=round(float(np.ptp(z))*1000,2))
        if held_by not in (None, "left", "right"):
            raise ValueError("held_by must be left, right or None")
        if not 2 <= len(observations) <= 16:
            return {"ok": False, "reason": "NEED_2_TO_16_VIEWS"}
        if not np.isfinite(tolerance_mm) or tolerance_mm <= 0.:
            return {"ok": False, "reason": "INVALID_TOLERANCE"}
        rays = []
        now = int(self.bridge.step_count)
        for step, cam, u, v in observations:
            step = int(step)
            try:
                cam=self._normalize_cam_name(cam)
            except ValueError:
                return {"ok": False, "reason": "UNKNOWN_CAMERA"}
            if not (0 <= u < 640 and 0 <= v < 480):
                return {"ok": False, "reason": "PIXEL_OUTSIDE_FRAME"}
            if held_by:
                model = self._held_models.get(held_by, {})
                last_shift = model.get("shifted_step")
                if last_shift is not None or step < model.get("stable_since", 0):
                    return dict(ok=False, reason="RIGID_GEOMETRY_CHANGED")
            if step == now:
                obs = self.bridge.latest_obs()
            else:
                snap = self._step_robot_snapshots.get(step)
                if not snap:
                    return {"ok": False, "reason": "MISSING_POSE", "step": step}
                obs = {"state": {a+"_arm_joint_state": snap[a]["q"] for a in ("left","right")}}
            o, d = self.cal.pixel_ray_world(float(u), float(v), cam, obs)
            if held_by:
                T = self.cal.get_tcp_T_world(held_by, self._read_arm_q(obs, held_by))
                o, d = T[:3,:3].T @ (o-T[:3,3]), T[:3,:3].T @ d
            rays.append((o, d, 1./self.cal.get_camera_matrices(cam, obs)[0][0,0]))
        out = evidence.intersect_rays(rays, float(tolerance_mm)/1000.)
        if held_by and out["ok"]:
            T = self.cal.get_tcp_T_world(held_by, self._read_arm_q(self.bridge.latest_obs(), held_by))
            out["tool_offset_local_m"] = out["point_m"]
            out["point_m"] = (T[:3,3] + T[:3,:3] @ out["tool_offset_local_m"]).round(6).tolist()
        return out

    def measure_held_tip(
        self,
        arm: str,
        prompt: str,
        axis_dir: Optional[Sequence[float]] = None,
        feature_mode: str = "tip",
        annotate: bool = False,
    ) -> Dict[str, Any]:
        """Zero-step multi-view ray triangulation of a held tool/payload feature (`tip`, `centroid`, `lowest_z`, or `aperture`) relative to TCP.

        When the object's geometry was known at grasp time (`ctrl.held_object`), a successful triangulation is
        cross-checked against that model (`model_tip_disagreement_mm`), and a failed one of `tip`/`lowest_z` is
        answered from the model instead (`source` starts with `held_object_model`, `views_used` is 0).
        """
        res = self._measure_held_tip_visual(arm, prompt, axis_dir=axis_dir, feature_mode=feature_mode, annotate=annotate)
        fmode = str(feature_mode or "tip").strip().lower()
        if fmode not in ("tip", "lowest_z"):
            return res
        try:
            if fmode == "lowest_z":
                a_m = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            elif axis_dir is not None:
                a_m = np.asarray(axis_dir, dtype=np.float64).reshape(3)
            else:
                a_m = self.cal.get_tcp_T_world(arm, self._read_arm_q(self.bridge.latest_obs(), arm))[:3, 0]
            ho = self.held_object(arm, axis_dir=a_m)
        except Exception:
            ho = {"ok": False}
        if not ho.get("ok"):
            return res
        if res.get("ok"):
            res["source"] = "triangulated" if res.get("views_used", 0) >= 2 else "one_view_on_jaw_mid_plane"
            res["model_tip_disagreement_mm"] = round(
                1000.0 * float(np.linalg.norm(np.asarray(res["tool_offset_m"]) - np.asarray(ho["tool_offset_m"]))), 1
            )
            return res
        # A model built from stereo surfels or silhouettes bounds the object's real surface; a box drawn around a
        # single-view belief does not, so it is reported but never substituted for a measurement.
        usable = ho["source"] in ("fused_stereo", "silhouette_hull") and not ho["shifted_since_grasp"]
        if not usable:
            res["held_model_estimate"] = {
                "source": ho["source"],
                "sigma_mm": ho["sigma_mm"],
                "shifted_since_grasp": ho["shifted_since_grasp"],
                "tool_offset_local_m": ho["tip_offset_local_m"],
                "tool_offset_m": ho["tool_offset_m"],
            }
            return res
        tcp_w = np.asarray(ho["tip_world_m"], dtype=np.float64) - np.asarray(ho["tool_offset_m"], dtype=np.float64)
        return {
            "ok": True,
            "feature_mode": fmode,
            "source": f"held_object_model:{ho['source']}",
            "views_used": 0,
            "cams_used": [],
            "skew_mm": None,
            "sigma_mm": ho["sigma_mm"],
            "visual_failure_reason": res.get("reason"),
            "tcp_world_m": [round(float(x), 4) for x in tcp_w],
            "tip_world_m": ho["tip_world_m"],
            "tool_offset_m": ho["tool_offset_m"],
            "tool_offset_local_m": ho["tip_offset_local_m"],
            "annotated_image": None,
        }

    def _measure_held_tip_visual(
        self,
        arm: str,
        prompt: str,
        axis_dir: Optional[Sequence[float]] = None,
        feature_mode: str = "tip",
        annotate: bool = False,
    ) -> Dict[str, Any]:
        fmode = str(feature_mode or "tip").strip().lower()
        if fmode not in ("tip", "centroid", "lowest_z", "aperture"):
            raise ValueError(f"feature_mode must be 'tip', 'centroid', 'lowest_z', or 'aperture'; got {feature_mode!r}")

        obs = self.bridge.latest_obs()
        paths = self._record_obs(obs, save_disk=True)
        q_arm = self._read_arm_q(obs, arm)
        T_tcp = self.cal.get_tcp_T_world(arm, q_arm)
        tcp_w = T_tcp[:3, 3].copy()
        R_tcp = T_tcp[:3, :3].copy()

        if axis_dir is not None:
            a_w = np.asarray(axis_dir, dtype=np.float64).reshape(3)
            a_w /= np.linalg.norm(a_w) + 1e-12
        else:
            a_w = R_tcp[:, 0].copy()  # default along tool forward axis

        other = "right" if arm == "left" else "left"
        cams_to_try = ["cam_head", f"cam_{other}_wrist", f"cam_{arm}_wrist"]
        rays: List[Tuple[str, Tuple[float, float], np.ndarray, np.ndarray]] = []

        for cname in cams_to_try:
            if cname not in paths:
                continue
            rgb_c = np.asarray(obs["vision"][cname]["color"], dtype=np.uint8)
            H, W = rgb_c.shape[:2]
            uv_tcp = self.cal.project_world_to_pixel(tcp_w, cname, obs)
            dir_vec_w = np.array([0.0, 0.0, -1.0], dtype=np.float64) if fmode == "lowest_z" else a_w
            uv_dir = self.cal.project_world_to_pixel(tcp_w + 0.05 * dir_vec_w, cname, obs)

            seg = self.perception.segment(image_path=paths[cname], prompt=prompt, threshold=0.18, max_masks=4)
            masks = seg.get("masks") or []
            best_mask = None
            best_dist = 1e9
            for m in masks:
                c_uv = m.get("centroid_uv", [W / 2.0, H / 2.0])
                d_px = math.hypot(c_uv[0] - uv_tcp[0], c_uv[1] - uv_tcp[1]) if uv_tcp else 0.0
                if d_px < best_dist and (uv_tcp is None or d_px < 210.0):
                    best_dist = d_px
                    best_mask = m

            if best_mask is None and uv_tcp is not None and (0 <= uv_tcp[0] < W and 0 <= uv_tcp[1] < H):
                roi_box = [
                    max(0.0, float(uv_tcp[0]) - 150.0),
                    max(0.0, float(uv_tcp[1]) - 150.0),
                    min(float(W), float(uv_tcp[0]) + 150.0),
                    min(float(H), float(uv_tcp[1]) + 150.0),
                ]
                seg_roi = self.perception.segment(
                    image_path=paths[cname], prompt=prompt, box_xyxy=roi_box, threshold=0.14, max_masks=3
                )
                for m in (seg_roi.get("masks") or []):
                    c_uv = m.get("centroid_uv", [uv_tcp[0], uv_tcp[1]])
                    d_px = math.hypot(c_uv[0] - uv_tcp[0], c_uv[1] - uv_tcp[1])
                    if d_px < best_dist and d_px < 190.0:
                        best_dist = d_px
                        best_mask = m

            m_bool: Optional[np.ndarray] = unpack_mask(best_mask["bits"], (H, W)) if best_mask is not None else None
            fk_jaw = self._project_arm_gripper_mask_in_cam(arm, cname, obs)

            if m_bool is None and cname == f"cam_{arm}_wrist" and uv_tcp is not None:
                s0_rgb = self._step0_wrist_rgb.get(cname)
                if s0_rgb is not None and s0_rgb.shape == rgb_c.shape:
                    fg_diff = np.max(np.abs(rgb_c.astype(np.int16) - s0_rgb.astype(np.int16)), axis=2) > 26
                    fg_diff = fg_diff & (~fk_jaw)
                    yy, xx = np.ogrid[:H, :W]
                    in_r = ((xx - float(uv_tcp[0])) ** 2 + (yy - float(uv_tcp[1])) ** 2) <= (150.0 ** 2)
                    cand_fg = fg_diff & in_r
                    cand_u8 = cv2.morphologyEx(cand_fg.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    if int(np.count_nonzero(cand_u8)) >= 25:
                        m_bool = cand_u8 > 0

            if m_bool is None:
                continue

            m_sub = m_bool & (~fk_jaw)
            if int(np.count_nonzero(m_sub)) >= 10:
                m_use = m_sub
            else:
                m_use = m_bool

            ys, xs = np.nonzero(m_use)
            if len(xs) < 6:
                continue

            u_feat: Optional[float] = None
            v_feat: Optional[float] = None
            if fmode == "aperture":
                cnts, hier = cv2.findContours(m_use.astype(np.uint8) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                if hier is not None and len(cnts) > 0:
                    best_hole_area = 0.0
                    for idx_c, cnt_c in enumerate(cnts):
                        if int(hier[0][idx_c][3]) >= 0:
                            a_h = float(cv2.contourArea(cnt_c))
                            if a_h >= 6.0 and a_h > best_hole_area:
                                M_h = cv2.moments(cnt_c)
                                if M_h["m00"] > 1e-5:
                                    best_hole_area = a_h
                                    u_feat = float(M_h["m10"] / M_h["m00"])
                                    v_feat = float(M_h["m01"] / M_h["m00"])
                if u_feat is None or v_feat is None:
                    u_feat = float(np.median(xs))
                    v_feat = float(np.median(ys))
            elif fmode == "centroid":
                u_feat = float(np.median(xs))
                v_feat = float(np.median(ys))
            else:
                if uv_tcp is not None and uv_dir is not None:
                    du_a = uv_dir[0] - uv_tcp[0]
                    dv_a = uv_dir[1] - uv_tcp[1]
                    dn = math.hypot(du_a, dv_a)
                    if dn > 2.0:
                        proj = (xs - uv_tcp[0]) * (du_a / dn) + (ys - uv_tcp[1]) * (dv_a / dn)
                    else:
                        proj = np.hypot(xs - uv_tcp[0], ys - uv_tcp[1])
                elif uv_tcp is not None:
                    proj = np.hypot(xs - uv_tcp[0], ys - uv_tcp[1])
                else:
                    proj = ys.astype(np.float64)
                p96 = float(np.percentile(proj, 96))
                tip_sel = proj >= p96
                u_feat = float(xs[tip_sel].mean())
                v_feat = float(ys[tip_sel].mean())

            orig, d_ray = self.cal.pixel_ray_world(u_feat, v_feat, cname, obs)
            rays.append((cname, (u_feat, v_feat), orig, d_ray))

        if not rays:
            return {"ok": False, "views_used": 0, "reason": "NO_MASK_FOUND", "error": f"Could not segment held feature '{prompt}' near {arm} TCP"}

        skew_mm: Optional[float] = None
        used_cams: List[str] = []
        single_view_plane = False
        if len(rays) >= 2:
            best_tri: Optional[Dict[str, Any]] = None
            best_pair_cams: List[str] = []
            best_cost = math.inf
            for i in range(len(rays)):
                for j in range(i + 1, len(rays)):
                    tri = self.cal.triangulate_two_rays_world(
                        rays[i][0], rays[i][1], rays[j][0], rays[j][1], obs=obs, max_skew_m=0.032
                    )
                    if not tri.get("ok") or tri["ray_angle_deg"] < 7.:
                        continue
                    point = np.asarray(tri["point_m"])
                    if point[2] < TABLE_Z-.008 or np.linalg.norm(point-tcp_w) > .19:
                        continue
                    cost = (float(tri["skew_mm"])+1.) / math.sin(math.radians(tri["ray_angle_deg"]))
                    if cost < best_cost:
                        best_cost = cost
                        best_tri = tri
                        best_pair_cams = [rays[i][0], rays[j][0]]
            if best_tri is None:
                # The two silhouettes do not show the same physical point (a wide or foreshortened object has a
                # different extreme pixel in each view). One view alone still fixes the point if the object is
                # taken to lie in the plane between the pads, where closing jaws centre it: use the view that
                # looks most squarely onto that plane.
                n_sym = R_tcp[:, 1]
                best_plane: Optional[Tuple[float, str, np.ndarray]] = None
                for c_k, _, o_k, d_k in rays:
                    den_k = float(np.dot(d_k, n_sym))
                    if abs(den_k) < 0.28:
                        continue
                    s_k = float(np.dot(tcp_w - o_k, n_sym)) / den_k
                    cand_k = o_k + s_k * d_k
                    if not (0.06 <= s_k <= 1.80) or float(cand_k[2]) < TABLE_Z - 0.008 or float(np.linalg.norm(cand_k - tcp_w)) > 0.19:
                        continue
                    if best_plane is None or abs(den_k) > best_plane[0]:
                        best_plane = (abs(den_k), c_k, cand_k)
                if best_plane is None:
                    return {
                        "ok": False,
                        "views_used": len(rays),
                        "reason": "RAY_TRIANGULATION_SKEW_TOO_HIGH",
                        "error": f"Two-view rays for '{prompt}' did not intersect cleanly near {arm} TCP",
                    }
                tip_w = best_plane[2]
                used_cams = [best_plane[1]]
                single_view_plane = True
            else:
                tip_w = np.asarray(best_tri["point_m"], dtype=np.float64).reshape(3)
                skew_mm = round(float(best_tri["skew_mm"]), 2)
                used_cams = best_pair_cams
        else:
            # Single-view fallback ONLY when viewing the jaw symmetry plane (normal = R_tcp[:, 1]) from a valid lateral angle;
            # NEVER project onto the 1D centerline `tcp_w + s * a_w` (which fabricates zero lateral offset!).
            c1, _, o1, d1 = rays[0]
            n_sym = R_tcp[:, 1]
            denom_sym = float(np.dot(d1, n_sym))
            if abs(denom_sym) < 0.28:
                return {
                    "ok": False,
                    "views_used": 1,
                    "cams_used": [c1],
                    "reason": "SINGLE_VIEW_DEPTH_AMBIGUOUS",
                    "error": (
                        f"Only 1 camera ({c1}) detected '{prompt}' near edge-on symmetry plane (|d·n|={abs(denom_sym):.2f} < 0.28); "
                        f"present held payload into cam_head + wrist FOV for 2-view triangulation"
                    ),
                }
            s_plane = float(np.dot(tcp_w - o1, n_sym)) / denom_sym
            tip_cand = o1 + s_plane * d1
            if not (0.06 <= s_plane <= 1.80) or float(tip_cand[2]) < TABLE_Z - 0.008 or float(np.linalg.norm(tip_cand - tcp_w)) > 0.19:
                return {
                    "ok": False,
                    "views_used": 1,
                    "cams_used": [c1],
                    "reason": "SINGLE_VIEW_OUT_OF_BOUNDS",
                    "error": f"Single-view plane intersection for '{prompt}' fell outside valid near-TCP volume",
                }
            tip_w = tip_cand
            used_cams = [c1]
            single_view_plane = True

        fit = None
        if not single_view_plane and len(rays) >= 3:
            fit = self.triangulate_feature([(self.bridge.step_count, cam, *uv) for cam, uv, _, _ in rays])
            if fit.get("reason") == "CONFLICTING_VIEWS":
                return {"ok": False, "views_used": 0, "reason": "CONFLICTING_VIEWS"}
            if fit.get("ok") and fit["views_used"] >= 3:
                candidate = np.asarray(fit["point_m"])
                if candidate[2] >= TABLE_Z-.008 and np.linalg.norm(candidate-tcp_w) <= .19:
                    tip_w = candidate
                    used_cams = [ray[0] for ray in rays]
        off_w = tip_w - tcp_w
        off_local = R_tcp.T @ off_w

        annot_path: Optional[str] = None
        if annotate:
            try:
                tiles: List[np.ndarray] = []
                for vc in ("cam_head", f"cam_{arm}_wrist"):
                    img_v = np.asarray(obs["vision"][vc]["color"], dtype=np.uint8).copy()
                    uv_t0 = self.cal.project_world_to_pixel(tcp_w, vc, obs)
                    uv_f0 = self.cal.project_world_to_pixel(tip_w, vc, obs)
                    if uv_t0 is not None:
                        cv2.circle(img_v, (int(round(uv_t0[0])), int(round(uv_t0[1]))), 5, (80, 200, 255), 2)
                    if uv_f0 is not None:
                        p_px = (int(round(uv_f0[0])), int(round(uv_f0[1])))
                        cv2.drawMarker(img_v, p_px, (60, 255, 90), markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
                    tiles.append(cv2.resize(img_v, (360, 270)))
                strip_m = np.hstack(tiles)
                annot_path = self.show_image(strip_m, label=f"held_{fmode}_{arm}")
            except Exception:
                annot_path = None

        return {
            "ok": True,
            "feature_mode": fmode,
            "views_used": len(used_cams),
            "cams_used": used_cams,
            "skew_mm": skew_mm,
            "ray_angle_deg": None if single_view_plane else best_tri["ray_angle_deg"],
            "uncertain": bool(single_view_plane or best_tri["high_skew_warning"]),
            "method": ("one_view_on_jaw_mid_plane" if single_view_plane else
                       "multiview_triangulation" if len(used_cams) >= 3 else "two_view_triangulation"),
            "ray_errors_mm": fit["ray_errors_mm"] if len(used_cams) >= 3 else None,
            "tcp_world_m": [round(float(x), 4) for x in tcp_w],
            "tip_world_m": [round(float(x), 4) for x in tip_w],
            "tool_offset_m": [round(float(x), 4) for x in off_w],
            "tool_offset_local_m": [round(float(x), 4) for x in off_local],
            "annotated_image": annot_path,
        }

    @_acting_primitive
    def align_held_feature(
        self,
        arm: str,
        prompt: str,
        target_xyz: Optional[Sequence[float]] = None,
        feature_mode: str = "tip",
        axis_dir: Optional[Sequence[float]] = None,
        annotate: bool = True,
    ) -> Dict[str, Any]:
        """0-step dual-view 3D measurement of a held feature (`tip`, `centroid`, `lowest_z`, `aperture`) plus exact TCP target offset to place that feature at `target_xyz`."""
        meas = self.measure_held_tip(arm, prompt=prompt, axis_dir=axis_dir, feature_mode=feature_mode, annotate=annotate)
        if not meas.get("ok") or target_xyz is None:
            return meas
        tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        feat_w = np.asarray(meas["tip_world_m"], dtype=np.float64).reshape(3)
        tcp_w = np.asarray(meas["tcp_world_m"], dtype=np.float64).reshape(3)
        delta_w = tgt - feat_w
        rec_tcp = tcp_w + delta_w
        out = dict(meas)
        out["target_xyz_m"] = [round(float(x), 4) for x in tgt]
        out["delta_to_target_m"] = [round(float(x), 4) for x in delta_w]
        out["recommended_tcp_xyz_m"] = [round(float(x), 4) for x in rec_tcp]
        return out

    @_acting_primitive
    def probe_tool_contact_z(
        self,
        arm: str,
        probe_xy: Optional[Sequence[float]] = None,
        support_z_m: float = TABLE_Z,
        max_drop_m: float = 0.085,
    ) -> Dict[str, Any]:
        """Guarded `spiral` touch-down onto a horizontal support plane (`support_z_m`, default `TABLE_Z`) to calibrate a held implement's exact bottom Z protrusion relative to TCP, then retract."""
        step0_pr = self.bridge.step_count
        pose0 = self.get_tcp_pose(arm)
        tcp0 = np.asarray(pose0["tcp_m"], dtype=np.float64).reshape(3)
        p_deg, y_deg, r_deg = float(pose0["pitch_down_deg"]), float(pose0["yaw_deg"]), float(pose0["roll_deg"])

        self._action_log_depth += 1
        try:
            start_pt = tcp0.copy()
            if probe_xy is not None:
                start_pt[0] = float(probe_xy[0])
                start_pt[1] = float(probe_xy[1])
                start_pt[2] = max(float(tcp0[2]), float(support_z_m) + 0.055)
                mv0 = self.move_to(arm, start_pt, pitch_down_deg=p_deg, yaw_deg=y_deg, roll_deg=r_deg, speed="loaded")
                if not mv0.get("ok"):
                    return {"ok": False, "stage": "move_above_probe_xy", "detail": mv0}
                start_pt = np.asarray(self.get_tcp_pose(arm)["tcp_m"], dtype=np.float64)

            drop_goal = start_pt.copy()
            drop_goal[2] = max(float(support_z_m) + 0.004, float(start_pt[2]) - abs(float(max_drop_m)))
            mv_touch = self.move_to(
                arm, drop_goal, pitch_down_deg=p_deg, yaw_deg=y_deg, roll_deg=r_deg,
                speed="spiral", guard_contact=True, tau0_mm=1.9, min_table_mm=-20.0,
            )
            obs_c = self.bridge.latest_obs()
            q_c = self._read_arm_q(obs_c, arm)
            T_c = self.cal.get_tcp_T_world(arm, q_c)
            tcp_c = T_c[:3, 3].copy()
            self.move_to(arm, start_pt, pitch_down_deg=p_deg, yaw_deg=y_deg, roll_deg=r_deg, speed="loaded")
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

        contact_detected = bool(mv_touch.get("stalled", False))
        off_world = np.array([0.0, 0.0, float(support_z_m) - float(tcp_c[2])], dtype=np.float64)
        off_local = T_c[:3, :3].T @ off_world
        return {
            "ok": contact_detected,
            "contact_detected": contact_detected,
            "support_z_m": round(float(support_z_m), 4),
            "contact_tcp_m": [round(float(x), 4) for x in tcp_c],
            "tool_offset_z_m": round(float(off_world[2]), 4),
            "tool_offset_m": [round(float(x), 4) for x in off_world],
            "tool_offset_local_m": [round(float(x), 4) for x in off_local],
            "steps_used": self.bridge.step_count - step0_pr,
        }

    @_acting_primitive
    def brace_receptacle(
        self,
        brace_arm: str,
        receptacle_xyz: Sequence[float],
        work_arm: str,
        axis_dir: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Dynamically deploy idle arm to pin a runtime-detected movable receptacle at >=40mm GJK clearance."""
        obs = self.bridge.latest_obs()
        rec = np.asarray(receptacle_xyz, dtype=np.float64).reshape(3)
        q_work = self._read_arm_q(obs, work_arm)
        work_tcp = self.cal.get_tcp_T_world(work_arm, q_work)[:3, 3]
        # Place bracing finger pad on the downstream side of axis_dir (or radially opposite work arm)
        if axis_dir is not None and float(np.linalg.norm(np.asarray(axis_dir)[:2])) > 0.25:
            axy = np.asarray(axis_dir, dtype=np.float64)[:2]
            dir_xy = axy / float(np.linalg.norm(axy))
        else:
            rad = rec[:2] - work_tcp[:2]
            rn = float(np.linalg.norm(rad))
            dir_xy = (rad / rn) if rn > 0.01 else np.array([1.0 if brace_arm == "right" else -1.0, 0.0])
        flank = np.array(
            [rec[0] + 0.032 * dir_xy[0], rec[1] + 0.032 * dir_xy[1], max(TABLE_Z + 0.012, rec[2] + 0.005)],
            dtype=np.float64,
        )
        hover = flank + np.array([0.0, 0.0, 0.055])

        self.close_gripper(brace_arm, target=0.0)
        q_cur = self._read_arm_q(self.bridge.latest_obs(), brace_arm)
        sol_h = self.kin.solve_ik_tcp(
            brace_arm, hover, pitch_down_deg=65.0, yaw_deg=90.0, q_cur=q_cur,
            other_arm_q=q_work, min_table_mm=-10.0,
        )
        if sol_h is not None:
            d_h, _, _ = (
                self.kin.dual_arm_clearance_mm(sol_h.q, q_work)
                if brace_arm == "left"
                else self.kin.dual_arm_clearance_mm(q_work, sol_h.q)
            )
            if d_h < 40.0:
                sol_h = None
        sol_p = self.kin.solve_ik_tcp(
            brace_arm, flank, pitch_down_deg=65.0, yaw_deg=90.0,
            q_cur=sol_h.q if sol_h else q_cur, other_arm_q=q_work, min_table_mm=-15.0,
        )
        if sol_p is not None:
            d_p, _, _ = (
                self.kin.dual_arm_clearance_mm(sol_p.q, q_work)
                if brace_arm == "left"
                else self.kin.dual_arm_clearance_mm(q_work, sol_p.q)
            )
            if d_p < 40.0:
                sol_p = None
        if sol_h is None or sol_p is None:
            return {"ok": False, "reason": "No GJK >=40mm bracing pose"}

        self._execute_arm_trajectory(brace_arm, sol_h.q, max_step_rad=MotionRegime.EMPTY_TRANSIT_HOME)
        mv_pin = self._execute_arm_trajectory(
            brace_arm, sol_p.q, max_step_rad=MotionRegime.SPIRAL_CONTACT_DESCENT, guard_contact=True, tau0_mm=2.0
        )
        self._bracing_arm = brace_arm
        return {"ok": True, "brace_arm": brace_arm, "flank_m": [round(float(x), 4) for x in flank], "pin": mv_pin}

    @_acting_primitive
    def insert(
        self,
        arm: str,
        target_xyz: Sequence[float],
        yaw_deg: float = 90.0,
        pitch_down_deg: float = 60.0,
        roll_deg: float = 0.0,
        axis_dir: Sequence[float] = (0.0, 0.0, -1.0),
        tool_offset_m: Optional[Sequence[float]] = None,
        tool_offset_local_m: Optional[Sequence[float]] = None,
        tool_prompt: Optional[str] = None,
        insert_depth_m: float = 0.030,
        pre_standoff_m: float = 0.045,
        spiral_radius_m: float = 0.006,
        pivot_deg: float = 0.0,
        torsion_dither_deg: float = 0.0,
        release_after: bool = True,
        receptacle_prompt: Optional[str] = None,
        obj_id: Optional[str] = None,
        probe_mobility: bool = True,
        retract_mode: str = "auto",
        release_gap_mm: Optional[float] = None,
        verify_support_before_release: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Arbitrary-3D-axis precision insertion with held-tool tip offset compensation, optional axial torsion dither,
        optional mobility probe toggle, and orientation-aware retraction (`retract_mode`: `'auto' | 'reverse_axis' | 'flange_back' | 'none'`).
        """
        step0 = self.bridge.step_count
        try:
            motion.State.observe(self).require_fresh(arm)
        except motion.Infeasible as exc:
            return exc.receipt
        self._action_log_depth += 1
        try:
            return self._insert_impl(
                step0=step0,
                arm=arm,
                target_xyz=target_xyz,
                yaw_deg=yaw_deg,
                pitch_down_deg=pitch_down_deg,
                roll_deg=roll_deg,
                axis_dir=axis_dir,
                tool_offset_m=tool_offset_m,
                tool_offset_local_m=tool_offset_local_m,
                tool_prompt=tool_prompt,
                insert_depth_m=insert_depth_m,
                pre_standoff_m=pre_standoff_m,
                spiral_radius_m=spiral_radius_m,
                pivot_deg=pivot_deg,
                torsion_dither_deg=torsion_dither_deg,
                release_after=release_after,
                receptacle_prompt=receptacle_prompt,
                obj_id=obj_id,
                probe_mobility=probe_mobility,
                retract_mode=retract_mode,
                release_gap_mm=release_gap_mm,
                verify_support_before_release=verify_support_before_release,
                dry_run=dry_run,
            )
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

    def _insert_impl(
        self,
        step0: int,
        arm: str,
        target_xyz: Sequence[float],
        yaw_deg: float,
        pitch_down_deg: float,
        roll_deg: float,
        axis_dir: Sequence[float],
        tool_offset_m: Optional[Sequence[float]],
        tool_offset_local_m: Optional[Sequence[float]],
        tool_prompt: Optional[str],
        insert_depth_m: float,
        pre_standoff_m: float,
        spiral_radius_m: float,
        pivot_deg: float,
        torsion_dither_deg: float,
        release_after: bool,
        receptacle_prompt: Optional[str],
        obj_id: Optional[str],
        probe_mobility: bool = True,
        retract_mode: str = "auto",
        release_gap_mm: Optional[float] = None,
        verify_support_before_release: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        rmode = str(retract_mode or "auto").strip().lower()
        if rmode not in ("auto", "reverse_axis", "flange_back", "none"):
            raise ValueError(f"retract_mode must be 'auto', 'reverse_axis', 'flange_back', or 'none'; got {retract_mode!r}")
        t_tip = np.asarray(target_xyz, dtype=np.float64).reshape(3).copy()
        a = np.asarray(axis_dir, dtype=np.float64).reshape(3).copy()
        an = float(np.linalg.norm(a))
        if an < 1e-9 or not np.isfinite(an) or pre_standoff_m<0 or insert_depth_m<=0:
            return dict(ok=False,reason="INVALID_INSERTION_GEOMETRY",steps=0,released=False)
        a /= an

        # Build right-handed orthonormal basis (e_u, e_v) perpendicular to axis_dir `a`
        ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(a[2])) < 0.85 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e_u = ref_up - float(np.dot(ref_up, a)) * a
        e_u /= np.linalg.norm(e_u) + 1e-12
        e_v = np.cross(a, e_u)
        e_v /= np.linalg.norm(e_v) + 1e-12

        # Resolve held tool tip offset in link6-local coordinates (for lever-arm-exact rotation compensation)
        _, R_f0 = build_work_flange_pose(t_tip, pitch_down_deg=pitch_down_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
        if tool_offset_local_m is not None:
            off_local = np.asarray(tool_offset_local_m, dtype=np.float64).reshape(3)
            off_source = "EXPLICIT_LOCAL"
        elif tool_offset_m is not None:
            off_local = R_f0.T @ np.asarray(tool_offset_m, dtype=np.float64).reshape(3)
            off_source = "EXPLICIT_WORLD"
        elif tool_prompt:
            mt = self.measure_held_tip(arm, tool_prompt, axis_dir=a)
            if not mt.get("ok"):
                # The caller asked for a measured tool tip; acting with the pad centre instead would miss
                # by the whole tool length, so nothing is moved.
                return {
                    "ok": False, "stage": "tool_offset", "reason": "TOOL_OFFSET_UNMEASURED",
                    "error": "measure_held_tip failed; pass tool_offset_local_m / tool_offset_m explicitly or re-measure",
                    "detail": mt,
                }
            off_local = np.asarray(mt["tool_offset_local_m"], dtype=np.float64)
            off_source = "MEASURED"
        else:
            off_local = np.zeros(3, dtype=np.float64)
            off_source = "NONE_PAD_CENTRE"

        def _tip_to_tcp(p_tip: Sequence[float], p_deg: float, y_deg: float, r_deg: float) -> np.ndarray:
            _, Rf = build_work_flange_pose(p_tip, pitch_down_deg=p_deg, yaw_deg=y_deg, roll_deg=r_deg)
            p_tcp = np.asarray(p_tip, dtype=np.float64).reshape(3) - (Rf @ off_local)
            return p_tcp

        def _cur_tip() -> np.ndarray:
            obs_c = self.bridge.latest_obs()
            q_c = self._read_arm_q(obs_c, arm)
            T_c = self.cal.get_tcp_T_world(arm, q_c)
            return T_c[:3, 3] + (T_c[:3, :3] @ off_local)

        def _invalid_move(move):
            return motion_failed(move) or move.get("in_hand_slip_detected")

        standoff = float(pre_standoff_m)
        pre_tip = t_tip - standoff * a
        # Keep the offset feature on the requested axis, even beyond vertical.
        angles=(pitch_down_deg,yaw_deg,roll_deg)
        state=motion.State.observe(self)
        try:
            pre=motion.compile_motion(self,state,arm,pre_tip-R_f0@off_local,angles,
                    vmax=MotionRegime.LOADED_CLOSED_RIGID,route=True,terminal_contact=True)
            stroke=motion.compile_motion(self,state.after(arm,pre.path[-1]),arm,
                    t_tip+insert_depth_m*a-R_f0@off_local,angles,
                    vmax=MotionRegime.SPIRAL_CONTACT_DESCENT,min_table_mm=-22.,cartesian=True,
                    scene=False,tracked=False)
        except motion.Infeasible as exc:
            return dict(exc.receipt,released=False,stage="preflight")
        if dry_run:
            return dict(ok=True,dry_run=True,steps=0,released=False,
                        estimated_steps=len(pre.path)+len(stroke.path),
                        pre_standoff_m=standoff,pre=pre.summary(),advance=stroke.summary(),
                        tool_offset_source=off_source,
                        scope="approach and rigid axial advance only. Search, refinement, bracing, pivot and release are conditional")
        mv_h=self._stream_motion(pre,strict=True)
        if _invalid_move(mv_h):
            return {"ok": False, "stage": "pre_standoff", "released": False, "detail": mv_h}
        used_pitch = float(mv_h.get("used_pitch_deg", pitch_down_deg))

        # Stage 1: Optional 3D orthogonal-plane IBVS refinement (Kp=0.55) if receptacle_prompt supplied
        if receptacle_prompt:
            cam_w = f"cam_{arm}_wrist"
            for _ in range(2):
                obs_v = self.bridge.latest_obs()
                paths = self._record_obs(obs_v, save_disk=True)
                seg_cam = cam_w
                seg = self.perception.segment(image_path=paths[cam_w], prompt=receptacle_prompt, threshold=0.25, max_masks=1)
                if not seg.get("masks"):
                    seg_cam = "cam_head"
                    seg = self.perception.segment(image_path=paths["cam_head"], prompt=receptacle_prompt, threshold=0.25, max_masks=1)
                if seg.get("masks"):
                    u_m, v_m = seg["masks"][0]["centroid_uv"]
                    orig, d_ray = self.cal.pixel_ray_world(u_m, v_m, seg_cam, obs_v)
                    denom = float(np.dot(d_ray, a))
                    if abs(denom) > 0.12:
                        s_hit = float(np.dot(t_tip - orig, a)) / denom
                        if 0.05 < s_hit < 2.5:
                            pt_est = orig + s_hit * d_ray
                            err_vec = pt_est - t_tip
                            du = float(np.dot(err_vec, e_u))
                            dv = float(np.dot(err_vec, e_v))
                            err_mag = math.hypot(du, dv)
                            if 0.001 < err_mag < 0.025:
                                t_tip = t_tip + 0.55 * (du * e_u + dv * e_v)
                                pre_tip = t_tip - standoff * a
                                correction = self.move_to(
                                    arm, _tip_to_tcp(pre_tip, used_pitch, yaw_deg, roll_deg),
                                    pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg, speed="approach",
                                )

                                if _invalid_move(correction):
                                    return {"ok": False, "stage": "refine", "released": False, "detail": correction}

        obs_standoff = self.bridge.latest_obs()
        jaw_before_insert_mm = float(
            estimated_jaw_gap_mm(self._read_grip(obs_standoff, arm), g_cmd=self._latched_grip[arm])
        )

        # Stage 2: Optional zero-prior gentle light-touch optical-flow mobility probe along `axis_dir`
        if probe_mobility:
            obs_pre = self.bridge.latest_obs()
            rgb_h_0 = np.asarray(obs_pre["vision"]["cam_head"]["color"], dtype=np.uint8).copy()
            uv_t = self.cal.project_world_to_pixel(t_tip, "cam_head", obs_pre)
            head_box = [uv_t[0] - 35, uv_t[1] - 35, uv_t[0] + 35, uv_t[1] + 35] if uv_t else None

            touch_tip = t_tip - 0.004 * a
            mv_touch = self.move_to(
                arm, _tip_to_tcp(touch_tip, used_pitch, yaw_deg, roll_deg),
                pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
                speed="spiral", cartesian=True, guard_contact=True, min_table_mm=-18.0,
            )
            if _invalid_move(mv_touch):
                return {"ok": False, "stage": "touch", "released": False, "detail": mv_touch}
            obs_post_touch = self.bridge.latest_obs()
            rgb_h_1 = np.asarray(obs_post_touch["vision"]["cam_head"]["color"], dtype=np.uint8)
            head_flow_px, _, _ = measure_optical_flow_shift_px(rgb_h_0, rgb_h_1, box_xyxy=head_box)

            mobility = "FIXED_RIGID"
            braced = False
            if head_flow_px > 1.5 and not mv_touch.get("stalled", False):
                mobility = "MOVABLE_LIGHT"
                back = self.move_to(
                    arm, _tip_to_tcp(pre_tip, used_pitch, yaw_deg, roll_deg),
                    pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg, speed="approach",
                )
                if _invalid_move(back):
                    return {"ok": False, "stage": "backoff", "released": False, "detail": back}
                idle_arm = "right" if arm == "left" else "left"
                if self._holding[idle_arm] is None:
                    br = self.brace_receptacle(idle_arm, t_tip, arm, axis_dir=a)
                    if br.get("ok"):
                        mobility = "BRACED_RIGID"
                        braced = True
            if obj_id and obj_id in self.ledger.objects:
                self.ledger.objects[obj_id].mobility = mobility
        else:
            mobility = "SKIPPED_PROBE"
            braced = False
            head_flow_px = 0.0

        # Stage 3: Axial advance + orthogonal (e_u, e_v) Archimedean micro-spiral + optional tip-pinned axial torsion dither
        depth = abs(float(insert_depth_m))
        mouth = t_tip.copy()
        goal_tip = t_tip + depth * a
        seated = False
        torsion_amp = abs(float(torsion_dither_deg))
        phi_locked_deg = 0.0
        _, R_f_base = build_work_flange_pose(t_tip, pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg)

        def _torsion_tip_pose(p_tip_des: np.ndarray, phi_deg: float, dp_wob: float = 0.0, dy_wob: float = 0.0) -> Tuple[np.ndarray, float, float, float]:
            if abs(phi_deg) <= 1e-4:
                p_out = float(used_pitch + dp_wob)
                y_out = float(yaw_deg + dy_wob)
                r_out = float(roll_deg)
                return _tip_to_tcp(p_tip_des, p_out, y_out, r_out), p_out, y_out, r_out
            R_wob = build_work_flange_pose(
                p_tip_des,
                pitch_down_deg=float(used_pitch + dp_wob),
                yaw_deg=float(yaw_deg + dy_wob),
                roll_deg=float(roll_deg),
            )[1]
            R_rot = axis_angle_to_R(a, phi_deg) @ R_wob
            p_out, y_out, r_out = flange_R_to_pyr_deg(R_rot, default_yaw_deg=yaw_deg)
            p_tcp_out = np.asarray(p_tip_des, dtype=np.float64).reshape(3) - (R_rot @ off_local)
            return p_tcp_out, p_out, y_out, r_out

        mv_ins = self.move_to(
            arm, _tip_to_tcp(goal_tip, used_pitch, yaw_deg, roll_deg),
            pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
            speed="spiral", cartesian=True, guard_contact=True, min_table_mm=-22.0,
        )
        cur_tip = _cur_tip()
        axial_prog = float(np.dot(cur_tip - t_tip, a))
        best_axial_prog = axial_prog
        uv_locked = np.zeros(3, dtype=np.float64)
        seat_tol = min(0.007, 0.35 * depth)
        entry_thresh = min(0.005, 0.25 * depth)
        stopped_inside = 0

        def _advance_failed():
            return bool(_invalid_move(mv_ins))

        if not _advance_failed() and axial_prog >= depth - seat_tol:
            seated = True
        elif spiral_radius_m > 0.0 or torsion_amp > 1e-3:
            base_probes = 8 if mobility in ("FIXED_RIGID", "BRACED_RIGID") else 4
            n_probes = max(base_probes, 10) if torsion_amp > 1e-3 else base_probes
            n_pairs = max(1, (n_probes + 1) // 2)
            for k in range(1, n_probes + 1):
                # A shifted payload invalidates the fixed tip offset.
                if _advance_failed():
                    break
                ang = k * (2.0 * math.pi / 5.0)
                r = float(spiral_radius_m) * (k / float(n_probes)) if spiral_radius_m > 0.0 else 0.0
                uv_off = uv_locked + r * (math.cos(ang) * e_u + math.sin(ang) * e_v) if best_axial_prog < entry_thresh else uv_locked.copy()

                # Decay axial torsion amplitude smoothly to 0.0 once bore-mouth entry is achieved to prevent shaft binding
                if torsion_amp > 1e-3:
                    if best_axial_prog >= entry_thresh:
                        decay = 0.0
                    elif best_axial_prog <= 0.001:
                        decay = 1.0
                    else:
                        decay = max(0.0, 1.0 - (best_axial_prog / max(1e-6, entry_thresh)))
                    sgn_phi = 1.0 if (k % 2 == 1) else -1.0
                    pair_frac = ((k + 1) // 2) / float(n_pairs)
                    phi_k = phi_locked_deg + decay * sgn_phi * pair_frac * torsion_amp
                else:
                    decay = 1.0
                    phi_k = 0.0

                # Compliant angular micro-wobble around tip to clear chamfer/bore edges (disabled once inside bore mouth)
                wob_scale = 0.0 if best_axial_prog >= entry_thresh else 1.0
                dyaw = wob_scale * (2.5 * math.sin(ang) if k % 2 == 0 else 0.0)
                dpitch = wob_scale * (2.0 * math.cos(ang) if k % 2 == 0 else 0.0)

                back_tip = t_tip + max(-0.006, axial_prog - 0.006) * a + uv_off
                back_tcp, p_try, y_try, r_try = _torsion_tip_pose(back_tip, phi_k, dp_wob=dpitch, dy_wob=dyaw)
                back = self.move_to(
                    arm, back_tcp,
                    pitch_down_deg=p_try, yaw_deg=y_try, roll_deg=r_try, speed="spiral", cartesian=True, min_table_mm=-22.0,
                )
                if _invalid_move(back):
                    mv_ins = back
                    axial_prog = float((_cur_tip() - mouth) @ a)
                    break
                goal_tcp, p_try, y_try, r_try = _torsion_tip_pose(goal_tip + uv_off, phi_k, dp_wob=dpitch, dy_wob=dyaw)
                mv_ins = self.move_to(
                    arm, goal_tcp,
                    pitch_down_deg=p_try, yaw_deg=y_try, roll_deg=r_try,
                    speed="spiral", cartesian=True, guard_contact=True, min_table_mm=-22.0,
                )
                cur_tip = _cur_tip()
                axial_prog = float(np.dot(cur_tip - t_tip, a))

                if _advance_failed():
                    break
                if axial_prog <= best_axial_prog + 0.0012 and best_axial_prog >= entry_thresh:
                    # The tip is inside the opening and a fresh advance on the same line stops at the same
                    # depth: that is the end of the travel (or a jam that backing off does not free), not a
                    # missed mouth. Further sideways probing cannot help and only costs steps.
                    stopped_inside += 1
                    if stopped_inside >= 2:
                        break
                else:
                    stopped_inside = 0
                if axial_prog > best_axial_prog + 0.0012:
                    best_axial_prog = axial_prog
                    phi_locked_deg = phi_k
                    uv_locked = uv_off.copy()
                    # If bore-mouth entry just unlocked during torsion probe, drive straight along `a` at locked torsion with zero wobble
                    if torsion_amp > 1e-3 and axial_prog >= entry_thresh and axial_prog < depth - seat_tol:
                        lock_tcp, lp, ly, lr = _torsion_tip_pose(goal_tip + uv_locked, phi_locked_deg, dp_wob=0.0, dy_wob=0.0)
                        mv_ins = self.move_to(
                            arm, lock_tcp, pitch_down_deg=lp, yaw_deg=ly, roll_deg=lr,
                            speed="spiral", cartesian=True, guard_contact=True, min_table_mm=-22.0,
                        )
                        cur_tip = _cur_tip()
                        axial_prog = float(np.dot(cur_tip - t_tip, a))
                        best_axial_prog = max(best_axial_prog, axial_prog)

                if axial_prog >= depth - seat_tol:
                    seated = True
                    t_tip = t_tip + uv_off
                    _, used_pitch, yaw_deg, roll_deg = _torsion_tip_pose(t_tip, phi_locked_deg, dp_wob=0.0, dy_wob=0.0)
                    break

            if not seated and abs(phi_locked_deg) > 1e-4:
                _, used_pitch, yaw_deg, roll_deg = _torsion_tip_pose(t_tip, phi_locked_deg, dp_wob=0.0, dy_wob=0.0)

        # A roll around the flange would follow the wrong axis in a side grasp.
        pivot = None
        jaw_pre_pivot = estimated_jaw_gap_mm(self._read_grip(self.bridge.latest_obs(), arm), g_cmd=self._latched_grip[arm])
        if (abs(float(pivot_deg)) > 0.5 and not _advance_failed()
                and abs(jaw_pre_pivot - jaw_before_insert_mm) < IN_HAND_SHIFT_MM):
            if seated:
                pivot = self.pivot_held(arm, a, pivot_deg, off_local)
                if _invalid_move(pivot):
                    mv_ins = pivot
                else:
                    pose = self.get_tcp_pose(arm)
                    used_pitch, yaw_deg, roll_deg = (pose[k] for k in ("pitch_down_deg", "yaw_deg", "roll_deg"))
                axial_prog = float((_cur_tip() - mouth) @ a)
                if axial_prog < depth - seat_tol:
                    seated = False
                    if not _advance_failed():
                        mv_ins = {"ok": False, "reason": "AXIAL_TRAVEL_LOST_DURING_PIVOT"}
            else:
                mv_ins = {"ok": False, "reason": "PIVOT_NEEDS_FULL_ADVANCE"}

        obs_post_ins = self.bridge.latest_obs()
        jaw_after_insert_mm = float(
            estimated_jaw_gap_mm(self._read_grip(obs_post_ins, arm), g_cmd=self._latched_grip[arm])
        )
        in_hand_slip_mm = round(abs(jaw_after_insert_mm - jaw_before_insert_mm), 2)
        self.last_event_wrist_cam = f"cam_{arm}_wrist"
        # The advance is measured at the gripper. If the object moved between the pads on the way (the jaw gap
        # changed by more than pad compliance, same threshold as the contact guard), the gripper's travel is
        # not the object's travel and the depth reached by the tip is unknown.
        shifted_in_grip = bool(in_hand_slip_mm >= IN_HAND_SHIFT_MM or mv_ins.get("in_hand_slip_detected"))
        seated_by_travel = bool(seated)
        if shifted_in_grip or _advance_failed():
            seated = False

        released = False
        used_retract_mode = "none"
        no_support = verify_support_before_release and release_after and not seated
        if _advance_failed() or shifted_in_grip or no_support:
            reason = "INSERT_ADVANCE_FAILED" if _advance_failed() else "UNSEATED_KEEP_GRIP"
            if pivot is not None or mv_ins.get("reason") == "PIVOT_NEEDS_FULL_ADVANCE":
                reason = mv_ins.get("reason") or "PIVOT_INCOMPLETE"
            if shifted_in_grip:
                reason = "HELD_OBJECT_SHIFTED_ON_CONTACT"
            if mv_ins.get("payload_dropped"):
                reason = "PAYLOAD_DROPPED_IN_TRANSIT"
            if braced and self._bracing_arm is not None:
                b_arm = self._bracing_arm
                b_tcp = self.get_tcp_pose(b_arm)["tcp_m"]
                self.move_to(b_arm, [b_tcp[0], b_tcp[1], b_tcp[2] + 0.08], speed="transit")
                self._bracing_arm = None
            cur_tip = _cur_tip()
            cur_z = float(self.get_tcp_pose(arm)["tcp_m"][2])
            self._record_metric(
                step0,
                f"insert(arm={arm}, xyz={[round(float(x),3) for x in t_tip]}, axis={[round(float(x),2) for x in a]})",
                f"Advance {depth*1000:.1f}mm along axis {[round(float(x),2) for x in a]}",
                f"{reason} (axial_prog={axial_prog*1000:.1f}mm), no release command",
                mv_ins.get("tcp_err_mm", [0, 0, 0]),
                float(mv_ins.get("peak_lag_mm", 0.0)),
                "INSERT_RELEASE_ABORTED",
            )
            return {
                "ok": False,
                "reason": reason, "detail": mv_ins,
                "held_object_shifted_in_grip": shifted_in_grip,
                "gripper_travel_complete": seated_by_travel,
                "tip_lateral_error_mm": round(1000. * float(np.linalg.norm(np.cross(cur_tip - mouth, a))), 2),
                "seated": False,
                "released": False,
                "axial_progress_mm": round(axial_prog * 1000.0, 2),
                "target_depth_mm": round(depth * 1000.0, 2),
                "in_hand_slip_mm": in_hand_slip_mm,
                "final_tip_m": [round(float(x), 4) for x in cur_tip],
                "final_z_m": round(cur_z, 4),
            }

        # Sample the distal point while it is still attached to the gripper.
        # Applying the old offset after opening would measure an empty hand.
        cur_tip = _cur_tip()
        lateral = cur_tip - mouth
        lateral -= a * float(lateral @ a)
        failure = None
        retreat = None
        if release_after:
            op = self.open_gripper(arm, steps=ACTUATOR_GRIP_SETTLE_STEPS, target_gap_mm=release_gap_mm)
            released = opened_as_requested(op[f"{arm}_jaw_mm"], release_gap_mm)
            if not released:
                failure = "JAW_OPENING_INCOMPLETE"
            elif self._release_events:
                ev = self._release_events[-1]
                if ev["step"] == self.bridge.step_count and ev["arm"] == arm:
                    # Look at the interaction site even when the gripper is off to one side.
                    ev.update(anchor=mouth, radius=.035)
            use_flange_back = (rmode == "flange_back") or (
                rmode == "auto" and abs(float(used_pitch)) < 35.0 and abs(float(a[2])) > 0.80
            )
            if not released or rmode == "none":
                used_retract_mode = "none"
            elif use_flange_back:
                # Horizontal side-grasp on a vertical insertion axis: back out along -X_flange first
                # so the 72.7 mm distal fingers clear any vertical shaft/column before lifting!
                used_retract_mode = "flange_back"
                T_now = self.cal.get_tcp_T_world(arm, self._read_arm_q(self.bridge.latest_obs(), arm))
                p_back = T_now[:3, 3] - 0.095 * T_now[:3, 0]
                p_back[2] = max(TABLE_Z + 0.010, float(p_back[2]))
                retreat = self.move_to(
                    arm, p_back, pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg, speed="approach"
                )
                if not motion_failed(retreat):
                    retreat = self.move_to(
                        arm, p_back + np.array([0.0, 0.0, 0.045], dtype=np.float64),
                        pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg, speed="transit",
                    )
            else:
                used_retract_mode = "reverse_axis"
                retract_tip = t_tip - (standoff + 0.035) * a
                retreat = self.move_to(
                    arm, _tip_to_tcp(retract_tip, used_pitch, yaw_deg, roll_deg),
                    pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg, speed="transit",
                )

        if retreat is not None and motion_failed(retreat):
            failure = "RETRACT_FAILED"

        if braced and self._bracing_arm is not None:
            b_arm = self._bracing_arm
            b_tcp = self.get_tcp_pose(b_arm)["tcp_m"]
            self.move_to(b_arm, [b_tcp[0], b_tcp[1], b_tcp[2] + 0.08], speed="transit")
            self._bracing_arm = None

        cur_z = float(self.get_tcp_pose(arm)["tcp_m"][2])
        self._record_metric(
            step0,
            f"insert(arm={arm}, xyz={[round(float(x),3) for x in t_tip]}, axis={[round(float(x),2) for x in a]}, depth={depth*1000:.0f}mm)",
            f"Advance {depth*1000:.1f}mm along axis {[round(float(x),2) for x in a]}",
            f"mobility={mobility}, braced={braced}, axial_prog={axial_prog*1000:.1f}mm, seated={seated}, retract={used_retract_mode}"
            + (f", held object shifted in the grip by {in_hand_slip_mm:.1f}mm of jaw gap (tip depth unknown)" if shifted_in_grip else "")
            + (", advance ended inside the opening" if (stopped_inside >= 2 and not seated_by_travel) else ""),
            mv_ins.get("tcp_err_mm", [0, 0, 0]),
            float(mv_ins.get("peak_lag_mm", 0.0)),
            failure or ("PASS" if seated else "CONTACT_BLOCKED"),
        )
        self._last_manip_context = {
            "kind": "insert",
            "obj_id": obj_id,
            "target_xyz": [float(x) for x in t_tip],
            "step": self.bridge.step_count,
        }
        return {
            "ok": failure is None and seated,
            **({"reason": failure or "INCOMPLETE_ADVANCE"} if failure or not seated else {}),
            "pre_standoff_m":standoff,
            "advance":mv_ins,
            "seated": seated,
            "released": released,
            "retract_mode_used": used_retract_mode,
            "axial_progress_mm": round(axial_prog * 1000.0, 2),
            "target_depth_mm": round(depth * 1000.0, 2),
            "pivot": pivot,
            "object_depth_verified": None,
            "locked_torsion_deg": round(float(phi_locked_deg), 2),
            "in_hand_slip_mm": in_hand_slip_mm,
            "held_object_shifted_in_grip": shifted_in_grip,
            "gripper_travel_complete": seated_by_travel,
            "stopped_inside_opening": bool(stopped_inside >= 2 and not seated_by_travel),
            "axis_dir": [round(float(x), 4) for x in a],
            "tool_offset_local_m": [round(float(x), 4) for x in off_local],
            "tool_offset_source": off_source,
            "mobility": mobility,
            "braced": braced,
            "head_flow_px": round(head_flow_px, 2),
            "final_tip_m": [round(float(x), 4) for x in cur_tip],
            "tip_lateral_error_mm": round(1000. * float(np.linalg.norm(lateral)), 2),
            "final_z_m": round(cur_z, 4),
        }

    # -----------------------------------------------------------------------
    # Primitive 6: ctrl.push_or_sweep() — Unconditional Closed-Jaw Single-Point Pusher
    # -----------------------------------------------------------------------

    @_acting_primitive
    def push_or_sweep(
        self,
        arm: str,
        start_xyz: Sequence[float],
        end_xyz: Sequence[float],
        pitch_down_deg: float = 65.0,
        yaw_deg: Optional[float] = None,
        hover_dz: float = 0.075,
        keep_tool_grip: bool = False,
        roll_deg: float = 0.0,
        contact_ref: str = "tcp",
        tool_offset_local_m: Optional[Sequence[float]] = None,
        waypoints: Optional[Sequence[Any]] = None,
        guard_descent: bool = False,
        compliant_z_relief: bool = False,
        target_gap_mm: Optional[float] = None,
        *,
        dry_run=False,
        include_path=False,
    ):
        """Follow a contact path, retaining its measured heights. Verify the object separately.

        waypoints, when supplied, contain the entire stroke including both ends.
        compliant_z_relief accepts the measured guarded entry height up to 6 mm above
        the request. A grip shift interrupts the stroke. A positive result only
        confirms the tool path and withdrawal. Inspect observed_change and RGB.
        """
        pts = np.asarray(waypoints if waypoints is not None else [start_xyz, end_xyz], float)
        if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] != 3 or hover_dz < 0.0:
            return dict(ok=False, steps=0, reason="INVALID_STROKE")
        if yaw_deg is None:
            dx, dy = pts[1, :2] - pts[0, :2]
            yaw_deg = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1e-4 else 90.0
        return contact.run(
            self,
            arm,
            pts,
            (pitch_down_deg, yaw_deg, roll_deg),
            np.array([0.0, 0.0, hover_dz]),
            contact_ref=contact_ref,
            offset=tool_offset_local_m,
            grip=None if keep_tool_grip else target_gap_mm or 0.0,
            guard_entry=guard_descent or compliant_z_relief,
            compliant=compliant_z_relief,
            yield_on_load=False,
            dry_run=dry_run,
            include_path=include_path,
        )

    @_acting_primitive
    def press(
        self,
        arm,
        start_xyz,
        travel_m,
        axis_dir=(0, 0, -1),
        pitch_down_deg=60.0,
        yaw_deg=90.0,
        roll_deg=0.0,
        standoff_m=0.045,
        contact_ref="fingertip",
        tool_offset_local_m=None,
        keep_tool_grip=False,
        *,
        dry_run=False,
        include_path=False,
    ):
        """Load a moving surface along its axis and immediately withdraw on resistance.

        start_xyz is the surface at rest. travel_m bounds the stroke from that
        surface. Verify the effect after unloading. A hard stop is not proof
        that a mechanism latched. Use small travel when the range is uncertain.
        """
        axis = np.array(axis_dir, float).reshape(3)
        norm = np.linalg.norm(axis)
        if not np.isfinite([norm, travel_m, standoff_m]).all() or min(norm, travel_m, standoff_m) <= 0:
            return dict(ok=False, steps=0, reason="INVALID_STROKE")
        axis /= norm
        start = np.array(start_xyz, float)
        return contact.run(
            self,
            arm,
            [start, start + travel_m * axis],
            (pitch_down_deg, yaw_deg, roll_deg),
            -standoff_m * axis,
            contact_ref=contact_ref,
            offset=tool_offset_local_m,
            grip=None if keep_tool_grip else 0.0,
            guard_entry=True,
            compliant=False,
            yield_on_load=True,
            dry_run=dry_run,
            include_path=include_path,
        )

    # -----------------------------------------------------------------------
    # Primitive 7: ctrl.strike() — Unramped Ballistic Impulse Downstroke + 45mm Rebound
    # -----------------------------------------------------------------------

    @_acting_primitive
    def strike(
        self,
        arm: str,
        target_xyz: Sequence[float],
        yaw_deg: float = 90.0,
        pitch_down_deg: float = 55.0,
        roll_deg: float = 0.0,
        rebound_dz: float = 0.045,
        strike_dz: float = 0.014,
        tool_offset_m: Optional[Sequence[float]] = None,
        tool_offset_local_m: Optional[Sequence[float]] = None,
        tool_prompt: Optional[str] = None,
        min_impact_speed_mps: float = 0.45,
    ) -> Dict[str, Any]:
        """Ballistic impulse strike (with optional rigid-body distal tip offset and step-quantization cliff compensation):
        hover +rebound_dz -> unramped zero-deceleration downstroke -> +rebound_dz rebound.
        """
        step0 = self.bridge.step_count
        self._action_log_depth += 1
        try:
            return self._strike_impl(
                step0=step0,
                arm=arm,
                target_xyz=target_xyz,
                yaw_deg=yaw_deg,
                pitch_down_deg=pitch_down_deg,
                roll_deg=roll_deg,
                rebound_dz=rebound_dz,
                strike_dz=strike_dz,
                tool_offset_m=tool_offset_m,
                tool_offset_local_m=tool_offset_local_m,
                tool_prompt=tool_prompt,
                min_impact_speed_mps=min_impact_speed_mps,
            )
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

    def _strike_impl(
        self,
        step0: int,
        arm: str,
        target_xyz: Sequence[float],
        yaw_deg: float,
        pitch_down_deg: float,
        roll_deg: float,
        rebound_dz: float,
        strike_dz: float,
        tool_offset_m: Optional[Sequence[float]],
        tool_offset_local_m: Optional[Sequence[float]],
        tool_prompt: Optional[str],
        min_impact_speed_mps: float = 0.45,
    ) -> Dict[str, Any]:
        t = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        _, R_f0 = build_work_flange_pose(t, pitch_down_deg=pitch_down_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
        if tool_offset_local_m is not None:
            off_local = np.asarray(tool_offset_local_m, dtype=np.float64).reshape(3)
            off_source = "EXPLICIT_LOCAL"
        elif tool_offset_m is not None:
            off_local = R_f0.T @ np.asarray(tool_offset_m, dtype=np.float64).reshape(3)
            off_source = "EXPLICIT_WORLD"
        elif tool_prompt:
            mt = self.measure_held_tip(arm, tool_prompt)
            if not mt.get("ok"):
                # The caller asked for a measured tool tip; acting with the pad centre instead would miss
                # by the whole tool length, so nothing is moved.
                return {
                    "ok": False, "stage": "tool_offset", "reason": "TOOL_OFFSET_UNMEASURED",
                    "error": "measure_held_tip failed; pass tool_offset_local_m / tool_offset_m explicitly or re-measure",
                    "detail": mt,
                }
            off_local = np.asarray(mt["tool_offset_local_m"], dtype=np.float64)
            off_source = "MEASURED"
        else:
            off_local = np.zeros(3, dtype=np.float64)
            off_source = "NONE_PAD_CENTRE"

        def _tip_to_tcp(p_tip: np.ndarray, p_deg: float) -> np.ndarray:
            _, Rf = build_work_flange_pose(p_tip, pitch_down_deg=p_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
            p_tcp = p_tip - (Rf @ off_local)
            p_tcp[2] = max(TABLE_Z + 0.008, float(p_tcp[2]))
            return p_tcp

        def _world_tip_from_q(q_val: np.ndarray) -> np.ndarray:
            T_c = self.cal.get_tcp_T_world(arm, q_val)
            return T_c[:3, 3] + (T_c[:3, :3] @ off_local)

        above_tip = t + np.array([0.0, 0.0, max(0.040, float(rebound_dz))])
        hit_tip = t - np.array([0.0, 0.0, float(strike_dz)])

        mv_a = self.move_to(
            arm, _tip_to_tcp(above_tip, pitch_down_deg),
            pitch_down_deg=pitch_down_deg, yaw_deg=yaw_deg, roll_deg=roll_deg, speed="loaded",
        )
        if motion_failed(mv_a):
            return {"ok": False, "stage": "above", "detail": mv_a}
        used_pitch = float(mv_a.get("used_pitch_deg", pitch_down_deg))

        obs = self.bridge.latest_obs()
        other = "right" if arm == "left" else "left"
        q_above = self._read_arm_q(obs, arm)
        q_other = self._read_arm_q(obs, other)
        jaw_before_mm = float(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=self._latched_grip[arm]))

        sol_hit = self.kin.solve_ik_tcp(
            arm, _tip_to_tcp(hit_tip, used_pitch),
            pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg,
            q_cur=q_above, other_arm_q=q_other, min_table_mm=-18.0,
        )
        impact_tip_vz_mps = 0.0
        strike_steps = 0
        contact_detected = False
        contact_tip_z: Optional[float] = None
        stop_above_cmd_mm = 0.0
        if sol_hit is None:
            mv_s = self.move_to(
                arm, _tip_to_tcp(hit_tip, used_pitch), pitch_down_deg=used_pitch,
                yaw_deg=yaw_deg, roll_deg=roll_deg, speed="strike", guard_contact=False, min_table_mm=-18.0,
            )
            if motion_failed(mv_s):
                return {"ok": False, "stage": "downstroke", "detail": mv_s, "contact_detected": None}
            strike_steps = int(mv_s.get("steps", 0))
            stop_above_cmd_mm = float(_world_tip_from_q(self._read_arm_q(self.bridge.latest_obs(), arm))[2] - hit_tip[2]) * 1000.0
            contact_detected = stop_above_cmd_mm > 4.0
            if contact_detected:
                contact_tip_z = float(hit_tip[2] + stop_above_cmd_mm / 1000.0)
        else:
            # Compensate integer-step quantization cliff (e.g. 2->3 steps at extended reach) so Cartesian tip velocity
            # maintains >= `min_impact_speed_mps` across near and far workspace radii.
            tip_start = _world_tip_from_q(q_above)
            tip_goal = _world_tip_from_q(sol_hit.q)
            tip_drop_m = max(0.010, float(tip_start[2] - tip_goal[2]))
            max_dq = float(np.max(np.abs(sol_hit.q - q_above)))
            vmax_strike = float(MotionRegime.STRIKE_IMPULSE)
            n_nom = max(1, int(math.ceil(max_dq / vmax_strike)))
            pd_gain_est = 0.78
            v_pred = pd_gain_est * tip_drop_m / (n_nom * DT_STEP)
            if v_pred < float(min_impact_speed_mps) and n_nom >= 2:
                n_fast = max(1, int(math.floor((pd_gain_est * tip_drop_m) / (max(0.10, float(min_impact_speed_mps)) * DT_STEP))))
                if n_fast < n_nom:
                    vmax_strike = min(0.185, max(vmax_strike, (max_dq / float(n_fast)) + 1e-4))

            traj_s = self.kin.cosine_ramp_trajectory(
                q_above, sol_hit.q, max_step_rad=vmax_strike, ramp_steps=0, settle_steps=0
            )
            gL, gR = self._latched_grip["left"], self._latched_grip["right"]
            prev_tip = tip_start
            peak_lag_s = 0.0
            for idx_s, q_cmd in enumerate(traj_s):
                is_last = idx_s == len(traj_s) - 1
                if arm == "left":
                    obs_s = self._send_step(q_cmd, gL, q_other, gR, save_disk=is_last)
                else:
                    obs_s = self._send_step(q_other, gL, q_cmd, gR, save_disk=is_last)
                q_act = self._read_arm_q(obs_s, arm)
                cur_tip_s = _world_tip_from_q(q_act)
                vz_down = float(prev_tip[2] - cur_tip_s[2]) / DT_STEP
                if vz_down > impact_tip_vz_mps:
                    impact_tip_vz_mps = vz_down
                prev_tip = cur_tip_s
                lag_s = float(
                    np.linalg.norm(
                        self.cal.get_tcp_T_world(arm, q_cmd)[:3, 3] - self.cal.get_tcp_T_world(arm, q_act)[:3, 3]
                    )
                ) * 1000.0
                if lag_s > peak_lag_s:
                    peak_lag_s = lag_s
            strike_steps = len(traj_s)
            # Did the downstroke hit something? A tip that has come to rest above the commanded depth was stopped
            # by a surface; a tip still travelling has not met one yet, so the hit pose is held for at most two
            # more control periods until it either rests on a surface or arrives at the commanded depth.
            vz_last = vz_down if traj_s else 0.0
            for _hold_i in range(3):
                stop_above_cmd_mm = float(prev_tip[2] - tip_goal[2]) * 1000.0
                resting = abs(vz_last) < max(0.02, 0.10 * impact_tip_vz_mps)
                if stop_above_cmd_mm <= 4.0:
                    break
                if resting:
                    contact_detected = True
                    contact_tip_z = float(prev_tip[2])
                    break
                if _hold_i == 2:
                    break
                if arm == "left":
                    obs_s = self._send_step(sol_hit.q, gL, q_other, gR, save_disk=True)
                else:
                    obs_s = self._send_step(q_other, gL, sol_hit.q, gR, save_disk=True)
                cur_tip_s = _world_tip_from_q(self._read_arm_q(obs_s, arm))
                vz_last = float(prev_tip[2] - cur_tip_s[2]) / DT_STEP
                if vz_last > impact_tip_vz_mps:
                    impact_tip_vz_mps = vz_last
                prev_tip = cur_tip_s
                strike_steps += 1
            q_fin_s = self._read_arm_q(self.bridge.latest_obs(), arm)
            tcp_fin_s = self.cal.get_tcp_T_world(arm, q_fin_s)[:3, 3]
            tcp_des_s = self.cal.get_tcp_T_world(arm, sol_hit.q)[:3, 3]
            err_s = (tcp_fin_s - tcp_des_s) * 1000.0
            mv_s = {
                "ok": True,
                "steps": strike_steps,
                "stalled": False,
                "peak_lag_mm": round(peak_lag_s, 2),
                "tcp_err_mm": [round(float(x), 2) for x in err_s],
                "tcp_m": [round(float(x), 4) for x in tcp_fin_s],
                "impact_tip_vz_mps": round(impact_tip_vz_mps, 3),
            }

        obs_post_s = self.bridge.latest_obs()
        jaw_after_mm = float(estimated_jaw_gap_mm(self._read_grip(obs_post_s, arm), g_cmd=self._latched_grip[arm]))
        jaw_delta_mm = round(abs(jaw_after_mm - jaw_before_mm), 2)

        # Immediate clean rebound >= 45 mm
        mv_r = self.move_to(
            arm, _tip_to_tcp(above_tip, used_pitch),
            pitch_down_deg=used_pitch, yaw_deg=yaw_deg, roll_deg=roll_deg, speed="loaded",
        )

        self._record_metric(
            step0,
            f"strike(arm={arm}, xyz={[round(float(x),3) for x in t]})",
            f"Ballistic impulse strike at {[round(float(x),3) for x in t]} (+{rebound_dz*1000:.0f}mm rebound)",
            f"Strike steps={strike_steps}, tip_vz={impact_tip_vz_mps:.2f}m/s, peak_lag={mv_s.get('peak_lag_mm')}mm, "
            + (
                f"tip stopped on a surface at z={contact_tip_z:.4f} ({stop_above_cmd_mm:.1f}mm above the commanded depth)"
                if contact_detected and contact_tip_z is not None
                else (
                    f"arm reached the commanded depth (tip model z={float(hit_tip[2]):.4f}) with no resistance felt by the arm; "
                    f"a tool that gives way in the jaws can still have hit, so contact is unconfirmed"
                )
            ),
            mv_s.get("tcp_err_mm", [0, 0, 0]),
            float(mv_s.get("peak_lag_mm", 0.0)),
            "REBOUND_FAILED" if motion_failed(mv_r) else ("PASS" if contact_detected else "STRIKE_CONTACT_UNCONFIRMED"),
        )
        rebound_ok = not motion_failed(mv_r)
        # The arm can only confirm a hit when the surface stopped it. A held tool pivots in a two-pad grip on
        # impact, so reaching the commanded depth does not prove a miss: report that case as unknown (None).
        return {
            "ok": rebound_ok,
            "rebound_ok": rebound_ok,
            **({} if rebound_ok else {"reason": "REBOUND_FAILED"}),
            "contact_detected": (True if contact_detected else None),
            "contact_tip_z_m": (None if contact_tip_z is None else round(float(contact_tip_z), 4)),
            "commanded_hit_tip_z_m": round(float(hit_tip[2]), 4),
            "strike_steps": strike_steps,
            "impact_tip_vz_mps": round(impact_tip_vz_mps, 3),
            "jaw_delta_mm": jaw_delta_mm,
            "tool_offset_local_m": [round(float(x), 4) for x in off_local],
            "tool_offset_source": off_source,
            "strike": mv_s,
            "rebound": mv_r,
        }

    # -----------------------------------------------------------------------
    # Auxiliary Continuous Primitives: pour_tilt, turn_wrist, wait_quiescent
    # -----------------------------------------------------------------------

    @_acting_primitive
    def pour_tilt(
        self,
        arm: str,
        pour_xyz: Sequence[float],
        tilt_roll_deg: float = 130.0,
        hold_steps: int = 28,
        pitch_down_deg: Optional[float] = None,
        yaw_deg: float = 90.0,
        start_roll_deg: Optional[float] = None,
        pivot_offset_local_m: Optional[Sequence[float]] = None,
        receiver_radius_m: Optional[float] = None,
        lip_clearance_z_m: float = 0.020,
        upwind_ratio: float = 0.48,
        head_bleed_deg: Optional[float] = 116.0,
        head_bleed_steps: int = 16,
        pour_step_deg: float = 1.6,
        tilt_axis_world: Optional[Sequence[float]] = None,
        avoid_tracked_objects: bool = False,
        obstacle_clearance_m: float = 0.010,
        ignore_obj_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Collision-free upwind pre-tilt entry + lip-pinned SE(3) RCM pour with two-stage hydrostatic head bleed + upright return.

        Physics & geometry guarantees when `pivot_offset_local_m` (`r_local` of vessel spout/lip in grasp flange frame) is provided:
          1. World-horizontal tilt axis (`tilt_axis_world`, defaulting to `[cos(yaw_deg), sin(yaw_deg), 0]`) prevents
             out-of-plane lateral spout whip even when grasped with non-zero `pitch_down_deg` (auto-inherited from current
             held flange pitch when `pitch_down_deg=None`).
          2. Upwind pre-tilt entry (`0 -> ~78 deg`): lifts vertically first, then starts upright safely upwind and elevated
             clear of both tabletop and standing receiver, smoothly gliding the pouring lip onto the target anchor as the
             vessel base swings upward.
          3. Upwind-third lip pinning: when `receiver_radius_m` is supplied (`pour_xyz` = receiver top rim center `[cx, cy, z_rim]`),
             automatically anchors the pouring lip at `pour_xyz - upwind_ratio * R * pour_dir + lip_clearance_z_m * z_hat` so both
             initial Torricelli ballistic jets and final vertical drips land cleanly inside the receiver opening.
          4. Two-stage quasi-static head bleed: steps quasi-statically at `pour_step_deg`/step and pauses `head_bleed_steps` at `head_bleed_deg` to bleed peak hydrostatic head
             without surge splash before advancing to full `tilt_roll_deg` drainage (`hold_steps`), then retraces the
             collision-free arc back to the exact upright orientation (`0 deg`).
        """
        step0_pt = self.bridge.step_count
        self._action_log_depth += 1
        try:
            out_pt = self._pour_tilt_impl(
                arm=arm,
                pour_xyz=pour_xyz,
                tilt_roll_deg=tilt_roll_deg,
                hold_steps=hold_steps,
                pitch_down_deg=pitch_down_deg,
                yaw_deg=yaw_deg,
                start_roll_deg=start_roll_deg,
                pivot_offset_local_m=pivot_offset_local_m,
                receiver_radius_m=receiver_radius_m,
                lip_clearance_z_m=lip_clearance_z_m,
                upwind_ratio=upwind_ratio,
                head_bleed_deg=head_bleed_deg,
                head_bleed_steps=head_bleed_steps,
                pour_step_deg=pour_step_deg,
                tilt_axis_world=tilt_axis_world,
                avoid_tracked_objects=avoid_tracked_objects,
                obstacle_clearance_m=obstacle_clearance_m,
                ignore_obj_ids=ignore_obj_ids,
            )
            if self.bridge.step_count > step0_pt:
                self._record_metric(
                    step0_pt,
                    f"pour_tilt(arm={arm}, tilt={tilt_roll_deg:.0f}deg)",
                    f"Pour around {[round(float(x),3) for x in pour_xyz]} and restore upright",
                    f"Completed in {self.bridge.step_count - step0_pt} steps (ok={out_pt.get('ok')})",
                    [0.0, 0.0, 0.0],
                    0.0,
                    "PASS" if out_pt.get("ok") else "POUR_FAIL",
                )
            return out_pt
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

    def _pour_tilt_impl(
        self,
        arm: str,
        pour_xyz: Sequence[float],
        tilt_roll_deg: float = 130.0,
        hold_steps: int = 28,
        pitch_down_deg: Optional[float] = None,
        yaw_deg: float = 90.0,
        start_roll_deg: Optional[float] = None,
        pivot_offset_local_m: Optional[Sequence[float]] = None,
        receiver_radius_m: Optional[float] = None,
        lip_clearance_z_m: float = 0.020,
        upwind_ratio: float = 0.48,
        head_bleed_deg: Optional[float] = 116.0,
        head_bleed_steps: int = 16,
        pour_step_deg: float = 1.6,
        tilt_axis_world: Optional[Sequence[float]] = None,
        avoid_tracked_objects: bool = False,
        obstacle_clearance_m: float = 0.010,
        ignore_obj_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        p_rcm = np.asarray(pour_xyz, dtype=np.float64).reshape(3)
        total_deg = float(tilt_roll_deg)
        sgn_tilt = 1.0 if total_deg >= 0.0 else -1.0
        abs_total = abs(total_deg)

        obs_init = self.bridge.latest_obs()
        q_arm_init = self._read_arm_q(obs_init, arm)
        T_tcp_init = self.cal.get_tcp_T_world(arm, q_arm_init)
        cur_p_deg, _, cur_r_deg = flange_R_to_pyr_deg(T_tcp_init[:3, :3], default_yaw_deg=float(yaw_deg))

        t_ax: Optional[np.ndarray] = None
        if tilt_axis_world is not None:
            ta = np.asarray(tilt_axis_world, dtype=np.float64).reshape(3)
            tn = float(np.linalg.norm(ta))
            if tn > 1e-9:
                t_ax = ta / tn

        if pivot_offset_local_m is None and t_ax is None:
            p_leg = 30.0 if pitch_down_deg is None else float(pitch_down_deg)
            r0_leg = 0.0 if start_roll_deg is None else float(start_roll_deg)
            mv1 = self.move_to(
                arm, p_rcm, pitch_down_deg=p_leg, yaw_deg=yaw_deg, roll_deg=r0_leg,
                speed="open_container", avoid_tracked_objects=avoid_tracked_objects,
                obstacle_clearance_m=obstacle_clearance_m, ignore_obj_ids=ignore_obj_ids,
            )
            if motion_failed(mv1):
                return {"ok": False, "stage": "position", "detail": mv1}
            used_p = float(mv1.get("used_pitch_deg", p_leg))
            mv2 = self.move_to(
                arm, p_rcm, pitch_down_deg=used_p, yaw_deg=yaw_deg, roll_deg=r0_leg + total_deg,
                speed="open_container", avoid_tracked_objects=avoid_tracked_objects,
                obstacle_clearance_m=obstacle_clearance_m, ignore_obj_ids=ignore_obj_ids,
            )
            obs = self.bridge.latest_obs()
            qL, qR = self._read_arm_q(obs, "left"), self._read_arm_q(obs, "right")
            n_hold = 0 if motion_failed(mv2) else max(1, int(hold_steps))
            for k in range(n_hold):
                self._send_step(qL, self._latched_grip["left"], qR, self._latched_grip["right"], save_disk=(k == n_hold - 1))
            mv3 = self.move_to(
                arm, p_rcm, pitch_down_deg=used_p, yaw_deg=yaw_deg, roll_deg=r0_leg,
                speed="open_container", avoid_tracked_objects=avoid_tracked_objects,
                obstacle_clearance_m=obstacle_clearance_m, ignore_obj_ids=ignore_obj_ids,
            )
            failed = "tilt" if motion_failed(mv2) else ("upright" if motion_failed(mv3) else None)
            return {"ok": failed is None, "stage": failed, "rcm_active": False, "tilt": mv2, "upright": mv3}

        base_p_deg = float(cur_p_deg) if pitch_down_deg is None else float(pitch_down_deg)
        r0 = float(cur_r_deg) if start_roll_deg is None else float(start_roll_deg)

        r_loc = (
            np.asarray(pivot_offset_local_m, dtype=np.float64).reshape(3)
            if pivot_offset_local_m is not None
            else np.zeros(3, dtype=np.float64)
        )
        if t_ax is None:
            yr_rad = math.radians(float(yaw_deg))
            t_ax = np.array([math.cos(yr_rad), math.sin(yr_rad), 0.0], dtype=np.float64)

        # Horizontal pouring direction in world XY: right-hand rotation of +Z around t_ax by sgn_tilt
        pour_vec = sgn_tilt * np.cross(t_ax, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        pv_xy_norm = math.hypot(float(pour_vec[0]), float(pour_vec[1]))
        if pv_xy_norm > 1e-6:
            pour_dir = np.array([pour_vec[0] / pv_xy_norm, pour_vec[1] / pv_xy_norm, 0.0], dtype=np.float64)
        else:
            pour_dir = np.array([1.0 if arm == "left" else -1.0, 0.0, 0.0], dtype=np.float64)

        r_recv = max(0.0, float(receiver_radius_m)) if receiver_radius_m is not None else 0.0
        uw_ratio = float(np.clip(upwind_ratio, -1.0, 1.2))
        if receiver_radius_m is not None:
            p_anchor = p_rcm - (uw_ratio * r_recv) * pour_dir + np.array([0.0, 0.0, max(0.010, float(lip_clearance_z_m))], dtype=np.float64)
        else:
            p_anchor = p_rcm.copy()

        _, Rf_init = build_work_flange_pose(p_anchor, pitch_down_deg=base_p_deg, yaw_deg=float(yaw_deg), roll_deg=r0)
        spout_off_0 = Rf_init @ r_loc
        L_up = max(0.0, float(spout_off_0[2]))

        # Upwind pre-tilt entry standoff & elevation so upright tall vessels clear tabletop & standing receiver
        theta_lock = min(96.0, 0.85 * abs_total)
        d_upwind = max(0.055, 0.65 * L_up + r_recv + 0.045) if L_up > 0.035 else max(0.035, r_recv + 0.025)
        min_entry_tcp_z = max(float(p_anchor[2]) - 0.010, TABLE_Z + (0.140 if L_up > 0.060 else 0.075))
        dz_entry = max(0.035, (min_entry_tcp_z + L_up) - float(p_anchor[2]))

        cos_lock = math.cos(math.radians(theta_lock))

        def _pivot_at(abs_deg: float) -> np.ndarray:
            if abs_deg >= theta_lock or theta_lock <= 1e-6:
                return p_anchor.copy()
            tau = 1.0 - (abs_deg / theta_lock)
            s_xy = tau * tau * (3.0 - 2.0 * tau)
            s_z = max(0.0, (math.cos(math.radians(abs_deg)) - cos_lock) / max(1e-4, 1.0 - cos_lock))
            return p_anchor - (s_xy * d_upwind) * pour_dir + np.array([0.0, 0.0, s_z * dz_entry], dtype=np.float64)

        def _rcm_pose(delta_deg: float, z_relief_m: float = 0.0) -> Tuple[np.ndarray, float, float, float]:
            Rf = axis_angle_to_R(t_ax, delta_deg) @ Rf_init
            po, yo, ro = flange_R_to_pyr_deg(Rf, default_yaw_deg=float(yaw_deg))
            piv = _pivot_at(abs(delta_deg))
            if z_relief_m != 0.0:
                piv = piv + np.array([0.0, 0.0, z_relief_m], dtype=np.float64)
            pt = piv - (Rf @ r_loc)
            pt[2] = max(TABLE_Z + 0.012, float(pt[2]))
            return pt, po, yo, ro

        obs0 = self.bridge.latest_obs()
        other = "right" if arm == "left" else "left"
        q_cur = self._read_arm_q(obs0, arm)
        q_other = self._read_arm_q(obs0, other)
        cur_tcp = self.cal.get_tcp_T_world(arm, q_cur)[:3, 3]

        pt0, p0_d, y0_d, r0_d = _rcm_pose(0.0)
        # If upwind entry is out of outer X reach, trim d_upwind inward while preserving receiver clearance
        if self.kin.solve_ik_tcp(arm, pt0, pitch_down_deg=p0_d, yaw_deg=y0_d, roll_deg=r0_d, q_cur=q_cur, other_arm_q=q_other) is None:
            for scale_u in (0.75, 0.55, 0.40):
                d_try = max(r_recv + 0.035, scale_u * d_upwind)
                pt_try = (p_anchor - d_try * pour_dir + np.array([0.0, 0.0, dz_entry])) - spout_off_0
                pt_try[2] = max(TABLE_Z + 0.015, float(pt_try[2]))
                if self.kin.solve_ik_tcp(arm, pt_try, pitch_down_deg=p0_d, yaw_deg=y0_d, roll_deg=r0_d, q_cur=q_cur, other_arm_q=q_other) is not None:
                    d_upwind = d_try
                    pt0, p0_d, y0_d, r0_d = _rcm_pose(0.0)
                    break

        # Vertical lift before horizontal transit to prevent sideswiping nearby standing receptacles
        entry_wps: List[Tuple[np.ndarray, float, float, float]] = []
        if float(cur_tcp[2]) < float(pt0[2]) - 0.018 and math.hypot(float(cur_tcp[0] - pt0[0]), float(cur_tcp[1] - pt0[1])) > 0.035:
            p_lift = np.array([float(cur_tcp[0]), float(cur_tcp[1]), float(pt0[2])], dtype=np.float64)
            if self.kin.solve_ik_tcp(arm, p_lift, pitch_down_deg=p0_d, yaw_deg=y0_d, roll_deg=r0_d, q_cur=q_cur, other_arm_q=q_other) is not None:
                entry_wps.append((p_lift, p0_d, y0_d, r0_d))
        entry_wps.append((pt0, p0_d, y0_d, r0_d))

        mv1 = self.follow_path(
            arm, entry_wps, speed="open_container",
            avoid_tracked_objects=avoid_tracked_objects,
            obstacle_clearance_m=obstacle_clearance_m,
            ignore_obj_ids=ignore_obj_ids,
        )
        if motion_failed(mv1):
            return {"ok": False, "stage": "rcm_entry", "detail": mv1}

        def _solve_verified_arc(
            deg_list: List[float], q_seed: np.ndarray
        ) -> Tuple[List[Tuple[np.ndarray, float, float, float]], List[np.ndarray], np.ndarray, float]:
            wps: List[Tuple[np.ndarray, float, float, float]] = []
            qs: List[np.ndarray] = []
            qp = q_seed.copy()
            last_d = 0.0
            for d_val in deg_list:
                chosen_wp = None
                chosen_q = None
                for dz_r in (0.0, 0.008, -0.006, 0.016):
                    cand_wp = _rcm_pose(d_val, z_relief_m=dz_r)
                    sol = self.kin.solve_ik_tcp(
                        arm, cand_wp[0], pitch_down_deg=cand_wp[1], yaw_deg=cand_wp[2], roll_deg=cand_wp[3],
                        q_cur=qp, other_arm_q=q_other, min_table_mm=6.0,
                    )
                    if sol is not None:
                        chosen_wp = cand_wp
                        chosen_q = sol.q
                        break
                if chosen_wp is None or chosen_q is None:
                    break
                wps.append(chosen_wp)
                qs.append(chosen_q)
                qp = chosen_q
                last_d = d_val
            return wps, qs, qp, last_d

        step_deg_active = float(np.clip(pour_step_deg, 0.4, 8.0))

        def _stream_quasi_static_arc(q_targets: List[np.ndarray]) -> Dict[str, Any]:
            obs_s = self.bridge.latest_obs()
            q_a = self._read_arm_q(obs_s, arm)
            q_o = self._read_arm_q(obs_s, other)
            gL_s, gR_s = self._latched_grip["left"], self._latched_grip["right"]
            max_dq = min(MotionRegime.GUARDED_APPROACH, max(0.008, math.radians(step_deg_active) * 1.25))
            n_sent = 0
            for idx_q, q_t in enumerate(q_targets):
                diff = q_t - q_a
                n_sub = max(1, int(math.ceil(float(np.max(np.abs(diff))) / max_dq)))
                for ks in range(1, n_sub + 1):
                    q_cmd = q_a + diff * (ks / float(n_sub))
                    is_last = (idx_q == len(q_targets) - 1) and (ks == n_sub)
                    if arm == "left":
                        obs_s = self._send_step(q_cmd, gL_s, q_o, gR_s, save_disk=is_last)
                    else:
                        obs_s = self._send_step(q_o, gL_s, q_cmd, gR_s, save_disk=is_last)
                    n_sent += 1
                q_a = self._read_arm_q(obs_s, arm)
            return {"ok": True, "steps": n_sent}

        obs_e = self.bridge.latest_obs()
        q_e = self._read_arm_q(obs_e, arm)

        # Stage A: Smooth pre-tilt entry glide (0 -> theta_lock) before flow onset
        n_pre = max(4, int(math.ceil(theta_lock / 14.0)))
        degs_pre = [sgn_tilt * (k / float(n_pre)) * theta_lock for k in range(1, n_pre + 1)]
        wps_pre, _, q_after_pre, reached_pre = _solve_verified_arc(degs_pre, q_e)
        if not wps_pre:
            return {"ok": False, "stage": "rcm_pretilt", "error": "Pre-tilt arc IK infeasible"}
        mv_pre = self.follow_path(
            arm, wps_pre, speed="open_container",
            avoid_tracked_objects=avoid_tracked_objects,
            obstacle_clearance_m=obstacle_clearance_m,
            ignore_obj_ids=ignore_obj_ids,
        )
        if motion_failed(mv_pre):
            return {"ok": False, "stage": "rcm_pretilt", "detail": mv_pre}

        # Stage B: Quasi-static hydrostatic head bleed (theta_lock -> min(abs_total, head_bleed_deg)) at pour_step_deg/step
        bleed_cap = (
            min(abs_total, float(head_bleed_deg))
            if (head_bleed_deg is not None and float(head_bleed_deg) > 0.0)
            else abs_total
        )
        mv_bleed = None
        q_curr = self._read_arm_q(self.bridge.latest_obs(), arm)
        max_abs_reached = abs(reached_pre)
        all_down_wps: List[Tuple[np.ndarray, float, float, float]] = list(wps_pre)

        if max_abs_reached >= theta_lock - 1e-6 and bleed_cap > theta_lock + 0.5:
            n_bl = max(2, int(math.ceil((bleed_cap - theta_lock) / step_deg_active)))
            degs_bl = [sgn_tilt * (theta_lock + (k / float(n_bl)) * (bleed_cap - theta_lock)) for k in range(1, n_bl + 1)]
            wps_bl, qs_bl, q_curr, reached_bl = _solve_verified_arc(degs_bl, q_curr)
            if qs_bl:
                mv_bleed = _stream_quasi_static_arc(qs_bl)
                all_down_wps.extend(wps_bl)
                max_abs_reached = abs(reached_bl)
                if max_abs_reached >= bleed_cap - 1e-6 and int(head_bleed_steps) > 0 and abs_total > bleed_cap + 2.0:
                    obs_b = self.bridge.latest_obs()
                    qLb, qRb = self._read_arm_q(obs_b, "left"), self._read_arm_q(obs_b, "right")
                    nb = int(head_bleed_steps)
                    for k in range(nb):
                        self._send_step(qLb, self._latched_grip["left"], qRb, self._latched_grip["right"], save_disk=(k == nb - 1))

        # Stage C: Quasi-static residual drainage (bleed_cap -> abs_total) at pour_step_deg/step + hold_steps dwell
        mv_drain = None
        if abs_total > max_abs_reached + 0.5:
            q_curr = self._read_arm_q(self.bridge.latest_obs(), arm)
            n_dr = max(2, int(math.ceil((abs_total - max_abs_reached) / step_deg_active)))
            degs_dr = [sgn_tilt * (max_abs_reached + (k / float(n_dr)) * (abs_total - max_abs_reached)) for k in range(1, n_dr + 1)]
            wps_dr, qs_dr, _, reached_dr = _solve_verified_arc(degs_dr, q_curr)
            if qs_dr:
                mv_drain = _stream_quasi_static_arc(qs_dr)
                all_down_wps.extend(wps_dr)
                max_abs_reached = abs(reached_dr)

        obs_h = self.bridge.latest_obs()
        qLh, qRh = self._read_arm_q(obs_h, "left"), self._read_arm_q(obs_h, "right")
        n_hold = max(1, int(hold_steps))
        for k in range(n_hold):
            self._send_step(qLh, self._latched_grip["left"], qRh, self._latched_grip["right"], save_disk=(k == n_hold - 1))

        # Stage D: Retrace collision-free upwind arc smoothly back to exact upright orientation (delta_deg = 0.0)
        stride_up = max(1, len(all_down_wps) // 8)
        arc_up = list(reversed(all_down_wps[:-1:stride_up]))
        arc_up.append((pt0, p0_d, y0_d, r0_d))
        mv_up = self.follow_path(
            arm, arc_up, speed="open_container",
            avoid_tracked_objects=avoid_tracked_objects,
            obstacle_clearance_m=obstacle_clearance_m,
            ignore_obj_ids=ignore_obj_ids,
        )
        failed = "upright" if motion_failed(mv_up) else ("partial_arc" if max_abs_reached + .5 < abs_total else None)
        return {
            "ok": failed is None,
            "stage": failed,
            "rcm_active": True,
            "anchor_xyz_m": [round(float(v), 4) for v in p_anchor],
            "entry_tcp_m": [round(float(v), 4) for v in pt0],
            "max_tilt_deg": round(float(sgn_tilt * max_abs_reached), 2),
            "upwind_ratio": round(uw_ratio, 3),
            "head_bleed_deg": round(float(bleed_cap), 2),
            "pour_step_deg": round(step_deg_active, 2),
            "pretilt": mv_pre,
            "bleed": mv_bleed,
            "drain": mv_drain,
            "upright": mv_up,
        }

    @_acting_primitive
    def pivot_held(self, arm, axis_dir, angle_deg, tool_offset_local_m, dry_run=False):
        """Right-handed turn around a world axis through a gripper-local feature.

        Plan from the measured pose and keep the predicted feature stationary.
        A full path must be feasible before motion starts. Measurements assume
        rigid attachment and do not establish how far the object rotated.
        """
        start = self.bridge.step_count
        axis = np.asarray(axis_dir, float).reshape(3)
        offset = np.asarray(tool_offset_local_m, float).reshape(3)
        angle = float(angle_deg)
        if not np.isfinite([*axis, *offset, angle]).all() or np.linalg.norm(axis) < 1e-8 or abs(angle) > 180.:
            return {"ok": False, "reason": "INVALID_AXIS_OR_ANGLE", "steps": 0}
        axis = axis / np.linalg.norm(axis)
        obs = self.bridge.latest_obs()
        q0 = self._read_arm_q(obs, arm)
        other = self._read_arm_q(obs, "right" if arm == "left" else "left")
        pose = self.cal.get_tcp_T_world(arm, q0)
        anchor = pose[:3, 3] + pose[:3, :3] @ offset
        jaw = estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=self._latched_grip[arm])
        vmax = MotionRegime.GUARDED_APPROACH
        n = max(2, math.ceil(abs(math.radians(angle))/vmax))
        for _ in range(4):
            path, prev = [], q0
            for t in np.linspace(0., 1., n+1)[1:]:
                R = axis_angle_to_R(axis, angle*t) @ pose[:3, :3]
                flange = anchor - R @ offset - PAD_CENTER_X * R[:, 0]
                sol = self.kin.solve_ik_flange(
                    arm, flange, R, q_cur=prev, other_arm_q=other, min_table_mm=-22.,
                    finger_m=jaw_gap_mm_to_finger_m(jaw))
                if sol is None or sol.pos_err_mm > .15 or sol.ori_err_deg > .05:
                    return {"ok": False, "reason": "PIVOT_NO_IK", "steps": 0, "at_deg": round(t*angle, 2)}
                prev = sol.q
                path.append(prev)
            ratio = np.max(np.abs(np.diff([q0, *path], axis=0))) / vmax
            if ratio <= 1.00001:
                break
            n = math.ceil(n * ratio * 1.05)
            if n > 4*max(3, math.ceil(abs(math.radians(angle))/vmax)):
                return {"ok": False, "reason": "PIVOT_JOINT_DISCONTINUITY", "steps": 0}
        else:
            return {"ok": False, "reason": "PIVOT_JOINT_RATE", "steps": 0}
        path.append(path[-1])
        if self._latched_grip[arm]<=.18 and jaw>=3.5:
            path=self._retime_for_held_payload(arm,q0,path)
        sweep=motion.Sweep(self,motion.State.observe(self),arm,.003)
        hit=sweep.check(path,-22.,terminal_contact="stroke")
        if hit:
            return dict(ok=False,steps=0,reason="BLOCKED_PATH",first_conflict=hit,checks=sweep.summary())
        if dry_run:
            return dict(ok=True,dry_run=True,steps=0,estimated_steps=len(path),pivot_m=anchor.tolist(),
                        path_id=motion.digest(path),checks=sweep.summary())
        mv=self._execute_arm_trajectory(arm,path[-1],ramp_steps=0,precision_path=path,
                        guard_in_hand_slip=True,abort_on_drop=True,lag_abort_mm=REACH_FAIL_MM)
        mv.update(path_id=motion.digest(path),steps=self.bridge.step_count-start)
        end = self.cal.get_tcp_T_world(arm, self._read_arm_q(self.bridge.latest_obs(), arm))
        drift = (end[:3, 3] + end[:3, :3] @ offset - anchor)*1000.
        error = math.degrees(float(np.linalg.norm(cv2.Rodrigues(end[:3, :3] @ R.T)[0])))
        mv.update(ok=bool(not mv["stalled"] and error <= 3. and np.linalg.norm(drift) <= REACH_TOL_MM),
                  orientation_error_deg=round(error, 2), pivot_error_mm=round(float(np.linalg.norm(drift)), 2),
                  object_rotation_deg=None)
        if not mv["ok"]:
            mv["reason"] = mv.get("stall_reason") or "PIVOT_INCOMPLETE"
        if self._action_log_depth == 0:
            self._record_metric(start, f"pivot_held({arm}, {angle:.1f}deg)", "Turn with the feature fixed",
                                f"orientation error={error:.1f}deg, estimated drift={mv['pivot_error_mm']}mm",
                                mv["tcp_err_mm"], mv["peak_lag_mm"], mv.get("reason", "PASS"))
        return mv

    @_acting_primitive
    def turn_wrist(self, arm: str, delta_j6_deg: float, speed: str = "loaded") -> Dict[str, Any]:
        """Pure in-axis joint6 rotation without XY drift (default 0.080 rad/step for step efficiency)."""
        obs = self.bridge.latest_obs()
        q = self._read_arm_q(obs, arm).copy()
        j6 = q[5]
        q[5] = float(np.clip(j6 + math.radians(float(delta_j6_deg)), SAFE_LO[5], SAFE_HI[5]))
        vel_map = {
            "transit": MotionRegime.EMPTY_TRANSIT_HOME,
            "loaded": MotionRegime.LOADED_CLOSED_RIGID,
            "approach": MotionRegime.GUARDED_APPROACH,
            "spiral": MotionRegime.SPIRAL_CONTACT_DESCENT,
        }
        vmax = vel_map.get(speed, MotionRegime.LOADED_CLOSED_RIGID)
        mv = self._execute_arm_trajectory(arm, q, max_step_rad=vmax, ramp_steps=2, settle_steps=1,
                                          guard_in_hand_slip=True, abort_on_drop=True)
        measured = math.degrees(self._read_arm_q(self.bridge.latest_obs(), arm)[5] - j6)
        commanded = math.degrees(q[5]-j6)
        mv.update(ok=bool(not mv["stalled"] and abs(measured-delta_j6_deg) <= 3.),
                  measured_j6_deg=round(measured, 2), commanded_j6_deg=round(commanded, 2),
                  object_rotation_deg=None)
        if not mv["ok"]:
            mv["reason"] = mv.get("stall_reason") or ("WRIST_LIMIT" if abs(commanded-delta_j6_deg) > .01
                                                      else "WRIST_ROTATION_INCOMPLETE")
        return mv

    @_acting_primitive
    def turn_regrasp(
        self,
        arm: str,
        axis_xyz: Sequence[float],
        total_deg: float,
        stroke_deg: float = 310.0,
        pitch_down_deg: float = 88.0,
        start_yaw_deg: float = 90.0,
        dz_per_360_m: float = 0.0,
        open_width: float = 0.65,
        close_target: float = 0.0,
        lift_rewind_m: float = 0.0,
    ) -> Dict[str, Any]:
        """High-efficiency continuous ratcheting rotation around a vertical axis using full-span J6 wrist spin.

        When `pitch_down_deg >= 82 deg` (vertical tool axis `[0, 0, -1]`), `joint6` (`[-3.06, +3.06] rad`)
        coincides directly with the vertical rotation axis (`dq6 > 0` = CW from above `total_deg < 0`;
        `dq6 < 0` = CCW from above `total_deg > 0`), allowing up to `320 deg` per stroke with ZERO XY
        wobble and ~80 steps per full revolution (2.4x faster than 150-deg Cartesian yaw sweeps).
        """
        step0 = self.bridge.step_count
        self._action_log_depth += 1
        try:
            return self._turn_regrasp_impl(
                step0=step0,
                arm=arm,
                axis_xyz=axis_xyz,
                total_deg=total_deg,
                stroke_deg=stroke_deg,
                pitch_down_deg=pitch_down_deg,
                start_yaw_deg=start_yaw_deg,
                dz_per_360_m=dz_per_360_m,
                open_width=open_width,
                close_target=close_target,
                lift_rewind_m=lift_rewind_m,
            )
        finally:
            self._action_log_depth = max(0, self._action_log_depth - 1)

    def _turn_regrasp_impl(
        self,
        step0: int,
        arm: str,
        axis_xyz: Sequence[float],
        total_deg: float,
        stroke_deg: float,
        pitch_down_deg: float,
        start_yaw_deg: float,
        dz_per_360_m: float,
        open_width: float,
        close_target: float,
        lift_rewind_m: float,
    ) -> Dict[str, Any]:
        p = np.asarray(axis_xyz, dtype=np.float64).reshape(3).copy()
        # World XY rotation sign: total_deg < 0 => CW from above => dq6 > 0 when link6 points -Z
        world_sgn = 1.0 if float(total_deg) >= 0.0 else -1.0
        dq6_sgn = -world_sgn
        rem = abs(float(total_deg))
        other = "right" if arm == "left" else "left"
        completed_deg = 0.0
        stroke_log: List[Dict[str, Any]] = []
        failure = None

        def run_stroke(path, degrees, vertical):
            """Track signed wrist progress, excluding the unloaded rewind."""
            obs = self.bridge.latest_obs()
            qs = self._read_arm_q(obs, arm).copy()
            qo = self._read_arm_q(obs, other)
            gL, gR = self._latched_grip["left"], self._latched_grip["right"]
            cmd = self._latched_grip[arm]
            gaps = [estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=cmd)]
            if not jaws_blocked(gaps[0], cmd):
                return False
            for idx, q in enumerate(path):
                left, right = (q, qo) if arm == "left" else (qo, q)
                obs = self._send_step(left, gL, right, gR, save_disk=idx == len(path)-1)
                gaps.append(estimated_jaw_gap_mm(self._read_grip(obs, arm), g_cmd=cmd))
            qe = self._read_arm_q(obs, arm)
            end = self.cal.get_tcp_T_world(arm, qe)
            if vertical:
                angle = dq6_sgn * math.degrees(float(qe[5]-qs[5]))
            else:
                # The oblique sweep is at most 165 degrees, so the relative
                # rotation about world Z has an unambiguous principal angle.
                delta = end[:3, :3] @ self.cal.get_tcp_T_world(arm, qs)[:3, :3].T
                angle = world_sgn * math.degrees(math.atan2(delta[1, 0], delta[0, 0]))
            stroke_log.append({
                "jaw_mm": round(gaps[0], 2), "min_jaw_mm": round(min(gaps), 2),
                "gripped": jaws_blocked(min(gaps), cmd),
                "rot_deg": round(angle, 1), "rot_cmd_deg": round(degrees, 1),
                "z_above_cmd_mm": round(float(end[2, 3] - self.cal.get_tcp_T_world(arm, path[-1])[2, 3])*1000., 2),
            })
            return True

        def stroke_failure():
            row = stroke_log[-1]
            if not row["gripped"]:
                return "GRIP_UNCONFIRMED"
            if row["rot_cmd_deg"] - row["rot_deg"] > min(15., max(2., .5*row["rot_cmd_deg"])):
                return "WRIST_ROTATION_INCOMPLETE"
            return None

        if rem <= 1.0:
            return {"ok": True, "completed_deg": 0., "commanded_deg": 0., "strokes": 0, "steps_used": 0,
                    "object_rotation_deg": None, "final_z_m": float(self.cal.get_tcp_T_world(
                        arm, self._read_arm_q(self.bridge.latest_obs(), arm))[2, 3])}

        obs = self.bridge.latest_obs()
        q_cur = self._read_arm_q(obs, arm)
        q_other = self._read_arm_q(obs, other)

        # Prefer vertical pitch (88..85 deg) for pure-J6 310-deg full-span strokes; fall back to Cartesian sweep if unreachable
        base_sol = None
        used_pitch = float(pitch_down_deg)
        for p_try in (max(86.0, float(pitch_down_deg)), 88.0, 84.0, 78.0, 70.0):
            s = self.kin.solve_ik_tcp(
                arm, p, pitch_down_deg=p_try, yaw_deg=start_yaw_deg,
                q_cur=q_cur, other_arm_q=q_other, min_table_mm=-20.0,
            )
            if s is not None:
                base_sol = s
                used_pitch = float(p_try)
                break
        if base_sol is None:
            return {"ok": False, "error": f"IK infeasible for turn_regrasp at {list(p)}"}

        if used_pitch >= 82.0:
            # Pure J6 coaxial mode: full [-2.82, +2.82] rad (323 deg) stroke per cycle!
            j6_lim = 2.82
            max_j6_stroke_deg = math.degrees(2.0 * j6_lim)
            stroke = max(45.0, min(max_j6_stroke_deg, abs(float(stroke_deg))))
            j6_start = -dq6_sgn * math.radians(0.5 * stroke)
            j6_stop = dq6_sgn * j6_lim

            initially_holding = self._latched_grip[arm] < (float(open_width) - 0.05)
            avail_first_deg = math.degrees(abs(j6_stop - q_cur[5])) if (dq6_sgn * (j6_stop - q_cur[5])) > 0 else 0.0

            if initially_holding and avail_first_deg >= 25.0:
                # Keep jaws CLOSED on Stroke 1 so an unengaged mating part never slips off before initial threads lock!
                q_engage = base_sol.q.copy()
                q_engage[5] = float(np.clip(q_cur[5], SAFE_LO[5], SAFE_HI[5]))
                engagement = self._execute_arm_trajectory(arm, q_engage, max_step_rad=MotionRegime.GUARDED_APPROACH, ramp_steps=1, settle_steps=1)
            else:
                # Gripper is open (or already at J6 stop): pre-wind open jaws to j6_start at axis_xyz before first close
                if initially_holding:
                    self.close_gripper(arm, target=float(open_width), steps=3)
                q_engage = base_sol.q.copy()
                q_engage[5] = float(np.clip(j6_start, SAFE_LO[5], SAFE_HI[5]))
                engagement = self._execute_arm_trajectory(arm, q_engage, max_step_rad=MotionRegime.EMPTY_TRANSIT_HOME, ramp_steps=2, settle_steps=1)

            if engagement["stalled"] or engagement["residual_norm_mm"] > REACH_FAIL_MM:
                return {"ok": False, "stage": "engage", "detail": engagement, "completed_deg": 0.}
            first_cycle = True
            while rem > 1.0:
                if not (first_cycle and initially_holding and avail_first_deg >= 25.0):
                    self.close_gripper(arm, target=close_target, steps=ACTUATOR_GRIP_SETTLE_STEPS)
                first_cycle = False

                obs = self.bridge.latest_obs()
                q_s = self._read_arm_q(obs, arm).copy()
                q_other = self._read_arm_q(obs, other)
                max_to_stop_deg = max(0.0, math.degrees(dq6_sgn * (j6_stop - q_s[5])))
                cur_stroke = min(stroke, rem, max_to_stop_deg)
                cur_rad = math.radians(cur_stroke)

                # Compute target posture at new Z (if threaded descent dz_per_360_m != 0) while driving J6 monotonically
                z_next = max(TABLE_Z + 0.006, float(p[2] + dz_per_360_m * (cur_stroke / 360.0)))
                if abs(z_next - p[2]) > 1e-6:
                    sol_z = self.kin.solve_ik_tcp(
                        arm, [p[0], p[1], z_next], pitch_down_deg=used_pitch, yaw_deg=start_yaw_deg,
                        q_cur=q_s, other_arm_q=q_other, min_table_mm=-20.0,
                    )
                    if sol_z is None:
                        failure = "AXIAL_FEED_IK_FAILED"
                        break
                    q_goal = sol_z.q.copy()
                else:
                    q_goal = q_s.copy()
                q_goal[5] = float(np.clip(q_s[5] + dq6_sgn * cur_rad, SAFE_LO[5], SAFE_HI[5]))
                actual_rot_deg = math.degrees(abs(q_goal[5] - q_s[5]))
                if actual_rot_deg < 1e-4:
                    failure = "WRIST_LIMIT"
                    break

                # Stream loaded J6 spin at 0.165 rad/step (light wrist inertia, smooth vertical feed)
                traj_spin = self.kin.cosine_ramp_trajectory(q_s, q_goal, max_step_rad=0.165, ramp_steps=1, settle_steps=0)
                if not run_stroke(traj_spin, actual_rot_deg, True):
                    failure = "GRIP_UNCONFIRMED"
                    break
                p[2] = z_next
                completed_deg += actual_rot_deg
                rem -= actual_rot_deg
                failure = stroke_failure()
                if failure:
                    break

                if rem > 1.0:
                    # Release jaw quickly (3 steps) and fast-rewind J6 in-place at 0.195 rad/step
                    self.close_gripper(arm, target=float(np.clip(open_width, 0.45, 1.0)), steps=3)
                    obs = self.bridge.latest_obs()
                    q_cur_w = self._read_arm_q(obs, arm).copy()
                    gL, gR = self._latched_grip["left"], self._latched_grip["right"]
                    if lift_rewind_m > 0.002:
                        lift = self.move_to(arm, [p[0], p[1], p[2] + lift_rewind_m], pitch_down_deg=used_pitch, yaw_deg=start_yaw_deg, speed="transit")
                        if motion_failed(lift):
                            failure = "REWIND_LIFT_FAILED"
                            break
                        q_cur_w = self._read_arm_q(self.bridge.latest_obs(), arm).copy()
                    q_rew = q_cur_w.copy()
                    q_rew[5] = float(np.clip(j6_start, SAFE_LO[5], SAFE_HI[5]))
                    traj_rew = self.kin.cosine_ramp_trajectory(q_cur_w, q_rew, max_step_rad=0.195, ramp_steps=0, settle_steps=0)
                    for idx, q_cmd in enumerate(traj_rew):
                        if arm == "left":
                            self._send_step(q_cmd, gL, q_other, gR, save_disk=(idx == len(traj_rew) - 1))
                        else:
                            self._send_step(q_other, gL, q_cmd, gR, save_disk=(idx == len(traj_rew) - 1))
                    if lift_rewind_m > 0.002:
                        sol_d = self.kin.solve_ik_tcp(arm, p, pitch_down_deg=used_pitch, yaw_deg=start_yaw_deg, q_cur=q_rew, other_arm_q=q_other, min_table_mm=-20.0)
                        if sol_d is None:
                            failure = "REENGAGE_IK_FAILED"
                            break
                        qd = sol_d.q.copy()
                        qd[5] = q_rew[5]
                        down = self._execute_arm_trajectory(arm, qd, max_step_rad=MotionRegime.GUARDED_APPROACH, ramp_steps=1, settle_steps=1)
                        if down["stalled"] or down["residual_norm_mm"] > REACH_FAIL_MM:
                            failure = "REENGAGE_BLOCKED"
                            break
        else:
            # Oblique fallback (<82 deg pitch): multi-waypoint Cartesian yaw sweep up to 165 deg/stroke
            stroke = max(30.0, min(165.0, abs(float(stroke_deg))))
            yaw_a = float(start_yaw_deg)
            while rem > 1.0:
                cur_stroke = min(stroke, rem)
                engage = self.move_to(arm, p, pitch_down_deg=used_pitch, yaw_deg=yaw_a, speed="approach")
                if motion_failed(engage):
                    failure = "ENGAGE_FAILED"
                    break
                n_seg = max(3, int(math.ceil(cur_stroke / 30.0)))
                obs = self.bridge.latest_obs()
                q_prev = self._read_arm_q(obs, arm)
                q_other = self._read_arm_q(obs, other)
                q_sweep: List[np.ndarray] = []
                for k in range(1, n_seg + 1):
                    frac = k / float(n_seg)
                    yk = yaw_a + world_sgn * cur_stroke * frac
                    zk = max(TABLE_Z + 0.006, float(p[2] + (dz_per_360_m * (cur_stroke * frac / 360.0))))
                    sol = self.kin.solve_ik_tcp(
                        arm, [p[0], p[1], zk], pitch_down_deg=used_pitch, yaw_deg=yk,
                        q_cur=q_prev, other_arm_q=q_other, min_table_mm=-20.0,
                    )
                    if sol is None:
                        failure = "SWEEP_IK_FAILED"
                        break
                    seg = self.kin.cosine_ramp_trajectory(q_prev, sol.q, max_step_rad=MotionRegime.LOADED_CLOSED_RIGID, ramp_steps=0, settle_steps=0)
                    q_sweep.extend(seg)
                    q_prev = sol.q
                if failure:
                    break
                self.close_gripper(arm, target=close_target, steps=ACTUATOR_GRIP_SETTLE_STEPS)
                if not run_stroke(q_sweep, cur_stroke, False):
                    failure = "GRIP_UNCONFIRMED"
                    break
                p[2] = zk
                completed_deg += cur_stroke
                rem -= cur_stroke
                failure = stroke_failure()
                if failure:
                    break
                if rem > 1.0:
                    self.open_gripper(arm, steps=ACTUATOR_GRIP_SETTLE_STEPS)
                    if lift_rewind_m > .002:
                        lift = self.move_to(arm, [p[0], p[1], p[2]+lift_rewind_m], pitch_down_deg=used_pitch,
                                            yaw_deg=yaw_a + world_sgn*cur_stroke, speed="transit")
                        if motion_failed(lift):
                            failure = "REWIND_LIFT_FAILED"
                            break

        strokes_done = len(stroke_log)
        gripped_n = sum(1 for sl in stroke_log if sl["gripped"])
        rot_short = max([0.] + [sl["rot_cmd_deg"] - sl["rot_deg"] for sl in stroke_log])
        z_short = max([0.] + [sl["z_above_cmd_mm"] for sl in stroke_log])
        if failure == "GRIP_UNCONFIRMED" and gripped_n == 0:
            failure = "NOTHING_GRIPPED"
        tr_ok = failure is None and rem <= 1. and gripped_n > 0
        tr_tag = (
            (failure or "TURN_INCOMPLETE") if not tr_ok
            else ("WARN_TURN_NOT_FOLLOWED" if (gripped_n < len(stroke_log) or rot_short > 15.0 or z_short > 2.5) else "PASS")
        )
        self._record_metric(
            step0,
            f"turn_regrasp(arm={arm}, total_deg={total_deg:.0f}, strokes={strokes_done})",
            f"Rotate {total_deg:.0f} deg around {[round(float(x),3) for x in p]}",
            f"Commanded {completed_deg:.0f} deg in {self.bridge.step_count - step0} steps (commanded final_z={p[2]:.4f}m)"
            + (
                ""
                if not stroke_log
                else (
                    f"; strokes with something between the jaws: {gripped_n}/{len(stroke_log)}, "
                    f"wrist rotation short of command by up to {rot_short:.0f} deg, "
                    f"TCP ended up to {z_short:.1f}mm above the commanded axial feed"
                )
            ),
            [0.0, 0.0, 0.0],
            0.0,
            tr_tag,
        )
        out_tr: Dict[str, Any] = {
            "ok": bool(tr_ok),
            "commanded_deg": round(completed_deg, 1),
            "completed_deg": round(completed_deg, 1),
            "measured_wrist_deg": round(sum(row["rot_deg"] for row in stroke_log), 1),
            "object_rotation_deg": None,
            "measured_tcp_z_m": round(float(self.cal.get_tcp_T_world(
                arm, self._read_arm_q(self.bridge.latest_obs(), arm))[2, 3]), 4),
            "strokes": strokes_done,
            "steps_used": self.bridge.step_count - step0,
            "final_z_m": round(float(p[2]), 4),
        }
        if stroke_log:
            out_tr.update({
                "gripped_strokes": gripped_n,
                "max_rotation_shortfall_deg": round(rot_short, 1),
                "max_z_above_commanded_feed_mm": round(z_short, 2),
                "stroke_log": stroke_log,
            })
        if not tr_ok:
            out_tr["reason"] = failure or "TURN_INCOMPLETE"
        return out_tr

    def wait_quiescent(self, max_steps: int = 80, flow_thresh_px: float = 0.8, quiet_streak: int = 6) -> Dict[str, Any]:
        """Hold arms completely still until external scene optical flow decays below threshold."""
        step0_wq = self.bridge.step_count
        obs = self.bridge.latest_obs()
        qL, qR = self._read_arm_q(obs, "left"), self._read_arm_q(obs, "right")
        gL, gR = self._latched_grip["left"], self._latched_grip["right"]
        prev_rgb = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8).copy()
        streak = 0
        steps_waited = 0
        last_flow = 0.0
        for k in range(max(1, int(max_steps))):
            obs = self._send_step(qL, gL, qR, gR, save_disk=(k % 10 == 0))
            steps_waited += 1
            cur_rgb = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)
            flow, _, _ = measure_optical_flow_shift_px(prev_rgb, cur_rgb)
            prev_rgb = cur_rgb.copy()
            last_flow = flow
            if flow <= flow_thresh_px:
                streak += 1
                if streak >= quiet_streak:
                    break
            else:
                streak = 0
        self._record_obs(self.bridge.latest_obs(), save_disk=True)
        if self._action_log_depth == 0 and steps_waited > 0:
            self._record_metric(
                step0_wq,
                f"wait_quiescent(max_steps={max_steps})",
                "Hold still until scene optical flow quiescent",
                f"Waited {steps_waited} steps (last_flow={last_flow:.2f}px, quiescent={streak >= quiet_streak})",
                [0.0, 0.0, 0.0],
                0.0,
                "PASS",
            )
        return {"ok": True, "steps_waited": steps_waited, "last_flow_px": round(last_flow, 2), "quiescent": streak >= quiet_streak}

    def wait_for_scene_event(
        self,
        max_steps: int = 160,
        max_onset_wait: int = 75,
        onset_flow_px: float = 1.35,
        onset_diff_l1: float = 2.6,
        quiet_flow_px: float = 0.65,
        quiet_streak: int = 8,
        roi_xyxy: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Hold both arms completely motionless (`0.0 rad` delta) until an external scene event
        (actor/demonstration/dynamic motion) BOTH begins (`onset`) AND returns to sustained quiescence.

        Unlike `wait_quiescent` (which exits immediately if called before an external motion begins),
        this primitive waits up to `max_onset_wait` steps for motion onset first, then exits 8 steps
        after motion settles — avoiding blind 200-step fixed sleep loops.
        """
        step0_ev = self.bridge.step_count
        obs = self.bridge.latest_obs()
        qL, qR = self._read_arm_q(obs, "left"), self._read_arm_q(obs, "right")
        gL, gR = self._latched_grip["left"], self._latched_grip["right"]
        init_rgb = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8).copy()
        prev_rgb = init_rgb.copy()
        H, W = init_rgb.shape[:2]
        if roi_xyxy is not None and len(roi_xyxy) == 4:
            x0, y0, x1, y1 = [int(round(float(v))) for v in roi_xyxy]
            x0, x1 = max(0, min(W - 2, x0)), max(x0 + 2, min(W, x1))
            y0, y1 = max(0, min(H - 2, y0)), max(y0 + 2, min(H, y1))
            box = [x0, y0, x1, y1]
        else:
            box = None

        onset_detected = False
        onset_step: Optional[int] = None
        settled_step: Optional[int] = None
        streak = 0
        steps_waited = 0
        peak_flow = 0.0
        last_flow = 0.0

        for k in range(max(1, int(max_steps))):
            obs = self._send_step(qL, gL, qR, gR, save_disk=(k % 12 == 0))
            steps_waited += 1
            cur_rgb = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)
            flow, _, _ = measure_optical_flow_shift_px(prev_rgb, cur_rgb, box_xyxy=box)
            if box is not None:
                diff_init = float(
                    np.mean(
                        np.abs(
                            cur_rgb[box[1] : box[3], box[0] : box[2]].astype(np.float32)
                            - init_rgb[box[1] : box[3], box[0] : box[2]].astype(np.float32)
                        )
                    )
                )
                step_diff = float(
                    np.mean(
                        np.abs(
                            cur_rgb[box[1] : box[3], box[0] : box[2]].astype(np.float32)
                            - prev_rgb[box[1] : box[3], box[0] : box[2]].astype(np.float32)
                        )
                    )
                )
                tile_diff_init = diff_init
                tile_step_diff = step_diff
            else:
                abs_init = np.abs(cur_rgb.astype(np.float32) - init_rgb.astype(np.float32))
                abs_step = np.abs(cur_rgb.astype(np.float32) - prev_rgb.astype(np.float32))
                diff_init = float(np.mean(abs_init))
                step_diff = float(np.mean(abs_step))
                # 8x8 spatial tile pooling so localized motion on a small workspace object is never diluted below threshold
                th, tw = max(1, H // 8), max(1, W // 8)
                h8, w8 = th * 8, tw * 8
                tile_diff_init = float(np.max(abs_init[:h8, :w8].reshape(8, th, 8, tw, -1).mean(axis=(1, 3, 4))))
                tile_step_diff = float(np.max(abs_step[:h8, :w8].reshape(8, th, 8, tw, -1).mean(axis=(1, 3, 4))))
            prev_rgb = cur_rgb.copy()
            last_flow = flow
            if flow > peak_flow:
                peak_flow = flow

            if not onset_detected:
                if (
                    flow >= float(onset_flow_px)
                    or diff_init >= float(onset_diff_l1)
                    or step_diff >= 1.2
                    or tile_diff_init >= float(onset_diff_l1) * 3.2
                    or tile_step_diff >= 3.0
                ):
                    onset_detected = True
                    onset_step = self.bridge.step_count
                    streak = 0
                elif steps_waited >= int(max_onset_wait) and flow <= float(quiet_flow_px) and step_diff <= 0.45 and tile_step_diff <= 1.6:
                    # External event never started or already completed before call
                    settled_step = self.bridge.step_count
                    break
            else:
                if flow <= float(quiet_flow_px) and step_diff <= 0.55 and tile_step_diff <= 1.6:
                    streak += 1
                    if streak >= int(quiet_streak):
                        settled_step = self.bridge.step_count
                        break
                else:
                    streak = 0

        self._record_obs(self.bridge.latest_obs(), save_disk=True)
        self.frame_history.mark_scene_changed(self.bridge.step_count)
        if self._action_log_depth == 0 and steps_waited > 0:
            self._record_metric(
                step0_ev,
                f"wait_for_scene_event(max_steps={max_steps})",
                "Wait motionless for external motion onset -> quiescence",
                f"Waited {steps_waited} steps (onset={onset_step}, settled={settled_step}, peak_flow={peak_flow:.2f}px)",
                [0.0, 0.0, 0.0],
                0.0,
                "PASS",
            )
        return {
            "ok": True,
            "onset_detected": onset_detected,
            "onset_step": onset_step,
            "settled_step": settled_step,
            "quiescent": settled_step is not None,
            "steps_waited": steps_waited,
            "peak_flow_px": round(peak_flow, 2),
            "last_flow_px": round(last_flow, 2),
        }

    # -----------------------------------------------------------------------
    # Primitive 8: ctrl.finish() — Explicit or Default Terminal Posture Commit
    # -----------------------------------------------------------------------

    @_acting_primitive
    def finish(self, mode=None, force_open_and_home=None, dry_run=False, include_path=False):
        """Requested final posture. Preview the paired route and verify actual apertures and joint error.

        open_and_home and open_only open both hands in place. First ensure
        an appropriate release location. hold_in_place does not change the grip.
        """
        start = self.bridge.step_count
        goal = (
            self.ledger.normalize_terminal_mode(mode)
            if mode is not None
            else self.ledger.effective_terminal_mode()
        )
        if goal is None:
            raise ValueError("Unknown terminal pose")
        if force_open_and_home is not None:
            if force_open_and_home:
                goal = "OPEN_AND_HOME"
            elif goal == "OPEN_AND_HOME":
                goal = "HOLD_IN_PLACE_NO_HOME"
        opened = goal != "HOLD_IN_PLACE_NO_HOME"
        to_home = goal == "OPEN_AND_HOME"
        state = motion.State.observe(self)
        need_open = opened and (
            not to_home
            or any(
                state.held[a]
                or self._latched_grip[a] < 0.99
                or self._read_grip(self.latest_obs(), a) < 0.985
                for a in motion.ARMS
            )
        )
        planned = state
        if opened:
            for arm in motion.ARMS:
                planned = planned.grip(arm, GRIPPER_MAX_OPEN_MM)
        try:
            commands, meta = coordination.home(self, planned) if to_home else ([], {})
            if dry_run:
                if include_path:
                    meta["joint_path"] = np.array(commands)
                return dict(
                    meta,
                    ok=True,
                    dry_run=True,
                    steps=0,
                    mode=goal,
                    opens_both=opened,
                    estimated_steps=len(commands)
                    + (ACTUATOR_GRIP_SETTLE_STEPS if need_open or not opened else 0),
                )
            if mode is not None:
                self.ledger.set_terminal_mode(mode)
            if need_open:
                op = self.open_gripper("both", steps=ACTUATOR_GRIP_SETTLE_STEPS)
                if not all(opened_as_requested(op[a + "_jaw_mm"], None) for a in motion.ARMS):
                    return dict(
                        ok=False,
                        reason="JAW_OPENING_INCOMPLETE",
                        open=op,
                        steps_used=self.bridge.step_count - start,
                    )
                if to_home:
                    commands, meta = coordination.home(self, motion.State.observe(self))
            if not opened:
                for k in range(ACTUATOR_GRIP_SETTLE_STEPS):
                    self._send_step(
                        state.q["left"],
                        self._latched_grip["left"],
                        state.q["right"],
                        self._latched_grip["right"],
                        save_disk=k == 3,
                    )
            for k, (ql, qr) in enumerate(commands):
                self._send_step(ql, 1.0, qr, 1.0, save_disk=k == len(commands) - 1)
        except motion.Infeasible as exc:
            return dict(exc.receipt, steps=self.bridge.step_count - start, mode=goal)
        obs = self.latest_obs()
        errors = {
            a: round(float(np.max(abs(self._read_arm_q(obs, a) - self.q0[a]))), 4) for a in motion.ARMS
        }
        ok = (not to_home or max(errors.values()) < 0.04) and (
            not opened or all(self._read_grip(obs, a) > 0.96 for a in motion.ARMS)
        )
        elapsed = self.bridge.step_count - start
        self._record_metric(
            start,
            f"finish({goal})",
            goal,
            f"Posture in {elapsed} steps, joint deviations from home in radians {errors}",
            [0.0, 0.0, 0.0],
            0.0,
            "PASS" if ok else "TERMINAL_POSTURE_INCOMPLETE",
        )
        out = dict(meta, ok=ok, mode=goal, steps_used=elapsed, max_q_err_rad=errors)
        if not ok:
            out["reason"] = "TERMINAL_POSTURE_INCOMPLETE"
        return out

    def budget_status(self) -> Dict[str, Any]:
        """Return live motion costs and demonstration pace. Remaining steps are unknown."""
        return self.ledger.budget_status(self.bridge.step_count)

    # -----------------------------------------------------------------------
    # Structured Episode Subgoal Plan & Live Progress Checklist API
    # -----------------------------------------------------------------------

    def set_plan(
        self,
        steps: Sequence[str],
        goal_criteria: str = "",
        terminal_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register or replace the episode's structured subgoal checklist (Step 0 = IN_PROGRESS, others = PENDING)."""
        return self.ledger.set_plan(steps, goal_criteria=goal_criteria, terminal_mode=terminal_mode)

    def update_plan(
        self,
        done_idx: Any = None,
        current_idx: Optional[int] = None,
        note: str = "",
        retry_idx: Any = None,
    ) -> Dict[str, Any]:
        """Mark completed subgoals (`done_idx` int or list[int]), advance `current_idx`, or flag `retry_idx` with a brief note."""
        return self.ledger.update_plan(done_idx=done_idx, current_idx=current_idx, note=note, retry_idx=retry_idx)

    def _attach_visual_residual_to_latest(self, key: str, summary: str) -> None:
        """Write or update an object-level visual residual entry on the most recent StepMetricEntry."""
        if not self.ledger.history:
            return
        last = self.ledger.history[-1]
        if not last.obj_visual_residual:
            last.obj_visual_residual = summary
            return
        # Replace existing segment with same key prefix, or append concisely (max 2 object entries per step)
        prefix = summary.split(":", 1)[0].strip()
        parts = [p.strip() for p in last.obj_visual_residual.split(";") if p.strip()]
        replaced = False
        for i, p in enumerate(parts):
            if p.split(":", 1)[0].strip() == prefix:
                parts[i] = summary
                replaced = True
                break
        if not replaced:
            parts.append(summary)
        last.obj_visual_residual = "; ".join(parts[-2:])

    def _auto_backfill_locate_visual_residual(
        self,
        oid: str,
        label: str,
        new_center_m: Sequence[float],
        new_yaw_deg: float,
        prev_belief: Any,
        step_idx: int,
    ) -> None:
        """Automatically backfill object-level 3D visual displacement / goal residual when `locate()` re-observes a manipulated object."""
        if not self.ledger.history or step_idx <= 0:
            return
        last_rec = self.ledger.history[-1]
        new_p = np.asarray(new_center_m, dtype=np.float64).reshape(3)
        ctx = self._last_manip_context

        # Check if this object corresponds to the latest manipulation target or a nearby possibly-moved body
        matched_goal: Optional[np.ndarray] = None
        if ctx is not None and ctx.get("target_xyz") is not None:
            t_goal = np.asarray(ctx["target_xyz"], dtype=np.float64).reshape(3)
            # Nearby detections can belong to unrelated objects. A gripper
            # target is a reference, not a desired object centroid.
            if ctx.get("obj_id") == oid and ctx.get("kind") == "place":
                matched_goal = t_goal

        was_flagged = bool(prev_belief is not None and (prev_belief.possibly_moved or prev_belief.last_step < last_rec.step_end))
        if matched_goal is None and not was_flagged:
            return

        pieces: List[str] = []
        if prev_belief is not None and prev_belief.last_step < step_idx:
            old_p = np.asarray(prev_belief.center_m, dtype=np.float64).reshape(3)
            shift_mm = (new_p - old_p) * 1000.0
            shift_norm = float(np.linalg.norm(shift_mm[:2]))
            if shift_norm >= 2.0:
                pieces.append(
                    f"moved_dXY_mm={[round(float(shift_mm[0]),1), round(float(shift_mm[1]),1)]}"
                )
            elif prev_belief.possibly_moved:
                pieces.append("moved_dXY_mm=[0.0, 0.0](OBJECT_UNCHANGED)")

        if matched_goal is not None:
            to_goal_mm = (matched_goal - new_p) * 1000.0
            err_xy = round(float(np.linalg.norm(to_goal_mm[:2])), 1)
            pieces.append(
                f"to_commanded_tcp_dXYZ_mm={[round(float(x),1) for x in to_goal_mm]} (|err_xy|={err_xy}mm)"
            )

        if pieces:
            self._attach_visual_residual_to_latest(
                key=f"loc:{oid}",
                summary=f"{oid}: xyz={[round(float(v),3) for v in new_p]}m, " + ", ".join(pieces),
            )

    def record_visual_residual(
        self,
        label: str,
        target_pos: Sequence[float],
        measured_pos: Sequence[float],
        dyaw_deg: Optional[float] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        """Record object-level world visual residual (distinguishing real object pose error from wrist servo `tcp_err_mm`)."""
        tgt = np.asarray(target_pos, dtype=np.float64).reshape(-1)
        meas = np.asarray(measured_pos, dtype=np.float64).reshape(-1)
        dim = min(tgt.size, meas.size, 3)
        if dim < 2:
            raise ValueError("target_pos and measured_pos must have at least 2 coordinates (XY or XYZ in meters)")
        to_tgt_mm = [round(float((tgt[i] - meas[i]) * 1000.0), 1) for i in range(dim)]
        err_norm_mm = round(float(np.linalg.norm(np.asarray(to_tgt_mm, dtype=np.float64))), 1)
        axis_tag = "dXY_mm" if dim == 2 else "dXYZ_mm"
        yaw_part = f", dYaw={float(dyaw_deg):+.2f}deg" if dyaw_deg is not None else ""
        note_part = f" ({note.strip()})" if note and note.strip() else ""
        summary = f"{label}: to_target_{axis_tag}={to_tgt_mm} (|err|={err_norm_mm}mm){yaw_part}{note_part}"

        if self.ledger.history:
            self._attach_visual_residual_to_latest(key=f"manual:{label}", summary=summary)
        else:
            self._record_metric(
                self.bridge.step_count,
                f"record_visual_residual({label})",
                f"Object {label} at {[round(float(x),3) for x in tgt[:dim]]}",
                f"Measured at {[round(float(x),3) for x in meas[:dim]]}",
                [0.0, 0.0, 0.0],
                0.0,
                "VISUAL_CHECK",
            )
            self.ledger.history[-1].obj_visual_residual = summary

        return {
            "ok": True,
            "label": label,
            "to_target_mm": to_tgt_mm,
            "err_norm_mm": err_norm_mm,
            "dyaw_deg": round(float(dyaw_deg), 2) if dyaw_deg is not None else None,
            "summary": summary,
        }

    def _record_metric(
        self,
        step_start: int,
        action_summary: str,
        expected_summary: str,
        actual_summary: str,
        delta_xyz_mm: List[float],
        peak_lag_mm: float,
        verdict: str,
    ) -> None:
        self._turn_counter += 1
        obs = self.bridge.latest_obs()
        rec = StepMetricEntry(
            turn=self._turn_counter,
            step_start=step_start,
            step_end=self.bridge.step_count,
            action_summary=action_summary,
            expected_summary=expected_summary,
            actual_summary=actual_summary,
            delta_xyz_mm=[round(float(x), 2) for x in delta_xyz_mm],
            delta_rpy_deg=0.0,
            jaw_gap_mm={
                "left": round(estimated_jaw_gap_mm(self._read_grip(obs, "left"), g_cmd=self._latched_grip["left"]), 1),
                "right": round(estimated_jaw_gap_mm(self._read_grip(obs, "right"), g_cmd=self._latched_grip["right"]), 1),
            },
            peak_lag_mm=round(float(peak_lag_mm), 2),
            holding_status={
                "left": self._holding["left"] or "empty",
                "right": self._holding["right"] or "empty",
            },
            verdict=verdict,
        )
        self.ledger.append_step_record(rec)

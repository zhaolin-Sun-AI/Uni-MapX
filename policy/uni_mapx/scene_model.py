"""Persistent Multi-View Voxel-Hashed Inverse-Variance 3D World Scene Model.

Implements classical multi-view eye-in-hand + eye-to-hand 3D reconstruction:
  1. Voxel-hashed surfel map (2.0 mm grid, Niessner et al. / Keller et al.) with Curless-Levoy
     inverse-variance depth fusion (w = 1 / sigma_mm^2) across arbitrarily many moving wrist views.
  2. Free-space ray carving (Voxblox / Fusion++) automatically evicting vacated dynamic-object voxels
     whenever a newer high-confidence view sees through previously occupied space.
  3. Robot self-link AABB exclusion using live URDF forward kinematics so gripper fingers and arm
     links are never fused into the scene point cloud.
  4. 3-camera multi-view Visual-Hull silhouette filtering & top-elevation cross-section de-biasing
     (combining moving wrist stereo Z_top with overhead cam_head 360-deg silhouette to cancel both
     monocular height parallax and single-sided cylindrical R/2 surface centroid bias).
  5. Order-independent fusion: depth frames may be fused long after they were taken. Every frame carries
     its simulation step, and newer evidence always wins over older evidence: a frame never carves surfels
     observed after it, its points are dropped where a region was vacated after it or where a newer fused
     view saw through them, and each surfel counts the distinct frames that confirmed it.
  6. Trust: stereo depth is wrong wherever something moved between the two exposures of a pair (the other
     arm, whatever it carries). A surfel is trusted once two frames put a point into the same voxel, or
     when the single frame that saw it was triangulated while nothing but the camera moved. Queries return
     trusted surfels by default; the others stay in the map until they are confirmed or carved.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .calibration import inv_T

TABLE_Z = 0.765
# Height above the tabletop from which a surfel counts as part of an object (the default of every
# `above_table_mm` query).
ABOVE_TABLE_MIN_M = 0.0035


@dataclass(frozen=True)
class Region:
    """A local volume affected by a manipulation, with optional measured surface support."""

    center: np.ndarray
    axes: np.ndarray
    half: np.ndarray
    support: Optional[cKDTree] = None

    @classmethod
    def grasp(cls, tcp, gap_mm, points=None):
        # Only the space actually pinched and locally measured object material.
        # Clearing a sphere around the wrist erases adjacent walls and dividers.
        return cls(
            tcp[:3, 3],
            tcp[:3, :3],
            np.array([0.023, 0.0005 * gap_mm + 0.003, 0.019]),
            cKDTree(points) if points is not None and len(points) else None,
        )

    def contains(self, pts):
        inside = (np.abs((pts - self.center) @ self.axes) <= self.half + 1e-9).all(axis=1)
        if self.support is not None:
            tree = self.support
            near = ((pts >= tree.mins - 0.004) & (pts <= tree.maxes + 0.004)).all(axis=1)
            inside[near] |= tree.query(pts[near], distance_upper_bound=0.004)[0] <= 0.004
        return inside


def fit_circle_2d_taubin(xy: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Algebraic Kasa/Taubin circle fit on (N, 2) world XY points with robust MAD outlier trimming."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 10:
        return None

    def _solve_once(p: np.ndarray) -> Optional[Tuple[float, float, float]]:
        mean = p.mean(axis=0)
        u = p[:, 0] - mean[0]
        v = p[:, 1] - mean[1]
        z = u * u + v * v
        A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
        try:
            sol, _, _, _ = np.linalg.lstsq(A, z, rcond=None)
        except np.linalg.LinAlgError:
            return None
        cx_loc, cy_loc, c0 = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = cx_loc * cx_loc + cy_loc * cy_loc + c0
        if r2 <= 1e-8:
            return None
        r = math.sqrt(r2)
        if r < 0.006 or r > 0.25:
            return None
        return (float(mean[0] + cx_loc), float(mean[1] + cy_loc), r)

    first = _solve_once(pts)
    if first is None:
        return None
    cx, cy, r = first
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    resid = np.abs(dists - r)
    mad = float(np.median(resid)) + 1e-4
    inliers = pts[resid <= max(0.004, 2.5 * mad)]
    if len(inliers) >= 10:
        refined = _solve_once(inliers)
        if refined is not None:
            return refined
    return first


def prism_footprint_from_silhouette(
    mask_bool: np.ndarray,
    K: np.ndarray,
    T_world_cv: np.ndarray,
    z_top_m: float,
    z_bot_m: float,
    cell_m: float = 0.001,
) -> Optional[np.ndarray]:
    """Top face of the largest upright prism between two heights whose image stays inside a silhouette.

    A camera looking down at an angle sees the top face of a flat-topped object together with the side
    walls that face it, so the silhouette cast onto the top plane is larger than the object on that side.
    A point of the top plane belongs to the object's footprint only when the vertical line under it, from
    `z_top_m` down to `z_bot_m`, shows inside the silhouette at both ends. The silhouette edge is taken at
    half coverage of a lightly blurred mask, which places it between pixel centres.

    Returns the `(N, 2)` world xy centres of the footprint cells (`cell_m` grid), or None.
    """
    m = np.asarray(mask_bool, dtype=bool)
    ys, xs = np.nonzero(m)
    if len(xs) < 12 or float(z_top_m) < float(z_bot_m):
        return None
    Kf = np.asarray(K, dtype=np.float64)
    T = np.asarray(T_world_cv, dtype=np.float64)
    T_cv_w = inv_T(T)
    origin = T[:3, 3]
    corners = []
    for u_px in (float(xs.min()) - 1.0, float(xs.max()) + 2.0):
        for v_px in (float(ys.min()) - 1.0, float(ys.max()) + 2.0):
            d = T[:3, :3] @ np.array([(u_px - Kf[0, 2]) / Kf[0, 0], (v_px - Kf[1, 2]) / Kf[1, 1], 1.0])
            if d[2] > -1e-3:
                return None  # a sight line that does not come down onto the top plane
            corners.append((origin + d * ((float(z_top_m) - origin[2]) / d[2]))[:2])
    corners = np.asarray(corners, dtype=np.float64)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    cell = float(cell_m)
    if float(np.max(hi - lo)) / cell > 600.0:
        cell = float(np.max(hi - lo)) / 600.0
    gx = np.arange(lo[0], hi[0] + 1e-9, cell)
    gy = np.arange(lo[1], hi[1] + 1e-9, cell)
    if len(gx) < 3 or len(gy) < 3:
        return None
    X, Y = np.meshgrid(gx, gy)
    cells = np.column_stack([X.ravel(), Y.ravel()])
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.6)
    inside = np.ones(len(cells), dtype=bool)
    for z in (float(z_top_m), float(z_bot_m)):
        p_cv = np.column_stack([cells, np.full(len(cells), z)]) @ T_cv_w[:3, :3].T + T_cv_w[:3, 3]
        front = p_cv[:, 2] > 0.04
        z_safe = np.where(front, p_cv[:, 2], 1.0)
        # pixel (i, j) covers [j, j+1) x [i, i+1): its centre sits at j + 0.5, i + 0.5
        # Preserve the grid. Flattening it into one column overflows
        # OpenCV's image-dimension limit for ordinary silhouettes.
        map_u = (Kf[0, 0] * p_cv[:, 0] / z_safe + Kf[0, 2] - 0.5).astype(np.float32).reshape(X.shape)
        map_v = (Kf[1, 1] * p_cv[:, 1] / z_safe + Kf[1, 2] - 0.5).astype(np.float32).reshape(X.shape)
        cover = cv2.remap(soft, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        inside &= front & (cover.ravel() >= 0.5)
    if int(np.count_nonzero(inside)) < 12:
        return None
    return cells[inside]


def jaw_closure_check(
    pts_xy: np.ndarray,
    center_xy: Sequence[float],
    yaw_deg: float,
    pad_half_width_m: float,
    step_deg: float = 2.0,
    min_prominence_m: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """Where two flat parallel pads settle when they close from above on a planar outline.

    `pts_xy` fills the object's cross-section at grasp height. The pads are centred on `center_xy`, are
    `2 * pad_half_width_m` wide and close along the horizontal axis at `yaw_deg + 90 deg`; only the part of
    the outline between them can stop them. The distance at which they stop, as a function of the angle
    between jaws and object, is the object's width function. Closing pads can only shorten that distance,
    so a free object is pushed round until the width is at a local minimum (a flat side lying against a
    pad, or a corner on one pad facing a recess on the other). At any other angle the object is turned
    while the jaws close, or is caught on two points and stays free to swing about the line joining them.

    The width function is sampled every `step_deg` over its 180 deg period and averaged over five samples.
    `turn_deg` is the signed rotation of the jaws about the vertical from `yaw_deg` to the minimum that
    closing leads to (`steady_yaw_deg = yaw_deg + turn_deg`); `narrowing_m` is how much shorter the width is
    there. `shift_m` is how far the middle of the outline between the pads lies from `center_xy` along the
    closing axis. `steady_yaws_deg` lists the local minima that the width rises out of by at least
    `min_prominence_m` on both sides. None when the pads would close on nothing.
    """
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 12:
        return None
    d = pts - np.asarray(center_xy, dtype=np.float64).reshape(1, 2)
    step = float(step_deg)
    offs = np.arange(-90.0, 90.0 - 1e-9, step)
    width = np.zeros(len(offs), dtype=np.float64)
    middle = np.zeros(len(offs), dtype=np.float64)
    for i, off in enumerate(offs):
        psi = math.radians(float(yaw_deg) + float(off))
        u = d @ np.array([-math.sin(psi), math.cos(psi)])     # along the closing axis
        w = d @ np.array([math.cos(psi), math.sin(psi)])      # across the pads
        between = np.abs(w) <= float(pad_half_width_m)
        if int(np.count_nonzero(between)) < 8:
            return None
        u_hi, u_lo = float(u[between].max()), float(u[between].min())
        width[i] = u_hi - u_lo
        middle[i] = 0.5 * (u_hi + u_lo)
    n = len(offs)
    smooth = np.convolve(np.concatenate([width[-2:], width, width[:2]]), np.ones(5) / 5.0, mode="valid")
    i0 = int(np.argmin(np.abs(offs)))
    i, walked = i0, 0
    while walked < n:
        lower = [j for j in ((i - 1) % n, (i + 1) % n) if smooth[j] < smooth[i] - 1e-6]
        if not lower:
            break
        j = min(lower, key=lambda k: smooth[k])
        walked += 1 if (j - i) % n == 1 else -1
        i = j
        if abs(walked) >= n // 2:
            break
    turn = float(walked) * step

    def _wrap(a: float) -> float:
        return (float(a) + 180.0) % 360.0 - 180.0

    def _rise(k: int, direction: int) -> float:
        # highest width met when leaving minimum k in one direction, until the width falls below it again
        top = smooth[k]
        for m in range(1, n):
            v = smooth[(k + direction * m) % n]
            if v < smooth[k]:
                break
            top = max(top, v)
        return float(top - smooth[k])

    minima = [
        round(_wrap(float(yaw_deg) + float(offs[k])), 1)
        for k in range(n)
        if smooth[k] <= smooth[(k - 1) % n] and smooth[k] < smooth[(k + 1) % n]
        and min(_rise(k, -1), _rise(k, 1)) >= float(min_prominence_m)
    ]
    return {
        "jaw_gap_m": float(smooth[i0]),
        "shift_m": float(middle[i0]),
        "turn_deg": turn,
        "steady_yaw_deg": _wrap(float(yaw_deg) + turn),
        "jaw_gap_steady_m": float(smooth[i]),
        "narrowing_m": float(smooth[i0] - smooth[i]),
        "gap_min_m": float(smooth.min()),
        "gap_max_m": float(smooth.max()),
        "steady_yaws_deg": minima,
    }


def silhouette_grasp_check(
    mask_bool: np.ndarray,
    K: np.ndarray,
    T_world_cv: np.ndarray,
    z_top_m: float,
    z_bot_m: float,
    z_sigma_m: float,
    center_xy: Sequence[float],
    yaw_deg: float,
    pad_half_width_m: float,
) -> Dict[str, Any]:
    """`jaw_closure_check` on the footprint a silhouette gives, with what that silhouette can resolve.

    The footprint is recovered at the measured top height and at `z_sigma_m` below and above it. A turn
    counts only when the outline resolves it: the width between the pads must shrink by more than half a
    pixel (an outline edge is located to about that) over more than the angle one pixel subtends at the
    pads, at all three heights. Otherwise the grasp is steady as far as can be told. The three heights
    need not agree on the sense of the turn: at a maximum of the width (two corners caught between the
    pads) the object can go either way, and that is the least steady grasp of all.

    Returns `{"ok": False, "reason": ...}` or `{"ok": True, "steady": bool, "turn_deg": 0 when steady,
    "check": the result at the measured height, "check_at_centroid": the same with the pads centred on the
    footprint's centroid (None if they close on nothing there), "footprint_xy", "m_per_px",
    "resolved_turn_deg"}`.
    """
    Kf = np.asarray(K, dtype=np.float64)
    T = np.asarray(T_world_cv, dtype=np.float64)
    c = np.asarray(center_xy, dtype=np.float64).reshape(2)
    depth = float((inv_T(T) @ np.array([c[0], c[1], float(z_top_m), 1.0]))[2])
    if depth <= 0.04:
        return {"ok": False, "reason": "the grasp point is not in front of the camera that outlined the object"}
    px_m = depth / float(Kf[0, 0])
    tol_m = 0.5 * px_m
    checks: List[Dict[str, Any]] = []
    foot_nom: Optional[np.ndarray] = None
    for z_t in (float(z_top_m) - float(z_sigma_m), float(z_top_m), float(z_top_m) + float(z_sigma_m)):
        foot = prism_footprint_from_silhouette(mask_bool, Kf, T, max(z_t, float(z_bot_m) + 0.001), float(z_bot_m))
        res = jaw_closure_check(foot, c, yaw_deg, pad_half_width_m, min_prominence_m=tol_m) if foot is not None else None
        if res is None:
            return {"ok": False, "reason": "the pads would not close on the object's outline at this point"}
        checks.append(res)
        if len(checks) == 2:
            foot_nom = foot
    nom = checks[1]
    ang_res = math.degrees(math.atan2(px_m, 0.5 * nom["jaw_gap_m"]))
    unsteady = all(r["narrowing_m"] >= tol_m and abs(r["turn_deg"]) >= ang_res for r in checks)
    return {
        "ok": True,
        "steady": not unsteady,
        "turn_deg": float(nom["turn_deg"]) if unsteady else 0.0,
        "check": nom,
        "check_at_centroid": jaw_closure_check(
            foot_nom, foot_nom.mean(axis=0), yaw_deg, pad_half_width_m, min_prominence_m=tol_m
        ),
        "footprint_xy": foot_nom,
        "m_per_px": px_m,
        "resolved_turn_deg": ang_res,
    }


class WorldSceneModel:
    """Episode-persistent 2.0 mm voxel-hashed inverse-variance 3D world surfel map."""

    VOXEL_M = 0.002  # 2.0 mm spatial resolution
    ORIGIN = np.array([-0.60, -0.50, 0.740], dtype=np.float64)
    WS_MIN = np.array([-0.56, -0.44, TABLE_Z - 0.004], dtype=np.float64)
    WS_MAX = np.array([+0.56, +0.44, 1.260], dtype=np.float64)
    # Fused depth views kept in memory so that a frame fused late can be checked against newer ones.
    # Stored at half resolution (nearest surface of every 2x2 block, 0.3 MB per view).
    MAX_RECENT_VIEWS = 64
    MAX_VOXELS = 420000
    TRIM_TO_VOXELS = 380000

    def __init__(self, save_npz_path: Optional[str] = None, voxel_m: float = 0.002):
        self.voxel_m = float(voxel_m)
        self.save_npz_path = save_npz_path
        self.clear()

    def clear(self) -> None:
        self._keys = np.zeros(0, dtype=np.int64)
        self._pos_wsum = np.zeros((0, 3), dtype=np.float64)
        self._rgb_wsum = np.zeros((0, 3), dtype=np.float64)
        self._w_sum = np.zeros(0, dtype=np.float64)
        self._view_bits = np.zeros(0, dtype=np.uint16)
        self._last_step = np.zeros(0, dtype=np.int32)
        self._n_obs = np.zeros(0, dtype=np.uint16)
        self._at_rest = np.zeros(0, dtype=bool)
        self.frames_fused: int = 0
        self.carved_voxels_total: int = 0
        self.vetoed_points_total: int = 0
        self.fused_frame_signatures: set[Tuple[str, int]] = set()
        self._integrated_frames: set[Tuple[str, int]] = set()
        self._vacated_regions: List[Tuple[Region, int]] = []
        # newest fused depth views: {"step", "K", "T_cv_w", "z", "sigma"}
        self._recent_views: List[Dict[str, Any]] = []
        self._dirty: bool = False
        self._sys_sigma_cache: Optional[Tuple[Tuple[int, int], float]] = None

    @property
    def num_voxels(self) -> int:
        return int(len(self._keys))

    def _keep_rows(self, keep: np.ndarray) -> None:
        self._keys = self._keys[keep]
        self._pos_wsum = self._pos_wsum[keep]
        self._rgb_wsum = self._rgb_wsum[keep]
        self._w_sum = self._w_sum[keep]
        self._view_bits = self._view_bits[keep]
        self._last_step = self._last_step[keep]
        self._n_obs = self._n_obs[keep]
        self._at_rest = self._at_rest[keep]
        self._dirty = True

    def _pack_keys(self, pts: np.ndarray) -> np.ndarray:
        ijk = np.floor((pts - self.ORIGIN) / self.voxel_m).astype(np.int64)
        np.clip(ijk, 0, 2047, out=ijk)
        return (ijk[:, 0] << 22) | (ijk[:, 1] << 11) | ijk[:, 2]

    def invalidate_aabb(
        self, min_xyz: Sequence[float], max_xyz: Sequence[float], pad_m: float = 0.015, step: Optional[int] = None
    ) -> int:
        """Clear voxels inside an axis-aligned 3D region when a tracked object is picked or moved.

        With `step` (the simulation step of the manipulation) the region is also remembered, so that a depth
        frame taken before that step and fused afterwards does not put the departed object back.
        """
        lo = np.asarray(min_xyz, dtype=np.float64) - float(pad_m)
        hi = np.asarray(max_xyz, dtype=np.float64) + float(pad_m)
        return self.invalidate(Region((lo+hi)*.5, np.eye(3), (hi-lo)*.5), step)

    def invalidate(self, region, step):
        if step is not None:
            self._vacated_regions.append((region, int(step)))
            if len(self._vacated_regions) > 256:
                self._vacated_regions = self._vacated_regions[-256:]
        if len(self._keys) == 0:
            return 0
        pts = self._pos_wsum / self._w_sum[:, None]
        inside = region.contains(pts)
        if step is not None:
            inside &= self._last_step <= int(step)
        removed = int(np.sum(inside))
        if removed > 0:
            self._keep_rows(~inside)
            self.flush()
        return removed

    def _carve_free_space(
        self,
        z_depth: np.ndarray,
        sigma_z: np.ndarray,
        K: np.ndarray,
        T_world_cv: np.ndarray,
        frame_step: Optional[int] = None,
    ) -> int:
        """Evict previously mapped surfels that block high-confidence rays observing deeper surfaces.

        Only surfels last observed at or before `frame_step` can be evicted: a frame fused late says nothing
        about what arrived in its line of sight after it was taken.
        """
        if len(self._keys) == 0:
            return 0
        H, W = z_depth.shape[:2]
        pts_map = self._pos_wsum / self._w_sum[:, None]
        T_cv_w = inv_T(T_world_cv)
        R_cw = T_cv_w[:3, :3]
        t_cw = T_cv_w[:3, 3]
        pts_cv = pts_map @ R_cw.T + t_cw

        z_v = pts_cv[:, 2]
        in_front = z_v > 0.07
        if frame_step is not None:
            in_front &= self._last_step <= int(frame_step)
        if not np.any(in_front):
            return 0

        idx_front = np.nonzero(in_front)[0]
        p_f = pts_cv[idx_front]
        u = np.floor(K[0, 0] * (p_f[:, 0] / p_f[:, 2]) + K[0, 2]).astype(np.int32)
        v = np.floor(K[1, 1] * (p_f[:, 1] / p_f[:, 2]) + K[1, 2]).astype(np.int32)
        in_img = (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
        if not np.any(in_img):
            return 0

        idx_img = idx_front[in_img]
        u_i = u[in_img]
        v_i = v[in_img]
        z_expected = p_f[in_img, 2]

        z_obs = z_depth[v_i, u_i]
        s_obs = sigma_z[v_i, u_i]
        valid_obs = np.isfinite(z_obs) & np.isfinite(s_obs) & (s_obs > 0.0) & (s_obs < 0.008)
        margin = np.maximum(0.012, 3.5 * np.where(np.isfinite(s_obs), s_obs, 0.01))
        carved_local = valid_obs & (z_obs > z_expected + margin)
        n_carved = int(np.sum(carved_local))
        if n_carved > 0:
            evict_mask = np.zeros(len(self._keys), dtype=bool)
            evict_mask[idx_img[carved_local]] = True
            self._keep_rows(~evict_mask)
            self.carved_voxels_total += n_carved
        return n_carved

    def _seen_through_by_newer_views(self, pts_w: np.ndarray, frame_step: int) -> np.ndarray:
        """True for points that a fused view newer than `frame_step` looked straight through.

        The same line-of-sight test as free-space carving, applied in the other direction of time: what a
        later view saw as empty space is not re-created from an earlier frame.
        """
        gone = np.zeros(len(pts_w), dtype=bool)
        for view in self._recent_views:
            if int(view["step"]) <= int(frame_step) or not len(pts_w):
                continue
            T_cv_w, K_v, z_v, s_v = view["T_cv_w"], view["K"], view["z"], view["sigma"]
            H, W = 2 * z_v.shape[0], 2 * z_v.shape[1]
            p_cv = pts_w @ T_cv_w[:3, :3].T + T_cv_w[:3, 3]
            idx = np.nonzero((p_cv[:, 2] > 0.07) & ~gone)[0]
            if not len(idx):
                continue
            p = p_cv[idx]
            u = np.floor(K_v[0, 0] * (p[:, 0] / p[:, 2]) + K_v[0, 2]).astype(np.int32)
            v = np.floor(K_v[1, 1] * (p[:, 1] / p[:, 2]) + K_v[1, 2]).astype(np.int32)
            in_img = (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
            idx, p, u, v = idx[in_img], p[in_img], u[in_img], v[in_img]
            z_obs = z_v[v // 2, u // 2].astype(np.float32)
            s_obs = s_v[v // 2, u // 2].astype(np.float32)
            ok = np.isfinite(z_obs) & np.isfinite(s_obs) & (s_obs > 0.0) & (s_obs < 0.008)
            margin = np.maximum(0.012, 3.5 * np.where(np.isfinite(s_obs), s_obs, 0.01))
            gone[idx[ok & (z_obs > p[:, 2] + margin)]] = True
        return gone

    def integrate_depth_frame(
        self,
        z_depth: np.ndarray,
        sigma_z: np.ndarray,
        rgb: np.ndarray,
        K: np.ndarray,
        T_world_cv: np.ndarray,
        cam_name: str,
        step_idx: int,
        robot_link_aabbs: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        max_sigma_m: float = 0.018,
        persist: bool = True,
        pair_at_rest: bool = True,
        motion_view: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Unproject, filter self-arm & flying pixels, carve free space, and fuse into 2mm voxel hash.

        `step_idx` is the simulation step at which the frame was taken; frames may arrive in any order.
        `persist=False` defers rewriting the on-disk cloud to a later `flush()` (batch fusion).
        `pair_at_rest` tells whether the scene was at rest between the exposures the depth was triangulated
        from; surfels seen only by frames where it was not stay untrusted until a second frame confirms them.
        `motion_view = (changed_bool_image, K, T_world_cv)` narrows that down per point: where a fixed camera
        saw the scene change between those exposures, the points it covers are treated as not at rest.
        """
        sig_key = (str(cam_name), int(step_idx))
        self.fused_frame_signatures.add(sig_key)
        H, W = z_depth.shape[:2]

        # 1. Suppress depth-discontinuity flying pixels
        dz_ok = np.ones((H, W), dtype=bool)
        dz_u = np.abs(np.diff(z_depth, axis=1))
        dz_v = np.abs(np.diff(z_depth, axis=0))
        edge_thr = 0.014
        bad_u = ~(np.isfinite(dz_u) & (dz_u < edge_thr))
        bad_v = ~(np.isfinite(dz_v) & (dz_v < edge_thr))
        dz_ok[:, :-1] &= ~bad_u
        dz_ok[:, 1:] &= ~bad_u
        dz_ok[:-1, :] &= ~bad_v
        dz_ok[1:, :] &= ~bad_v

        valid = (
            dz_ok
            & np.isfinite(z_depth)
            & np.isfinite(sigma_z)
            & (z_depth >= 0.075)
            & (z_depth <= 1.15)
            & (sigma_z > 0.0)
            & (sigma_z <= float(max_sigma_m))
        )

        # 2. Carve vacated dynamic-object voxels along valid sight rays
        carved = self._carve_free_space(z_depth, sigma_z, K, T_world_cv, frame_step=int(step_idx))
        is_late = any(int(v["step"]) > int(step_idx) for v in self._recent_views)
        h2, w2 = (H // 2) * 2, (W // 2) * 2
        z_blk = np.asarray(z_depth, dtype=np.float32)[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2)
        s_blk = np.asarray(sigma_z, dtype=np.float32)[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2)
        blk_ok = np.isfinite(z_blk) & np.isfinite(s_blk)
        z_half = np.where(blk_ok, z_blk, np.inf).min(axis=(1, 3))
        s_half = np.where(blk_ok, s_blk, -np.inf).max(axis=(1, 3))
        any_ok = blk_ok.any(axis=(1, 3))
        self._recent_views.append({
            "step": int(step_idx), "K": np.asarray(K, dtype=np.float64).copy(), "T_cv_w": inv_T(T_world_cv),
            "z": np.where(any_ok, z_half, np.nan).astype(np.float16),
            "sigma": np.where(any_ok, s_half, np.nan).astype(np.float16),
        })
        if len(self._recent_views) > self.MAX_RECENT_VIEWS:
            self._recent_views.sort(key=lambda v: int(v["step"]))
            self._recent_views = self._recent_views[-self.MAX_RECENT_VIEWS:]

        def _done(added: int, vetoed: int = 0) -> Dict[str, Any]:
            if persist:
                self.flush()
            return {
                "added_pts": int(added), "carved_voxels": carved, "vetoed_pts": int(vetoed),
                "total_voxels": self.num_voxels, "frames_fused": self.frames_fused,
            }

        ys, xs = np.nonzero(valid)
        if len(xs) < 16:
            return _done(0)

        z_val = z_depth[ys, xs].astype(np.float64)
        s_mm = np.maximum(sigma_z[ys, xs].astype(np.float64) * 1000.0, 0.35)
        cols = rgb[ys, xs].astype(np.float64)

        x_cv = ((xs.astype(np.float64) + 0.5 - K[0, 2]) / K[0, 0]) * z_val
        y_cv = ((ys.astype(np.float64) + 0.5 - K[1, 2]) / K[1, 1]) * z_val
        pts_cv = np.column_stack([x_cv, y_cv, z_val])

        R_wc = T_world_cv[:3, :3]
        t_wc = T_world_cv[:3, 3]
        pts_w = pts_cv @ R_wc.T + t_wc

        # 3. Filter to tabletop workspace volume
        in_ws = np.all((pts_w >= self.WS_MIN) & (pts_w <= self.WS_MAX), axis=1)
        if not np.any(in_ws):
            return _done(0)
        pts_w = pts_w[in_ws]
        s_mm = s_mm[in_ws]
        cols = cols[in_ws]

        # 3b. A point within two sigma of the table plane may be table or a thin object lying on it. It is
        # kept only when it is precise enough to decide that at the height where the map separates objects
        # from the table; otherwise it would stay behind as a speck floating just above the tabletop.
        s_m = 1e-3 * s_mm
        undecidable = (np.abs(pts_w[:, 2] - TABLE_Z) < 2.0 * s_m) & (2.0 * s_m > ABOVE_TABLE_MIN_M)
        if np.any(undecidable):
            pts_w, s_mm, cols = pts_w[~undecidable], s_mm[~undecidable], cols[~undecidable]
        if len(pts_w) == 0:
            return _done(0)

        # 4. Exclude robot arm / gripper self-link volumes above table
        if robot_link_aabbs:
            not_self = np.ones(len(pts_w), dtype=bool)
            above_tbl = pts_w[:, 2] > (TABLE_Z + 0.006)
            for lo, hi in robot_link_aabbs:
                hit = above_tbl & np.all((pts_w >= lo) & (pts_w <= hi), axis=1)
                not_self &= ~hit
            pts_w = pts_w[not_self]
            s_mm = s_mm[not_self]
            cols = cols[not_self]

        # 4b. A frame fused after the fact must agree with everything that happened since it was taken
        vetoed = 0
        if len(pts_w):
            stale = np.zeros(len(pts_w), dtype=bool)
            for region, st_reg in self._vacated_regions:
                if st_reg >= int(step_idx):
                    stale |= region.contains(pts_w)
            if is_late:
                stale |= self._seen_through_by_newer_views(pts_w, int(step_idx))
            vetoed = int(np.sum(stale))
            if vetoed:
                pts_w, s_mm, cols = pts_w[~stale], s_mm[~stale], cols[~stale]
                self.vetoed_points_total += vetoed

        if len(pts_w) == 0:
            return _done(0, vetoed)

        # 5. Compute viewing-azimuth sector bit (8 x 45-deg sectors + camera bit)
        az = np.arctan2(t_wc[1] - pts_w[:, 1], t_wc[0] - pts_w[:, 0]) + math.pi
        sec = np.floor(az / (2.0 * math.pi) * 8.0).astype(np.int32) % 8
        cam_bit = 0x0100 if "left" in cam_name else (0x0200 if "right" in cam_name else 0x0400)
        vbits_new = ((1 << sec) | cam_bit).astype(np.uint16)

        weights = 1.0 / (s_mm * s_mm)
        keys_new = self._pack_keys(pts_w)
        pw_new = pts_w * weights[:, None]
        cw_new = cols * weights[:, None]
        steps_new = np.full(len(pts_w), int(step_idx), dtype=np.int32)

        # Several pixels of one frame falling into the same voxel are one observation of it
        o_new = np.argsort(keys_new, kind="mergesort")
        k_sorted = keys_new[o_new]
        first = np.empty(len(k_sorted), dtype=bool)
        first[0] = True
        first[1:] = k_sorted[1:] != k_sorted[:-1]
        obs_new = np.zeros(len(pts_w), dtype=np.uint16)
        if sig_key not in self._integrated_frames:
            # the same exposure fused a second time (e.g. re-triangulated by a later query) confirms nothing
            obs_new[o_new[first]] = 1
        self._integrated_frames.add(sig_key)

        # 6. Vectorized hash-merge with existing surfel map
        all_keys = np.concatenate([self._keys, keys_new])
        all_pw = np.vstack([self._pos_wsum, pw_new]) if len(self._keys) else pw_new
        all_cw = np.vstack([self._rgb_wsum, cw_new]) if len(self._keys) else cw_new
        all_w = np.concatenate([self._w_sum, weights])
        all_vb = np.concatenate([self._view_bits, vbits_new])
        all_st = np.concatenate([self._last_step, steps_new])
        all_ob = np.concatenate([self._n_obs, obs_new])
        rest_new = np.full(len(pts_w), bool(pair_at_rest), dtype=bool)
        if pair_at_rest and motion_view is not None:
            rest_new &= ~self.filter_points_by_camera_mask(pts_w, motion_view[0], motion_view[1], motion_view[2], dilate_px=0)
        all_ar = np.concatenate([self._at_rest, rest_new])

        order = np.argsort(all_keys, kind="mergesort")
        s_keys = all_keys[order]
        s_pw = all_pw[order]
        s_cw = all_cw[order]
        s_w = all_w[order]
        s_vb = all_vb[order]
        s_st = all_st[order]
        s_ob = all_ob[order].astype(np.int64)
        s_ar = all_ar[order]

        uniq_mask = np.empty(len(s_keys), dtype=bool)
        uniq_mask[0] = True
        uniq_mask[1:] = s_keys[1:] != s_keys[:-1]
        grp_starts = np.nonzero(uniq_mask)[0]

        self._keys = s_keys[grp_starts]
        self._pos_wsum = np.add.reduceat(s_pw, grp_starts, axis=0)
        self._rgb_wsum = np.add.reduceat(s_cw, grp_starts, axis=0)
        self._w_sum = np.add.reduceat(s_w, grp_starts)
        self._view_bits = np.bitwise_or.reduceat(s_vb, grp_starts)
        self._last_step = np.maximum.reduceat(s_st, grp_starts)
        self._n_obs = np.minimum(np.add.reduceat(s_ob, grp_starts), 65535).astype(np.uint16)
        self._at_rest = np.logical_or.reduceat(s_ar, grp_starts)
        self._dirty = True

        # Bound the map size. The bare tabletop alone is ~250k voxels at 2 mm, so when the map has to be
        # trimmed the least certain table-level surfels go first and everything standing on the table stays.
        if len(self._keys) > self.MAX_VOXELS:
            n_drop = len(self._keys) - self.TRIM_TO_VOXELS
            z_all = self._pos_wsum[:, 2] / self._w_sum
            rank_w = np.where(z_all < TABLE_Z + 0.0035, self._w_sum, np.inf)
            if int(np.sum(np.isfinite(rank_w))) < n_drop:
                rank_w = self._w_sum
            drop_idx = np.argpartition(rank_w, n_drop)[:n_drop]
            keep = np.ones(len(self._keys), dtype=bool)
            keep[drop_idx] = False
            self._keep_rows(keep)

        self.frames_fused += 1
        return _done(len(pts_w), vetoed)

    def _export_rows(self, above_table_mm: float, trusted_only: bool) -> Optional[np.ndarray]:
        """Row mask shared by the exports (None = every row)."""
        keep: Optional[np.ndarray] = None
        if trusted_only:
            keep = (self._n_obs >= 2) | self._at_rest
        if above_table_mm > 0.0:
            above = (self._pos_wsum[:, 2] / self._w_sum) >= float(TABLE_Z + above_table_mm * 1e-3)
            keep = above if keep is None else (keep & above)
        return keep

    def export_arrays(
        self, above_table_mm: float = 0.0, trusted_only: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (pts_world_m [N,3], rgb [N,3], sigma_mm [N], azimuth_sectors [N], last_step [N]).

        `trusted_only` (default) leaves out surfels that a single frame saw while the scene was in motion.
        """
        if len(self._keys) == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros(0, dtype=np.float32),
                np.zeros(0, dtype=np.uint8),
                np.zeros(0, dtype=np.int32),
            )
        pts = (self._pos_wsum / self._w_sum[:, None]).astype(np.float32)
        rgb = np.clip(self._rgb_wsum / self._w_sum[:, None], 0, 255).astype(np.uint8)
        # Averaging many frames shrinks only the random part of the error. What does not average out
        # (camera pose, stereo bias, the voxel a point was binned into) is added back as a floor.
        floor_mm = self.systematic_sigma_mm()
        sig = np.sqrt(1.0 / np.maximum(self._w_sum, 1e-6) + floor_mm * floor_mm).astype(np.float32)
        az_bits = (self._view_bits & 0x00FF).astype(np.uint8)
        # Vectorized popcount of 8-bit azimuth sector mask
        az_cnt = np.unpackbits(az_bits[:, None], axis=1).sum(axis=1).astype(np.uint8)
        st = self._last_step.copy()

        keep = self._export_rows(float(above_table_mm), bool(trusted_only))
        if keep is not None:
            pts, rgb, sig, az_cnt, st = pts[keep], rgb[keep], sig[keep], az_cnt[keep], st[keep]
        return pts, rgb, sig, az_cnt, st

    def systematic_sigma_mm(self) -> float:
        """Error floor of a surfel position in mm: half a voxel, or the measured table-plane residual if larger.

        The tabletop is a plane of known height, so the spread of the table-level surfels around it is a
        direct measurement of how wrong this map is, taken from the map itself.
        """
        cached = self._sys_sigma_cache
        if cached is not None and cached[0] == (len(self._keys), self.frames_fused):
            return cached[1]
        floor_mm = 500.0 * self.voxel_m
        if len(self._keys) >= 400:
            z = self._pos_wsum[:, 2] / self._w_sum
            tbl = z[(np.abs(z - TABLE_Z) < 0.0035) & (self._n_obs >= 2)]
            if len(tbl) >= 400:
                floor_mm = max(floor_mm, 1000.0 * float(np.sqrt(np.mean((tbl - TABLE_Z) ** 2))))
        self._sys_sigma_cache = ((len(self._keys), self.frames_fused), float(floor_mm))
        return float(floor_mm)

    def export_obs_count(self, above_table_mm: float = 0.0, trusted_only: bool = True) -> np.ndarray:
        """Number of distinct depth frames that confirmed each surfel, row-aligned with `export_arrays`."""
        if len(self._keys) == 0:
            return np.zeros(0, dtype=np.uint16)
        keep = self._export_rows(float(above_table_mm), bool(trusted_only))
        return self._n_obs.copy() if keep is None else self._n_obs[keep]

    def export_untrusted_points(self, above_table_mm: float = 0.0) -> np.ndarray:
        """Positions of the surfels held back because one frame saw them while the scene was moving."""
        if len(self._keys) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        untrusted = ~((self._n_obs >= 2) | self._at_rest)
        if above_table_mm > 0.0:
            untrusted &= (self._pos_wsum[:, 2] / self._w_sum) >= float(TABLE_Z + above_table_mm * 1e-3)
        return (self._pos_wsum[untrusted] / self._w_sum[untrusted, None]).astype(np.float32)

    def count_untrusted(self, above_table_mm: float = 0.0) -> int:
        return int(len(self.export_untrusted_points(above_table_mm)))

    def flush(self) -> None:
        """Write the on-disk cloud if the map changed since the last write."""
        if self._dirty:
            self._persist_npz()

    def supported_surfaces(self, above_table_mm=4.0, max_sigma_mm=10.0):
        """Trusted points with local 3-D support, preserving thin raised edges."""
        pts, _, sigma, _, steps = self.export_arrays(above_table_mm)
        count = self.export_obs_count(above_table_mm)
        i = np.flatnonzero(np.isfinite(pts).all(axis=1) & (sigma <= max_sigma_mm))
        if len(i):
            n = cKDTree(pts[i]).query_ball_point(pts[i], 0.007, return_length=True)
            i = i[(n >= 4) | ((count[i] >= 2) & (n >= 2))]
        return pts[i], sigma[i], steps[i]

    def height_field(self, cell_m=0.004, above_table_mm=4.0, min_pts_per_cell=1, max_sigma_mm=10.0):
        """Upper envelope for inspection. Unknown columns have NaN height, step -1.

        The motion checker uses the underlying 3-D surfaces, including voids.
        """
        pts, sigma, steps = self.supported_surfaces(above_table_mm, max_sigma_mm)
        if not len(pts):
            return None
        cell = max(self.voxel_m, float(cell_m))
        origin = self.ORIGIN[:2].astype(float)
        shape = np.maximum(1, np.ceil((self.WS_MAX[:2] - origin) / cell).astype(int))
        ij = np.floor((pts[:, :2] - origin) / cell).astype(int)
        valid = ((ij >= 0) & (ij < shape)).all(axis=1)
        flat = np.ravel_multi_index(ij[valid].T, shape)
        order = np.lexsort((-steps[valid], -pts[valid, 2], flat))
        ids, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
        keep = counts >= max(1, min_pts_per_cell)
        if not keep.any():
            return None
        idx = np.flatnonzero(valid)[order[starts[keep]]]
        H, uncertainty, seen = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, -1)
        H.flat[ids[keep]], uncertainty.flat[ids[keep]], seen.flat[ids[keep]] = (
            pts[idx, 2],
            sigma[idx],
            steps[idx],
        )
        return dict(
            origin_xy=origin,
            cell_m=cell,
            H=H,
            sigma_mm=uncertainty,
            last_step=seen,
            cells_with_data=len(idx),
        )

    def extract_obstacle_hulls(self, cluster_grid_m=0.035):
        """Optional coarse pose-search accelerator. No endpoint exemptions or height cutoff."""
        pts, _, _ = self.supported_surfaces()
        if not len(pts):
            return []
        cell = np.floor(pts / max(self.voxel_m, cluster_grid_m)).astype(np.int64)
        _, ids = np.unique(cell, axis=0, return_inverse=True)
        ids = ids.ravel()
        lo = np.full((ids.max() + 1, 3), np.inf)
        hi = np.full_like(lo, -np.inf)
        np.minimum.at(lo, ids, pts)
        np.maximum.at(hi, ids, pts)
        mask = np.indices((2, 2, 2)).reshape(3, -1).T
        return list(np.where(mask, hi[:, None, :] + 0.001, lo[:, None, :] - 0.001))

    def _persist_npz(self) -> None:
        self._dirty = False
        if not self.save_npz_path:
            return
        try:
            pts, rgb, sig, az_cnt, st = self.export_arrays(above_table_mm=0.0)
            # Written to a temporary file and renamed, so a reader never sees a half-written cloud
            tmp_path = f"{self.save_npz_path}.tmp"
            with open(tmp_path, "wb") as fh:
                np.savez_compressed(
                    fh,
                    pts_world_m=pts,
                    rgb=rgb,
                    sigma_mm=sig,
                    azimuth_sector_count=az_cnt,
                    last_step=st,
                    frame_count=self.export_obs_count(above_table_mm=0.0),
                )
            os.replace(tmp_path, self.save_npz_path)
        except Exception:
            pass

    @staticmethod
    def filter_points_by_camera_mask(
        pts_world: np.ndarray,
        mask_bool: np.ndarray,
        K: np.ndarray,
        T_world_cv: np.ndarray,
        dilate_px: int = 2,
    ) -> np.ndarray:
        """Boolean mask of 3D world points projecting inside a 2D camera segmentation silhouette."""
        if len(pts_world) == 0:
            return np.zeros(0, dtype=bool)
        H, W = mask_bool.shape[:2]
        m = mask_bool.astype(np.uint8)
        if dilate_px > 0:
            k = 2 * int(dilate_px) + 1
            m = cv2.dilate(m, np.ones((k, k), dtype=np.uint8), iterations=1)
        T_cv_w = inv_T(T_world_cv)
        pts_cv = pts_world.astype(np.float64) @ T_cv_w[:3, :3].T + T_cv_w[:3, 3]
        ok = pts_cv[:, 2] > 0.04
        res = np.zeros(len(pts_world), dtype=bool)
        if not np.any(ok):
            return res
        idx = np.nonzero(ok)[0]
        p = pts_cv[idx]
        u = np.floor(K[0, 0] * (p[:, 0] / p[:, 2]) + K[0, 2]).astype(np.int32)
        v = np.floor(K[1, 1] * (p[:, 1] / p[:, 2]) + K[1, 2]).astype(np.int32)
        in_im = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx_im = idx[in_im]
        res[idx_im] = m[v[in_im], u[in_im]] > 0
        return res

    @staticmethod
    def select_object_points(
        pts_world: np.ndarray,
        mask_bool: np.ndarray,
        K: np.ndarray,
        T_world_cv: np.ndarray,
        dilate_px: int = 2,
        cell_m: float = 0.008,
    ) -> np.ndarray:
        """Boolean mask of the 3D points that belong to the object outlined by a camera silhouette.

        A silhouette selects a cone of space, not an object: everything standing behind the object along
        the camera rays projects into it too. The points inside the cone are grouped into spatially
        connected clusters, and a cluster is kept when it is what the camera actually sees there, i.e. it
        is the nearest surface along a fair share of the silhouette's rays. Clusters hidden behind are
        dropped. (Something touching the object is one cluster with it and stays.)
        """
        in_m = WorldSceneModel.filter_points_by_camera_mask(pts_world, mask_bool, K, T_world_cv, dilate_px=dilate_px)
        idx = np.nonzero(in_m)[0]
        if len(idx) < 30:
            return in_m
        p = pts_world[idx].astype(np.float64)
        cells = np.floor(p / float(cell_m)).astype(np.int64)
        uniq, inv = np.unique(cells, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        n_c = len(uniq)
        if n_c < 2 or n_c > 20000:
            return in_m
        # connected components of occupied cells (26-neighbourhood)
        lut = {(int(c[0]), int(c[1]), int(c[2])): i for i, c in enumerate(uniq)}
        label = np.full(n_c, -1, dtype=np.int64)
        offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
        n_lab = 0
        for seed in range(n_c):
            if label[seed] >= 0:
                continue
            label[seed] = n_lab
            stack = [seed]
            while stack:
                cur = stack.pop()
                cx, cy, cz = int(uniq[cur, 0]), int(uniq[cur, 1]), int(uniq[cur, 2])
                for a, b, c in offs:
                    j = lut.get((cx + a, cy + b, cz + c))
                    if j is not None and label[j] < 0:
                        label[j] = n_lab
                        stack.append(j)
            n_lab += 1
        if n_lab < 2:
            return in_m
        pt_label = label[inv]
        # nearest surface per 4x4 px bundle of rays: which cluster owns it
        T_cv_w = inv_T(T_world_cv)
        p_cv = p @ T_cv_w[:3, :3].T + T_cv_w[:3, 3]
        z_c = np.maximum(p_cv[:, 2], 1e-3)
        ub = np.floor((K[0, 0] * p_cv[:, 0] / z_c + K[0, 2]) / 4.0).astype(np.int64)
        vb = np.floor((K[1, 1] * p_cv[:, 1] / z_c + K[1, 2]) / 4.0).astype(np.int64)
        bins = ub * 100003 + vb
        order = np.lexsort((z_c, bins))
        first = np.ones(len(order), dtype=bool)
        first[1:] = bins[order][1:] != bins[order][:-1]
        owner = pt_label[order[first]]
        front = np.bincount(owner, minlength=n_lab).astype(np.float64)
        keep_lab = front >= 0.2 * float(front.max())
        out = np.zeros(len(pts_world), dtype=bool)
        out[idx[keep_lab[pt_label]]] = True
        return out

    @staticmethod
    def summarize_object_cloud(
        pts_world: np.ndarray,
        sigma_mm: np.ndarray,
        az_counts: np.ndarray,
        head_mask_top_xy_bounds: Optional[Tuple[float, float, float, float]] = None,
        head_volumetric_xy: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Compute PCA axes, top rim circle fit, and 3-camera de-biased volumetric 3D center."""
        if len(pts_world) == 0:
            return {"ok": False, "num_points": 0}

        pts64 = pts_world.astype(np.float64)
        surf_med = np.median(pts64, axis=0)
        z_bot = float(np.percentile(pts64[:, 2], 2.0))
        z_top = float(np.percentile(pts64[:, 2], 98.5))
        height_m = max(0.0, z_top - TABLE_Z)

        # Top elevation slice for rim / top-cross-section analysis
        slice_dz = max(0.010, min(0.025, 0.18 * max(height_m, 0.02)))
        top_pts = pts64[pts64[:, 2] >= (z_top - slice_dz)]
        circle = fit_circle_2d_taubin(top_pts[:, :2]) if len(top_pts) >= 12 else None
        # How much of the fitted circle the observed points actually span, and how well they lie on it:
        # a circle fitted to a short arc has a poorly constrained centre and radius.
        rim_arc_deg: Optional[float] = None
        rim_rms_mm: Optional[float] = None
        if circle is not None:
            d_xy = top_pts[:, :2] - np.array([circle[0], circle[1]], dtype=np.float64)
            rad = np.linalg.norm(d_xy, axis=1)
            near = np.abs(rad - circle[2]) <= max(0.004, 0.25 * circle[2])
            if int(near.sum()) >= 6:
                sectors = np.unique((np.degrees(np.arctan2(d_xy[near, 1], d_xy[near, 0])) % 360.0 // 15.0).astype(int))
                rim_arc_deg = float(15.0 * len(sectors))
                rim_rms_mm = float(np.sqrt(np.mean((rad[near] - circle[2]) ** 2)) * 1000.0)
            else:
                rim_arc_deg = 0.0

        # Multi-view / overhead visual-hull self-occlusion de-biasing:
        # A single lateral wrist view only observes the front half-surface, shifting surface median toward the camera.
        # Combining stereo-measured [z_bot, z_top] with cam_head's parallax-decomposed 360-deg silhouette
        # (or multi-azimuth stereo / Taubin rim circle) recovers the true volumetric center at any oblique angle.
        max_sectors = int(az_counts.max()) if len(az_counts) else 1
        vol_xy = surf_med[:2].copy()
        debias_method = "surface_median"

        head_c_xy: Optional[np.ndarray] = None
        if head_volumetric_xy is not None:
            head_c_xy = np.array([float(head_volumetric_xy[0]), float(head_volumetric_xy[1])], dtype=np.float64)
        elif head_mask_top_xy_bounds is not None:
            xmin, xmax, ymin, ymax = head_mask_top_xy_bounds
            head_c_xy = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)], dtype=np.float64)

        if head_c_xy is not None:
            if max_sectors >= 3:
                box_min = np.percentile(pts64[:, :2], 3.0, axis=0)
                box_max = np.percentile(pts64[:, :2], 97.0, axis=0)
                mv_center = 0.5 * (box_min + box_max)
                vol_xy = 0.5 * (mv_center + head_c_xy)
                debias_method = "multiview_stereo_plus_head_3d_hull"
            else:
                vol_xy = head_c_xy
                debias_method = "stereo_z_decomposed_head_hull"
        elif circle is not None:
            vol_xy = np.array([circle[0], circle[1]], dtype=np.float64)
            debias_method = "top_rim_taubin_circle_fit"
        elif max_sectors >= 3:
            box_min = np.percentile(pts64[:, :2], 3.0, axis=0)
            box_max = np.percentile(pts64[:, :2], 97.0, axis=0)
            vol_xy = 0.5 * (box_min + box_max)
            debias_method = "multiview_aabb_midpoint"

        vol_center = [round(float(vol_xy[0]), 4), round(float(vol_xy[1]), 4), round(float(0.5 * (z_bot + z_top)), 4)]

        # 3D PCA principal axes
        centered = pts64 - pts64.mean(axis=0)
        if len(pts64) >= 6:
            cov = (centered.T @ centered) / max(1, len(pts64) - 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(-eigvals)
            axes = eigvecs[:, order].T  # rows: major, medium, minor unit vectors
            proj = centered @ axes.T
            extents = (np.percentile(proj, 98.0, axis=0) - np.percentile(proj, 2.0, axis=0)).tolist()
            pca_axes = [[round(float(v), 4) for v in row] for row in axes]
        else:
            extents = [0.0, 0.0, 0.0]
            pca_axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

        out: Dict[str, Any] = {
            "ok": True,
            "num_points": int(len(pts_world)),
            "volumetric_center_m": vol_center,
            "surface_centroid_m": [round(float(v), 4) for v in surf_med],
            "debias_method": debias_method,
            "top_z_m": round(z_top, 4),
            "bottom_z_m": round(z_bot, 4),
            "height_m": round(height_m, 4),
            "pca_extents_m": [round(float(e), 4) for e in extents],
            "pca_axes_rows_xyz": pca_axes,
            "mean_sigma_mm": round(float(np.mean(sigma_mm)), 2) if len(sigma_mm) else None,
            "max_azimuth_sectors": max_sectors,
        }
        if circle is not None:
            out["top_rim_circle_xy_r_m"] = [round(circle[0], 4), round(circle[1], 4), round(circle[2], 4)]
            out["top_rim_arc_coverage_deg"] = rim_arc_deg
            out["top_rim_fit_rms_mm"] = None if rim_rms_mm is None else round(rim_rms_mm, 2)
        return out

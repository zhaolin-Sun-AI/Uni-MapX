"""Perception service: text-prompted segmentation and learned stereo depth behind a small HTTP API.

  - `SegmenterAdapter`: SAM 3 with text, box and point prompts (SAM 2.1 as fallback); returns masks,
    boxes and simple appearance statistics.
  - `StereoAdapter`: FoundationStereo on rectified image pairs taken by a moving wrist camera or by two
    cameras, fused by inverse variance into metric depth and oriented 3D boxes.
  - `FrameHistory`: recent posed frames per camera, used to pick stereo pairs with a useful baseline.
  - `PerceptionClient`: the HTTP client used by the controller.

One service instance (shard) can serve several environments; `--port` and `--device` select the shard.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import collections
import hashlib
import math
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import httpx
import numpy as np
import PIL.Image

# ---------------------------------------------------------------------------
# Mask packing and appearance statistics
# ---------------------------------------------------------------------------

def pack_mask(mask: np.ndarray) -> str:
    return base64.b64encode(np.packbits(mask.astype(bool).reshape(-1))).decode("ascii")


def unpack_mask(bits_b64: str, shape: Sequence[int]) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    raw = np.frombuffer(base64.b64decode(bits_b64), dtype=np.uint8)
    bits = np.unpackbits(raw)[: h * w]
    return bits.reshape(h, w).astype(bool)


def erode_core_mask(mask: np.ndarray, px: int = 2) -> np.ndarray:
    if px <= 0 or mask.sum() < 25:
        return mask.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    eroded = cv2.erode(mask.astype(np.uint8), k) > 0
    return eroded if eroded.sum() >= 12 else mask.astype(bool)


def classify_optical_stratum(rgb: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    """Extract low-level optical observables (gradient density, specular fraction, OBB thickness)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 16:
        return {"stratum": "M3_ThinEdge_or_Glint", "g_tex": 0.0, "rho_spec": 0.0, "w_px": 0.0}
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    g_tex = float(np.median(gmag[mask]))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1].astype(np.float32) / 255.0
    v_ch = hsv[:, :, 2].astype(np.float32) / 255.0
    spec = (v_ch > 0.92) & (s_ch < 0.12) & mask
    rho_spec = float(spec.sum()) / float(max(1, mask.sum()))

    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    (_, (rw, rh), _) = cv2.minAreaRect(pts)
    w_px = float(min(rw, rh))

    if w_px < 12.0 or rho_spec > 0.12:
        stratum = "M3_ThinEdge_or_Glint"
    elif rho_spec >= 0.04:
        stratum = "M2_SpecularGlossy"
    elif g_tex < 12.0:
        stratum = "M1_LowTexSmooth"
    else:
        stratum = "M0_MatteTextured"
    return {
        "stratum": stratum,
        "g_tex": round(g_tex, 2),
        "rho_spec": round(rho_spec, 4),
        "w_px": round(w_px, 1),
    }


# ---------------------------------------------------------------------------
# Homography Rectification & Multi-Pair Inverse-Variance Stereo Fusion
# ---------------------------------------------------------------------------

SH = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_cv_view(rgb: np.ndarray, K: np.ndarray, T_world_cv: np.ndarray) -> Dict[str, Any]:
    """Build stereo view directly from OpenCV camera-to-world transform T_world_cv."""
    T = np.asarray(T_world_cv, dtype=np.float64)
    return {
        "rgb": np.ascontiguousarray(rgb),
        "K": np.asarray(K, dtype=np.float64),
        "R": T[:3, :3].T.copy(),   # world -> cv rotation
        "C": T[:3, 3].copy(),      # camera optical center in world
    }


class RectifiedStereoPair:
    """Rectify two arbitrary calibrated OpenCV views onto a shared epipolar plane."""

    MAX_GROW = 1.75
    MAX_OPTICAL_ANGLE_DEG = 25.0

    def __init__(self, ref: Dict[str, Any], src: Dict[str, Any]):
        H, W = ref["rgb"].shape[:2]
        self.H, self.W = H, W
        cos_opt = float(np.clip(np.dot(ref["R"][2], src["R"][2]), -1.0, 1.0))
        if cos_opt < math.cos(math.radians(self.MAX_OPTICAL_ANGLE_DEG + 3.0)):
            raise ValueError(f"Optical axis angle too wide for stereo rectification: {math.degrees(math.acos(cos_opt)):.1f} deg")
        x = src["C"] - ref["C"]
        self.B = float(np.linalg.norm(x))
        if self.B < 0.015:
            raise ValueError(f"Baseline too small: {self.B:.4f} m")
        x = x / self.B
        self.flip = not bool(float(x @ ref["R"][0]) > 0.0)
        if self.flip:
            x = -x
        z = ref["R"][2] + src["R"][2]
        z = z - float(z @ x) * x
        zn = float(np.linalg.norm(z))
        if zn < 1e-6:
            raise ValueError("Degenerate viewing angle for rectification")
        z = z / zn
        Rn = np.stack([x, np.cross(z, x), z])

        K = ref["K"]
        Ki, Si = np.linalg.inv(K), np.linalg.inv(SH)
        G = K @ Rn @ ref["R"].T @ Ki
        cor = np.array([[0, 0, 1.0], [W, 0, 1], [W, H, 1], [0, H, 1], [W / 2, H / 2, 1]]) @ G.T
        Wr, Hr, x0, y0 = W, H, 0.0, 0.0
        if (cor[:, 2] > 1e-6).all():
            uv = cor[:, :2] / cor[:, 2:3]
            lo, hi = uv[:4].min(0), uv[:4].max(0)
            Wr = int(min(math.ceil((hi[0] - lo[0]) / 32.0) * 32, math.floor(self.MAX_GROW * W / 32.0) * 32))
            Hr = int(min(math.ceil((hi[1] - lo[1]) / 32.0) * 32, math.floor(self.MAX_GROW * H / 32.0) * 32))
            Wr, Hr = max(Wr, W), max(Hr, H)
            x0 = (lo[0] + hi[0]) / 2.0 - Wr / 2.0 if (hi[0] - lo[0]) <= Wr else uv[4, 0] - Wr / 2.0
            y0 = (lo[1] + hi[1]) / 2.0 - Hr / 2.0 if (hi[1] - lo[1]) <= Hr else uv[4, 1] - Hr / 2.0
        self.Wr, self.Hr = Wr, Hr
        self.K = Kn = K.copy()
        Kn[0, 2] -= x0
        Kn[1, 2] -= y0

        self.Href = Si @ (Kn @ Rn @ ref["R"].T @ Ki) @ SH
        Hsrc = Si @ (Kn @ Rn @ src["R"].T @ np.linalg.inv(src["K"])) @ SH
        L = cv2.warpPerspective(ref["rgb"], self.Href, (Wr, Hr), flags=cv2.INTER_LINEAR)
        R = cv2.warpPerspective(src["rgb"], Hsrc, (Wr, Hr), flags=cv2.INTER_LINEAR)
        v = cv2.warpPerspective(np.ones(src["rgb"].shape[:2], np.uint8), Hsrc, (Wr, Hr), flags=cv2.INTER_NEAREST)
        v = cv2.erode(v, np.ones((5, 5), np.uint8)) > 0
        if self.flip:
            self.L, self.R, self.Rvalid = L[:, ::-1].copy(), R[:, ::-1].copy(), v[:, ::-1]
        else:
            self.L, self.R, self.Rvalid = L, R, v

        vs, us = np.mgrid[0:H, 0:W].astype(np.float32)
        q = np.stack([us, vs, np.ones_like(us)], -1).reshape(-1, 3) @ self.Href.T
        self.qu = (q[:, 0] / q[:, 2]).reshape(H, W).astype(np.float32)
        self.qv = (q[:, 1] / q[:, 2]).reshape(H, W).astype(np.float32)
        self.qz = q[:, 2].reshape(H, W)
        self.disp: Optional[np.ndarray] = None

    def range_map(self) -> np.ndarray:
        assert self.disp is not None
        H, W, Hr, Wr = self.H, self.W, self.Hr, self.Wr
        ys, xs = np.mgrid[0:Hr, 0:Wr]
        xr = np.rint(xs - self.disp).astype(int)
        seen = (xr >= 2) & (xr < Wr - 2) & self.Rvalid[ys, np.clip(xr, 0, Wr - 1)]
        disp, seen = (self.disp[:, ::-1], seen[:, ::-1]) if self.flip else (self.disp, seen)
        rm = lambda a, mode: cv2.remap(a, self.qu, self.qv, mode, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        d = rm(disp.astype(np.float32), cv2.INTER_LINEAR)
        dn = rm(disp.astype(np.float32), cv2.INTER_NEAREST)
        s = rm(np.ascontiguousarray(seen).astype(np.uint8), cv2.INTER_NEAREST) > 0
        inside = (self.qu > 1) & (self.qu < Wr - 2) & (self.qv > 1) & (self.qv < Hr - 2) & (self.qz > 0)
        ok = inside & s & (d > 1.0) & (np.abs(d - dn) < 1.5)
        zrect = self.K[0, 0] * self.B / np.maximum(d, 1e-6)
        rr = np.stack([self.qu + 0.5, self.qv + 0.5, np.ones_like(self.qu)], -1).reshape(-1, 3) @ np.linalg.inv(self.K).T
        return np.where(ok, zrect * np.linalg.norm(rr, axis=1).reshape(H, W), np.nan)


def inverse_variance_fuse(
    ranges: List[np.ndarray],
    baselines: List[float],
    focal_px: float,
    px_noise: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse-variance weighted fusion across 1..N stereo pairs (never equal-weight averaging)."""
    if len(ranges) == 1:
        r = ranges[0]
        v = np.isfinite(r)
        sig = np.where(v, (r ** 2) / (focal_px * max(baselines[0], 1e-3)) * px_noise, np.nan)
        return r.astype(np.float32), sig.astype(np.float32)

    R = np.stack(ranges)
    V = np.isfinite(R)
    B = np.asarray(baselines, dtype=np.float64)[:, None, None]
    R0 = np.where(V, R, 0.0)
    sig = np.where(V, (R0 ** 2) / (focal_px * np.maximum(B, 1e-3)) * px_noise, np.inf)
    w = np.where(V, 1.0 / np.maximum(sig, 1e-5) ** 2, 0.0)

    # Weighted median for robust outlier rejection
    Rinf = np.where(V, R, np.inf)
    order = np.argsort(Rinf, axis=0)
    Rs = np.take_along_axis(Rinf, order, axis=0)
    ws = np.take_along_axis(w, order, axis=0)
    cw = np.cumsum(ws, axis=0)
    idx = np.argmax(cw >= 0.5 * cw[-1:], axis=0)
    med = np.take_along_axis(Rs, idx[None], axis=0)[0]
    n_valid = V.sum(axis=0)
    medz = np.where((n_valid > 0) & np.isfinite(med), med, 1.0)
    inlier = V & (np.abs(R0 - medz) < np.maximum(np.maximum(0.002, 0.008 * medz), 2.5 * sig))

    ww = np.where(inlier, w, 0.0)
    wsum = ww.sum(axis=0)
    has = wsum > 1e-12
    r_fused = np.where(has, (ww * R0).sum(axis=0) / np.maximum(wsum, 1e-12), np.nan)
    s_fused = np.where(has, 1.0 / np.sqrt(np.maximum(wsum, 1e-12)), np.nan)
    return r_fused.astype(np.float32), s_fused.astype(np.float32)


def extract_3d_obb_and_polarity(
    z_depth: np.ndarray,
    sigma_z: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cv: np.ndarray,
    rgb: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Backproject eroded core mask into 3D world points and extract OBB + 180-deg polarity axis."""
    core = erode_core_mask(mask, px=2)
    ys, xs = np.nonzero(core & np.isfinite(z_depth) & (z_depth > 0.04) & (z_depth < 2.2))
    if len(xs) < 12:
        # Fallback to uneroded mask if thin object
        ys, xs = np.nonzero(mask & np.isfinite(z_depth) & (z_depth > 0.04) & (z_depth < 2.2))
    if len(xs) < 8:
        return None

    zs = z_depth[ys, xs].astype(np.float64)
    sigs = sigma_z[ys, xs].astype(np.float64)
    sigs = np.where(np.isfinite(sigs) & (sigs > 1e-5), sigs, 0.003)

    # MAD depth outlier trim
    z_med = float(np.median(zs))
    mad = float(np.median(np.abs(zs - z_med)))
    keep = np.abs(zs - z_med) <= max(0.015, 3.0 * 1.4826 * mad)
    if keep.sum() >= 8:
        ys, xs, zs, sigs = ys[keep], xs[keep], zs[keep], sigs[keep]

    xc = ((xs.astype(np.float64) + 0.5) - K[0, 2]) / K[0, 0] * zs
    yc = ((ys.astype(np.float64) + 0.5) - K[1, 2]) / K[1, 1] * zs
    pts_cv = np.stack([xc, yc, zs], axis=1)
    pts_w = (pts_cv @ T_world_cv[:3, :3].T) + T_world_cv[:3, 3]

    # Inverse-variance weighted centroid
    w = 1.0 / np.maximum(sigs, 5e-4) ** 2
    w /= w.sum()
    center = (pts_w * w[:, None]).sum(axis=0)
    sigma_xyz_m = float(np.sqrt(1.0 / max(1e-9, float((1.0 / np.maximum(sigs, 5e-4) ** 2).sum()))))
    sigma_xyz_m = max(sigma_xyz_m, float(np.median(sigs)) / math.sqrt(min(len(zs), 25)))

    # 2D tabletop PCA for principal yaw axis + 3-layer 180-deg polarity disambiguation
    xy = pts_w[:, :2] - center[:2]
    cov = (xy.T @ xy) / max(1, len(xy))
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_xy = eigvecs[:, 1]
    minor_xy = eigvecs[:, 0]
    proj_maj = xy @ major_xy
    proj_min = xy @ minor_xy

    # Polarity disambiguation:
    # Layer 1: Geometric asymmetry (heavier/wider end vs tapered tip via 3rd moment / width skew)
    # Layer 2: Elevation asymmetry (higher end vs lower end)
    # Layer 3: Appearance contrast along major axis if rgb provided
    pos_mask = proj_maj >= 0.0
    neg_mask = ~pos_mask
    pol_score = 0.0
    if pos_mask.sum() >= 4 and neg_mask.sum() >= 4:
        w_pos = float(np.percentile(proj_min[pos_mask], 90) - np.percentile(proj_min[pos_mask], 10))
        w_neg = float(np.percentile(proj_min[neg_mask], 90) - np.percentile(proj_min[neg_mask], 10))
        z_pos = float(np.mean(pts_w[pos_mask, 2]))
        z_neg = float(np.mean(pts_w[neg_mask, 2]))
        if abs(w_pos - w_neg) > 0.003:
            pol_score += 1.0 if w_pos > w_neg else -1.0
        elif abs(z_pos - z_neg) > 0.004:
            pol_score += 0.8 if z_pos > z_neg else -0.8
        elif rgb is not None:
            lum = 0.299 * rgb[ys, xs, 0] + 0.587 * rgb[ys, xs, 1] + 0.114 * rgb[ys, xs, 2]
            if abs(float(lum[pos_mask].mean() - lum[neg_mask].mean())) > 8.0:
                pol_score += 0.5 if lum[pos_mask].mean() > lum[neg_mask].mean() else -0.5

    if pol_score < 0.0:
        major_xy = -major_xy
    yaw_deg = math.degrees(math.atan2(float(major_xy[1]), float(major_xy[0])))

    p_lo = np.percentile(pts_w, 5, axis=0)
    p_hi = np.percentile(pts_w, 95, axis=0)
    len_maj = float(np.percentile(proj_maj, 95) - np.percentile(proj_maj, 5))
    len_min = float(np.percentile(proj_min, 95) - np.percentile(proj_min, 5))
    height_z = float(p_hi[2] - p_lo[2])

    return {
        "center_m": [round(float(c), 5) for c in center],
        "top_z_m": round(float(p_hi[2]), 5),
        "bottom_z_m": round(float(p_lo[2]), 5),
        "obb_extents_m": [round(len_maj, 4), round(len_min, 4), round(max(0.002, height_z), 4)],
        "yaw_deg": round(yaw_deg, 2),
        "polarity_vec_xy": [round(float(major_xy[0]), 4), round(float(major_xy[1]), 4)],
        "polarity_confidence": round(min(1.0, abs(pol_score)), 2),
        "sigma_xyz_mm": round(sigma_xyz_m * 1000.0, 2),
        "n_valid_pts": int(len(zs)),
        "ray_plane_fallback": False,
        "depth_source": "foundation_stereo",
    }


def ray_plane_fallback_obb(
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cv: np.ndarray,
    table_z: float = 0.765,
    plane_z: Optional[float] = None,
    rgb: Optional[np.ndarray] = None,
    fallback_sigma_mm: float = 35.0,
) -> Dict[str, Any]:
    """Guaranteed monocular ray-plane 3D OBB fallback when stereo overlap inside mask is insufficient.

    Intersects all mask pixel rays with horizontal plane `z = plane_z` (default `table_z + 0.015 m`,
    or a nominal `0.40 m` camera-forward plane if viewing horizontally) so `center_m` is NEVER None,
    while marking `sigma_xyz_mm` large (default 35.0 mm) to prompt close-range wrist stereo refinement.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        H, W = mask.shape[:2]
        ys = np.array([H // 2], dtype=np.int64)
        xs = np.array([W // 2], dtype=np.int64)

    # Subsample huge masks for speed while preserving full boundary geometry
    if len(xs) > 4000:
        step = max(1, len(xs) // 4000)
        xs_s, ys_s = xs[::step], ys[::step]
    else:
        xs_s, ys_s = xs, ys

    z_target = float(plane_z) if plane_z is not None else (float(table_z) + 0.015)
    orig = T_world_cv[:3, 3].astype(np.float64)
    R_wc = T_world_cv[:3, :3].astype(np.float64)

    dx_cv = ((xs_s.astype(np.float64) + 0.5) - K[0, 2]) / K[0, 0]
    dy_cv = ((ys_s.astype(np.float64) + 0.5) - K[1, 2]) / K[1, 1]
    dirs_cv = np.stack([dx_cv, dy_cv, np.ones_like(dx_cv)], axis=1)
    dirs_w = dirs_cv @ R_wc.T
    norms = np.linalg.norm(dirs_w, axis=1, keepdims=True) + 1e-12
    dirs_w = dirs_w / norms

    dz = dirs_w[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = np.where(np.abs(dz) > 0.08, (z_target - orig[2]) / dz, -1.0)
    valid_plane = (t_plane > 0.05) & (t_plane < 3.0)
    # If viewing horizontally or above horizon, fall back to 0.40 m range along ray
    t_ray = np.where(valid_plane, t_plane, 0.40)
    pts_w = orig[None, :] + t_ray[:, None] * dirs_w

    center = pts_w.mean(axis=0)
    xy = pts_w[:, :2] - center[:2]
    if len(pts_w) >= 4:
        cov = (xy.T @ xy) / float(len(xy))
        _, eigvecs = np.linalg.eigh(cov)
        major_xy = eigvecs[:, 1]
        minor_xy = eigvecs[:, 0]
        proj_maj = xy @ major_xy
        proj_min = xy @ minor_xy
        pos_mask = proj_maj >= 0.0
        neg_mask = ~pos_mask
        pol_score = 0.0
        if pos_mask.sum() >= 4 and neg_mask.sum() >= 4:
            w_pos = float(np.percentile(proj_min[pos_mask], 90) - np.percentile(proj_min[pos_mask], 10))
            w_neg = float(np.percentile(proj_min[neg_mask], 90) - np.percentile(proj_min[neg_mask], 10))
            if abs(w_pos - w_neg) > 0.003:
                pol_score = 1.0 if w_pos > w_neg else -1.0
            elif rgb is not None:
                lum = 0.299 * rgb[ys_s, xs_s, 0] + 0.587 * rgb[ys_s, xs_s, 1] + 0.114 * rgb[ys_s, xs_s, 2]
                if abs(float(lum[pos_mask].mean() - lum[neg_mask].mean())) > 8.0:
                    pol_score = 0.5 if lum[pos_mask].mean() > lum[neg_mask].mean() else -0.5
        if pol_score < 0.0:
            major_xy = -major_xy
        yaw_deg = math.degrees(math.atan2(float(major_xy[1]), float(major_xy[0])))
        len_maj = max(0.006, float(np.percentile(proj_maj, 95) - np.percentile(proj_maj, 5)))
        len_min = max(0.006, float(np.percentile(proj_min, 95) - np.percentile(proj_min, 5)))
    else:
        major_xy = np.array([1.0, 0.0], dtype=np.float64)
        pol_score = 0.0
        yaw_deg = 0.0
        len_maj, len_min = 0.025, 0.025

    est_h = max(0.010, 2.0 * max(0.008, float(center[2] - table_z)))
    bot_z = float(min(table_z, center[2] - 0.5 * est_h)) if not valid_plane.any() else float(table_z)
    top_z = float(center[2] + 0.5 * est_h)
    return {
        "center_m": [round(float(c), 5) for c in center],
        "top_z_m": round(top_z, 5),
        "bottom_z_m": round(bot_z, 5),
        "obb_extents_m": [round(len_maj, 4), round(len_min, 4), round(est_h, 4)],
        "yaw_deg": round(yaw_deg, 2),
        "polarity_vec_xy": [round(float(major_xy[0]), 4), round(float(major_xy[1]), 4)],
        "polarity_confidence": round(min(1.0, abs(pol_score)), 2),
        "sigma_xyz_mm": round(float(fallback_sigma_mm), 2),
        "n_valid_pts": 0,
        "ray_plane_fallback": True,
        "depth_source": "ray_plane_fallback",
    }


# ---------------------------------------------------------------------------
# GPU Models (Loaded Only When Running Perception Service Process)
# ---------------------------------------------------------------------------

class SegmenterAdapter:
    """Unified segmentation adapter: SAM 3 primary (text/box/point) + SAM 2.1 automatic fallback."""

    POINT_HALF = 6

    def __init__(self, sam3_ckpt: Optional[str], sam2_ckpt: Optional[str], device: str = "cuda:0"):
        import torch

        self.device = device
        self.backend = "none"
        self.lock = threading.Lock()
        self.image_states: collections.OrderedDict = collections.OrderedDict()
        self.result_cache: collections.OrderedDict = collections.OrderedDict()
        t0 = time.time()

        if sam3_ckpt and Path(sam3_ckpt).is_file():
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model

            self.model = build_sam3_image_model(checkpoint_path=sam3_ckpt, load_from_HF=False, device=device)
            self.model = self.model.to(device).eval()
            self.proc = Sam3Processor(self.model, device=device, confidence_threshold=0.35)
            self.backend = "sam3"
        elif sam2_ckpt and Path(sam2_ckpt).is_file():
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self.model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", sam2_ckpt, device=device)
            self.proc = SAM2ImagePredictor(self.model)
            self.backend = "sam2.1"
        else:
            raise FileNotFoundError(f"Neither SAM 3 ({sam3_ckpt}) nor SAM 2.1 ({sam2_ckpt}) checkpoint found")
        self.load_s = round(time.time() - t0, 2)

    @staticmethod
    def _load_rgb(image_path: Optional[str], image_b64: Optional[str]) -> np.ndarray:
        if image_path:
            p = Path(image_path)
            if p.suffix == ".npy":
                arr = np.load(p, allow_pickle=False)
            else:
                arr = np.asarray(PIL.Image.open(p).convert("RGB"))
        elif image_b64:
            import io
            arr = np.asarray(PIL.Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB"))
        else:
            raise ValueError("Provide image_path or image_b64")
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def segment(self, req: Dict[str, Any]) -> Dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        rgb = self._load_rgb(req.get("image_path"), req.get("image_b64"))
        sha = hashlib.sha256(rgb.tobytes()).hexdigest()[:20]
        prompt = str(req.get("prompt", "object"))
        box = req.get("box_xyxy")
        points = req.get("points") or []
        thr = float(req.get("threshold", 0.35))
        max_masks = int(req.get("max_masks", 5))
        mode = str(req.get("mode", "full"))

        # Identical pixels do not authorize reuse between episodes.
        scope = req.get("scope") or uuid.uuid4().hex
        cache_key = (scope, sha, prompt, tuple(box) if box else None, str(points), thr, max_masks, mode)
        if cache_key in self.result_cache:
            self.result_cache.move_to_end(cache_key)
            out = dict(self.result_cache[cache_key])
            out["cached"] = True
            return out

        H, W = rgb.shape[:2]
        ox, oy = 0, 0
        work = rgb
        if mode == "crop" and box:
            x0, y0, x1, y1 = [float(v) for v in box]
            m = 0.25 * max(x1 - x0, y1 - y0) + 10.0
            x0, y0 = int(max(0, x0 - m)), int(max(0, y0 - m))
            x1, y1 = int(min(W, x1 + m)), int(min(H, y1 + m))
            work = rgb[y0:y1, x0:x1]
            ox, oy = x0, y0

        with self.lock, torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")
        ):
            if self.backend == "sam3":
                skey = (scope, sha, mode, ox, oy, work.shape[:2])
                if skey in self.image_states:
                    self.image_states.move_to_end(skey)
                    state = self.image_states[skey]
                else:
                    state = self.proc.set_image(PIL.Image.fromarray(work))
                    self.image_states[skey] = state
                    while len(self.image_states) > 8:
                        self.image_states.popitem(last=False)
                self.proc.reset_all_prompts(state)
                self.proc.confidence_threshold = thr
                state = self.proc.set_text_prompt(prompt=prompt, state=state)
                h, w = work.shape[:2]
                if mode in ("box", "full") and box:
                    x0, y0, x1, y1 = [float(v) for v in box]
                    state = self.proc.add_geometric_prompt(
                        [(x0 + x1 - 2.0 * ox) / 2.0 / w, (y0 + y1 - 2.0 * oy) / 2.0 / h, (x1 - x0) / w, (y1 - y0) / h],
                        True,
                        state,
                    )
                for pt in points:
                    u, v = float(pt["uv"][0]) - ox, float(pt["uv"][1]) - oy
                    lbl = bool(pt.get("label", 1))
                    if 0 <= u < w and 0 <= v < h:
                        state = self.proc.add_geometric_prompt(
                            [u / w, v / h, 2.0 * self.POINT_HALF / w, 2.0 * self.POINT_HALF / h],
                            lbl,
                            state,
                        )
                masks_t = state.get("masks")
                scores_t = state.get("scores")
                masks_np = (
                    masks_t.squeeze(1).cpu().numpy().astype(bool)
                    if masks_t is not None and len(masks_t)
                    else np.zeros((0,) + work.shape[:2], dtype=bool)
                )
                scores_np = scores_t.float().cpu().numpy() if scores_t is not None and len(scores_t) else np.zeros(0)
            else:
                # SAM 2.1 fallback via point / box prompt
                self.proc.set_image(work)
                kw: Dict[str, Any] = {"multimask_output": True}
                if box:
                    x0, y0, x1, y1 = [float(v) for v in box]
                    kw["box"] = np.array([x0 - ox, y0 - oy, x1 - ox, y1 - oy], dtype=np.float32)
                if points:
                    kw["point_coords"] = np.array([[float(p["uv"][0]) - ox, float(p["uv"][1]) - oy] for p in points], dtype=np.float32)
                    kw["point_labels"] = np.array([int(p.get("label", 1)) for p in points], dtype=np.int32)
                m2, s2, _ = self.proc.predict(**kw)
                masks_np = m2.astype(bool)
                scores_np = s2.astype(np.float32)

            if self.device.startswith("cuda"):
                torch.cuda.synchronize(self.device)

        order = np.argsort(-scores_np)[:max_masks]
        out_masks = []
        for idx in order:
            full = np.zeros((H, W), dtype=bool)
            full[oy : oy + masks_np[idx].shape[0], ox : ox + masks_np[idx].shape[1]] = masks_np[idx]
            ys, xs = np.nonzero(full)
            if len(xs) == 0:
                continue
            core = erode_core_mask(full, px=2)
            opt = classify_optical_stratum(rgb, full)
            out_masks.append({
                "score": round(float(scores_np[idx]), 4),
                "area_px": int(len(xs)),
                "centroid_uv": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                "box_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                "optical": opt,
                "bits": pack_mask(full),
                "core_bits": pack_mask(core),
            })

        res = {
            "backend": self.backend,
            "shape": [H, W],
            "masks": out_masks,
            "cached": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        self.result_cache[cache_key] = res
        while len(self.result_cache) > 512:
            self.result_cache.popitem(last=False)
        return res


class StereoAdapter:
    """FoundationStereo (vitl) rectified multi-pair depth + 3D OBB estimator."""

    def __init__(self, fs_root: str, device: str = "cuda:0", valid_iters: int = 16):
        import torch
        from omegaconf import OmegaConf

        self.device = torch.device(device)
        self.valid_iters = valid_iters
        self.lock = threading.Lock()
        t0 = time.time()
        root = Path(fs_root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from core.foundation_stereo import FoundationStereo
        from core.utils.utils import InputPadder

        self._InputPadder = InputPadder
        cfg_path = root / "pretrained_models" / "23-51-11" / "cfg.yaml"
        pth_path = root / "pretrained_models" / "23-51-11" / "model_best_bp2.pth"
        cfg = OmegaConf.load(str(cfg_path))
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"
        cfg["valid_iters"] = valid_iters
        self.model = FoundationStereo(cfg)
        ckpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()
        self.load_s = round(time.time() - t0, 2)

    def infer_disparity(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> np.ndarray:
        import torch

        with self.lock, torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            img0 = torch.as_tensor(left_rgb, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
            img1 = torch.as_tensor(right_rgb, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
            padder = self._InputPadder(img0.shape, divis_by=32, force_square=False)
            l_pad, r_pad = padder.pad(img0, img1)
            disp = self.model.forward(l_pad, r_pad, iters=self.valid_iters, test_mode=True)
            disp = padder.unpad(disp.float()).squeeze().cpu().numpy()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        return disp

    def estimate_multiview_depth(
        self,
        ref_view: Dict[str, Any],
        src_views: List[Dict[str, Any]],
        save_npz_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        t0 = time.perf_counter()
        H, W = ref_view["rgb"].shape[:2]
        ranges: List[np.ndarray] = []
        baselines: List[float] = []
        for s in src_views:
            try:
                pair = RectifiedStereoPair(ref_view, s)
                pair.disp = self.infer_disparity(pair.L, pair.R)
                ranges.append(pair.range_map())
                baselines.append(pair.B)
            except Exception:
                continue

        if not ranges:
            z = np.full((H, W), np.nan, dtype=np.float32)
            sig = np.full((H, W), np.nan, dtype=np.float32)
            return z, sig, {"pairs": 0, "baselines_mm": [], "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1)}

        rng, sig_rng = inverse_variance_fuse(ranges, baselines, float(ref_view["K"][0, 0]))
        vs, us = np.mgrid[0:H, 0:W]
        rays = np.stack([us + 0.5, vs + 0.5, np.ones_like(us)], -1).reshape(-1, 3) @ np.linalg.inv(ref_view["K"]).T
        ray_norm = np.linalg.norm(rays, axis=1).reshape(H, W).astype(np.float32)
        z = (rng / ray_norm).astype(np.float32)
        sig_z = (sig_rng / ray_norm).astype(np.float32)
        if save_npz_path:
            np.savez_compressed(save_npz_path, z_depth=z, sigma_z=sig_z)
        valid_frac = float(np.isfinite(z).mean())
        info = {
            "pairs": len(ranges),
            "baselines_mm": [round(b * 1000.0, 1) for b in baselines],
            "valid_fraction": round(valid_frac, 3),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return z, sig_z, info


# ---------------------------------------------------------------------------
# FastAPI Service Entrypoint
# ---------------------------------------------------------------------------

def build_app(sam3_ckpt: str, sam2_ckpt: Optional[str], fs_root: str, device: str):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="Uni-MapX Perception Shard (SAM 3 + FoundationStereo)")
    seg = SegmenterAdapter(sam3_ckpt, sam2_ckpt, device=device)
    stereo = StereoAdapter(fs_root, device=device)

    @app.get("/health")
    def health():
        import torch

        mem_mb = round(torch.cuda.memory_allocated(device) / (1024 ** 2)) if device.startswith("cuda") else 0
        return {
            "ok": True,
            "device": device,
            "seg_backend": seg.backend,
            "sam_load_s": seg.load_s,
            "stereo_load_s": stereo.load_s,
            "gpu_mem_mb": mem_mb,
        }

    @app.post("/segment")
    def do_segment(req: Dict[str, Any]):
        try:
            return seg.segment(req)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/stereo_locate")
    def do_stereo_locate(req: Dict[str, Any]):
        """Run multi-view FoundationStereo + SAM 3 segmentation -> 3D OBB & polarity (with guaranteed ray-plane fallback)."""
        try:
            ref_spec = req["ref"]
            src_specs = req.get("srcs") or []
            table_z = float(req.get("table_z", 0.765))
            plane_z = req.get("plane_z")
            plane_z_f = float(plane_z) if plane_z is not None else None

            ref_rgb = SegmenterAdapter._load_rgb(ref_spec.get("image_path"), ref_spec.get("image_b64"))
            ref_K = np.asarray(ref_spec["K"], dtype=np.float64)
            ref_T = np.asarray(ref_spec["T_world_cv"], dtype=np.float64)
            ref_view = make_cv_view(ref_rgb, ref_K, ref_T)

            src_views = []
            for s in src_specs:
                srgb = SegmenterAdapter._load_rgb(s.get("image_path"), s.get("image_b64"))
                src_views.append(make_cv_view(srgb, np.asarray(s["K"], dtype=np.float64), np.asarray(s["T_world_cv"], dtype=np.float64)))

            if src_views:
                z, sig_z, st_info = stereo.estimate_multiview_depth(ref_view, src_views, save_npz_path=req.get("save_npz_path"))
            else:
                H, W = ref_rgb.shape[:2]
                z = np.full((H, W), np.nan, dtype=np.float32)
                sig_z = np.full((H, W), np.nan, dtype=np.float32)
                st_info = {"pairs": 0, "baselines_mm": [], "valid_fraction": 0.0, "latency_ms": 0.0, "fallback": "ray_plane"}

            # Segment target mask if prompt provided (with automatic cached-backbone low-threshold retry if 0 masks)
            seg_out = None
            mask_bits = req.get("mask_bits")
            if mask_bits:
                mask = unpack_mask(mask_bits, ref_rgb.shape[:2])
                ys, xs = np.nonzero(mask)
                seg_meta = {
                    "score": 1.0,
                    "area_px": int(len(xs)),
                    "box_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else [0, 0, 1, 1],
                    "centroid_uv": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)] if len(xs) else [320.0, 240.0],
                    "bits": mask_bits,
                }
                masks_list = [seg_meta]
            elif req.get("prompt"):
                req_thr = float(req.get("threshold", 0.32))
                seg_req = {
                    "scope": req.get("scope"),
                    "image_path": ref_spec.get("image_path"),
                    "image_b64": ref_spec.get("image_b64"),
                    "prompt": req["prompt"],
                    "box_xyxy": req.get("box_xyxy"),
                    "points": req.get("points"),
                    "mode": req.get("mode", "full"),
                    "threshold": req_thr,
                    "max_masks": req.get("max_masks", 5),
                }
                seg_out = seg.segment(seg_req)
                masks_list = seg_out["masks"]
                if not masks_list and req_thr > 0.16:
                    seg_req_lo = dict(seg_req, threshold=0.15)
                    seg_out_lo = seg.segment(seg_req_lo)
                    if seg_out_lo.get("masks"):
                        seg_out = seg_out_lo
                        masks_list = seg_out_lo["masks"]
            else:
                masks_list = []

            objects = []
            n_stereo_ok = 0
            n_fallback = 0
            for m in masks_list:
                m_bool = unpack_mask(m["bits"], ref_rgb.shape[:2])
                obb = extract_3d_obb_and_polarity(z, sig_z, m_bool, ref_K, ref_T, rgb=ref_rgb) if src_views else None
                if obb is None:
                    obb = ray_plane_fallback_obb(
                        m_bool, ref_K, ref_T, table_z=table_z, plane_z=plane_z_f, rgb=ref_rgb, fallback_sigma_mm=35.0
                    )
                    n_fallback += 1
                else:
                    n_stereo_ok += 1
                objects.append({
                    "score": m.get("score", 1.0),
                    "area_px": m.get("area_px", int(m_bool.sum())),
                    "box_xyxy": m.get("box_xyxy"),
                    "centroid_uv": m.get("centroid_uv"),
                    "optical": m.get("optical"),
                    "mask_bits": m.get("bits"),
                    "obb_3d": obb,
                    "center_m": obb["center_m"],
                    "top_z_m": obb["top_z_m"],
                    "bottom_z_m": obb["bottom_z_m"],
                    "obb_extents_m": obb["obb_extents_m"],
                    "yaw_deg": obb["yaw_deg"],
                    "sigma_xyz_mm": obb["sigma_xyz_mm"],
                    "depth_source": obb["depth_source"],
                    "ray_plane_fallback": obb["ray_plane_fallback"],
                })

            st_info = dict(st_info, stereo_objects=n_stereo_ok, ray_plane_fallback_objects=n_fallback)
            return {
                "stereo_info": st_info,
                "objects": objects,
                "seg_latency_ms": seg_out["latency_ms"] if seg_out else 0.0,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app


# ---------------------------------------------------------------------------
# Lightweight Client + 12-Frame Working-Wrist FrameHistory
# ---------------------------------------------------------------------------

class FrameHistory:
    """Stores keyframes per camera with exact FK poses for same-wrist motion stereo.

    Keyframe and stereo-pair selection:
      - Keeps wrist keyframes whenever moved >= 4 mm or rotated >= 1.5 deg.
      - A gripper opening or closing changes the scene. The steps at which that happened split the
        episode into epochs; two frames are paired only when both were taken within the same epoch.
        Frames of the current epoch (`step >= cut_step`) describe the scene as it is now.
      - Prioritizes same-camera pure-translation / low-rotation pairs; cross-camera pairing
        is strictly gated to optical-axis angle < 25.0 deg (never pairing wide-angle Step-0 views).
    """

    MAX_OPTICAL_ANGLE_DEG = 25.0
    PAIR_WINDOW = 36  # keyframes around a reference among which its stereo partners are sought

    def __init__(self, max_len: int = 36):
        self.max_len = max_len
        self.cut_step: int = 0
        self.change_steps: List[int] = []
        self.frames: Dict[str, collections.deque] = {
            "cam_head": collections.deque(maxlen=4),
            "cam_left_wrist": collections.deque(maxlen=max_len),
            "cam_right_wrist": collections.deque(maxlen=max_len),
        }

    def clear(self) -> None:
        self.cut_step = 0
        self.change_steps = []
        for dq in self.frames.values():
            dq.clear()

    def mark_scene_changed(self, step: int) -> None:
        """Start a new epoch when a gripper closes on or releases an object."""
        step = int(step)
        if not self.change_steps or step > self.change_steps[-1]:
            self.change_steps.append(step)
        self.cut_step = max(self.cut_step, step)

    def epoch_of(self, step: int) -> int:
        """Index of the epoch a frame taken at `step` belongs to (0 before the first scene change)."""
        return bisect.bisect_right(self.change_steps, int(step))

    def push(self, cam_name: str, image_path: str, K: np.ndarray, T_world_cv: np.ndarray, step: int) -> None:
        dq = self.frames.get(cam_name)
        if dq is None:
            return
        pos = T_world_cv[:3, 3]
        R = T_world_cv[:3, :3]
        if dq and dq[-1]["step"] >= self.cut_step and cam_name != "cam_head":
            last_T = dq[-1]["T_world_cv"]
            move = float(np.linalg.norm(pos - last_T[:3, 3]))
            cos_r = float(np.clip(0.5 * (np.trace(R.T @ last_T[:3, :3]) - 1.0), -1.0, 1.0))
            turn_deg = math.degrees(math.acos(cos_r))
            if move < 0.004 and turn_deg < 1.5:
                dq[-1] = {"image_path": image_path, "K": K.copy(), "T_world_cv": T_world_cv.copy(), "step": step}
                return
        dq.append({"image_path": image_path, "K": K.copy(), "T_world_cv": T_world_cv.copy(), "step": step})

    @staticmethod
    def _sin_half_diagonal_fov(K: np.ndarray) -> float:
        """Sine of the angle between the optical axis and the image corner (principal point taken as centre)."""
        K = np.asarray(K, dtype=np.float64)
        return float(math.sin(math.atan2(math.hypot(K[0, 2], K[1, 2]), 0.5 * (K[0, 0] + K[1, 1]))))

    def select_stereo_sources(
        self,
        ref_cam: str,
        ref_T: np.ndarray,
        approx_depth_m: float = 0.25,
        max_srcs: int = 3,
        max_angle_deg: float = MAX_OPTICAL_ANGLE_DEG,
        ref_step: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Select up to max_srcs stereo frames prioritizing same-camera translation pairs (<25 deg optical angle).

        Without `ref_step` the reference is the live view and partners come from the current epoch. With
        `ref_step` the reference is a stored frame taken at that step and partners come from its own epoch
        and its own camera only. Either way only the `PAIR_WINDOW` keyframes nearest in time are considered:
        the less time lies between two exposures, the less can have changed between them.
        """
        ref_epoch = self.epoch_of(self.cut_step if ref_step is None else int(ref_step))
        own = list(self.frames.get(ref_cam, ()))
        if ref_step is None:
            own = own[-self.PAIR_WINDOW:]
        else:
            i_ref = bisect.bisect_left([int(it["step"]) for it in own], int(ref_step))
            own = own[max(0, i_ref - self.PAIR_WINDOW // 2): i_ref + self.PAIR_WINDOW // 2 + 1]
        ref_pos = ref_T[:3, 3]
        ref_z = ref_T[:3, 2]
        cos_limit = math.cos(math.radians(float(max_angle_deg)))
        min_lat = math.sin(math.radians(20.0))  # reject pure forward/backward zoom along optical axis
        z_est = max(0.14, float(approx_depth_m))

        same_cam_cands: List[Tuple[float, Dict[str, Any]]] = []
        for item in own:
            if self.epoch_of(item["step"]) != ref_epoch:
                continue
            b_vec = item["T_world_cv"][:3, 3] - ref_pos
            B = float(np.linalg.norm(b_vec))
            if B < 0.015 or B > 0.24:
                continue
            src_z = item["T_world_cv"][:3, 2]
            cos_ang = float(np.clip(np.dot(src_z, ref_z), -1.0, 1.0))
            if cos_ang < cos_limit:
                continue
            rot_deg = math.degrees(math.acos(cos_ang))
            lat_ref = math.sqrt(max(0.0, 1.0 - (float(np.dot(b_vec, ref_z)) / B) ** 2))
            lat_src = math.sqrt(max(0.0, 1.0 - (float(np.dot(b_vec, src_z)) / B) ** 2))
            lat = min(lat_ref, lat_src)
            if lat < min_lat:
                continue
            bz = B / z_est
            if bz < 0.08 or bz > 1.25:
                continue
            # Strongly favor pure-translation lateral baselines with B/Z near 0.25..0.55
            score = 20.0 + 4.0 * lat - 0.20 * rot_deg - 3.0 * abs(bz - 0.35)
            same_cam_cands.append((score, item))

        candidates = list(same_cam_cands)
        # 2. Cross-camera fallback ONLY when optical-axis angle is strictly < 25 deg and neither camera
        #    lies inside the other's field of view. Two different cameras are usually far apart along the
        #    viewing direction (head above, wrist near the table); the point where one camera sees the other
        #    then falls inside the image, no rectification onto a common plane exists there, and the
        #    matcher returns depth that is wrong by a metre at centimetre-level claimed precision.
        if len(candidates) < max_srcs and ref_step is None:
            ref_K = own[-1]["K"] if own else None
            for other_cam, dq in self.frames.items():
                if other_cam == ref_cam or not dq:
                    continue
                item = dq[-1]
                b_vec = item["T_world_cv"][:3, 3] - ref_pos
                B = float(np.linalg.norm(b_vec))
                if B < 0.025 or B > 0.38:
                    continue
                src_z = item["T_world_cv"][:3, 2]
                cos_ang = float(np.clip(np.dot(src_z, ref_z), -1.0, 1.0))
                if cos_ang < cos_limit:
                    continue
                rot_deg = math.degrees(math.acos(cos_ang))
                lat = math.sqrt(max(0.0, 1.0 - (float(np.dot(b_vec, ref_z)) / B) ** 2))
                lat_src = math.sqrt(max(0.0, 1.0 - (float(np.dot(b_vec, src_z)) / B) ** 2))
                if lat < max(min_lat, self._sin_half_diagonal_fov(ref_K if ref_K is not None else item["K"])):
                    continue
                if lat_src < self._sin_half_diagonal_fov(item["K"]):
                    continue
                score = 8.0 + 2.0 * lat - 0.20 * rot_deg - 1.5 * abs((B / z_est) - 0.45)
                candidates.append((score, item))

        candidates.sort(key=lambda x: -x[0])
        selected: List[Dict[str, Any]] = []
        for _, item in candidates:
            if all(float(np.linalg.norm(item["T_world_cv"][:3, 3] - s["T_world_cv"][:3, 3])) > 0.018 for s in selected):
                selected.append(item)
            if len(selected) >= max_srcs:
                break
        return selected


class PerceptionClient:
    """HTTP client talking to a dedicated 2:1 local perception shard."""

    def __init__(self, base_url: str = "http://127.0.0.1:19100", timeout_s: float = 30.0):
        self.scope = uuid.uuid4().hex
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout_s, trust_env=False)

    def health(self) -> Dict[str, Any]:
        r = self.client.get(f"{self.base_url}/health")
        r.raise_for_status()
        return r.json()

    def segment(
        self,
        image_path: str,
        prompt: str,
        box_xyxy: Optional[Sequence[float]] = None,
        points: Optional[List[Dict[str, Any]]] = None,
        mode: str = "full",
        threshold: float = 0.35,
        max_masks: int = 5,
    ) -> Dict[str, Any]:
        payload = {
            "image_path": image_path,
            "prompt": prompt,
            "box_xyxy": list(box_xyxy) if box_xyxy else None,
            "points": points,
            "mode": mode,
            "threshold": threshold,
            "max_masks": max_masks,
        }
        payload["scope"] = self.scope
        r = self.client.post(f"{self.base_url}/segment", json=payload)
        r.raise_for_status()
        return r.json()

    def stereo_locate(
        self,
        ref: Dict[str, Any],
        srcs: List[Dict[str, Any]],
        prompt: Optional[str] = None,
        box_xyxy: Optional[Sequence[float]] = None,
        points: Optional[List[Dict[str, Any]]] = None,
        mode: str = "full",
        threshold: float = 0.32,
        save_npz_path: Optional[str] = None,
        table_z: float = 0.765,
        plane_z: Optional[float] = None,
    ) -> Dict[str, Any]:
        def _ser(v):
            return {
                "image_path": v["image_path"],
                "K": np.asarray(v["K"], dtype=float).tolist(),
                "T_world_cv": np.asarray(v["T_world_cv"], dtype=float).tolist(),
            }

        payload = {
            "ref": _ser(ref),
            "srcs": [_ser(s) for s in srcs],
            "prompt": prompt,
            "box_xyxy": list(box_xyxy) if box_xyxy else None,
            "points": points,
            "mode": mode,
            "threshold": threshold,
            "save_npz_path": save_npz_path,
            "table_z": float(table_z),
            "plane_z": float(plane_z) if plane_z is not None else None,
        }
        payload["scope"] = self.scope
        r = self.client.post(f"{self.base_url}/stereo_locate", json=payload)
        r.raise_for_status()
        return r.json()

    def close(self) -> None:
        self.client.close()


def main():
    import uvicorn

    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=19100)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights-root", default=os.environ.get("XINGHAN_WEIGHTS_ROOT", "weights"))
    p.add_argument("--sam3-ckpt", default=None)
    p.add_argument("--sam2-ckpt", default=None)
    p.add_argument("--fs-root", default=None)
    args = p.parse_args()

    wroot = Path(args.weights_root)
    sam3_ckpt = args.sam3_ckpt or str(wroot / "sam3" / "sam3.pt")
    sam2_ckpt = args.sam2_ckpt or str(wroot / "sam2" / "sam2.1_hiera_large.pt")
    fs_root = args.fs_root or str(wroot / "FoundationStereo")

    app = build_app(sam3_ckpt, sam2_ckpt, fs_root, args.device)
    print(f"[xinghan-perception] listening on {args.host}:{args.port} ({args.device})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

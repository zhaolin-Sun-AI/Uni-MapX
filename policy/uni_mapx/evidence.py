"""Local, time-stamped observations of the scene around an action."""
from __future__ import annotations

import cv2
import numpy as np


def height_at_xy(origin, direction, xy):
    """Intersect with a world vertical, conditional on a known XY location.

    This is a reprojection test, not independent depth. Also expose how much
    one millimetre of placement drift could change the height estimate.
    """
    u = direction[:2]
    lateral = float(np.linalg.norm(u))
    if lateral < 0.15:
        return None
    point = origin + direction * ((xy - origin[:2]) @ u / (u @ u))
    return dict(
        z_m=round(float(point[2]), 4),
        transverse_error_mm=round(1000 * float(np.linalg.norm(xy - point[:2])), 2),
        dz_per_mm_xy=round(abs(float(direction[2])) / lateral, 2),
    )


def compare_views(before, after, hidden, uv, radius_px):
    """Find a distinct change near a projected point without assigning object identity.

    Work in a window, exclude both robot silhouettes, and rank components
    by distance to the query. Avoid connecting adjacent changes by dilation.
    """
    u, v = np.rint(uv).astype(int)
    r = max(5, int(round(radius_px)))
    h, w = after.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return {"state": "outside"}
    x, y = max(0, u - 3*r), max(0, v - 3*r)
    roi = np.s_[y:min(h, v+3*r+1), x:min(w, u+3*r+1)]
    valid = ~hidden[roi].astype(bool)
    yy, xx = np.ogrid[:valid.shape[0], :valid.shape[1]]
    d2 = (xx+x-u)**2 + (yy+y-v)**2
    visible = np.count_nonzero(valid & (d2 <= r*r)) / (np.pi * r*r)
    out = {"visible_fraction": round(min(1., float(visible)), 2)}
    if visible < .65 or not valid[v-y, u-x]:
        return dict(out, state="occluded")

    def smooth(image):
        return cv2.GaussianBlur(image[roi], (5, 5), 0)

    diff = cv2.absdiff(smooth(before), smooth(after))
    if diff.ndim > 2:
        diff = diff.max(axis=2)
    # Use a local noise floor so exposure changes do not become a large object.
    ring = diff[valid & (d2 >= (2*r)**2)]
    floor = np.median(ring) if len(ring) else 0.
    if floor > 28:
        return dict(out, state="ambiguous")
    changed = ((diff > max(14., floor + 10.)) & valid).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(changed)
    candidates = []
    for i in range(1, count):
        l, t, width, height, area = stats[i]
        if area < max(16, .04 * r*r):
            continue
        centre = centres[i] + [x, y]
        dist = float(np.linalg.norm(centre - uv))
        if dist > 2.25*r:
            continue
        edge = l == 0 or t == 0 or l+width == valid.shape[1] or t+height == valid.shape[0]
        candidates.append((dist, i, centre, edge))
    if not candidates:
        return dict(out, state="no_distinct_change")
    candidates.sort(key=lambda c: c[0])
    dist, i, centre, edge = candidates[0]
    patch = labels == i
    if (edge or (len(candidates)>1 and candidates[1][0]-dist < .45*r)
            or np.any(cv2.dilate(patch.astype(np.uint8), np.ones((3,3), np.uint8)) & ~valid)):
        return dict(out, state="ambiguous")
    mask = np.zeros((h, w), bool)
    mask[roi] = patch
    return dict(out, state="change", patch_uv=centre.round(2).tolist(),
                area_px=int(stats[i, cv2.CC_STAT_AREA]), mask=mask)


def local_surface(scene, mask, K, pose, anchor, radius_m, since, through):
    """Summarize recent visible surfels. Missing data and occluded surfaces stay unknown."""
    pts, _, sigma, _, steps = scene.export_arrays(above_table_mm=2.)
    recent = (steps > since) & (steps <= through)
    if not recent.any():
        return None
    idx = np.flatnonzero(recent)
    p = pts[idx]
    near = (np.linalg.norm(p[:, :2] - anchor[:2], axis=1) <= 2.5*radius_m)
    near &= np.abs(p[:, 2]-anchor[2]) < max(.10, 3*radius_m)
    idx = idx[near]
    if len(idx) < 12:
        return None
    core = cv2.erode(mask.astype(np.uint8), np.ones((3,3), np.uint8))
    idx = idx[scene.filter_points_by_camera_mask(pts[idx], core, K, pose, dilate_px=0)]
    if len(idx) < 12:
        return None
    # Report percentiles so isolated depth outliers do not set the height.
    p = pts[idx]
    z = p[:, 2]
    lo, hi = np.percentile(z, [10, 90])
    return {"n": int(len(idx)), "latest_step": int(steps[idx].max()),
            "median_xyz_m": np.median(p.astype(float), axis=0).round(4).tolist(),
            "z_p10_p90_m": [round(float(lo), 4), round(float(hi), 4)],
            "median_sigma_mm": round(float(np.median(sigma[idx])), 2)}


def tile(bgr, uv, radius_px, label):
    """A crop centred on the projected query, with the original pixels unobscured."""
    u, v = np.rint(uv).astype(int)
    r = int(np.clip(2.6*radius_px, 36, 230))
    h, w = bgr.shape[:2]
    x0, x1 = max(0, u-r), min(w, u+r)
    y0, y1 = max(0, v-r), min(h, v+r)
    crop = np.zeros((2*r,2*r,3), np.uint8)
    crop[y0-v+r:y1-v+r, x0-u+r:x1-u+r] = bgr[y0:y1, x0:x1]
    img = cv2.resize(crop, (208,208), interpolation=cv2.INTER_AREA if r>104 else cv2.INTER_LINEAR)
    result = cv2.copyMakeBorder(img, 23,0,0,0,cv2.BORDER_CONSTANT,value=(26,26,26))
    cv2.putText(result, label, (6,16), cv2.FONT_HERSHEY_SIMPLEX, .46, (240,240,240), 1, cv2.LINE_AA)
    return result


def intersect_rays(rays, tolerance_m=.008):
    """Fit a point to bearing observations in one reference frame.

    Each observation has a unit direction and a one-pixel angular scale.
    Seed with well-conditioned pairs. Reject incompatible solutions with
    equal support and different positions. Refit inliers by weighted
    least squares using the transverse size of a pixel at estimated range.
    """
    if len(rays) < 2:
        return {"ok": False, "reason": "INSUFFICIENT_VIEWS"}
    o, d, scale = (np.asarray(x, dtype=float) for x in zip(*rays))
    proj = np.eye(3) - d[:, :, None] * d[:, None, :]
    tol = float(tolerance_m)
    hypotheses = []
    for i in range(len(d)):
        for j in range(i):
            sine = float(np.linalg.norm(np.cross(d[i], d[j])))
            if sine < .12 or np.linalg.norm(o[i]-o[j]) < .015:
                continue
            q = np.linalg.solve(proj[i]+proj[j], proj[i] @ o[i] + proj[j] @ o[j])
            distances = np.linalg.norm(np.cross(q-o, d), axis=1)
            depths = np.sum((q-o)*d, axis=1)
            inliers = (distances <= tol) & (depths >= .04) & (depths <= 3.)
            if not (inliers[i] and inliers[j]):
                continue
            noise = np.maximum(.0004, depths * scale)
            score = (distances[inliers].mean() + .5*max(noise[i], noise[j])/sine)
            hypotheses.append((int(inliers.sum()), float(score), q, inliers, noise))
    if not hypotheses:
        return {"ok": False, "reason": "NO_CONSISTENT_BASELINE"}
    hypotheses.sort(key=lambda v: (-v[0], v[1]))
    n, score, q, keep, noise = hypotheses[0]
    for m, loss, other, mask, _ in hypotheses[1:]:
        if m < n or loss > score + tol/2:
            break
        if not np.array_equal(keep, mask) and np.linalg.norm(q-other) > 2*tol:
            return {"ok": False, "reason": "CONFLICTING_VIEWS"}
    w = proj[keep] / noise[keep, None, None]**2
    normal = w.sum(axis=0)
    point = np.linalg.solve(normal, (w @ o[keep, :, None]).sum(axis=0).ravel())
    errors = np.linalg.norm(np.cross(point-o, d), axis=1)
    depths = np.sum((point-o)*d, axis=1)
    if errors[keep].max() > tol or np.any((depths[keep] < .04) | (depths[keep] > 3.)):
        return {"ok": False, "reason": "INCONSISTENT_REFIT"}
    return {"ok": True, "point_m": point.round(6).tolist(), "views_used": n,
            "inliers": np.flatnonzero(keep).tolist(),
            "ray_errors_mm": (1000.*errors).round(2).tolist(),
            "one_pixel_uncertainty_mm": round(float(1000./np.sqrt(np.linalg.eigvalsh(normal)[0])), 2)}


def change_sheet(first, last, start_step, end_step, *, columns=3):
    """Same-scale before/after head crops chosen by unexplained image change.

    Changes have no inferred semantics. Treat the two robot projections as
    missing data. Suppress global exposure changes and rank windows by local
    contrast against the typical background. The display budget limits crops.
    """
    if first is None or last is None or start_step >= end_step:
        return None
    before, hidden_a = first
    after, hidden_b = last
    if before.shape != after.shape:
        return None
    valid = ~(hidden_a | hidden_b)
    if not valid.any():
        return None
    delta = cv2.absdiff(cv2.GaussianBlur(before, (5, 5), 0),
                        cv2.GaussianBlur(after, (5, 5), 0)).max(axis=2)
    floor = np.median(delta[valid])
    signal = np.maximum(delta.astype(np.float32) - floor, 0)
    signal[~valid] = 0
    # Separate the high-contrast population from small image fluctuations.
    split, _ = cv2.threshold(delta[valid], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    signal[delta <= split] = 0
    h, w = valid.shape
    side = min(h, w)//3
    if side < 1:
        return None
    cells = []
    weight = cv2.getGaussianKernel(side | 1, side / 4, cv2.CV_32F)
    for _ in range(columns):
        energy = cv2.sepFilter2D(signal**2, -1, weight, weight, borderType=cv2.BORDER_CONSTANT)
        _, peak, _, (u, v) = cv2.minMaxLoc(energy)
        if peak <= 0:
            break
        x = min(w-side, max(0, u-side//2))
        y = min(h-side, max(0, v-side//2))
        box = np.s_[y:y+side, x:x+side]
        if not signal[box].any():
            break
        pair = []
        for img, step in ((before, start_step), (after, end_step)):
            zoom = cv2.resize(img[box], (288,288), interpolation=cv2.INTER_CUBIC)
            bar = np.full((26,288,3), 22, np.uint8)
            cv2.putText(bar, f"t={step}  u{x}:{x+side} v{y}:{y+side}",
                        (6,18), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
            pair.extend((bar, zoom))
        cells.append(np.vstack(pair))
        signal[max(0,y-side//4):y+side+side//4, max(0,x-side//4):x+side+side//4] = 0
    return np.hstack(cells) if cells else None


class PadVisibility:
    """Near closure, a surface can hide the fingers even when the encoder reads zero.

    Compare pixels *inside* the projected pad ends with the proximal part
    of those same fingers. Track sustained uncovering. A negative reading
    cannot distinguish dark material, a thin edge behind the pads and air.
    """

    def __init__(self, mask, tcp_uv, pixels_per_m):
        interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        y, x = np.where(interior)
        height = (y - tcp_uv[1]) / pixels_per_m
        self.distal = (y[height < 0.003], x[height < 0.003])
        proximal = (height > 0.012) & (height < 0.029)
        self.base = (y[proximal][::5], x[proximal][::5])
        self.uv = np.rint(tcp_uv[:2]).astype(int)
        self.reset()

    def reset(self):
        self.since = None
        self.ref_step = None
        self.ref_coverage = 0.0
        self.streak = 0
        self.clear = 0
        self.latest = {}

    def measure(self, img):
        if min(len(self.distal[0]), len(self.base[0])) < 50:
            return None
        base = img[self.base].astype(float)
        color = np.median(base, axis=0)
        spread = np.median(np.linalg.norm(base - color, axis=1))
        distance = np.linalg.norm(img[self.distal] - color, axis=1)
        return float(np.mean(distance > max(36.0, 4.0 * spread)))

    def observe(self, step, img):
        share = self.measure(img)
        if share is None:
            return None
        self.streak = self.streak + 1 if share > 0.30 else 0
        if self.streak >= 2 and share >= self.ref_coverage:
            if self.since is None:
                self.since = step
            self.ref_coverage = share
            self.ref_step = step
        self.clear = self.clear + 1 if share < 0.08 else 0
        revealed = self.ref_step is not None and self.clear >= 2
        self.latest = dict(
            step=step,
            covered_fraction=round(share, 3),
            reference_step=self.ref_step,
            since=self.since,
            reference_fraction=round(self.ref_coverage, 3),
            newly_exposed=revealed,
        )
        if revealed:
            self.since = None
            self.ref_step = None
            self.ref_coverage = 0.0
        return self.latest

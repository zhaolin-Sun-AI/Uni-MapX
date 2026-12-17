"""Kinematics, inverse kinematics, collision checking and trajectory generation for the dual-arm rig.

  - forward kinematics from the robot's public URDF, damped-least-squares IK with multiple seeds;
  - GJK minimum-distance checks between all link hulls of both arms, an optional held-object box
    and the table plane;
  - joint-space trajectories with cosine-ramped velocity profiles for the named speed regimes;
  - the gripper's command <-> jaw-gap mapping.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from .values import ClearanceMM, IKSolution
from .calibration import (
    PAD_CENTER_X,
    Step0Calibrator,
    X5KinematicsModel,
    find_robot_asset_dir,
    inv_T,
    make_T,
)

# True physical joint soft bounds (rad) with safety margin inside hardware stops
SAFE_LO = np.array([-3.06, -0.18, 0.01, -1.72, -1.49, -3.06], dtype=np.float64)
SAFE_HI = np.array([+3.06, +3.06, +3.06, +1.72, +1.49, +3.06], dtype=np.float64)

TABLE_Z = 0.765
KP_JOINT = 4400.0
KD_JOINT = 40.0
DT_STEP = 0.040  # 25 Hz control cycle (10 x 0.004s substeps)

# Gripper actuator kinematics from public X5A.urdf joint7/joint8 stroke [0, 0.044] m
# and public actuator mapping [-0.01, 0.044] m (max physical inner jaw opening = 88.82 mm;
# unloaded command dead-zone g_cmd <= 0.1852 corresponds to closed 0.82 mm inner pad clearance).
GRIPPER_MAX_OPEN_MM = 88.82
GRIPPER_MIN_CLOSED_MM = 0.82
GRIPPER_ACTUATOR_SPAN_MM = 108.0
GRIPPER_ACTUATOR_DEADZONE_OFFSET_MM = 19.18
GRIPPER_LOADED_SCALE_MM = 86.413
GRIPPER_GAP_SCALE_MM = GRIPPER_LOADED_SCALE_MM
GRIPPER_GAP_OFFSET_MM = 2.407
ACTUATOR_GRIP_SETTLE_STEPS = 4




class MotionRegime:
    """Calibrated 6-regime velocity caps (rad/step at 25 Hz) matching physical ARX-X5 PD bandwidth."""

    EMPTY_TRANSIT_HOME = 0.125
    LOADED_CLOSED_RIGID = 0.105
    OPEN_CONTAINER_CARRY = 0.055
    GUARDED_APPROACH = 0.055
    SPIRAL_CONTACT_DESCENT = 0.022
    STRIKE_IMPULSE = 0.135


def adaptive_tau_lag_mm(ee_speed_m_s: float, tau0_mm: float = 2.2) -> float:
    """Velocity-adaptive Cartesian PD tracking lag threshold tau_lag(v) in mm."""
    viscous_lag_mm = 2.0 * (KD_JOINT / KP_JOINT) * abs(float(ee_speed_m_s)) * 1000.0
    return max(float(tau0_mm), viscous_lag_mm)


def jaw_gap_mm_to_cmd(gap_mm: float) -> float:
    """Map desired unloaded physical inner jaw opening (mm, in [0.82, 88.82]) to normalized actuator command [0, 1]."""
    g_mm = float(gap_mm)
    if g_mm <= GRIPPER_MIN_CLOSED_MM + 1e-3:
        return 0.0
    cmd = (g_mm + GRIPPER_ACTUATOR_DEADZONE_OFFSET_MM) / GRIPPER_ACTUATOR_SPAN_MM
    return float(max(0.0, min(1.0, cmd)))


def cmd_to_unloaded_jaw_gap_mm(g_cmd: float) -> float:
    """Map normalized gripper position [0, 1] under unloaded free-air servoing to physical inner jaw gap (mm)."""
    c = max(0.0, min(1.0, float(g_cmd)))
    if c <= 1e-4:
        return 0.0
    return float(max(GRIPPER_MIN_CLOSED_MM, min(GRIPPER_MAX_OPEN_MM, GRIPPER_ACTUATOR_SPAN_MM * c - GRIPPER_ACTUATOR_DEADZONE_OFFSET_MM)))


def jaw_gap_mm_to_finger_m(gap_mm: float) -> float:
    """Convert physical inner jaw opening (mm) to per-finger URDF prismatic joint displacement [0.0, 0.044] m."""
    return float(max(0.0, min(0.044, 0.5 * max(0.0, float(gap_mm) - GRIPPER_MIN_CLOSED_MM) * 1e-3)))


def estimated_jaw_gap_mm(n_obs: float, g_cmd: Optional[float] = None) -> float:
    """Convert normalized gripper observation (>0) to physical jaw opening in mm.

    Handles both regimes self-consistently:
      - Position servoing (`g_cmd >= 0.185`, inside physical travel `[0, 0.044] m` with zero preload dead-zone):
        returns continuous monotonic inner pad separation `max(0.82, 108.0 * n_obs - 19.18)` mm across both
        unloaded convergence and wider object blocking (round-trip exact with `jaw_gap_mm_to_cmd`).
      - Closed-force loaded grasp (`g_cmd < 0.185` or unknown, where PD pre-load compresses `n_obs` down toward 0):
        maps `(0, 1] -> [2.41, 88.82]` mm with zero threshold drift at thin-grasp boundaries.
    """
    n = max(0.0, min(1.0, float(n_obs)))
    if n <= 1e-4:
        return 0.0
    if g_cmd is not None:
        gc = max(0.0, min(1.0, float(g_cmd)))
        if gc >= 0.185:
            return cmd_to_unloaded_jaw_gap_mm(n)
    return float(min(GRIPPER_MAX_OPEN_MM, GRIPPER_LOADED_SCALE_MM * n + GRIPPER_GAP_OFFSET_MM))


# ---------------------------------------------------------------------------
# Exact 3D GJK Distance Between Two Convex Point Clouds
# ---------------------------------------------------------------------------

def _support(pts: np.ndarray, d: np.ndarray) -> np.ndarray:
    idx = int(np.argmax(pts @ d))
    return pts[idx]


def _minkowski_support(pts_a: np.ndarray, pts_b: np.ndarray, d: np.ndarray) -> np.ndarray:
    return _support(pts_a, d) - _support(pts_b, -d)


def _closest_segment(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-15:
        return a, [a]
    u = -float(np.dot(a, ab)) / denom
    if u <= 0.0:
        return a, [a]
    if u >= 1.0:
        return b, [b]
    return a + u * ab, [a, b]


def _closest_triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    ab = b - a
    ac = c - a
    ap = -a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, [a]

    bp = -b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, [b]

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab, [a, b]

    cp = -c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, [c]

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac, [a, c]

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), [b, c]

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return a + v * ab + w * ac, [a, b, c]


def _closest_tetrahedron(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> Tuple[np.ndarray, List[np.ndarray]]:
    faces = ((a, b, c, d), (a, c, d, b), (a, d, b, c), (b, d, c, a))
    outside_any = False
    best_pt = a
    best_d2 = 1e18
    best_simp = [a]
    for p0, p1, p2, opp in faces:
        n = np.cross(p1 - p0, p2 - p0)
        if float(np.dot(n, opp - p0)) > 0.0:
            n = -n
        if float(np.dot(n, -p0)) > 1e-12:
            outside_any = True
            q, simp = _closest_triangle(p0, p1, p2)
            d2 = float(np.dot(q, q))
            if d2 < best_d2:
                best_d2 = d2
                best_pt = q
                best_simp = simp
    if not outside_any:
        return np.zeros(3, dtype=np.float64), [a, b, c, d]
    return best_pt, best_simp


def gjk_convex_hull_distance(pts_a: np.ndarray, pts_b: np.ndarray, max_iters: int = 28) -> float:
    """Exact 3D Euclidean distance (m) between conv(pts_a) and conv(pts_b); 0.0 on overlap."""
    d = pts_a.mean(axis=0) - pts_b.mean(axis=0)
    if float(np.linalg.norm(d)) < 1e-9:
        d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w = _minkowski_support(pts_a, pts_b, -d)
    simplex = [w]
    v = w
    for _ in range(max_iters):
        v2 = float(np.dot(v, v))
        if v2 < 1e-14:
            return 0.0
        w = _minkowski_support(pts_a, pts_b, -v)
        if v2 - float(np.dot(v, w)) <= 1e-10 * max(1.0, v2):
            return math.sqrt(max(0.0, v2))
        if any(float(np.linalg.norm(w - s)) < 1e-10 for s in simplex):
            return math.sqrt(max(0.0, v2))
        simplex.append(w)
        n = len(simplex)
        if n == 2:
            v, simplex = _closest_segment(simplex[0], simplex[1])
        elif n == 3:
            v, simplex = _closest_triangle(simplex[0], simplex[1], simplex[2])
        elif n == 4:
            v, simplex = _closest_tetrahedron(simplex[0], simplex[1], simplex[2], simplex[3])
        else:
            break
    return math.sqrt(max(0.0, float(np.dot(v, v))))


# ---------------------------------------------------------------------------
# Link Convex Hull Loader (11 Links: base_link..link6, camera_base, camera, link7, link8)
# ---------------------------------------------------------------------------

def _sphere_octahedron_pts(center: Sequence[float], radius: float) -> List[List[float]]:
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    r = float(radius)
    return [
        [cx + r, cy, cz], [cx - r, cy, cz],
        [cx, cy + r, cz], [cx, cy - r, cz],
        [cx, cy, cz + r], [cx, cy, cz - r],
    ]


def _select_extreme_vertices(pts: np.ndarray, max_pts: int = 36) -> np.ndarray:
    if len(pts) <= max_pts:
        return pts.astype(np.float64)
    dirs = np.array(
        [
            [dx, dy, dz]
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ],
        dtype=np.float64,
    )
    proj = pts @ dirs.T
    chosen = set(int(i) for i in np.argmax(proj, axis=0))
    step = max(1, len(pts) // max(1, max_pts - len(chosen)))
    for i in range(0, len(pts), step):
        if len(chosen) >= max_pts:
            break
        chosen.add(i)
    return pts[sorted(chosen)].astype(np.float64)


def _read_stl_vertices_pure_python(stl_path: Path) -> Optional[np.ndarray]:
    """Dependency-free binary & ASCII STL vertex loader (eliminates external trimesh dependency)."""
    try:
        data = stl_path.read_bytes()
    except Exception:
        return None
    if len(data) < 84:
        return None
    n_tri = struct.unpack("<I", data[80:84])[0]
    if 84 + n_tri * 50 == len(data) and n_tri > 0:
        dt = np.dtype([("normal", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
        arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
        pts = arr["v"].reshape(-1, 3).astype(np.float64)
        if np.isfinite(pts).all() and len(pts) >= 4:
            return pts
    verts: List[List[float]] = []
    for raw in data.decode("utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                try:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    continue
    if len(verts) >= 4:
        return np.asarray(verts, dtype=np.float64)
    return None


# Pre-extracted exact convex-hull extreme vertices (meters) from public X5A.urdf link6/7/8 STL geometry:
#   - link6: includes the full 174 mm wide transverse gripper rail (y in [-0.087, +0.087] m)
#   - link7 / link8: includes both the 61 mm tall slider bracket (z in [-0.0304, +0.0306] m near joint7/8)
#     and the tapered distal fingertip pad (x up to +0.071 m, z in [-0.0104, +0.0080] m).
_BUNDLED_LINK6_HULL = np.array(
    [
        [0.00000, -0.01650, 0.00000], [0.00100, -0.02133, -0.01890], [0.00100, -0.00115, -0.02848],
        [0.00350, -0.02691, -0.00916], [0.00350, -0.02133, 0.01890], [0.00350, -0.00115, 0.02848],
        [0.00350, 0.01974, -0.02055], [0.00350, 0.01974, 0.02055], [0.00350, 0.02691, -0.00916],
        [0.05700, -0.02200, 0.03030], [0.05900, 0.00000, -0.03000], [0.06650, 0.00000, 0.03000],
        [0.07157, -0.08700, -0.00500], [0.07157, -0.08700, 0.01200], [0.07157, 0.08700, -0.01200],
        [0.07157, 0.08700, 0.00500], [0.07807, -0.08500, -0.00420], [0.07807, 0.08500, -0.00420],
        [0.08400, -0.00500, -0.01250], [0.08400, 0.00500, 0.01250],
    ],
    dtype=np.float64,
)

_BUNDLED_LINK7_HULL = np.array(
    [
        [-0.01500, -0.01604, -0.02440], [-0.01500, 0.01286, -0.02440], [-0.01300, 0.00786, 0.00960],
        [-0.01134, 0.01286, 0.00460], [-0.00600, -0.01104, 0.00960], [-0.00500, -0.01604, -0.03040],
        [-0.00500, -0.01604, 0.03060], [-0.00500, 0.01093, -0.02847], [-0.00500, 0.01093, 0.02867],
        [0.00000, 0.00341, -0.01040], [0.02500, 0.00500, -0.01040], [0.02500, 0.00500, 0.00800],
        [0.05600, -0.02449, -0.01036], [0.05600, -0.02149, 0.00797], [0.07100, -0.02449, -0.00490],
        [0.07100, -0.02449, 0.00510], [0.07100, -0.02149, -0.00490], [0.07100, -0.02149, 0.00510],
    ],
    dtype=np.float64,
)

_BUNDLED_LINK8_HULL = np.array(
    [
        [-0.01500, -0.01286, 0.02460], [-0.01500, 0.01604, 0.02460], [-0.01293, 0.01104, 0.00935],
        [-0.00600, -0.00394, 0.01635], [-0.00500, -0.01093, -0.02847], [-0.00500, -0.01093, 0.02867],
        [-0.00500, -0.00627, -0.03040], [-0.00500, -0.00627, 0.03060], [-0.00500, 0.01604, -0.03040],
        [-0.00500, 0.01604, 0.03060], [0.00000, -0.00341, -0.01040], [0.02500, -0.00500, -0.01040],
        [0.02500, -0.00500, 0.00800], [0.05600, 0.02449, -0.01036], [0.05600, 0.02149, 0.00797],
        [0.07100, 0.02149, -0.00490], [0.07100, 0.02149, 0.00510], [0.07100, 0.02449, -0.00490],
        [0.07100, 0.02449, 0.00510],
    ],
    dtype=np.float64,
)


def load_x5_link_hulls(curobo_yml: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """Load convex-hull vertices for all 11 X5 links using pure-Python STL parsing + public sphere/URDF hulls."""
    hulls: Dict[str, np.ndarray] = {}

    # 1. Link meshes of the public robot description (binary STL, parsed without extra dependencies)
    asset_dir = find_robot_asset_dir()
    mesh_dir = asset_dir / "meshes" if (asset_dir / "meshes").is_dir() else None
    if mesh_dir is not None:
        for lname in (
            "base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8",
        ):
            for ext in (".STL", ".stl"):
                f = mesh_dir / f"{lname}{ext}"
                if f.is_file():
                    verts = _read_stl_vertices_pure_python(f)
                    if verts is not None and len(verts) >= 4:
                        hulls[lname] = _select_extreme_vertices(verts, max_pts=36)
                    break

    # 2. Camera mount, camera and any link without a mesh: collision spheres of the public cuRobo description
    if curobo_yml is None:
        curobo_yml = asset_dir / "curobo_tmp.yml"

    if curobo_yml is not None and curobo_yml.is_file():
        cfg = yaml.safe_load(curobo_yml.read_text(encoding="utf-8"))
        spheres = cfg.get("robot_cfg", {}).get("kinematics", {}).get("collision_spheres", {})
        for lname, slist in spheres.items():
            if lname in hulls:
                continue
            pts = []
            for s in slist:
                pts.extend(_sphere_octahedron_pts(s["center"], s["radius"]))
            if pts:
                hulls[lname] = _select_extreme_vertices(np.asarray(pts, dtype=np.float64), max_pts=32)

    # 3. Guarantee exact URDF/STL hulls for link6 (174mm rail) and link7/link8 (61mm bracket + tapered tips)
    if "link6" not in hulls or float(hulls["link6"][:, 1].max() - hulls["link6"][:, 1].min()) < 0.15:
        hulls["link6"] = _BUNDLED_LINK6_HULL.copy()
    hulls.setdefault("link7", _BUNDLED_LINK7_HULL.copy())
    hulls.setdefault("link8", _BUNDLED_LINK8_HULL.copy())
    return hulls


# ---------------------------------------------------------------------------
# Multi-Seed Damped Least-Squares 6-DoF IK + Collision Checker + Trajectory Planner
# ---------------------------------------------------------------------------

def _rot_log_err(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    Re = R_des @ R_cur.T
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(Re)) - 1.0)))
    ang = math.acos(tr)
    vec = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=np.float64)
    if math.pi - ang < 1e-5:
        # At a half turn the antisymmetric component vanishes even for a
        # large error. The rotation axis is the +1 eigenvector.
        _, basis = np.linalg.eigh(Re + Re.T)
        axis = basis[:, -1]
        return axis * (ang if np.dot(axis, vec) >= 0 else -ang)
    if ang < 1e-6:
        return 0.5 * vec
    return (ang / (2.0 * math.sin(ang))) * vec


def build_work_flange_pose(
    target_tcp: Sequence[float],
    pitch_down_deg: float = 60.0,
    yaw_deg: float = 90.0,
    roll_deg: float = 0.0,
    tcp_offset_x: float = PAD_CENTER_X,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute link6 (p_flange, R_flange) placing TCP at target_tcp with given pitch-down, yaw, roll."""
    pr = math.radians(float(pitch_down_deg))
    yr = math.radians(float(yaw_deg))
    rr = math.radians(float(roll_deg))
    ax = np.array([math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), -math.sin(pr)], dtype=np.float64)
    ay0 = np.array([-math.sin(yr), math.cos(yr), 0.0], dtype=np.float64)
    az0 = np.cross(ax, ay0)
    # Apply jaw roll around link6 +X axis
    cr, sr = math.cos(rr), math.sin(rr)
    ay = cr * ay0 + sr * az0
    az = -sr * ay0 + cr * az0
    R = np.column_stack([ax, ay, az])
    p_flange = np.asarray(target_tcp, dtype=np.float64).reshape(3) - ax * float(tcp_offset_x)
    return p_flange, R


def flange_R_to_pyr_deg(R_flange: np.ndarray, default_yaw_deg: float = 90.0) -> Tuple[float, float, float]:
    """Exact closed-form inverse of `build_work_flange_pose`: maps R_flange in SO(3) -> (pitch_down_deg, yaw_deg, roll_deg)."""
    R = np.asarray(R_flange, dtype=np.float64).reshape(3, 3)
    ax = R[:, 0]
    ay = R[:, 1]
    pr = math.asin(float(np.clip(-ax[2], -1.0, 1.0)))
    pitch_down_deg = math.degrees(pr)
    horiz = math.hypot(float(ax[0]), float(ax[1]))
    if horiz > 1e-6:
        yr = math.atan2(float(ax[1]), float(ax[0]))
    else:
        yr = math.radians(float(default_yaw_deg))
    yaw_deg = math.degrees(yr)
    ay0 = np.array([-math.sin(yr), math.cos(yr), 0.0], dtype=np.float64)
    az0 = np.cross(ax, ay0)
    nz = float(np.linalg.norm(az0))
    if nz > 1e-9:
        az0 /= nz
    rr = math.atan2(float(np.dot(ay, az0)), float(np.dot(ay, ay0)))
    roll_deg = math.degrees(rr)
    return (pitch_down_deg, yaw_deg, roll_deg)


def axis_angle_to_R(
    axis: Sequence[float],
    deg: Optional[float] = None,
    *,
    angle_deg: Optional[float] = None,
) -> np.ndarray:
    """Rodrigues rotation matrix exp([theta * u]_x) in SO(3)."""
    ang = angle_deg if deg is None else deg
    if ang is None:
        raise TypeError("axis_angle_to_R() missing required angle argument 'deg'")
    u = np.asarray(axis, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(u))
    if n < 1e-12 or abs(float(ang)) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = u / n
    th = math.radians(float(ang))
    c, s = math.cos(th), math.sin(th)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * np.outer(u, u)


def obb_to_world_vertices(center_m: Sequence[float], extents_m: Sequence[float], yaw_deg: float = 0.0) -> np.ndarray:
    """Build the 8 world-frame convex vertices of a 3D oriented bounding box."""
    c = np.asarray(center_m, dtype=np.float64).reshape(3)
    ext = np.maximum(0.004, np.asarray(extents_m, dtype=np.float64).reshape(3))
    hx, hy, hz = 0.5 * float(ext[0]), 0.5 * float(ext[1]), 0.5 * float(ext[2])
    yr = math.radians(float(yaw_deg))
    cy, sy = math.cos(yr), math.sin(yr)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    local = np.array(
        [[sx, sy_l, sz] for sx in (-hx, hx) for sy_l in (-hy, hy) for sz in (-hz, hz)],
        dtype=np.float64,
    )
    return (local @ Rz.T) + c


def build_wrist_cam_lookat_flange(
    rig: X5KinematicsModel,
    cam_pos: Sequence[float],
    target: Sequence[float],
    y_down_hint: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute link6 (p, R) so the 30.002-deg wrist camera optical center sits at cam_pos with its true optical axis pointing directly through target.

    Uses a singularity-free, zero-flip up/down reference:
      - For downward/oblique tabletop views (|z_cv[2]| >= 0.45), OpenCV image-down (+Y_cv) aligns
        with world -Y (robot base side), matching pitch=60, yaw=90, roll=0 with zero 180-deg wrist flip.
      - For horizontal side/front views (|z_cv[2]| < 0.45), OpenCV image-down (+Y_cv) aligns with
        world -Z (gravity down), keeping the wrist camera horizon upright.
    """
    c = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    t = np.asarray(target, dtype=np.float64).reshape(3)
    z_cv = t - c
    z_cv /= np.linalg.norm(z_cv) + 1e-12
    if y_down_hint is not None:
        yh = np.asarray(y_down_hint, dtype=np.float64).reshape(3)
    elif abs(float(z_cv[2])) >= 0.45:
        yh = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        yh = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    x_cv = np.cross(yh, z_cv)
    if float(np.linalg.norm(x_cv)) < 1e-6:
        x_cv = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_cv /= np.linalg.norm(x_cv)
    y_cv = np.cross(z_cv, x_cv)
    y_cv /= np.linalg.norm(y_cv) + 1e-12
    R_w_cv = np.column_stack([x_cv, y_cv, z_cv])
    T_w_cv = make_T(R_w_cv, c)
    T_w_l6 = T_w_cv @ inv_T(rig.T_link6_wrist_cv)
    return T_w_l6[:3, 3].copy(), T_w_l6[:3, :3].copy()


class ModeAKinematicsEngine:
    """Fast multi-seed DLS-IK, 132-pair full-mesh GJK collision guard, and cosine-ramp planner."""

    def __init__(self, calibrator: Step0Calibrator):
        self.cal = calibrator
        self.rig = calibrator.rig
        self.link_hulls = load_x5_link_hulls()
        self.q_min = SAFE_LO.copy()
        self.q_max = SAFE_HI.copy()
        # Optional hook invoked at every IK / clearance query (the controller uses it to bound runaway searches).
        self.compute_guard: Optional[Callable[[], None]] = None
        self._chain_R0: List[np.ndarray] = []
        self._chain_p0: List[np.ndarray] = []
        self._chain_ax: List[np.ndarray] = []
        self._chain_K: List[np.ndarray] = []
        self._chain_K2: List[np.ndarray] = []
        for jname in self.rig.ARM_JOINTS:
            T0 = self.rig._joint_T0[jname]
            ax = np.asarray(self.rig.joints[jname]["axis"], dtype=np.float64).reshape(3)
            ax = ax / (float(np.linalg.norm(ax)) + 1e-12)
            ux, uy, uz = float(ax[0]), float(ax[1]), float(ax[2])
            K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
            self._chain_R0.append(T0[:3, :3].copy())
            self._chain_p0.append(T0[:3, 3].copy())
            self._chain_ax.append(ax)
            self._chain_K.append(K)
            self._chain_K2.append(K @ K)
        self._chain_base = np.stack(self._chain_R0)
        self._chain_sin = self._chain_base @ self._chain_K
        self._chain_cos = self._chain_base @ self._chain_K2

    def _fk_and_spatial_jacobian_world(self, Tb: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact single-pass world-frame link6 (p6, R6) and 6x6 analytical spatial geometric Jacobian."""
        R = Tb[:3, :3].copy()
        p = Tb[:3, 3].copy()
        origins = np.empty((6, 3), dtype=np.float64)
        axes_w = np.empty((6, 3), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        for i in range(6):
            p = p + R @ self._chain_p0[i]
            R = R @ self._chain_R0[i]
            origins[i] = p
            axes_w[i] = R @ self._chain_ax[i]
            th = float(q[i])
            s, c = math.sin(th), math.cos(th)
            Rj = eye3 + s * self._chain_K[i] + (1.0 - c) * self._chain_K2[i]
            R = R @ Rj
        J = np.empty((6, 6), dtype=np.float64)
        J[:3, :] = np.cross(axes_w, p - origins).T
        J[3:, :] = axes_w.T
        return p, R, J

    def _refine_seeds(self, Tb, p_des, R_des, seeds, max_iters):
        """Solve the fallback DLS starts in parallel, freezing converged rows."""
        qs = np.clip(np.stack(seeds), SAFE_LO, SAFE_HI)
        n = len(qs)
        active = np.ones(n, dtype=bool)
        weights = .40
        origins = np.empty((n, 6, 3))
        axes = np.empty_like(origins)
        J = np.empty((n, 6, 6))
        eye = np.eye(6)
        for it in range(max_iters):
            # Batch Rodrigues rotations, accumulate world transforms down the arm.
            angles = qs[:, :, None, None]
            rot = (self._chain_base + np.sin(angles) * self._chain_sin
                   + (1. - np.cos(angles)) * self._chain_cos)
            p, R = Tb[:3, 3], Tb[:3, :3]
            for i in range(6):
                p = p + R @ self._chain_p0[i]
                R = R @ rot[:, i]
                origins[:, i] = p
                axes[:, i] = R @ self._chain_ax[i]
            ep = p_des - p
            re = R_des @ R.transpose(0, 2, 1)
            angle = np.arccos(np.clip((re.trace(axis1=1, axis2=2) - 1.) * .5, -1., 1.))
            skew = re - re.transpose(0, 2, 1)
            factor = .5 / np.maximum(1e-8, np.sinc(angle / math.pi))
            eo = skew[:, [2, 0, 1], [1, 2, 0]] * factor[:, None]
            for i in np.flatnonzero(math.pi - angle < 1e-5):
                eo[i] = _rot_log_err(R[i], R_des)
            pe = np.linalg.norm(ep, axis=1)
            active &= ~((pe < .0004) & (angle < math.radians(.30)))
            if it == 22:
                active &= ~((pe > .12) & (angle > .75))
            if not active.any():
                break
            J[:, :3] = np.cross(axes, p[:, None] - origins).transpose(0, 2, 1)
            J[:, 3:] = axes.transpose(0, 2, 1) * weights
            err = np.concatenate([ep, weights * eo], axis=1)
            jt = J.transpose(0, 2, 1)
            lam = np.where((pe < .06) & (angle < .35), .015, .06)
            A = jt @ J + (lam[:, None, None] ** 2) * eye
            dq = np.linalg.solve(A, jt @ err[..., None])[..., 0]
            dq /= np.maximum(1., np.max(np.abs(dq), axis=1, keepdims=True) / .35)
            qs = np.clip(qs + dq * active[:, None], SAFE_LO, SAFE_HI)
        return qs

    def _geometric_seeds(self, Tb, p_des, R_des, q_ref) -> List[np.ndarray]:
        """Closed-form X5 seeds, followed by the full URDF and collision checks.

        Removing the final axial offset leaves a wrist centre in the shoulder
        plane (up to a fixed transverse offset). The tool axis then determines
        wrist yaw and total pitch. The remaining two links form a planar triangle.
        Ignore the tiny deviations of fixed joint rotations from pi here only.
        """
        offsets = self._chain_p0
        R = Tb[:3, :3].T @ R_des
        p = Tb[:3, :3].T @ (p_des - Tb[:3, 3]) - offsets[5][0] * R[:, 0]
        lateral = -offsets[4][1]
        radial_sq = p[0]**2 + p[1]**2 - lateral**2
        if radial_sq <= 0.0:
            return []
        a = -offsets[2][0]
        b = math.hypot(offsets[3][0], offsets[3][2])
        beta = math.atan2(-offsets[3][2], offsets[3][0])
        base_angle = math.atan2(p[1], p[0])
        sols = []
        for radius in (math.sqrt(radial_sq), -math.sqrt(radial_sq)):
            j1 = base_angle - math.atan2(lateral, radius)
            c1, s1 = math.cos(j1), math.sin(j1)
            ux, uy, uz = R[:, 0]
            j5 = math.asin(np.clip(s1*ux - c1*uy, -1., 1.))
            pitch = math.atan2(-uz, c1*ux + s1*uy)
            cp, sp = math.cos(pitch), math.sin(pitch)
            # Third column before roll is unchanged by the fifth joint.
            normal = np.array([c1*sp, s1*sp, cp])
            j6 = math.atan2(normal @ R[:, 1], normal @ R[:, 2])
            x = radius - offsets[1][0] - offsets[4][0] * cp
            z = p[2] - offsets[0][2] - offsets[1][2] + offsets[4][0] * sp
            cos_elbow = (x*x + z*z - a*a - b*b) / (2*a*b)
            if abs(cos_elbow) > 1.0001:
                continue
            phi = math.acos(min(1., max(-1., cos_elbow)))
            for elbow in (-phi, phi):
                j3 = math.pi - beta + elbow
                j2 = math.pi - math.atan2(z, x) + math.atan2(b*math.sin(elbow), a+b*math.cos(elbow))
                j4 = j2 - j3 - pitch
                q = np.array([j1, j2, j3, j4, j5, j6])
                q = (q + math.pi) % (2.0 * math.pi) - math.pi
                if np.all(q >= SAFE_LO) and np.all(q <= SAFE_HI):
                    sols.append(q)
        ref = q_ref if q_ref is not None else np.zeros(6)
        return sorted(sols, key=lambda q: float(np.linalg.norm(q - ref)))

    def _aim_seeds(
        self,
        arm: str,
        p_flange: np.ndarray,
        q_cur: Optional[np.ndarray] = None,
        lateral_look: bool = False,
    ) -> List[np.ndarray]:
        Tb = self.cal.T_world_base[arm]
        dx = float(p_flange[0] - Tb[0, 3])
        dy = float(p_flange[1] - Tb[1, 3])
        j1 = max(-2.9, min(2.9, math.atan2(-dx, max(0.05, dy))))
        seeds: List[np.ndarray] = []
        if q_cur is not None:
            seeds.append(np.asarray(q_cur, dtype=np.float64).copy())
        seeds.extend([
            np.array([j1, 1.15, 1.35, -1.05, 0.0, 0.0], dtype=np.float64),
            np.array([j1, 1.55, 1.50, -1.20, 0.0, 0.0], dtype=np.float64),
            np.array([j1, 0.75, 0.95, -0.75, 0.0, 0.0], dtype=np.float64),
            np.array([j1, 1.25, 1.40, -1.00, 0.5, 0.0], dtype=np.float64),
            np.array([j1, 1.25, 1.40, -1.00, -0.5, 0.0], dtype=np.float64),
            np.array([j1, 1.00, 1.20, -0.50, 0.0, 1.4], dtype=np.float64),
            np.array([j1, 1.00, 1.20, -0.50, 0.0, -1.4], dtype=np.float64),
        ])
        if lateral_look:
            sgn = 1.0 if arm == "right" else -1.0
            seeds.extend([
                np.array([j1, 0.90, 1.15, -0.35, sgn * 0.75, 0.0], dtype=np.float64),
                np.array([j1, 1.15, 1.35, -0.50, sgn * 0.95, 0.0], dtype=np.float64),
                np.array([j1, 1.40, 1.50, -0.60, sgn * 1.15, 0.0], dtype=np.float64),
            ])
        return seeds

    def world_link_hulls(
        self,
        arm: str,
        q6: Sequence[float],
        finger_m: float = 0.018,
        held_box: Optional[Tuple[float, float, float, float]] = None,
    ) -> Dict[str, np.ndarray]:
        Tb = self.cal.T_world_base[arm]
        base_links = self.rig.fk_base_links(q6, finger_m=finger_m)
        out: Dict[str, np.ndarray] = {}
        for lname, verts in self.link_hulls.items():
            if lname not in base_links:
                continue
            Tw = Tb @ base_links[lname]
            out[lname] = (verts @ Tw[:3, :3].T) + Tw[:3, 3]
        if held_box is not None:
            xc, hx, hy, hz = held_box
            Tw6 = Tb @ base_links["link6"]
            corners = np.array(
                [
                    [xc + sx * hx, sy * hy, sz * hz]
                    for sx in (-1, 1)
                    for sy in (-1, 1)
                    for sz in (-1, 1)
                ],
                dtype=np.float64,
            )
            out["held_object"] = (corners @ Tw6[:3, :3].T) + Tw6[:3, 3]
        return out

    @staticmethod
    def pyr_to_R(pitch_down_deg: float = 60.0, yaw_deg: float = 90.0, roll_deg: float = 0.0) -> np.ndarray:
        """Build 3x3 link6 flange rotation matrix R_flange from (pitch_down_deg, yaw_deg, roll_deg)."""
        _, R = build_work_flange_pose([0.0, 0.0, TABLE_Z + 0.10], pitch_down_deg=pitch_down_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
        return R

    @staticmethod
    def R_to_pyr(R_flange: np.ndarray, default_yaw_deg: float = 90.0) -> Tuple[float, float, float]:
        """Convert 3x3 link6 flange rotation matrix R_flange to (pitch_down_deg, yaw_deg, roll_deg)."""
        return flange_R_to_pyr_deg(R_flange, default_yaw_deg=default_yaw_deg)

    @staticmethod
    def axis_angle_to_R(
        axis: Sequence[float],
        deg: Optional[float] = None,
        *,
        angle_deg: Optional[float] = None,
    ) -> np.ndarray:
        """Rodrigues rotation matrix exp([theta * u]_x) in SO(3)."""
        return axis_angle_to_R(axis, deg=deg, angle_deg=angle_deg)

    @staticmethod
    def jaw_gap_mm_to_cmd(gap_mm: float) -> float:
        """Map desired physical inner jaw opening (mm, in [0.82, 88.82]) to actuator command [0.0, 1.0]."""
        return jaw_gap_mm_to_cmd(gap_mm)

    jaw_gap_mm_to_finger_m = staticmethod(jaw_gap_mm_to_finger_m)

    @staticmethod
    def estimated_jaw_gap_mm(n_obs: float, g_cmd: Optional[float] = None) -> float:
        """Decode normalized gripper observation to physical inner jaw opening (mm)."""
        return estimated_jaw_gap_mm(n_obs, g_cmd=g_cmd)

    def min_table_clearance_detail(
        self,
        arm: str,
        q6: Sequence[float],
        finger_m: float = 0.018,
        support_z_m: float = TABLE_Z,
        distal_only: bool = False,
    ) -> Tuple[float, str]:
        """Return (min_clearance_mm, lowest_link_name) above horizontal plane z = support_z_m."""
        hulls = self.world_link_hulls(arm, q6, finger_m=finger_m)
        best = 1e9
        worst_link = ""
        z_ref = float(support_z_m)
        distal_links = ("link6", "link7", "link8", "camera_base", "camera")
        for lname, verts in hulls.items():
            if lname in ("base_link", "link1"):
                continue
            if distal_only and lname not in distal_links:
                continue
            zmin = float(verts[:, 2].min())
            c = (zmin - z_ref) * 1000.0
            if c < best:
                best = c
                worst_link = lname
        return best, worst_link

    def min_table_clearance_mm(
        self,
        arm: str,
        q6: Sequence[float],
        finger_m: float = 0.018,
        support_z_m: float = TABLE_Z,
        distal_only: bool = False,
    ) -> float:
        best, _ = self.min_table_clearance_detail(
            arm, q6, finger_m=finger_m, support_z_m=support_z_m, distal_only=distal_only
        )
        return best

    def dual_arm_clearance_mm(
        self,
        q_left: Sequence[float],
        q_right: Sequence[float],
        finger_left_m: float = 0.018,
        finger_right_m: float = 0.018,
        held_left: Optional[Tuple[float, float, float, float]] = None,
        held_right: Optional[Tuple[float, float, float, float]] = None,
        sweep_finger_stroke: bool = False,
    ) -> Tuple[float, str, str]:
        """Exact 132-pair (11x11 + held) full-mesh 3D GJK minimum clearance in mm."""
        if self.compute_guard is not None:
            self.compute_guard()
        if not sweep_finger_stroke:
            stroke_pairs = [(float(finger_left_m), float(finger_right_m))]
        else:
            fL_set = sorted({round(float(finger_left_m), 4), 0.002, 0.044})
            fR_set = sorted({round(float(finger_right_m), 4), 0.002, 0.044})
            stroke_pairs = [(fl, fr) for fl in fL_set for fr in fR_set]

        min_mm = 1e9
        pair = ("", "")
        for fl_m, fr_m in stroke_pairs:
            hL = self.world_link_hulls("left", q_left, finger_m=fl_m, held_box=held_left)
            hR = self.world_link_hulls("right", q_right, finger_m=fr_m, held_box=held_right)
            # AABB separation is a lower bound on convex distance. Evaluate
            # pairs in that order, stopping when no remaining pair can win.
            names_l, names_r = list(hL), list(hR)
            lo_l = np.array([v.min(axis=0) for v in hL.values()])
            hi_l = np.array([v.max(axis=0) for v in hL.values()])
            lo_r = np.array([v.min(axis=0) for v in hR.values()])
            hi_r = np.array([v.max(axis=0) for v in hR.values()])
            gap = np.maximum(0., np.maximum(lo_l[:, None] - hi_r, lo_r - hi_l[:, None]))
            bounds = np.linalg.norm(gap, axis=2).ravel() * 1000.
            for flat in np.argsort(bounds, kind="stable"):
                if bounds[flat] >= min_mm:
                    break
                i, j = divmod(int(flat), len(names_r))
                nL, nR = names_l[i], names_r[j]
                d_mm = gjk_convex_hull_distance(hL[nL], hR[nR]) * 1000.
                if d_mm < min_mm:
                    min_mm = d_mm
                    pair = (nL, nR)
        return ClearanceMM(min_mm, pair[0], pair[1])

    def arm_obstacles_clearance_mm(
        self,
        arm: str,
        q6: Sequence[float],
        obstacles_verts: Sequence[np.ndarray],
        finger_m: float = 0.018,
        held_box: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[float, int, str]:
        """Exact 3D GJK minimum clearance (mm) between an arm (+ optional held box) and tracked 3D scene OBBs."""
        if not obstacles_verts:
            return 1e9, -1, ""
        hulls = self.world_link_hulls(arm, q6, finger_m=finger_m, held_box=held_box)
        obs_bounds = [(ov, ov.min(axis=0), ov.max(axis=0)) for ov in obstacles_verts]
        min_mm = 1e9
        best_obs_idx = -1
        best_link = ""
        for lname, vL in hulls.items():
            if lname in ("base_link", "link1"):
                continue
            loL, hiL = vL.min(axis=0), vL.max(axis=0)
            for o_idx, (vO, loO, hiO) in enumerate(obs_bounds):
                gap = np.maximum(0.0, np.maximum(loL - hiO, loO - hiL))
                if float(np.linalg.norm(gap)) * 1000.0 >= min_mm:
                    continue
                d_mm = gjk_convex_hull_distance(vL, vO) * 1000.0
                if d_mm < min_mm:
                    min_mm = d_mm
                    best_obs_idx = o_idx
                    best_link = lname
        return min_mm, best_obs_idx, best_link

    def check_arm_trajectory_obstacles_mm(
        self,
        arm: str,
        q_traj: Sequence[np.ndarray],
        obstacles_verts: Sequence[np.ndarray],
        sample_stride: int = 2,
        held_box: Optional[Tuple[float, float, float, float]] = None,
    ) -> float:
        """Minimum 3D GJK clearance (mm) across a joint trajectory against tracked scene OBBs."""
        if not obstacles_verts or not q_traj:
            return 1e9
        n = len(q_traj)
        min_mm = 1e9
        indices = list(range(0, n, max(1, sample_stride)))
        if indices[-1] != n - 1:
            indices.append(n - 1)
        for i in indices:
            d_mm, _, _ = self.arm_obstacles_clearance_mm(arm, q_traj[i], obstacles_verts, held_box=held_box)
            if d_mm < min_mm:
                min_mm = d_mm
        return min_mm

    def solve_ik_flange(
        self,
        arm: str,
        p_flange_des: Sequence[float],
        R_flange_des: np.ndarray,
        q_cur: Optional[Sequence[float]] = None,
        max_iters: int = 45,
        lateral_look: bool = False,
        min_table_mm: float = -15.0,
        other_arm_q: Optional[Sequence[float]] = None,
        min_dual_clear_mm: float = 3.0,
        obstacles_verts: Optional[Sequence[np.ndarray]] = None,
        min_obstacle_clear_mm: float = 0.0,
        held_box: Optional[Tuple[float, float, float, float]] = None,
        finger_m: float = 0.010,
        local_support_z_m: Optional[float] = None,
        local_support_min_mm: Optional[float] = None,
    ) -> Optional[IKSolution]:
        """Multi-seed damped least-squares 6-DoF IK with continuity & collision preference."""
        if self.compute_guard is not None:
            self.compute_guard()
        p_des = np.asarray(p_flange_des, dtype=np.float64).reshape(3)
        R_des = np.asarray(R_flange_des, dtype=np.float64).reshape(3, 3)
        Tb = self.cal.T_world_base[arm]
        # Exact conservative URDF kinematic envelope pre-check (max link6 reach 0.712m, min link6 height above table)
        if float(p_des[2]) < TABLE_Z + 0.001 * float(min_table_mm) + 0.022:
            return None
        use_local_sup = local_support_z_m is not None and float(local_support_z_m) > TABLE_Z + 1e-4
        loc_min_mm = float(min_table_mm if local_support_min_mm is None else local_support_min_mm)
        if use_local_sup and float(p_des[2]) < float(local_support_z_m) + 0.001 * loc_min_mm + 0.010:
            return None
        if float(np.linalg.norm(p_des - Tb[:3, 3])) > 0.745:
            return None
        q_ref = np.asarray(q_cur, dtype=np.float64).reshape(6) if q_cur is not None else None
        exact = self._geometric_seeds(Tb, p_des, R_des, q_ref)

        def _candidates():
            yield from exact
            seeds = self._aim_seeds(arm, p_des, q_cur=q_ref, lateral_look=lateral_look)
            yield from self._refine_seeds(Tb, p_des, R_des, seeds, max_iters)

        best_sol: Optional[IKSolution] = None
        best_cost = 1e18
        for seed_idx, q in enumerate(_candidates()):
            T6 = Tb @ self.rig.fk_link6(q)
            pe_mm = float(np.linalg.norm(p_des - T6[:3, 3])) * 1000.0
            oe_deg = math.degrees(float(np.linalg.norm(_rot_log_err(T6[:3, :3], R_des))))
            if pe_mm > 3.5 or oe_deg > 2.5:
                continue

            tbl_mm = self.min_table_clearance_mm(arm, q, finger_m=float(finger_m))
            if tbl_mm < min_table_mm:
                continue
            if use_local_sup:
                loc_mm = self.min_table_clearance_mm(
                    arm, q, finger_m=float(finger_m), support_z_m=float(local_support_z_m), distal_only=True
                )
                if loc_mm < loc_min_mm:
                    continue
                tbl_mm = min(tbl_mm, loc_mm)

            if other_arm_q is not None:
                if arm == "left":
                    d_mm, _, _ = self.dual_arm_clearance_mm(q, other_arm_q, finger_left_m=max(0.010, float(finger_m)), held_left=held_box)
                else:
                    d_mm, _, _ = self.dual_arm_clearance_mm(other_arm_q, q, finger_right_m=max(0.010, float(finger_m)), held_right=held_box)
                if d_mm < min_dual_clear_mm:
                    continue

            if obstacles_verts and float(min_obstacle_clear_mm) > 0.0:
                obs_mm, _, _ = self.arm_obstacles_clearance_mm(arm, q, obstacles_verts, finger_m=max(0.010, float(finger_m)), held_box=held_box)
                if obs_mm < float(min_obstacle_clear_mm):
                    continue

            # Prefer minimal joint excursion from q_cur (avoids wrist flips!)
            move_cost = float(np.linalg.norm(q - q_ref)) if q_ref is not None else float(np.linalg.norm(q))
            cost = move_cost + 0.5 * pe_mm + 0.2 * oe_deg
            if cost < best_cost:
                best_cost = cost
                best_sol = IKSolution(q=q.copy(), pos_err_mm=pe_mm, ori_err_deg=oe_deg, table_clear_mm=tbl_mm)
                if seed_idx < len(exact) and pe_mm < .05 and oe_deg < .01:
                    # Geometric candidates are ordered by joint excursion.
                    return best_sol
                if q_ref is not None and seed_idx == len(exact) and move_cost < 1.65 and pe_mm < 1.2 and oe_deg < 0.8:
                    break

        return best_sol

    def solve_ik_tcp(
        self,
        arm: str,
        target_tcp: Sequence[float],
        pitch_down_deg: float = 60.0,
        yaw_deg: float = 90.0,
        roll_deg: float = 0.0,
        q_cur: Optional[Sequence[float]] = None,
        other_arm_q: Optional[Sequence[float]] = None,
        min_table_mm: float = -15.0,
        min_dual_clear_mm: float = 3.0,
        tcp_offset_x: float = PAD_CENTER_X,
        obstacles_verts: Optional[Sequence[np.ndarray]] = None,
        min_obstacle_clear_mm: float = 0.0,
        held_box: Optional[Tuple[float, float, float, float]] = None,
        finger_m: float = 0.010,
        local_support_z_m: Optional[float] = None,
        local_support_min_mm: Optional[float] = None,
    ) -> Optional[IKSolution]:
        p_f, R_f = build_work_flange_pose(
            target_tcp,
            pitch_down_deg=pitch_down_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            tcp_offset_x=tcp_offset_x,
        )
        return self.solve_ik_flange(
            arm, p_f, R_f, q_cur=q_cur, other_arm_q=other_arm_q,
            min_table_mm=min_table_mm, min_dual_clear_mm=min_dual_clear_mm,
            obstacles_verts=obstacles_verts, min_obstacle_clear_mm=min_obstacle_clear_mm,
            held_box=held_box, finger_m=finger_m,
            local_support_z_m=local_support_z_m, local_support_min_mm=local_support_min_mm,
        )

    def solve_ik(
        self,
        arm: str,
        target_xyz: Sequence[float],
        pitch_down_deg: float = 60.0,
        yaw_deg: float = 90.0,
        roll_deg: float = 0.0,
        q_cur: Optional[Sequence[float]] = None,
        other_arm_q: Optional[Sequence[float]] = None,
        min_table_mm: float = -16.0,
        min_dual_clear_mm: float = 3.0,
        tcp_offset_x: float = PAD_CENTER_X,
        obstacles_verts: Optional[Sequence[np.ndarray]] = None,
        min_obstacle_clear_mm: float = 0.0,
        held_box: Optional[Tuple[float, float, float, float]] = None,
        finger_m: float = 0.010,
        local_support_z_m: Optional[float] = None,
        local_support_min_mm: Optional[float] = None,
    ) -> Optional[IKSolution]:
        """0-step pure-math 6-DoF TCP IK + table, 132-pair dual-arm GJK, & optional 3D scene-OBB GJK verification.

        Returns `IKSolution(q, pos_err_mm, ori_err_deg, table_clear_mm)` if reachable & collision-free, else `None`.
        """
        return self.solve_ik_tcp(
            arm=arm,
            target_tcp=target_xyz,
            pitch_down_deg=pitch_down_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            q_cur=q_cur,
            other_arm_q=other_arm_q,
            min_table_mm=min_table_mm,
            min_dual_clear_mm=min_dual_clear_mm,
            tcp_offset_x=tcp_offset_x,
            obstacles_verts=obstacles_verts,
            min_obstacle_clear_mm=min_obstacle_clear_mm,
            held_box=held_box,
            finger_m=finger_m,
            local_support_z_m=local_support_z_m,
            local_support_min_mm=local_support_min_mm,
        )

    def jacobian_pos(self, arm: str, q6: Sequence[float], offset_x: float = PAD_CENTER_X) -> np.ndarray:
        """3x6 world-frame TCP linear Jacobian."""
        q = np.asarray(q6, dtype=np.float64).reshape(6)
        p0 = self.cal.get_tcp_T_world(arm, q, offset_x=offset_x)[:3, 3]
        J = np.empty((3, 6), dtype=np.float64)
        eps = 1e-5
        for i in range(6):
            qp = q.copy()
            qp[i] += eps
            pp = self.cal.get_tcp_T_world(arm, qp, offset_x=offset_x)[:3, 3]
            J[:, i] = (pp - p0) / eps
        return J

    @staticmethod
    def cosine_ramp_trajectory(
        q_start: Sequence[float],
        q_goal: Sequence[float],
        max_step_rad: float = MotionRegime.EMPTY_TRANSIT_HOME,
        ramp_steps: int = 3,
        settle_steps: int = 1,
    ) -> List[np.ndarray]:
        """Generate smooth cosine-ramped joint waypoints respecting max_step_rad per 25Hz step."""
        qs = np.asarray(q_start, dtype=np.float64).reshape(6)
        qg = np.asarray(q_goal, dtype=np.float64).reshape(6)
        diff = qg - qs
        max_delta = float(np.max(np.abs(diff)))
        if max_delta < 1e-4:
            return [qg.copy()] * max(1, settle_steps)

        if ramp_steps <= 0:
            # Unramped linear trajectory (used for ballistic impulse strikes)
            n_steps = max(1, int(math.ceil(max_delta / max(1e-4, max_step_rad))))
            pts = [qs + (k / n_steps) * diff for k in range(1, n_steps + 1)]
        else:
            # Trapezoidal with cosine acceleration/deceleration edges
            # Peak velocity is max_step_rad; average velocity over ramp is 0.5 * max_step_rad
            n_min = int(math.ceil(max_delta / max(1e-4, max_step_rad))) + ramp_steps
            n_steps = max(2, n_min)
            # Build smooth s(t) via integrated cosine bell weights
            weights = np.ones(n_steps, dtype=np.float64)
            r = min(ramp_steps, n_steps // 2)
            for i in range(r):
                w = 0.5 * (1.0 - math.cos(math.pi * (i + 0.5) / r))
                weights[i] = max(0.15, w)
                weights[n_steps - 1 - i] = max(0.15, w)
            s_vals = np.cumsum(weights) / float(np.sum(weights))
            # Rescale n_steps if peak increment slightly exceeds max_step_rad
            peak_ds = float(np.max(np.diff(np.concatenate([[0.0], s_vals]))))
            if peak_ds * max_delta > max_step_rad * 1.05:
                extra = int(math.ceil((peak_ds * max_delta) / max_step_rad * n_steps))
                n_steps = max(n_steps + 1, extra)
                weights = np.ones(n_steps, dtype=np.float64)
                r = min(ramp_steps, n_steps // 2)
                for i in range(r):
                    w = 0.5 * (1.0 - math.cos(math.pi * (i + 0.5) / r))
                    weights[i] = max(0.15, w)
                    weights[n_steps - 1 - i] = max(0.15, w)
                s_vals = np.cumsum(weights) / float(np.sum(weights))
            pts = [qs + float(s) * diff for s in s_vals]

        for _ in range(settle_steps):
            pts.append(qg.copy())
        return pts

    @staticmethod
    def cosine_via_trajectory(
        q_waypoints: Sequence[Sequence[float]],
        max_step_rad: float = MotionRegime.EMPTY_TRANSIT_HOME,
        ramp_steps: int = 3,
        settle_steps: int = 1,
        min_steps: int = 0,
    ) -> List[np.ndarray]:
        """Blend multiple joint waypoints `[q_0, q_1, ..., q_m]` into one continuous C1 joint curve
        that passes directly through every intermediate via-point WITHOUT stopping to zero velocity,
        ramping smoothly only at start `q_0` and final target `q_m`.

        `min_steps` is a lower bound on the number of interpolation steps. Callers that densify a
        Cartesian path into fixed-spacing IK nodes pass the node count here, which bounds the TCP
        speed to one node spacing per control step regardless of how small the joint-space arc is.
        """
        wps = [np.asarray(q, dtype=np.float64).reshape(6) for q in q_waypoints]
        if not wps:
            return []
        if len(wps) == 1:
            return [wps[0].copy()] * max(1, int(settle_steps))

        seg_lens: List[float] = []
        clean_wps: List[np.ndarray] = [wps[0]]
        for q_nxt in wps[1:]:
            d_inf = float(np.max(np.abs(q_nxt - clean_wps[-1])))
            if d_inf >= 1e-4:
                seg_lens.append(d_inf)
                clean_wps.append(q_nxt)
        if not seg_lens:
            return [wps[-1].copy()] * max(1, int(settle_steps))

        total_len = float(sum(seg_lens))
        vmax = max(1e-4, float(max_step_rad))
        r_steps = max(0, int(ramp_steps))
        n_steps = max(2, int(min_steps), int(math.ceil(total_len / vmax)) + r_steps)

        def _build_s(n: int) -> np.ndarray:
            if r_steps <= 0:
                return np.linspace(1.0 / n, 1.0, n, dtype=np.float64)
            weights = np.ones(n, dtype=np.float64)
            r = min(r_steps, n // 2)
            for i in range(r):
                w = 0.5 * (1.0 - math.cos(math.pi * (i + 0.5) / r))
                weights[i] = max(0.18, w)
                weights[n - 1 - i] = max(0.18, w)
            return np.cumsum(weights) / float(np.sum(weights))

        s_vals = _build_s(n_steps)
        peak_ds = float(np.max(np.diff(np.concatenate([[0.0], s_vals]))))
        if peak_ds * total_len > vmax * 1.05:
            n_steps = max(n_steps + 1, int(math.ceil((peak_ds * total_len) / vmax * n_steps)))
            s_vals = _build_s(n_steps)

        cum = np.concatenate([[0.0], np.cumsum(seg_lens) / total_len])
        pts: List[np.ndarray] = []
        for s in s_vals:
            sf = float(np.clip(s, 0.0, 1.0))
            seg_idx = int(np.searchsorted(cum, sf, side="right")) - 1
            seg_idx = max(0, min(len(seg_lens) - 1, seg_idx))
            s0, s1 = float(cum[seg_idx]), float(cum[seg_idx + 1])
            alpha = (sf - s0) / max(1e-12, s1 - s0)
            pts.append(clean_wps[seg_idx] + alpha * (clean_wps[seg_idx + 1] - clean_wps[seg_idx]))

        for _ in range(max(0, int(settle_steps))):
            pts.append(clean_wps[-1].copy())
        return pts

    def explain_ik(
        self,
        arm: str,
        target_xyz: Sequence[float],
        pitch_down_deg: float = 60.0,
        yaw_deg: float = 90.0,
        roll_deg: float = 0.0,
        q_cur: Optional[Sequence[float]] = None,
        other_arm_q: Optional[Sequence[float]] = None,
        min_table_mm: float = -16.0,
        min_dual_clear_mm: float = 3.0,
        tcp_offset_x: float = PAD_CENTER_X,
        obstacles_verts: Optional[Sequence[np.ndarray]] = None,
        min_obstacle_clear_mm: float = 0.0,
        held_box: Optional[Tuple[float, float, float, float]] = None,
        finger_m: float = 0.010,
    ) -> Dict[str, object]:
        """Structured 0-step IK diagnostic isolating exact geometric or collision cause when infeasible."""
        sol = self.solve_ik_tcp(
            arm=arm,
            target_tcp=target_xyz,
            pitch_down_deg=pitch_down_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            q_cur=q_cur,
            other_arm_q=other_arm_q,
            min_table_mm=min_table_mm,
            min_dual_clear_mm=min_dual_clear_mm,
            tcp_offset_x=tcp_offset_x,
            obstacles_verts=obstacles_verts,
            min_obstacle_clear_mm=min_obstacle_clear_mm,
            held_box=held_box,
            finger_m=finger_m,
        )
        p_f, R_f = build_work_flange_pose(
            target_xyz,
            pitch_down_deg=pitch_down_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            tcp_offset_x=tcp_offset_x,
        )
        Tb = self.cal.T_world_base[arm]
        reach_m = float(np.linalg.norm(p_f - Tb[:3, 3]))
        if sol is not None:
            return {
                "ok": True,
                "reason": "OK",
                "arm": arm,
                "solution": sol,
                "q": [round(float(x), 5) for x in sol.q],
                "pos_err_mm": round(float(sol.pos_err_mm), 2),
                "ori_err_deg": round(float(sol.ori_err_deg), 2),
                "table_clear_mm": round(float(sol.table_clear_mm), 2),
                "reach_m": round(reach_m, 4),
            }

        min_flange_z = TABLE_Z + 0.001 * float(min_table_mm) + 0.022
        if float(p_f[2]) < min_flange_z:
            return {
                "ok": False,
                "reason": "FLANGE_BELOW_TABLE",
                "arm": arm,
                "flange_z_m": round(float(p_f[2]), 4),
                "min_flange_z_m": round(min_flange_z, 4),
                "reach_m": round(reach_m, 4),
                "suggestion": "Increase target z or increase pitch_down_deg so link6 flange stays above tabletop.",
            }
        if reach_m > 0.745:
            return {
                "ok": False,
                "reason": "OUT_OF_REACH",
                "arm": arm,
                "reach_m": round(reach_m, 4),
                "max_reach_m": 0.745,
                "suggestion": "Switch to opposite arm or use `ctrl.handover(...)` across workspace.",
            }

        # Re-solve without collision filters to isolate which constraint blocked convergence
        sol_unconstrained = self.solve_ik_flange(
            arm, p_f, R_f, q_cur=q_cur, other_arm_q=None,
            min_table_mm=-1e6, min_dual_clear_mm=-1e6, obstacles_verts=None, min_obstacle_clear_mm=0.0,
            finger_m=finger_m,
        )
        if sol_unconstrained is None:
            relax_pitch = None
            for dp in (-8.0, 8.0, -16.0, 16.0, -25.0, 25.0):
                pt = float(np.clip(pitch_down_deg + dp, -45.0, 88.0))
                s_try = self.solve_ik_tcp(
                    arm, target_xyz, pitch_down_deg=pt, yaw_deg=yaw_deg, roll_deg=roll_deg,
                    q_cur=q_cur, other_arm_q=other_arm_q, min_table_mm=min_table_mm,
                    min_dual_clear_mm=min_dual_clear_mm, tcp_offset_x=tcp_offset_x, finger_m=finger_m,
                )
                if s_try is not None:
                    relax_pitch = round(pt, 1)
                    break
            return {
                "ok": False,
                "reason": "JOINT_LIMIT_OR_ORIENTATION",
                "arm": arm,
                "reach_m": round(reach_m, 4),
                "nearest_valid_pitch_deg": relax_pitch,
                "suggestion": (
                    f"Relax pitch_down_deg to {relax_pitch} deg."
                    if relax_pitch is not None
                    else "Adjust yaw_deg (e.g. +180 deg antipodal symmetry) or pitch_down_deg."
                ),
            }

        tbl_mm_unc, worst_tbl_link = self.min_table_clearance_detail(arm, sol_unconstrained.q, finger_m=float(finger_m))
        if float(tbl_mm_unc) < float(min_table_mm):
            return {
                "ok": False,
                "reason": "TABLE_COLLISION",
                "arm": arm,
                "colliding_link": worst_tbl_link,
                "table_clear_mm": round(float(tbl_mm_unc), 2),
                "required_min_table_mm": round(float(min_table_mm), 2),
                "suggestion": (
                    f"Link '{worst_tbl_link}' drops below table allowance ({tbl_mm_unc:.1f}mm < {min_table_mm:.1f}mm); "
                    "raise target_xyz[2], adjust roll_deg toward 0, or steepen pitch_down_deg."
                ),
            }

        if other_arm_q is not None:
            if arm == "left":
                d_mm, la, lb = self.dual_arm_clearance_mm(sol_unconstrained.q, other_arm_q, held_left=held_box)
            else:
                d_mm, la, lb = self.dual_arm_clearance_mm(other_arm_q, sol_unconstrained.q, held_right=held_box)
            if d_mm < float(min_dual_clear_mm):
                return {
                    "ok": False,
                    "reason": "DUAL_ARM_COLLISION",
                    "arm": arm,
                    "dual_clear_mm": round(float(d_mm), 2),
                    "colliding_links": [la, lb],
                    "suggestion": "Park idle companion arm toward its home pose before moving active arm.",
                }

        if obstacles_verts and float(min_obstacle_clear_mm) > 0.0:
            obs_mm, obs_idx, lname = self.arm_obstacles_clearance_mm(
                arm, sol_unconstrained.q, obstacles_verts, held_box=held_box
            )
            if obs_mm < float(min_obstacle_clear_mm):
                return {
                    "ok": False,
                    "reason": "OBSTACLE_COLLISION",
                    "arm": arm,
                    "obstacle_clear_mm": round(float(obs_mm), 2),
                    "obstacle_index": int(obs_idx),
                    "link": lname,
                    "suggestion": "Adjust approach yaw/pitch or clear obstructing object first.",
                }

        return {
            "ok": False,
            "reason": "CONSTRAINT_CONFLICT",
            "arm": arm,
            "reach_m": round(reach_m, 4),
        }

    def solve_constrained_pose(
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
        q_cur_map: Optional[Dict[str, np.ndarray]] = None,
        min_table_mm: float = -16.0,
        min_dual_clear_mm: float = 4.0,
        tcp_offset_x: float = PAD_CENTER_X,
        obstacles_map: Optional[Dict[str, Sequence[np.ndarray]]] = None,
        min_obstacle_clear_mm: float = 0.0,
        finger_m: float = 0.010,
    ) -> Dict[str, object]:
        """Deterministic 0-step constrained 6-DoF pose & arm solver.

        Searches permitted angular freedoms `(pitch, yaw, roll)` and candidate arms in milliseconds,
        returning the minimum-excursion collision-free IK solution or structured per-arm diagnostics.
        """
        pt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        if arm == "auto":
            arms = ["left", "right"] if float(pt[0]) <= 0.0 else ["right", "left"]
        else:
            arms = [arm]

        p_steps = [0.0]
        if float(pitch_tol_deg) > 1.0:
            for d in (6.0, 12.0, 18.0, 24.0):
                if d <= float(pitch_tol_deg) + 0.5:
                    p_steps.extend([-d, +d])
        pitches = []
        for dp in p_steps:
            pv = float(np.clip(float(pitch_down_deg) + dp, -45.0, 88.0))
            if all(abs(pv - x) > 1.0 for x in pitches):
                pitches.append(pv)

        if free_yaw:
            base_y = float(yaw_deg)
            yaws = [((base_y + dy + 180.0) % 360.0) - 180.0 for dy in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)]
        else:
            y_base = [float(yaw_deg)]
            if float(yaw_tol_deg) > 1.0:
                for dy in (10.0, 20.0, 30.0, 45.0):
                    if dy <= float(yaw_tol_deg) + 0.5:
                        y_base.extend([float(yaw_deg) - dy, float(yaw_deg) + dy])
            if antipodal_yaw:
                y_anti = [((y + 180.0 + 180.0) % 360.0) - 180.0 for y in list(y_base)]
                y_base.extend(y_anti)
            yaws = []
            for yv in y_base:
                yn = ((yv + 180.0) % 360.0) - 180.0
                if all(abs(((yn - x + 180.0) % 360.0) - 180.0) > 1.5 for x in yaws):
                    yaws.append(yn)

        rolls = [float(r) for r in (roll_candidates or (float(roll_deg),))]
        best: Optional[Dict[str, object]] = None
        best_score = 1e18
        diagnostics: Dict[str, Dict[str, object]] = {}

        for cand_arm in arms:
            other_arm = "right" if cand_arm == "left" else "left"
            qc = q_cur_map.get(cand_arm) if q_cur_map else None
            qo = q_cur_map.get(other_arm) if q_cur_map else None
            obs_v = obstacles_map.get(cand_arm) if obstacles_map else None

            diagnostics[cand_arm] = self.explain_ik(
                cand_arm, pt, pitch_down_deg=pitch_down_deg, yaw_deg=yaw_deg, roll_deg=roll_deg,
                q_cur=qc, other_arm_q=qo, min_table_mm=min_table_mm, min_dual_clear_mm=min_dual_clear_mm,
                tcp_offset_x=tcp_offset_x, obstacles_verts=obs_v, min_obstacle_clear_mm=min_obstacle_clear_mm,
                finger_m=finger_m,
            )

            for r_val in rolls:
                for y_val in yaws:
                    for p_val in pitches:
                        sol = self.solve_ik_tcp(
                            cand_arm, pt, pitch_down_deg=p_val, yaw_deg=y_val, roll_deg=r_val,
                            q_cur=qc, other_arm_q=qo, min_table_mm=min_table_mm,
                            min_dual_clear_mm=min_dual_clear_mm, tcp_offset_x=tcp_offset_x,
                            obstacles_verts=obs_v, min_obstacle_clear_mm=min_obstacle_clear_mm,
                            finger_m=finger_m,
                        )
                        if sol is None:
                            continue
                        dq_inf = float(np.max(np.abs(sol.q - qc))) if qc is not None else float(np.max(np.abs(sol.q)))
                        est_steps = int(math.ceil(dq_inf / MotionRegime.EMPTY_TRANSIT_HOME)) + 4
                        dy_pen = abs(((y_val - float(yaw_deg) + 180.0) % 360.0) - 180.0)
                        if antipodal_yaw:
                            dy_pen = min(dy_pen, abs(180.0 - dy_pen))
                        dp_pen = abs(p_val - float(pitch_down_deg))
                        dr_pen = abs(r_val - float(roll_deg))
                        arm_bias = 0.15 if (cand_arm == "left" and pt[0] > 0.08) or (cand_arm == "right" and pt[0] < -0.08) else 0.0
                        sc = float(np.linalg.norm(sol.q - qc) if qc is not None else np.linalg.norm(sol.q)) + 0.015 * dp_pen + 0.006 * dy_pen + 0.008 * dr_pen + arm_bias
                        if sc < best_score:
                            best_score = sc
                            best = {
                                "ok": True,
                                "arm": cand_arm,
                                "q": [round(float(x), 5) for x in sol.q],
                                "solution": sol,
                                "pitch_down_deg": round(p_val, 2),
                                "yaw_deg": round(y_val, 2),
                                "roll_deg": round(r_val, 2),
                                "estimated_steps": est_steps,
                                "table_clear_mm": round(float(sol.table_clear_mm), 2),
                            }
                    if best is not None and best["arm"] == cand_arm and best_score < 0.95:
                        break
                if best is not None and best["arm"] == cand_arm and best_score < 0.95:
                    break

        if best is not None:
            return best
        return {
            "ok": False,
            "reason": "NO_FEASIBLE_POSE_IN_CONSTRAINTS",
            "per_arm_diagnostics": diagnostics,
        }

    def check_dual_trajectory_clearance_mm(
        self,
        traj_left: Sequence[np.ndarray],
        traj_right: Sequence[np.ndarray],
        sample_stride: int = 3,
        held_left: Optional[Tuple[float, float, float, float]] = None,
        held_right: Optional[Tuple[float, float, float, float]] = None,
    ) -> float:
        """Check 132-pair full-mesh GJK minimum clearance along synchronized dual-arm trajectories."""
        n = max(len(traj_left), len(traj_right))
        if n == 0:
            return 999.0
        min_mm = 999.0
        indices = list(range(0, n, max(1, sample_stride)))
        if (n - 1) not in indices:
            indices.append(n - 1)
        for idx in indices:
            qL = traj_left[min(idx, len(traj_left) - 1)]
            qR = traj_right[min(idx, len(traj_right) - 1)]
            d_mm, _, _ = self.dual_arm_clearance_mm(qL, qR, held_left=held_left, held_right=held_right)
            if d_mm < min_mm:
                min_mm = d_mm
        return min_mm

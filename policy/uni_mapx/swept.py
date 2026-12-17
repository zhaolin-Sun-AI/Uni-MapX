"""Sample actual commands against measured 3-D surfaces, moving links and payloads.

Unknown space stays unknown. A height field can suggest a detour but cannot
distinguish the inside of a receptacle from its rim or an overhang from a wall.
Use the surfaces themselves for the final test, preserving their timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .calibration import PAD_CENTER_X
from .kinematics_gjk import TABLE_Z, gjk_convex_hull_distance, jaw_gap_mm_to_finger_m

PADS = {"link7", "link8"}
DISTAL = PADS | {"payload"}


@dataclass(frozen=True)
class Body:
    vertices: np.ndarray
    faces: np.ndarray
    center: np.ndarray
    radius: float

    @classmethod
    def fit(cls, vertices):
        xyz = np.asarray(vertices, float).reshape(-1, 3)
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("No finite vertices")
        try:
            hull = ConvexHull(xyz)
        except QhullError:
            # A single visible face may be planar. Use a one-voxel thick envelope.
            lo, hi = xyz.min(0) - 0.001, xyz.max(0) + 0.001
            xyz = np.where(np.indices((2, 2, 2)).reshape(3, -1).T, hi, lo)
            hull = ConvexHull(xyz)
        xyz = xyz[hull.vertices]
        c = (xyz.max(0) + xyz.min(0)) * 0.5
        return cls(xyz, hull.equations, c, float(np.linalg.norm(xyz - c, axis=1).max()))

    def local_gap(self, points):
        # Maximum signed half-space distance is a conservative separation bound.
        return (points @ self.faces[:, :3].T + self.faces[:, 3]).max(axis=1)


@dataclass(frozen=True)
class Scene:
    xyz: np.ndarray
    sigma: np.ndarray
    seen: np.ndarray
    tree: cKDTree
    withheld: int

    @classmethod
    def from_map(cls, model):
        points, sigma, steps = model.supported_surfaces()
        idx = np.arange(len(points))
        if len(points):
            # One representative per 4 mm cell. Prefer recent, precise measurements.
            cells = np.floor(points * 250).astype(np.int64)
            key = (cells[:, 0] * 4096 + cells[:, 1]) * 4096 + cells[:, 2]
            order = np.lexsort((sigma, -steps, key))
            idx = order[np.r_[True, np.diff(key[order]) != 0]]
        xyz = points[idx].astype(float)
        return cls(xyz, sigma[idx] / 1000.0, steps[idx], cKDTree(xyz), len(points) - len(idx))


def snapshot(ctrl):
    m = ctrl.scene_model
    # Pairs are fused under the controller's scene lock, which the planner
    # acquires after winding down any pending background inference.
    key = (id(m), id(m._keys), m.frames_fused, m.num_voxels)
    cached = getattr(ctrl, "_swept_cache", None)
    if cached is None or cached[0] != key:
        cached = key, Scene.from_map(m)
        ctrl._swept_cache = cached
    return cached[1]


def poses(ctrl, arm, q, gap):
    links = ctrl.cal.rig.fk_base_links(q, finger_m=jaw_gap_mm_to_finger_m(gap))
    base = ctrl.cal.T_world_base[arm]
    transforms = {
        k: base @ links[k] for k in ctrl.kin.link_hulls if k in links and k not in ("base_link", "link1")
    }
    tcp = transforms["link6"].copy()
    tcp[:3, 3] += tcp[:3, 0] * PAD_CENTER_X
    transforms["payload"] = tcp
    return transforms


def body_set(ctrl, local):
    cache = getattr(ctrl, "_link_bodies", None)
    if cache is None:
        cache = {
            k: Body.fit(v) for k, v in ctrl.kin.link_hulls.items() if k not in ("base_link", "link1")
        }
        ctrl._link_bodies = cache
    if local is None or len(local) < 3:
        return cache
    return {**cache, "payload": Body.fit(local)}


def world_vertices(body, T):
    return body.vertices @ T[:3, :3].T + T[:3, 3]


def overlap(a, b, margin):
    if np.any(np.maximum(b.min(0) - a.max(0), a.min(0) - b.max(0)) > margin):
        return False
    return gjk_convex_hull_distance(a, b) < max(margin, 1e-7)


def sample_path(ctrl, arm, start, path):
    """Subsample each commanded joint interval too, including the first one."""
    last = start
    prev = ctrl.cal.get_tcp_T_world(arm, last)
    for i, q in enumerate(path):
        tcp = ctrl.cal.get_tcp_T_world(arm, q)
        n = max(
            1,
            math.ceil(
                max(np.linalg.norm(tcp[:3, 3] - prev[:3, 3]) / 0.012, np.max(np.abs(q - last)) / 0.065)
            ),
        )
        for j in range(1, n + 1):
            yield i + j / n, last + (q - last) * (j / n)
        last, prev = q, tcp


class Sweep:
    """A fixed scene, arm aperture and payload for checking many route candidates."""

    def __init__(self, ctrl, state, arm, margin_m, ignore=(), scene=True, tracked=True):
        self.ctrl, self.arm = ctrl, arm
        self.other = "right" if arm == "left" else "left"
        self.gap = state.gap[arm]
        self.bodies = body_set(ctrl, state.payload.get(arm))
        self.margin = max(0.0, float(margin_m))
        self.scene = snapshot(ctrl) if scene else None
        self.vacated = set()
        if self.scene is not None:
            for region in state.vacated:
                self.vacated.update(np.flatnonzero(region.contains(self.scene.xyz)))
        self.ignored = set(ignore or ()) | set(state.moved)
        self.track_ids, self.tracks = (
            ctrl._collect_obstacle_hulls(arm, ignore_obj_ids=self.ignored) if tracked else ([], [])
        )
        if tracked:
            for pts in state.placed:
                self.track_ids.append("predicted_release")
                self.tracks.append(Body.fit(pts).vertices)
        q = state.q[self.other]
        other = body_set(ctrl, state.payload.get(self.other))
        Ts = poses(ctrl, self.other, q, state.gap[self.other])
        self.neighbor = {k: world_vertices(v, Ts[k]) for k, v in other.items()}
        self.start = state.q[arm]
        self.first = poses(ctrl, arm, self.start, self.gap)
        self.initial = {}
        self.cloud_hits = 0
        self.extent = max(
            (b.radius + np.linalg.norm(b.center) for k, b in self.bodies.items() if k == "payload"),
            default=0.0,
        )
        self.unknown = bool(
            (state.held.get(arm) or arm in state.tentative) and "payload" not in self.bodies
        )
        if self.scene is not None and len(self.scene.xyz):
            for k, body in self.bodies.items():
                ids, gap = self._contacts(body, self.first[k])
                self.initial[k] = dict(zip(ids, gap))

    def _contacts(self, body, T):
        scene = self.scene
        R, t = T[:3, :3], T[:3, 3]
        center = R @ body.center + t
        ids = scene.tree.query_ball_point(center, body.radius + self.margin + 0.005)
        if not ids:
            return (), ()
        ids = np.asarray(ids)
        local = (scene.xyz[ids] - t) @ R
        lo = body.vertices.min(0) - self.margin - 0.005
        hi = body.vertices.max(0) + self.margin + 0.005
        near = np.all((local >= lo) & (local <= hi), axis=1)
        if not near.any():
            return (), ()
        ids = ids[near]
        gaps = body.local_gap(local[near]) - np.minimum(scene.sigma[ids], 0.005)
        selected = gaps < self.margin
        if self.vacated:
            selected &= np.fromiter((i not in self.vacated for i in ids), bool, len(ids))
        return ids[selected], gaps[selected]

    def summary(self):
        return dict(
            surfels=None if self.scene is None else len(self.scene.xyz) - len(self.vacated),
            tracked_hulls=len(self.tracks),
            payload=("bounded" if "payload" in self.bodies else "unknown" if self.unknown else "none"),
            unobserved="unknown",
        )

    def clearance(self, q):
        transforms = poses(self.ctrl, self.arm, q, self.gap)
        best = np.inf
        link = oid = None
        for k, b in self.bodies.items():
            T = transforms[k]
            vertices = world_vertices(b, T)
            for name, h in zip(self.track_ids, self.tracks):
                d = gjk_convex_hull_distance(vertices, h)
                if d < best:
                    best, link, oid = d, k, name
            if self.scene is not None:
                for start in range(0, len(self.scene.xyz), 1024):
                    local = (self.scene.xyz[start : start + 1024] - T[:3, 3]) @ T[:3, :3]
                    sigma = np.minimum(0.005, self.scene.sigma[start : start + 1024])
                    gaps = b.local_gap(local) - sigma
                    idx = int(np.argmin(gaps))
                    if gaps[idx] < best:
                        best, link, oid = gaps[idx], k, "surfel"
        count = len(self.tracks) + (len(self.scene.xyz) if self.scene is not None else 0)
        return dict(
            ok=True,
            arm=self.arm,
            min_clear_mm=round(float(best) * 1000, 2) if count else None,
            closest_obj_id=oid,
            closest_link=link,
            num_obstacles=count,
            checks=self.summary(),
        )

    def check(self, path, min_table_mm, *, terminal_contact=False, other=True):
        """Report the first unsafe sample. A departing contact is directional,
        local to its own body, and expires when separated. No global cell exemptions.
        """
        if not len(path):
            raise ValueError("Empty motion stream")
        initial = self.initial
        prev = {k: dict(v) for k, v in initial.items()}
        departing = {
            (k, j): float(np.linalg.norm(world_vertices(body, self.first[k]).mean(0) - hull.mean(0)))
            for k, body in self.bodies.items()
            for j, hull in enumerate(self.tracks)
            if overlap(world_vertices(body, self.first[k]), hull, self.margin)
        }
        end = self.ctrl.cal.get_tcp_T_world(self.arm, path[-1])[:3, 3]
        # Restrict terminal contact to the contiguous end of the trajectory,
        # even on paths that loop back to the same position.
        tail = len(path)
        if terminal_contact is True:
            for i in reversed(range(len(path))):
                if np.linalg.norm(self.ctrl.cal.get_tcp_T_world(self.arm, path[i])[:3, 3] - end) > 0.025:
                    break
                tail = i
        for tick, q in sample_path(self.ctrl, self.arm, self.start, path):
            T = poses(self.ctrl, self.arm, q, self.gap)
            tcp = T["payload"][:3, 3]
            dist = float(np.linalg.norm(tcp - end))
            for k, body in self.bodies.items():
                part = T[k]
                v = world_vertices(body, part)
                low = float(v[:, 2].min())

                def hit(kind, at=None, **kw):
                    p = tcp if at is None else at
                    return dict(
                        kind=kind,
                        link=k,
                        tick=round(tick, 2),
                        xyz_m=np.round(p, 5).tolist(),
                        tcp_m=np.round(tcp, 5).tolist(),
                        **kw,
                    )

                if low < TABLE_Z + 0.001 * min_table_mm - 1e-6:
                    return hit(
                        "table", v[v[:, 2].argmin()], clearance_mm=round(1000 * (low - TABLE_Z), 2)
                    )
                if other:
                    for other_name, w in self.neighbor.items():
                        if overlap(v, w, 0.003):
                            return hit("other_arm", other_link=other_name)
                # Intended interaction only permits distal parts near the goal.
                contact = terminal_contact == "stroke" or (
                    terminal_contact is True and tick > tail and dist <= 0.025
                )
                if contact and k in DISTAL:
                    continue
                if self.scene is not None and len(self.scene.xyz):
                    ids, gaps = self._contacts(body, part)
                    self.cloud_hits += len(ids)
                    accepted = {}
                    for j in np.argsort(gaps):
                        idx = int(ids[j])
                        gap = float(gaps[j])
                        # A hand may lift away from an already touched surface,
                        # but cannot push further into it or re-enter it later.
                        if idx in prev[k] and gap >= initial[k][idx] - 0.0015:
                            accepted[idx] = gap
                            continue
                        pt = self.scene.xyz[idx]
                        return hit(
                            "surfel",
                            pt,
                            clearance_mm=round(1000 * gap, 2),
                            seen_step=int(self.scene.seen[idx]),
                            sigma_mm=round(1000 * float(self.scene.sigma[idx]), 2),
                        )
                    prev[k] = accepted
                for j, hull in enumerate(self.tracks):
                    if not overlap(v, hull, self.margin):
                        departing.pop((k, j), None)
                        continue
                    distance = np.linalg.norm(v.mean(0) - hull.mean(0))
                    if (k, j) in departing and distance >= departing[k, j] - 0.0005:
                        departing[k, j] = max(departing[k, j], distance)
                        continue
                    return hit("tracked", hull.mean(0), obj_id=self.track_ids[j])
        return None


def paired_clearance(ctrl, state):
    """Return the clearance function for time coordination, including both carried geometries."""
    gaps = state.gap
    fingers = {arm: jaw_gap_mm_to_finger_m(gaps[arm]) for arm in gaps}
    bodies = {arm: body_set(ctrl, state.payload.get(arm)) for arm in gaps}
    carried = any("payload" in m for m in bodies.values())
    cache = {}

    def parts(arm, q):
        key = arm, q.tobytes()
        if key not in cache:
            M = poses(ctrl, arm, q, gaps[arm])
            cache[key] = {k: world_vertices(b, M[k]) for k, b in bodies[arm].items()}
        return cache[key]

    def clearance(ql, qr):
        best = float(
            ctrl.kin.dual_arm_clearance_mm(
                ql, qr, finger_left_m=fingers["left"], finger_right_m=fingers["right"]
            )
        )
        if carried:
            left, right = parts("left", ql), parts("right", qr)
            for a, x in left.items():
                for b, y in right.items():
                    if "payload" not in (a, b):
                        continue
                    bound = np.maximum(y.min(0) - x.max(0), x.min(0) - y.max(0))
                    if np.max(bound) * 1000 < best:
                        best = min(best, 1000 * gjk_convex_hull_distance(x, y))
        return best

    return clearance

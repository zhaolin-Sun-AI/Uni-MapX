"""Stateful, zero-step compilation of Cartesian motion into checked 25 Hz commands.

A plan is conditional on the observation, the map and a rigid grasp. It predicts
commands and their kinematic consequences, not contacts or physical success.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from typing import Optional

import numpy as np

from .calibration import PAD_CENTER_X, rotvec_to_R
from .kinematics_gjk import (
    TABLE_Z,
    GRIPPER_MAX_OPEN_MM,
    MotionRegime,
    SAFE_LO,
    SAFE_HI,
    _rot_log_err,
    cmd_to_unloaded_jaw_gap_mm,
    estimated_jaw_gap_mm,
    jaw_gap_mm_to_finger_m,
)
from .scene_model import Region
from .swept import Sweep

ARMS = ("left", "right")


class Infeasible(ValueError):
    """An explained preflight rejection, always before a simulator command."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        error = "IK infeasible" if reason == "IK_FAILED" else reason
        self.receipt = dict(ok=False, reason=reason, steps=0, error=error, **details)


@dataclass(frozen=True)
class State:
    q: dict
    gap: dict
    held: dict
    payload: dict
    moved: frozenset = frozenset()
    vacated: tuple = ()
    placed: tuple = ()
    uncertain_gap: frozenset = frozenset()
    tentative: frozenset = frozenset()
    stale: frozenset = frozenset()

    def require_fresh(self, arm):
        if arm in self.stale:
            raise Infeasible(
                "REMEASURE_SHIFTED_PAYLOAD",
                arm=arm,
                recovery="Observe both ends. Rebind current geometry with observed_step, withdraw in free motion or open if supported.",
            )

    @classmethod
    def observe(cls, ctrl):
        obs = ctrl.latest_obs()
        return cls(
            {a: ctrl._read_arm_q(obs, a).copy() for a in ARMS},
            {
                a: estimated_jaw_gap_mm(ctrl._read_grip(obs, a), ctrl._latched_grip[a])
                for a in ARMS
            },
            ctrl._holding.copy(),
            {
                a: h["pts_local"]
                for a, h in ctrl._held_models.items()
                if ctrl._holding.get(a) and h.get("shifted_step") is None
            },
            tentative=frozenset(
                a for a, w in ctrl._pad_watch.items() if w.ref_step is not None
            ),
            stale=frozenset(
                a
                for a, h in ctrl._held_models.items()
                if ctrl._holding.get(a) and h.get("shifted_step") is not None
            ),
        )

    def after(self, arm, q):
        return replace(self, q={**self.q, arm: np.asarray(q)})

    def grip(self, arm, gap, held=None, local=None, *, estimated=False):
        original = self.held.get(arm)
        moved = self.moved.union(x for x in (original, held) if x and x != "object")
        uncertain = (
            self.uncertain_gap | {arm} if estimated else self.uncertain_gap - {arm}
        )
        return replace(
            self,
            gap={**self.gap, arm: float(gap)},
            held={**self.held, arm: held},
            uncertain_gap=uncertain,
            tentative=self.tentative - {arm},
            stale=self.stale - {arm},
            payload={**self.payload, arm: local},
            moved=moved,
        )

    def brief(self, ctrl):
        return {
            a: dict(
                tcp_m=np.round(ctrl.cal.get_tcp_T_world(a, q)[:3, 3], 5).tolist(),
                gap_mm=round(self.gap[a], 2),
                held=self.held[a],
                gap_unknown=a in self.uncertain_gap,
                possible_thin_hold=a in self.tentative,
                shape_known=self.payload.get(a) is not None,
                remeasure=a in self.stale,
            )
            for a, q in self.q.items()
        }


def digest(path):
    return hashlib.sha256(np.asarray(path, dtype="<f4").tobytes()).hexdigest()[:16]


@dataclass
class Motion:
    arm: str
    start: np.ndarray
    path: list
    pitch: float
    route: dict
    checks: dict
    original: State
    limits: tuple
    adjusted_deg: float = 0.0

    def validate(self, ctrl):
        """Check a changed starting configuration without quietly replacing the command stream."""
        observed = State.observe(ctrl)
        if self.original.payload.get(self.arm) is not None:
            observed.require_fresh(self.arm)
        if all(
            np.array_equal(observed.q[a], self.original.q[a])
            and observed.gap[a] == self.original.gap[a]
            and observed.payload.get(a) is self.original.payload.get(a)
            for a in ARMS
        ):
            return
        margin, ignore, scene, tracked, table, contact = self.limits
        observed = replace(
            observed, vacated=self.original.vacated, placed=self.original.placed
        )
        if np.max(abs(observed.q[self.arm] - self.start)) > 0.10:
            raise Infeasible("START_POSE_CHANGED", arm=self.arm)
        sweep = Sweep(ctrl, observed, self.arm, margin, ignore, scene, tracked)
        hit = sweep.check(self.path, table, terminal_contact=contact)
        if hit:
            raise Infeasible(
                "OBSERVATION_BLOCKS_PATH", first_conflict=hit, checks=sweep.summary()
            )
        self.checks.update(sweep.summary(), revalidated=True)

    def summary(self, include_path=False):
        data = dict(
            ok=True,
            dry_run=True,
            steps=0,
            arm=self.arm,
            estimated_steps=len(self.path),
            used_pitch_deg=round(self.pitch, 3),
            max_pitch_relax_deg=round(self.adjusted_deg, 3),
            q=self.path[-1].round(7).tolist(),
            path_id=digest(self.path),
            path=self.route,
            checks=self.checks,
        )
        if self.route.get("via_m"):
            data["scene_route"] = self.route
        if include_path:
            data["joint_path"] = np.array(self.path)
        return data


def pose(ctrl, arm, q):
    t = ctrl.cal.get_tcp_T_world(arm, q)
    return t[:3, 3], t[:3, :3]


def rotation(ctrl, angles):
    return ctrl.kin.pyr_to_R(*angles)


def _line(ctrl, arm, start, q1, min_table_mm, gap, tol):
    """Recursively split until a joint chord follows the pose segment to tolerance."""
    p0, r0 = pose(ctrl, arm, start)
    p1, r1 = pose(ctrl, arm, q1)
    omega = _rot_log_err(r0, r1)
    length = float(np.linalg.norm(p1 - p0))
    out = []

    def split(a, b, t0, t1, depth):
        t = 0.5 * (t0 + t1)
        center = p0 + t * (p1 - p0)
        R = rotvec_to_R(t * omega) @ r0
        mid = (a + b) * 0.5
        pos, rot = pose(ctrl, arm, mid)
        error = np.linalg.norm(pos - center)
        angle = np.linalg.norm(_rot_log_err(rot, R))
        if (
            error <= tol
            and angle <= tol / 0.12
            and np.max(abs(b - a)) <= 0.45
            and length * (t1 - t0) <= 0.045
        ):
            out.append(b)
            return True
        if depth >= 8:
            return False
        ik = ctrl.kin.solve_ik_flange(
            arm,
            center - PAD_CENTER_X * R[:, 0],
            R,
            q_cur=mid,
            min_table_mm=min_table_mm,
            finger_m=jaw_gap_mm_to_finger_m(gap),
        )
        if (
            ik is None
            or ik.pos_err_mm > tol * 500
            or ik.ori_err_deg > math.degrees(tol / 0.3)
        ):
            return False
        return split(a, ik.q, t0, t, depth + 1) and split(ik.q, b, t, t1, depth + 1)

    return out if split(start, q1, 0.0, 1.0, 0) else None


def _stream(ctrl, state, arm, nodes, vmax, ramp, settle, *, preserve=False):
    q0 = state.q[arm]
    path = ctrl.kin.cosine_via_trajectory(
        [q0, *nodes], max_step_rad=vmax, ramp_steps=ramp, settle_steps=settle
    )
    if (state.held.get(arm) or arm in state.tentative) and ramp:
        path = ctrl._retime_for_held_payload(arm, q0, path)
        if preserve:
            # Smoothing in joint space can reintroduce curvature. Keep the
            # resulting timing and project back to the certified IK chords.
            path = project_to_chords(q0, nodes, path)
    return list(np.clip(path, SAFE_LO, SAFE_HI))


def project_to_chords(start, nodes, path):
    joints = np.array([start, *nodes])
    diff = np.diff(joints, axis=0)
    lengths = np.maximum(1e-18, np.sum(diff * diff, axis=1))
    out = []
    progress = 0.0
    for q in path:
        t = np.clip(((q - joints[:-1]) * diff).sum(1) / lengths, 0.0, 1.0)
        poses = joints[:-1] + t[:, None] * diff
        cost = np.sum((poses - q) ** 2, axis=1)
        cost[np.arange(len(nodes)) + t < progress - 1e-6] = np.inf
        i = int(cost.argmin())
        if np.isfinite(cost[i]):
            progress = i + t[i]
            out.append(poses[i])
        else:
            out.append(out[-1])
    out[-1] = nodes[-1]
    return out


def chord_error(ctrl, arm, q0, path):
    a, _ = pose(ctrl, arm, q0)
    b, _ = pose(ctrl, arm, path[-1])
    d = b - a
    x = np.array([pose(ctrl, arm, q)[0] for q in path]) - a
    fraction = np.clip((x @ d) / max(1e-12, d @ d), 0.0, 1.0)
    return float(np.max(np.linalg.norm(x - fraction[:, None] * d, axis=1)) * 1000)


def _detours(ctrl, state, arm, goal, hit, margin):
    """Propose lifted endpoints and side passages. All candidates need a full sweep."""
    p0, R0 = pose(ctrl, arm, state.q[arm])
    p1, R1 = pose(ctrl, arm, goal)
    mid = 0.5 * (p0 + p1)
    Rm = rotvec_to_R(0.5 * _rot_log_err(R0, R1)) @ R0
    u = p1[:2] - p0[:2]
    length = np.linalg.norm(u)
    side = (
        np.r_[-u[1], u[0], 0.0] / length
        if length > 0.001
        else np.array([1.0, 0.0, 0.0])
    )
    extension = 0.0
    local = state.payload.get(arm)
    if local is not None and len(local):
        extension = max(0.0, *[-float(np.min(local @ R[2])) for R in (R0, Rm, R1)])
    z0 = max(p0[2], p1[2])
    z1 = max(z0, hit["xyz_m"][2] + margin + extension + 0.02)
    lift = np.array([0.0, 0.0, 1.0])
    # An arch with one waypoint is cheaper when the obstruction is local.
    yield [(mid + (z1 + 0.045 - mid[2]) * lift, Rm)]
    for dz in (0.0, 0.055, 0.12):
        z = z1 + dz
        vias = []
        for p, R in ((p0, R0), (p1, R1)):
            if z - p[2] > 0.006:
                vias.append((p + (z - p[2]) * lift, R))
        if vias and z < TABLE_Z + 0.48:
            yield vias
    for offset in (0.075, 0.15):
        for sign in (1.0, -1.0):
            yield [(mid + sign * offset * side + (z0 + 0.025 - mid[2]) * lift, Rm)]


def compile_motion(
    ctrl,
    state,
    arm,
    target,
    pyr,
    *,
    vmax,
    ramp=3,
    settle=1,
    min_table_mm=-12.0,
    allow_relax=False,
    cartesian=None,
    route=False,
    terminal_contact=False,
    scene=True,
    tracked=True,
    margin=0.008,
    ignore=(),
    via=(),
    simultaneous=False,
    max_joint_jump_rad=None,
    max_step_m=None,
):
    """Compile once. The returned array is the one checked, reported and streamed."""
    if arm not in ARMS:
        raise Infeasible("INVALID_ARM")
    if terminal_contact:
        state.require_fresh(arm)
    start = state.q[arm]
    xyz = np.asarray(target, float).reshape(3)
    if not np.isfinite(np.r_[xyz, pyr]).all():
        raise Infeasible("INVALID_TARGET")
    pitch, yaw, roll = map(float, pyr)
    gap = state.gap[arm]
    other = None if simultaneous else state.q["right" if arm == "left" else "left"]

    def solve(p, R, q):
        return ctrl.kin.solve_ik_flange(
            arm,
            p - PAD_CENTER_X * R[:, 0],
            R,
            q_cur=q,
            other_arm_q=other,
            finger_m=jaw_gap_mm_to_finger_m(gap),
            min_table_mm=min_table_mm,
        )

    q0 = start
    requested = []
    for pos, *angles in via:
        R = rotation(ctrl, angles)
        sol = solve(pos, R, q0)
        if sol is None or (
            cartesian is True and (sol.pos_err_mm > 1.0 or sol.ori_err_deg > 0.5)
        ):
            raise Infeasible("VIA_IK_FAILED", via_index=len(requested))
        q0 = sol.q
        requested.append(q0)
    for delta in (0.0, -5.0, 5.0, -10.0, 10.0, -16.0, 16.0) if allow_relax else (0.0,):
        result = solve(xyz, rotation(ctrl, (pitch + delta, yaw, roll)), q0)
        if result is not None:
            break
    else:
        raise Infeasible(
            "IK_FAILED",
            target_xyz_m=xyz.tolist(),
            arm=arm,
            suggestion="Inspect kin.explain_ik or try a different arm, approach or grip.",
        )
    goal = result.q
    end_p, end_r = pose(ctrl, arm, goal)
    fit_mm = 1000 * float(np.linalg.norm(end_p - xyz))
    if cartesian is True and (fit_mm > 1.0 or result.ori_err_deg > 0.5):
        raise Infeasible(
            "INEXACT_POSE",
            position_mm=round(fit_mm, 3),
            angle_deg=round(result.ori_err_deg, 3),
        )
    sweep = Sweep(ctrl, state, arm, margin, ignore, scene, tracked)
    facts = sweep.summary()
    facts.update(
        table=True,
        other_arm=not simultaneous,
        goal_error_mm=round(fit_mm, 3),
        orientation_error_deg=round(result.ori_err_deg, 3),
        contact_tail=terminal_contact,
    )
    begin_p, begin_r = pose(ctrl, arm, start)
    turn = np.linalg.norm(_rot_log_err(begin_r, end_r))
    precise = cartesian is True or (
        cartesian is None
        and turn < math.radians(5)
        and np.linalg.norm(end_p - begin_p) < 0.18
    )
    tolerance = 0.00007 if precise else 0.00085

    def candidate(vias):
        nodes = []
        q = start
        mode = "cartesian"
        for n, dst in enumerate([*vias, goal]):
            segment = (
                None
                if cartesian is False
                else _line(ctrl, arm, q, dst, min_table_mm, gap, tolerance)
            )
            if segment is None:
                if (
                    n > 0
                    and max_joint_jump_rad
                    and np.max(abs(dst - q)) > max_joint_jump_rad
                ):
                    raise Infeasible("JOINT_DISCONTINUITY", arm=arm, waypoint=n)
                if cartesian is True:
                    return None, None
                mode = "joint" if cartesian is False else "joint_fallback"
                segment = [dst]
            nodes.extend(segment)
            q = dst
        path = _stream(ctrl, state, arm, nodes, vmax, ramp, settle, preserve=precise)
        if max_step_m is not None:
            samples = []
            q = start
            for nxt in path:
                dist = np.linalg.norm(pose(ctrl, arm, q)[0] - pose(ctrl, arm, nxt)[0])
                samples.extend(
                    np.linspace(q, nxt, max(1, math.ceil(dist / max_step_m)) + 1)[1:]
                )
                q = nxt
            path = samples
        hit = sweep.check(
            path,
            min_table_mm,
            terminal_contact=terminal_contact,
            other=not simultaneous,
        )
        if hit is not None:
            return None, hit
        via_m = [pose(ctrl, arm, q)[0].round(5).tolist() for q in vias]
        report = dict(
            mode=mode,
            via_m=via_m,
            max_chord_error_mm=round(chord_error(ctrl, arm, start, path), 3),
        )
        if cartesian is True and not vias and report["max_chord_error_mm"] > 0.35:
            return None, None
        limits = (margin, ignore, scene, tracked, min_table_mm, terminal_contact)
        return Motion(
            arm, start, path, pitch + delta, report, facts, state, limits, abs(delta)
        ), None

    motion, hit = candidate(requested)
    if motion:
        return motion
    if hit is None:
        raise Infeasible("CARTESIAN_PATH_INFEASIBLE", checks=facts)
    if route and not requested and cartesian is not True:
        for points in _detours(ctrl, state, arm, goal, hit, margin):
            qs = []
            for p, R in points:
                sol = solve(p, R, qs[-1] if qs else start)
                if sol is None:
                    break
                qs.append(sol.q)
            else:
                motion, _ = candidate(qs)
                if motion:
                    via = motion.route["via_m"]
                    motion.route.update(
                        first_conflict=hit,
                        routed_over=max(v[2] for v in via) > hit["xyz_m"][2],
                        travel_z_m=max(v[2] for v in via),
                    )
                    return motion
    raise Infeasible(
        "BLOCKED_PATH",
        first_conflict=hit,
        checks=facts,
        suggestion="Change the staging point, orientation or arm. Check the observed surface and its age.",
    )


@dataclass
class Transfer:
    transit: Motion
    descent: Motion
    retreat: Optional[Motion]
    state: State
    opening: int
    grip_steps: int
    held_source: str

    def summary(self, include_path=False):
        moves = dict(transit=self.transit, descent=self.descent, retreat=self.retreat)
        phases = {k: len(v.path) if v else 0 for k, v in moves.items()}
        phases.update(pre_open=self.opening, gripper=self.grip_steps)
        summary = dict(
            ok=True,
            dry_run=True,
            steps=0,
            arm=self.transit.arm,
            estimated_steps=sum(phases.values()),
            phase_steps=phases,
            used_pitch_deg=self.transit.pitch,
            retreat_ik=True,
            held_source=self.held_source,
            segments={k: v.summary(include_path) for k, v in moves.items() if v},
        )
        if self.transit.route["via_m"]:
            summary["scene_route"] = self.transit.route
        return summary


def compile_transfer(
    ctrl,
    state,
    arm,
    target,
    pyr,
    *,
    picking,
    approach,
    hover_dz,
    retreat_dz,
    obj_id=None,
    pre_gap=None,
    release=True,
    release_gap=None,
    open_container=False,
    via=(),
    margin=0.008,
    ignore=(),
    scene=True,
    tracked=True,
    allow_relax=True,
    expected_gap=None,
):
    """A single pitch and sequential IK seed across approach, closure and escape."""
    target = np.asarray(target, float)
    d = np.asarray(approach, float)
    if not np.isfinite(d).all() or np.linalg.norm(d) < 1e-8:
        raise Infeasible("INVALID_APPROACH")
    d = d / np.linalg.norm(d)
    hover = target - hover_dz * d
    if hover[2] < TABLE_Z + 0.003:
        raise Infeasible("APPROACH_BELOW_TABLE", hover_m=hover.tolist())
    carry = (
        MotionRegime.OPEN_CONTAINER_CARRY
        if open_container
        else MotionRegime.LOADED_CLOSED_RIGID
    )
    opening = 0
    if picking:
        opening = (
            4
            if pre_gap is not None or state.gap[arm] < GRIPPER_MAX_OPEN_MM - 1.0
            else 0
        )
        state = state.grip(arm, GRIPPER_MAX_OPEN_MM if pre_gap is None else pre_gap)
    source = "live" if state.payload.get(arm) is not None else "unknown"
    ignore = set(ignore or ())
    if obj_id:
        ignore.add(obj_id)
    # A local scan is an estimate of a future payload, never evidence of capture.
    points = None
    if picking and obj_id:
        points, source, _ = ctrl._object_points_world(obj_id)
    reason = None
    for dp in (0.0, -5.0, 5.0, -10.0, 10.0, -16.0, 16.0) if allow_relax else (0.0,):
        angles = (pyr[0] + dp, *pyr[1:])
        try:
            transit = compile_motion(
                ctrl,
                state,
                arm,
                hover,
                angles,
                vmax=MotionRegime.EMPTY_TRANSIT_HOME if picking else carry,
                scene=scene,
                tracked=tracked,
                route=True,
                ignore=ignore,
                margin=margin,
                via=via,
                settle=0,
            )
            after = state.after(arm, transit.path[-1])
            descent = compile_motion(
                ctrl,
                after,
                arm,
                target,
                angles,
                vmax=MotionRegime.GUARDED_APPROACH,
                scene=scene,
                tracked=tracked,
                margin=min(0.003, margin),
                ignore=ignore,
                cartesian=True,
                min_table_mm=-18.0 if picking else -15.0,
                terminal_contact=True,
                ramp=2,
            )
            after = after.after(arm, descent.path[-1])
            if picking:
                local = None
                if points is not None and len(points) >= 8:
                    p, R = pose(ctrl, arm, after.q[arm])
                    local = (points - p) @ R
                width = expected_gap
                if width is None and local is not None:
                    touch = local[
                        (abs(local[:, 0]) < 0.020) & (abs(local[:, 2]) < 0.020)
                    ]
                    if len(touch) >= 5:
                        width = float(np.ptp(touch[:, 1]) * 1000)
                # Unknown width is only a motion estimate. Never assume an
                # unmeasured surface is clear just because the jaws closed.
                gap = min(
                    after.gap[arm], width if width is not None else after.gap[arm]
                )
                after = after.grip(
                    arm, gap, obj_id or "object", local, estimated=width is None
                )
                region = Region.grasp(
                    ctrl.cal.get_tcp_T_world(arm, after.q[arm]),
                    gap,
                    points if source == "fused_stereo" else None,
                )
                after = replace(after, vacated=(*after.vacated, region))
            elif release:
                local = after.payload.get(arm)
                if local is not None:
                    p, R = pose(ctrl, arm, after.q[arm])
                    after = replace(after, placed=(*after.placed, local @ R.T + p))
                after = after.grip(
                    arm, GRIPPER_MAX_OPEN_MM if release_gap is None else release_gap
                )
            retreat = None
            if retreat_dz > 0:
                retreat = compile_motion(
                    ctrl,
                    after,
                    arm,
                    target + [0, 0, retreat_dz],
                    angles,
                    vmax=carry
                    if picking or not release
                    else MotionRegime.EMPTY_TRANSIT_HOME,
                    scene=scene,
                    tracked=tracked,
                    cartesian=True,
                    margin=min(0.003, margin),
                    ignore=ignore,
                    min_table_mm=-18.0,
                )
                after = after.after(arm, retreat.path[-1])
            return Transfer(
                transit,
                descent,
                retreat,
                after,
                opening,
                4 if picking or release else 0,
                source,
            )
        except Infeasible as exc:
            if reason is None:
                reason = exc
    raise reason


def forecast(ctrl, state, method, params):
    """Normalize the same arguments for a single skill and for a virtual chain."""
    arm = params["arm"]
    if arm not in ARMS:
        raise Infeasible("INVALID_ARM")
    p = np.asarray(params["target_xyz"], float).reshape(3).copy()
    if p[2] < TABLE_Z - 0.01 or not np.isfinite(p).all():
        raise Infeasible("INVALID_TARGET", target_xyz_m=p.tolist())
    angles = (
        float(params["pitch_down_deg"]),
        float(params["yaw_deg"]),
        float(params["roll_deg"]),
    )
    via = params.get("via_xyz")
    via = (
        ctrl._normalize_pose_waypoints(
            ctrl._wrap_single_or_seq_target(via), default_pyr=angles
        )
        if via is not None and len(via)
        else ()
    )
    checked = params.get("use_scene_cloud_obstacles")
    tracked = params.get("avoid_tracked_objects")
    margin = float(params["obstacle_clearance_m"])
    if not (math.isfinite(margin) and margin >= 0.0):
        raise Infeasible("INVALID_CLEARANCE")
    common = dict(
        margin=margin,
        ignore=params.get("ignore_obj_ids"),
        allow_relax=params["allow_pitch_relax"],
        via=via,
    )
    if method == "move_to":
        name = str(params["speed"]).lower()
        guard = bool(params["guard_contact"])
        transit = (
            name
            in {
                "transit",
                "fast",
                "loaded",
                "medium",
                "open_container",
                "careful_carry",
            }
            and not guard
        )
        explicit = params["route_over_scene"]
        route = transit if explicit is None else bool(explicit)
        use_map = route or (explicit is None and name != "strike" and not guard)
        vmax = ctrl._resolve_motion_speed(name, guard_contact=guard, allow_strike=True)
        move = compile_motion(
            ctrl,
            state,
            arm,
            p,
            angles,
            vmax=vmax,
            ramp=0 if name == "strike" else 3,
            min_table_mm=params["min_table_mm"],
            cartesian=params["cartesian"],
            scene=use_map if checked is None else checked,
            tracked=use_map if tracked is None else tracked,
            terminal_contact=guard,
            route=route,
            **common,
        )
        return move, state.after(arm, move.path[-1])
    picking = method == "pick"
    if not picking:
        state.require_fresh(arm)
    approach = params.get("approach_dir")
    if approach is None:
        approach = (0.0, 0.0, -1.0)
    release = bool(params.get("release", True))
    gap = params.get("pre_open_gap_mm")
    if params.get("pre_open_grip") is not None and gap is None:
        gap = cmd_to_unloaded_jaw_gap_mm(params["pre_open_grip"])
    if picking and state.held[arm]:
        raise Infeasible("GRIPPER_OCCUPIED", arm=arm, held=state.held[arm])
    for key in ("pre_open_gap_mm", "expected_gap_mm", "release_gap_mm"):
        value = params.get(key)
        if value is not None and not 0 <= value <= GRIPPER_MAX_OPEN_MM:
            raise Infeasible(
                "GAP_OUT_OF_RANGE", field=key, maximum_mm=GRIPPER_MAX_OPEN_MM
            )
    if picking and gap is not None and (params.get("expected_gap_mm") or 0) > gap:
        raise Infeasible("OPENING_TOO_SMALL", gap_mm=gap)
    if (
        not picking
        and release
        and state.held[arm]
        and params.get("release_gap_mm") is not None
    ):
        if (
            params["release_gap_mm"] <= state.gap[arm]
            and arm not in state.uncertain_gap
        ):
            raise Infeasible("OPENING_TOO_SMALL", jaw_mm=state.gap[arm])
    retreat = params["lift_dz"] if picking else params["retract_dz"]
    if not picking and not release and not params["retract_while_holding"]:
        retreat = 0.0
    if (
        not np.isfinite([params["hover_dz"], retreat]).all()
        or min(params["hover_dz"], retreat) < 0
    ):
        raise Infeasible("NEGATIVE_DISTANCE")
    job = compile_transfer(
        ctrl,
        state,
        arm,
        p,
        angles,
        picking=picking,
        approach=approach,
        hover_dz=params["hover_dz"],
        retreat_dz=retreat,
        obj_id=ctrl.ledger.resolve_object(params.get("obj_id")),
        pre_gap=gap,
        release=release,
        release_gap=params.get("release_gap_mm"),
        open_container=params["open_container"],
        tracked=tracked is not False,
        scene=checked is not False,
        expected_gap=params.get("expected_gap_mm"),
        **common,
    )
    return job, job.state

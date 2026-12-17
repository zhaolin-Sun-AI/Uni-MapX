"""Timing and orientation geometry for sampled paths."""

from __future__ import annotations

import heapq
import math
import numpy as np

from .calibration import rotvec_to_R
from .kinematics_gjk import _rot_log_err, build_work_flange_pose, flange_R_to_pyr_deg


def interpolate_segment(start, end, step_dist_m, step_ang_deg):
    """Linear translation and shortest SO(3) arc, independent of Euler chart."""
    a, *angles_a = start
    b, *angles_b = end
    _, ra = build_work_flange_pose(a, *angles_a)
    _, rb = build_work_flange_pose(b, *angles_b)
    omega = _rot_log_err(ra, rb)
    count = max(
        1,
        math.ceil(
            max(np.linalg.norm(b - a) / step_dist_m, math.degrees(np.linalg.norm(omega)) / step_ang_deg)
        ),
    )
    for i in range(1, count):
        t = i / count
        rotation = rotvec_to_R(t * omega) @ ra
        yield (a + t * (b - a), *flange_R_to_pyr_deg(rotation, default_yaw_deg=angles_a[1]))
    yield end


def coordinate(left, right, clearance, required, flexible):
    """Find a shortest monotone schedule for two equal-duration sampled joint paths.

    Paths include the current pose at index zero. Each tick advances either
    or both indices by one. Check joint samples and edge midpoints. This is
    discrete clearance, with no guarantee between samples.
    """
    n = len(left) - 1
    if n < 1 or len(right) != n + 1:
        raise ValueError("Expected paired streams including start")
    cache = {}

    def distance(i, j):
        # Twice the path indices represent half-steps without rounding.
        if (i, j) not in cache:

            def sample(path, k):
                return (path[k // 2] + path[k // 2 + 1]) / 2 if k % 2 else path[k // 2]

            d = float(clearance(sample(left, i), sample(right, j)))
            if not math.isfinite(d):
                raise ValueError("Non-finite clearance")
            cache[i, j] = d
        return cache[i, j]

    def edge(a, b):
        return min(distance(2 * b[0], 2 * b[1]), distance(a[0] + b[0], a[1] + b[1]))

    direct = [distance(k, k) for k in range(1, 2 * n + 1)]
    lowest = min(direct)
    result = dict(
        ok=lowest >= required,
        direct_clear_mm=lowest,
        closest_tick=(direct.index(lowest) + 1) / 2,
        extra_steps=0,
        clearance_mm=lowest,
    )
    if result["ok"]:
        return result, [(i, i) for i in range(1, n + 1)]
    if not flexible or direct[-1] < required:
        return result, []

    # A* with an admissible remaining-ticks bound. The first feasible
    # diagonal needs no search. For ties prefer progress with less skew.
    start, goal = (0, 0), (n, n)
    parent = {}
    cost = {start: 0}
    queue = [(n, 0, 0, start)]
    while queue:
        _, _, neg_time, a = heapq.heappop(queue)
        if -neg_time != cost[a]:
            continue
        if a == goal:
            path, gap = [], math.inf
            while a != start:
                path.append(a)
                gap = min(gap, edge(parent[a], a))
                a = parent[a]
            result.update(ok=True, extra_steps=len(path) - n, clearance_mm=gap)
            return result, path[::-1]
        time = cost[a] + 1
        for di, dj in ((1, 1), (1, 0), (0, 1)):
            i, j = b = (a[0] + di, a[1] + dj)
            if max(b) > n or cost.get(b, math.inf) <= time or edge(a, b) < required:
                continue
            cost[b], parent[b] = time, a
            heapq.heappush(queue, (time + n - min(b), abs(i - j), -time, b))
    return result, []


def resample(start, stream, ticks):
    """Synchronize durations without jumping to the other arm's first sample."""
    if len(stream) == ticks:
        return list(stream)
    q = np.vstack([start, *stream])
    times = np.linspace(0.0, len(stream), ticks + 1)[1:]
    return list(np.column_stack([np.interp(times, np.arange(len(q)), axis) for axis in q.T]))


def compile_pair(ctrl, state, goals, *, vmax, min_dual_clear_mm, flexible_timing, **config):
    """Check both arms independently against the scene, then jointly in time.

    Keep matching waypoints synchronized. When paths have different lengths
    only the final endpoints are paired. Time dilation only inserts points on
    checked chords. A* may add holds only when explicitly requested.
    """
    from .motion import ARMS, Infeasible, compile_motion, digest
    from .swept import Sweep, paired_clearance

    segments = {a: [] for a in ARMS}
    streams = {a: [] for a in ARMS}
    start = state
    paired = len(goals["left"]) == len(goals["right"])
    for i in range(len(goals["left"]) if paired else 1):
        raw = {}
        for arm in ARMS:
            path = goals[arm][i : i + 1] if paired else goals[arm]
            if not path:
                raw[arm] = [state.q[arm]]
                continue
            xyz, *angles = path[-1]
            cmd = compile_motion(
                ctrl,
                state,
                arm,
                xyz,
                angles,
                vmax=vmax,
                ramp=1,
                settle=0,
                simultaneous=True,
                via=path[:-1],
                **config,
            )
            segments[arm].append(cmd)
            raw[arm] = cmd.path
        ticks = max(map(len, raw.values()))
        for arm in ARMS:
            streams[arm].extend(resample(state.q[arm], raw[arm], ticks))
            state = state.after(arm, raw[arm][-1])
    for arm in ARMS:
        stream = streams[arm]
        stream.append(stream[-1])
        # Resampling at a bend may cut a corner. Check that actual polyline too.
        if goals[arm]:
            sweep = Sweep(
                ctrl, start, arm, config["margin"], config["ignore"], config["scene"], config["tracked"]
            )
            hit = sweep.check(
                stream, config["min_table_mm"], other=False, terminal_contact=config["terminal_contact"]
            )
            if hit:
                raise Infeasible("BLOCKED_PATH", arm=arm, first_conflict=hit, checks=sweep.summary())
    left, right = ([start.q[a], *streams[a]] for a in ARMS)
    timing, order = coordinate(
        left, right, paired_clearance(ctrl, start), min_dual_clear_mm, flexible_timing
    )
    if not order:
        raise Infeasible(
            "DUAL_ARM_COLLISION", timing=timing, min_dual_clear_mm=round(timing["direct_clear_mm"], 2)
        )
    commands = [(left[i], right[j]) for i, j in order]
    report = dict(
        timing=timing,
        min_dual_clear_mm=round(timing["clearance_mm"], 2),
        path_id=digest(commands),
        max_pitch_relax_deg_by_arm={
            a: max((m.adjusted_deg for m in arr), default=0.0) for a, arr in segments.items()
        },
        paths={a: [m.route for m in arr] for a, arr in segments.items()},
        payloads={
            a: (
                "bounded"
                if start.payload.get(a) is not None
                else "unknown"
                if start.held.get(a)
                else "none"
            )
            for a in ARMS
        },
        checks=dict(surfaces=config["scene"], tracks=config["tracked"], table=True, other_arm=True),
    )
    return commands, report


def home(ctrl, state):
    """Paired withdrawal to recorded starting joints. Try direct and elevated routes."""
    from .motion import ARMS, Infeasible, compile_motion, digest, pose
    from .kinematics_gjk import MotionRegime, SAFE_LO, SAFE_HI, flange_R_to_pyr_deg
    from .swept import Sweep, paired_clearance

    speed = MotionRegime.EMPTY_TRANSIT_HOME

    def path_for(arm, rise):
        q = state.q[arm]
        xyz, R = pose(ctrl, arm, q)
        prefix = []
        if rise > xyz[2] + 0.005:
            mid = xyz.copy()
            mid[2] = rise
            lift = compile_motion(
                ctrl,
                state,
                arm,
                mid,
                flange_R_to_pyr_deg(R),
                vmax=speed,
                margin=0.003,
                cartesian=True,
                settle=0,
                simultaneous=True,
            )
            prefix = lift.path
            q = prefix[-1]
        goal = np.clip(ctrl.q0[arm], SAFE_LO, SAFE_HI)
        travel = ctrl.kin.cosine_ramp_trajectory(
            q, goal, max_step_rad=speed, ramp_steps=3, settle_steps=2
        )
        path = prefix + travel
        sweep = Sweep(ctrl, state, arm, 0.004)
        hit = sweep.check(path, -16, other=False)
        if hit:
            raise Infeasible("HOME_PATH_BLOCKED", arm=arm, first_conflict=hit)
        return path

    low = min(pose(ctrl, a, state.q[a])[0][2] for a in ARMS)
    # The joint chord has no guarantee of a vertical departure near a support.
    from .kinematics_gjk import TABLE_Z

    heights = [TABLE_Z + 0.16, TABLE_Z + 0.23, TABLE_Z + 0.30]
    if low >= TABLE_Z + 0.11:
        heights.insert(0, 0.0)
    else:
        heights.append(0.0)
    first = None
    for rise in heights:
        try:
            streams = [path_for(arm, rise) for arm in ARMS]
            n = max(map(len, streams))
            left, right = (
                [state.q[arm], *path, *[path[-1]] * (n - len(path))] for arm, path in zip(ARMS, streams)
            )
            timing, order = coordinate(left, right, paired_clearance(ctrl, state), 3.0, True)
            if not order:
                raise Infeasible("DUAL_ARM_COLLISION", timing=timing)
            commands = [(left[i], right[j]) for i, j in order]
            return commands, dict(path_id=digest(commands), timing=timing, rise_to_m=rise or None)
        except Infeasible as exc:
            if first is None:
                first = exc
    raise first

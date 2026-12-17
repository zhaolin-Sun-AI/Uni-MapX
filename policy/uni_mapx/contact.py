"""Directed contact with a measured tool feature.

Plan from a point in the contact frame, not the wrist centre. The kinematic
stroke and the change seen after unloading are different observations.
"""

from __future__ import annotations

import numpy as np

from . import motion
from .calibration import FINGERTIP_X, PAD_CENTER_X
from .kinematics_gjk import MotionRegime, jaw_gap_mm_to_cmd


def run(
    ctrl,
    arm,
    points,
    angles,
    approach,
    *,
    contact_ref,
    offset,
    grip,
    guard_entry,
    compliant,
    yield_on_load,
    dry_run,
    include_path,
):
    start = ctrl.bridge.step_count
    pts = np.asarray(points, float).reshape(-1, 3)
    if len(pts) < 2 or not np.isfinite(pts).all() or not np.isfinite(approach).all():
        return dict(ok=False, steps=0, reason="INVALID_STROKE")
    if contact_ref not in ("tcp", "fingertip", "tool_tip"):
        return dict(ok=False, steps=0, reason="UNKNOWN_CONTACT_FRAME")
    if contact_ref == "tool_tip" and offset is None:
        return dict(ok=False, steps=0, reason="TOOL_OFFSET_UNMEASURED")
    if offset is not None:
        contact_ref = "tool_tip"
        offset = np.array(offset, float).reshape(3)
    else:
        offset = np.array([FINGERTIP_X - PAD_CENTER_X if contact_ref == "fingertip" else 0, 0, 0])
    if grip is not None and ctrl._holding.get(arm):
        return dict(ok=False, steps=0, reason="GRIPPER_OCCUPIED", suggestion="Set keep_tool_grip=True")
    state, grips = ctrl._planned_grips({arm: None if grip is None else jaw_gap_mm_to_cmd(grip)})
    targets = pts - ctrl.kin.pyr_to_R(*angles) @ offset
    line = dict(cartesian=True, min_table_mm=-15.0, margin=0.003)

    def compile_stroke(s, path):
        return motion.compile_motion(
            ctrl,
            s,
            arm,
            path[-1],
            angles,
            via=[(p, *angles) for p in path[1:-1]],
            vmax=MotionRegime.SPIRAL_CONTACT_DESCENT if yield_on_load else MotionRegime.GUARDED_APPROACH,
            terminal_contact="stroke",
            max_step_m=0.0025 if yield_on_load else 0.012,
            **line,
        )

    def compile_clear(s):
        return motion.compile_motion(
            ctrl,
            s,
            arm,
            targets[-1] + approach,
            angles,
            vmax=MotionRegime.GUARDED_APPROACH,
            terminal_contact="withdraw",
            **line,
        )

    def compile_all(s):
        transit = motion.compile_motion(
            ctrl,
            s,
            arm,
            targets[0] + approach,
            angles,
            vmax=MotionRegime.LOADED_CLOSED_RIGID if s.held.get(arm) else MotionRegime.EMPTY_TRANSIT_HOME,
            route=True,
            settle=0,
        )
        s = s.after(arm, transit.path[-1])
        entry = motion.compile_motion(
            ctrl,
            s,
            arm,
            targets[0],
            angles,
            vmax=MotionRegime.GUARDED_APPROACH,
            terminal_contact=True,
            **line,
        )
        stroke = compile_stroke(s.after(arm, entry.path[-1]), targets)
        clear = compile_clear(s.after(arm, stroke.path[-1]))
        return transit, entry, stroke, clear

    label = "press" if yield_on_load else "push_or_sweep"
    base = dict(
        contact_ref=contact_ref,
        tool_offset_local_m=offset.tolist(),
        commanded_contact_z_m=pts[:, 2].tolist(),
        object_motion_verified=None,
    )
    ctrl._action_log_depth += 1
    try:
        moves = compile_all(state)
        if dry_run:
            return dict(
                base,
                ok=True,
                dry_run=True,
                steps=0,
                estimated_steps=sum(len(m.path) for m in moves) + (4 if grips else 0),
                segments=[m.summary(include_path) for m in moves],
            )
        if grips:
            ctrl._set_grips(grips)
            if ctrl._holding.get(arm):
                return dict(
                    base, ok=False, reason="UNEXPECTED_GRIP", steps=ctrl.bridge.step_count - start
                )
            moves = compile_all(motion.State.observe(ctrl))
        transit, entry, stroke, clear = moves

        def failed(stage, res):
            return dict(base, ok=False, stage=stage, detail=res, steps=ctrl.bridge.step_count - start)

        carry = ctrl._stream_motion(transit, strict=True, guard_slip=True)
        if not carry["ok"]:
            return failed("transit", carry)
        touch = ctrl._stream_motion(entry, guard=guard_entry, guard_slip=True)
        if not touch["ok"] or touch["residual_norm_mm"] > 6.0:
            return failed("entry", touch)
        relief = 0.0
        if touch["stalled"]:
            if compliant:
                relief = max(0.0, touch["tcp_m"][2] - targets[0, 2])
            stroke = compile_stroke(motion.State.observe(ctrl), targets + [0, 0, relief])
        before = ctrl.bridge.step_count
        result = ctrl._stream_motion(
            stroke,
            guard=yield_on_load,
            guard_slip=True,
            yield_on_load=yield_on_load,
            tau=1.7 if yield_on_load else 2.2,
        )
        after = ctrl.bridge.step_count
        if not result["ok"]:
            return failed("stroke", result)
        state = motion.State.observe(ctrl)
        p, R = motion.pose(ctrl, arm, state.q[arm])
        tip = p + R @ offset
        residual = tip - pts[-1]
        ctrl.frame_history.mark_scene_changed(after)
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        for point in pts:
            ctrl.ledger.mark_nearby_possibly_moved(point, radius_m=0.05)
        if result["stalled"] or np.max(abs(state.q[arm] - clear.start)) > 0.012:
            # Unload from the contact actually reached. Never advance to the
            # remaining target just to get back onto the nominal retreat.
            clear = motion.compile_motion(
                ctrl,
                state,
                arm,
                p + approach,
                angles,
                vmax=MotionRegime.GUARDED_APPROACH,
                terminal_contact="withdraw",
                **line,
            )
        withdrawal = ctrl._stream_motion(clear, strict=True, guard_slip=True)
    except motion.Infeasible as exc:
        return dict(base, **exc.receipt, steps_used=ctrl.bridge.step_count - start)
    finally:
        ctrl._action_log_depth -= 1
    error = float(np.linalg.norm(residual))
    complete = error <= 0.006 or bool(yield_on_load and result.get("contact_detected"))
    ctrl._record_metric(
        start,
        f"{label}(arm={arm}, ref={contact_ref})",
        f"Move contact point through {len(pts)} positions",
        f"End error {1000 * error:.2f} mm, stopped={result['stalled']}, cleared={withdrawal['ok']}. Verify object.",
        (residual * 1000).tolist(),
        result["peak_lag_mm"],
        "VERIFY_EFFECT" if complete else "PARTIAL_STROKE",
    )
    changes = [ctrl.check_change(p, start) for p in (pts[0], pts[-1])]
    return dict(
        base,
        ok=complete and withdrawal["ok"],
        steps=ctrl.bridge.step_count - start,
        entry=touch,
        stroke=result,
        withdrawal=withdrawal,
        contact_detected=result.get("contact_detected"),
        waypoints=len(pts),
        ik_skipped_waypoints=0,
        push_steps=after - before,
        stroke_steps=[before, after],
        peak_lag_mm=result["peak_lag_mm"],
        z_contact_shift_mm=round(1000 * relief, 2),
        stroke_completed_fraction=round(max(0.0, 1 - error / max(length, 1e-8)), 3),
        end_xy_short_mm=round(1000 * float(np.linalg.norm(residual[:2])), 2),
        end_tcp=p.round(5).tolist(),
        end_feature_m=tip.round(5).tolist(),
        feature_error_mm=(1000 * residual).round(2).tolist(),
        observed_change=changes,
    )

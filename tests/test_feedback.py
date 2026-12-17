"""Behavior under synthetic contact, changing aperture, and missed observations."""

import numpy as np
import pytest
from uni_mapx.scene_model import Region
from uni_mapx.motion import State
from uni_mapx.swept import paired_clearance
from tests.rig import rig, grid, surfels


def jam_at_height(ctrl, zmin):
    original = ctrl.bridge.step
    blocked = []

    def step(action):
        q = action["left_arm_joint_state"]
        if ctrl.cal.get_tcp_T_world("left", q)[2, 3] < zmin:
            blocked.append(q)
            action = dict(action, left_arm_joint_state=ctrl._read_arm_q(ctrl.latest_obs(), "left"))
        return original(action)

    ctrl.bridge.step = step
    return blocked


def test_press_yields_without_repeating_load():
    with rig() as c:
        args = dict(arm="left", start_xyz=[-0.20, -0.15, 0.875], travel_m=0.055, pitch_down_deg=75)
        dry = c.press(**args, dry_run=True)
        assert dry["ok"] and dry["steps"] == 0 and len(dry["segments"]) == 4
        blocked = jam_at_height(c, 0.856)
        r = c.press(**args)
        assert r["ok"] and r["contact_detected"] and r["object_motion_verified"] is None
        assert r["stroke"]["rechecks"] == 0
        assert 1 <= len(blocked) <= 2
        assert r["stroke"]["samples_sent"] < dry["segments"][2]["estimated_steps"]
        assert c.get_tcp_pose("left")["tcp_m"][2] > 0.88


def test_stroke_complete_preflight_and_tip_height():
    with rig() as c:
        args = dict(
            arm="left",
            start_xyz=[-0.21, -0.16, 0.765],
            end_xyz=[-0.14, -0.16, 0.765],
            pitch_down_deg=75,
            yaw_deg=70,
            contact_ref="tool_tip",
            tool_offset_local_m=[0.058, 0, 0],
            keep_tool_grip=True,
        )
        bad = c.push_or_sweep(**dict(args, end_xyz=[1.3, -0.14, 0.765]))
        assert not bad["ok"] and not c.bridge.actions
        dry = c.push_or_sweep(**args, dry_run=True)
        assert dry["ok"] and not c.bridge.actions
        res = c.push_or_sweep(**args)
        assert res["ok"] and res["object_motion_verified"] is None
        assert abs(res["end_feature_m"][2] - 0.765) < 0.0001
        assert res["stroke"]["path_id"] == dry["segments"][2]["path_id"]
        assert "observed_change" in res


@pytest.mark.parametrize("skill", ["pick", "place"])
def test_obstacle_contact_cannot_trigger_late_grip_change(skill):
    with rig() as c:
        if skill == "place":
            c.close_gripper("left")
        gap = c._latched_grip["left"]
        blocked = jam_at_height(c, 0.834)
        res = getattr(c, skill)("left", [-0.19, -0.16, 0.8], pitch_down_deg=74)
        assert blocked and not res["ok"] and res["reason"].startswith("EARLY_CONTACT_NO_")
        assert c._latched_grip["left"] == gap


def test_pinch_does_not_delete_wall():
    with rig() as c:
        point = np.array([-0.20, -0.16, 0.8])
        wall = grid([-0.18, -0.17, 0.79], [-0.175, -0.15, 0.81])
        pinch = grid([-0.204, -0.164, 0.795], [-0.196, -0.156, 0.805])
        surfels(c, np.vstack([wall, pinch]))
        T = np.eye(4)
        T[:3, 3] = point
        T[:3, :3] = c.kin.pyr_to_R(90, 90, 0)
        c.scene_model.invalidate(Region.grasp(T, 20), step=1)
        kept = c.scene_model.export_arrays()[0]
        assert len(kept) == len(wall) and kept[:, 0].min() > -0.19


def test_payload_participates_in_dual_scheduling():
    with rig() as c:
        state = State.observe(c)
        left, right = state.q.values()
        T = c.cal.get_tcp_T_world("left", left)
        target = c.cal.get_tcp_T_world("right", right)[:3, 3]
        uniform = grid(target - 0.04, target + 0.04, 0.02)
        carried = state.grip("left", 32.0, "object", (uniform - T[:3, 3]) @ T[:3, :3])
        assert paired_clearance(c, state)(left, right) > 50
        # 80 mm fits between 88.82 mm open jaws, with 4.41 mm on each side.
        assert paired_clearance(c, carried)(left, right) == pytest.approx(4.41, abs=0.1)
        closed = carried.grip("right", 40.0)
        assert paired_clearance(c, closed)(left, right) < 1


def test_pair_preview_matches_execution():
    with rig() as c:
        kw = dict(
            left_target=([-0.19, -0.14, 0.875], 73, 83, 0),
            right_target=([0.18, -0.15, 0.89], 71, 97, 0),
            include_path=True,
        )
        p = c.bimanual_move(**kw, dry_run=True)
        assert p["ok"] and c.bridge.step_count == 0
        r = c.bimanual_move(**kw)
        assert r["ok"] and p["path_id"] == r["path_id"]
        assert c.bridge.step_count == p["estimated_steps"]
        for i, side in enumerate(("left", "right")):
            actual = [a[side + "_arm_joint_state"] for a in c.bridge.actions]
            np.testing.assert_allclose(actual, p["joint_path"][:, i, :], atol=2e-7)


def test_follow_preflight_does_not_close_on_failure():
    with rig() as c:
        r = c.follow_path("left", [[0.1, -0.12, 0.95], [1.7, -0.3, 0.84]], gripper="close")
        assert not r["ok"] and not c.bridge.actions and c._latched_grip["left"] == 1.0


def test_first_segment_is_checked_and_interpolated():
    with rig() as c:
        assert c.move_to("left", [-0.23, -0.15, 0.86], 70, 70)["ok"]
        kw = dict(arm="left", waypoints=[([-0.035, -0.16, 0.86], 70, 70, 0)], cartesian=True)
        p = c.follow_path(**kw, dry_run=True)
        assert p["ok"] and p["path"]["max_chord_error_mm"] < 0.1
        surfels(c, grid([-0.12, -0.19, 0.79], [-0.11, -0.12, 0.92]))
        n = c.bridge.step_count
        r = c.follow_path(**kw)
        assert not r["ok"] and r["reason"] == "BLOCKED_PATH" and c.bridge.step_count == n

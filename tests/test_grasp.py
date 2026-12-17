"""Contracts for solid grasp preview, stale geometry and relative progress."""

from contextlib import closing

import numpy as np
import pytest

from tests.rig import rig, surfels, grid
from uni_mapx.grasp import progress
from uni_mapx.notebook import EpisodeSandbox


def box(c, extent=(0.08, 0.012, 0.04), offset=(0, 0, 0)):
    t = c.cal.get_tcp_T_world("left", c._read_arm_q(c.latest_obs(), "left"))
    xyz = (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * extent + offset
    return xyz @ t[:3, :3].T + t[:3, 3]


def test_direction_inverse_uses_hand_frame_and_sign():
    with rig() as c:
        assert c.move_to("left", [-0.18, -0.15, 0.9], 48, 65, 90)["ok"]
        end = [82, 125, 0]
        tcp = c.cal.get_tcp_T_world("left", c._read_arm_q(c.latest_obs(), "left"))
        direction = tcp[:3, :3] @ c.kin.pyr_to_R(*end).T @ [0.0, 0.0, 1.0]
        start = c.bridge.step_count
        kw = dict(arm="left", points=box(c), final_pyr=end)
        good = c.grasp(**kw, direction=direction, dry_run=True)
        assert good["ok"] and good["orientation"]["angle_error_deg"] < 0.01
        assert good["pad"]["opposed_patch_fraction"] == 1
        bad = c.grasp(**kw, direction=-direction)
        assert bad["reason"] == "WRONG_TERMINAL_DIRECTION"
        assert bad["orientation"]["reversed"] and c.bridge.step_count == start


def test_grasp_preview_preopen_coverage_and_sweep():
    with rig() as c:
        assert c.move_to("left", [-0.18, -0.15, 0.94], 70, 90)["ok"]
        p = box(c)
        args = dict(skill="grasp", arm="left", points=p)
        change = dict(skill="open_gripper", arm="left", target_gap_mm=33)
        start = c.bridge.step_count
        plan = c.plan(
            [
                change,
                args,
                dict(
                    skill="move_to",
                    arm="left",
                    target_xyz=[-0.175, -0.13, 0.944],
                    pitch_down_deg=70,
                ),
            ],
            show=True,
        )
        assert plan["ok"], plan
        assert plan["stages"][1]["opening_mm"] == 33
        assert plan["stages"][1]["after"]["left"]["shape_known"]
        assert plan["stages"][2]["checks"]["payload"] == "bounded"
        bad = c.plan([{**change, "target_gap_mm": 8}, args])
        assert bad["reason"] == "OPENING_TOO_SMALL"
        assert not c.grasp("left", box(c, offset=(0.039, 0, 0)), dry_run=True)["ok"]
        assert (
            c.grasp("left", p[:3], dry_run=True)["reason"]
            == "NEED_FINITE_SOLID_VERTICES"
        )
        t = c.cal.get_tcp_T_world("left", c._read_arm_q(c.latest_obs(), "left"))
        wall = (
            grid([-0.003, 0.021, -0.003], [0.003, 0.026, 0.003], 0.002) @ t[:3, :3].T
            + t[:3, 3]
        )
        surfels(c, wall)
        blocked = c.grasp("left", p, dry_run=True)
        assert blocked["reason"] == "FINGER_SWEEP_SURFACE"
        assert c.bridge.step_count == start


def test_grasp_ramp_without_capture_does_not_lift():
    with rig() as c:
        assert c.move_to("left", [-0.18, -0.15, 0.9], 70, 90)["ok"]
        p = box(c)
        z = c.get_tcp_pose("left")["tcp_m"][2]
        start = c.bridge.step_count
        plan = c.plan(
            [
                dict(skill="grasp", arm="left", points=p),
                dict(
                    skill="move_to",
                    arm="left",
                    target_xyz=[-0.18, -0.15, 0.96],
                    pitch_down_deg=70,
                ),
            ]
        )
        assert plan["ok"]
        res = c.execute_plan(plan)
        assert not res["ok"] and res["reason"] == "NO_MEASURED_GRIP"
        gap = [a["left_ee_joint_state"][0] for a in c.bridge.actions[start:]]
        assert np.max(np.diff(gap)) <= 0 and len(set(gap)) >= 4
        assert c.get_tcp_pose("left")["tcp_m"][2] == z


def test_shift_removes_old_tip_and_requires_measurement_for_guard():
    with rig() as c:
        c.move_to("left", [-0.2, -0.16, 0.94], 70, 90)
        c._holding["left"] = "object"
        p = box(c)
        assert c.bind_payload("left", p)["ok"]
        start = c.bridge.step_count
        c._note_in_hand_shift("left", 5)
        assert not c.held_object("left")["ok"]
        assert "tip_world_m" not in c.held_object("left")
        assert "lowest point" not in c.robot_state_summary()
        assert not c.bind_payload("left", p, observed_step=start - 1)["ok"]
        kw = dict(
            arm="left",
            target_xyz=[-0.2, -0.16, 0.913],
            pitch_down_deg=70,
            guard_contact=True,
        )
        assert c.move_to(**kw)["reason"] == "REMEASURE_SHIFTED_PAYLOAD"
        assert (
            c.place("left", [-0.2, -0.16, 0.9])["reason"] == "REMEASURE_SHIFTED_PAYLOAD"
        )
        assert c.bridge.step_count == start
        assert c.bind_payload("left", p + [0.002, 0, 0], observed_step=start)["ok"]
        assert c.move_to(**kw, dry_run=True)["ok"]
        assert "lowest point" in c.robot_state_summary()
        assert "moved between" not in c.robot_state_summary()


def test_pose_fit_signed_endpoints_and_narrowing():
    with rig() as c:
        slot = np.array([[-0.045, 0.0, 0.85], [0.045, 0.0, 0.85]])
        edge = slot + [[0, 0.002, 0.01], [0, -0.002, 0.012]]
        a = c.fit_check(edge, slot, 20.0, 12.0, sigma_mm=1)
        assert a["horizontal_fit"] and a["tilt_mm"] == 2
        b = c.fit_check(edge, slot, [20.0, 15.0], 12.0, sigma_mm=1)
        assert not b["horizontal_fit"] and b["clearance_mm"][1] < 0
        assert b["center_correction_m"] == [0, 0, 0]
        with pytest.raises(ValueError):
            c.fit_check(edge, slot, 20.0, 12.0, axis=[1, 0, 0])


def test_relative_motion_includes_rotation_and_independent_progress():
    x = np.eye(4)
    y = np.eye(4)
    y[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    y[:3, 3] = [0.0, 0.0, -0.022]
    a = np.array([[0.01, 0, 0.83], [0.01, 0.03, 0.84]])
    b = a @ y[:3, :3].T + y[:3, 3]
    assert progress(x, y, a, b, [0, 0, -1], 1)["rigid_follow"] == "consistent"
    assert progress(x, y, a, a, [0, 0, -1], 1)["rigid_follow"] == "inconsistent"
    assert progress(x, x, a, a, [0, 0, -1], 1)["rigid_follow"] == "unresolved"


def test_native_grasp_preview_does_not_close():
    with rig() as c, closing(EpisodeSandbox(c)) as shell:
        c.move_to("left", [-0.18, -0.15, 0.9], 70, 90)
        start = c.bridge.step_count
        with shell.decision():
            r = shell.probe(
                "skill",
                dict(name="grasp", kwargs=dict(arm="left", points=box(c).tolist())),
            )
            assert (
                not r["isError"] and "opposed_patch_fraction" in r["content"][0]["text"]
            )
        assert c.bridge.step_count == start


def test_reference_transfer_uses_common_instant_and_preserves_sign():
    from uni_mapx.demo_distiller import _handoff_direction
    from uni_mapx.kinematics_gjk import axis_angle_to_R

    t = np.zeros((8, 3))
    r = np.repeat(np.eye(3)[None], 8, axis=0)
    left = r.copy()
    left[2] = axis_angle_to_R([0, 0, 1], 90)
    left[3] = axis_angle_to_R([0, 0, 1], -90)
    right = r.copy()
    right[6] = axis_angle_to_R([1, 0, 0], 90)
    kin = {
        "left": dict(tcp=t, rot=left),
        "right": dict(tcp=t + [0, 0.065, 0], rot=right),
    }
    events = [(0, "left", 0, 3, 8, None), (2, "right", 1, 6, 13, None)]
    hint = _handoff_direction(kin, events, 0)
    assert hint["receiver_above_donor_cos"] == 1.0
    assert hint["up_from_first_grasp"] == pytest.approx([1, 0, 0])
    kin["right"]["tcp"] = t + [0.32, 0, 0]
    assert _handoff_direction(kin, events, 0) is None

"""Unit contracts. The encoder echoes commands and never supplies simulator state."""

from contextlib import closing

import numpy as np
import pytest

from uni_mapx.motion import State
from uni_mapx.notebook import EpisodeSandbox
from uni_mapx.primitives import ActionStepBridge
from uni_mapx.swept import Sweep, snapshot
from tests.rig import rig, grid, surfels


def test_native_capabilities():
    with rig() as c, closing(EpisodeSandbox(c)) as shell:
        with pytest.raises(PermissionError):
            shell.probe("python", dict(code="1"))
        with shell.decision():
            a = shell.probe("skill", dict(name="get_tcp_pose", kwargs={"arm": "left"}))
            assert not a["isError"] and "88.82" in a["content"][0]["text"]
            b = shell.probe(
                "python", dict(code="width=_result['jaw_mm']\nctrl.show_image(ctrl.get_rgb('head'))")
            )
            assert b["content"][-1]["type"] == "image" and not c.pending_images
            for code in [
                "ctrl.open_gripper('left')",
                "ctrl.bridge.step({})",
                "ctrl.move_to('left', [0,0,1], dry_run=False)",
                "ctrl.finish(dry_run=False)",
                "ctrl.set_plan(['ignored'])",
                "open('skills/INDEX.md','w')",
                "open('/home/host-state')",
                "ctrl.cal.calibrate_from_step0({})",
            ]:
                assert shell.probe("python", dict(code=code))["isError"], code
            ok = shell.probe("python", dict(code="ctrl.move_to('left',[-.15,-.16,.94])"))
            assert not ok["isError"] and "dry_run" in ok["content"][0]["text"]
        assert c.bridge.step_count == 0 and len(c.ledger.history) == 0
        with shell.decision():
            assert "177.64" in shell.probe("python", dict(code="width*2"))["content"][0]["text"]
        ok, r = shell.execute("assert width>88\nctrl.open_gripper('left',target_gap_mm=40)")
        assert ok and c.bridge.step_count == 4 and "40.0" in r


def test_bridge_cannot_queue_in_probe():
    b = ActionStepBridge({})
    b.query_only = True
    with pytest.raises(PermissionError):
        b.step({}, timeout_s=0.01)
    assert not b.has_pending_action()


def test_live_precondition_and_hypothetical_failure_are_different():
    with rig() as c, closing(EpisodeSandbox(c)) as shell:
        ok, out = shell.execute("print(ctrl.move_to('left',[3.,0.,.9]))\nctrl.close_gripper('left')")
        assert "CODE BLOCK STOPPED" in out and not c.bridge.actions
        ok, out = shell.execute(
            "print(ctrl.move_to('left',[3.,0.,.9],dry_run=True))\nctrl.close_gripper('left')"
        )
        assert ok and c.bridge.step_count > 0


def test_virtual_follow_and_estimated_grip():
    with rig() as c:
        actions = [
            dict(skill="move_to", arm="left", target_xyz=[-0.23, -0.16, 0.89], pitch_down_deg=74),
            dict(skill="follow_path", arm="left", waypoints=[([-0.18, -0.16, 0.89], 74, 90, 0)]),
        ]
        p = c.plan(actions)
        assert p["ok"] and p["stages"][-1]["after"]["left"]["tcp_m"] == pytest.approx(
            [-0.18, -0.16, 0.89], abs=0.0001
        )
        assert not c.bridge.actions
        assert c.execute_plan(p)["ok"]


def test_no_geometry_has_unknown_clearance():
    with rig() as c:
        assert c.check_obstacle_clearance("left")["min_clear_mm"] is None
        tcp = np.array(c.get_tcp_pose("left")["tcp_m"])
        surfels(c, grid(tcp - 0.055, tcp + 0.055, 0.006))
        result = c.check_obstacle_clearance("left")
        assert result["min_clear_mm"] <= 0 and result["closest_obj_id"] == "surfel"


def test_image_and_solver_memory_and_worker_restart():
    with rig() as c, closing(EpisodeSandbox(c)) as shell, shell.decision():
        for _ in range(3):
            res = shell.probe(
                "python",
                dict(
                    code="""
im=cv2.resize(ctrl.get_rgb(), (1280,960))
from scipy.spatial import cKDTree
assert cv2.getNumThreads() == 1
ctrl.show_image(im)
"""
                ),
            )
            assert not res["isError"] and res["content"][-1]["type"] == "image"
        error = shell.probe("python", dict(code="import os; os._exit(1)"))
        assert error["isError"] and "restarted" in error["content"][0]["text"]
        assert not shell.probe("python", dict(code="ctrl.get_tcp_pose('left')"))["isError"]
        assert c.bridge.step_count == 0


def test_history_honest():
    class Perception:
        def stereo_locate(self, **kw):
            assert kw["ref"]["step"] == 0
            return {"objects": [{"center_m": [0, 0, 0.8]}]}

    with rig(perception=Perception()) as c:
        # Evaluate a focus that becomes blocked by the moving arm.
        target = [-0.20, -0.18, 0.82]
        assert c.move_to("left", [-0.20, -0.18, 0.89], 75)["ok"]
        now = c.bridge.step_count
        views = c.views(target, cam="head")
        assert views[0]["step"] < now and views[0]["center_visible"]
        prior = c.locate("shape", cam="head", step=0, annotate=False)
        assert prior["historical"] and prior["measured_step"] == 0
        assert not c.ledger.objects
        assert c.bridge.step_count == now
        with pytest.raises(ValueError):
            c.load_crop(now + 1, "head", [1, 2, 3, 4])
        assert not np.allclose(c.camera("left", step=0)["T_world_cv"], c.camera("left")["T_world_cv"])


def test_plan_chains_and_does_not_move():
    with rig() as c:
        actions = [
            dict(
                skill="pick",
                arm="left",
                target_xyz=[-0.2, -0.16, 0.78],
                yaw_deg=75,
                pitch_down_deg=80,
                pre_open_gap_mm=45,
                expected_gap_mm=24,
            ),
            dict(
                skill="place", arm="left", target_xyz=[-0.13, -0.19, 0.82], yaw_deg=80, pitch_down_deg=73
            ),
        ]
        res = c.plan(actions, include_paths=True)
        assert res["ok"] and c.bridge.step_count == 0 and not c.ledger.history
        grab, place = res["stages"]
        assert grab["after"]["left"]["held"] and grab["after"]["left"]["gap_mm"] == 24
        assert place["after"]["left"]["held"] is None
        assert res["estimated_steps"] == sum(x["estimated_steps"] for x in res["stages"])
        assert np.linalg.norm(np.array(res["final"]["left"]["tcp_m"]) - [-0.13, -0.19, 0.91]) < 0.0001
        assert (
            c.plan(actions + [dict(skill="move_to", arm="left", target_xyz=[2, 0, 1])])["failed_index"]
            == 2
        )
        assert c.bridge.step_count == 0 and not any(c._holding.values())
        c.open_gripper("left")
        assert c.execute_plan(res)["reason"] == "STALE_OR_BLOCKED_PLAN"


def test_release_false_holds_pose():
    with rig() as c:
        p = dict(arm="left", target_xyz=[-0.2, -0.16, 0.8], pitch_down_deg=78, yaw_deg=82, release=False)
        d = c.place(**p, dry_run=True)
        assert d["ok"] and d["phase_steps"]["retreat"] == 0
        r = c.place(**p)
        assert r["ok"] and not r["release_commanded"] and r["retract"] is None
        np.testing.assert_allclose(c.get_tcp_pose("left")["tcp_m"], p["target_xyz"], atol=0.0005)


def test_exact_stream_and_curvature():
    with rig() as c:
        r = c.move_to("left", [-0.23, -0.15, 0.86], 70, 70)
        assert r["ok"]
        args = dict(
            arm="left", target_xyz=[-0.035, -0.16, 0.86], pitch_down_deg=70, yaw_deg=70, include_path=True
        )
        chord = c.move_to(**args, dry_run=True, cartesian=False)
        straight = c.move_to(**args, dry_run=True, cartesian=True)
        assert straight["ok"] and chord["ok"]
        assert straight["path"]["max_chord_error_mm"] <= 0.35
        assert chord["path"]["max_chord_error_mm"] > 2
        start = c.bridge.step_count
        r = c.move_to(**args, cartesian=True)
        assert r["path_id"] == straight["path_id"]
        ticks = np.array([a["left_arm_joint_state"] for a in c.bridge.actions[start:]])
        np.testing.assert_allclose(ticks, straight["joint_path"], atol=2e-7)


def test_route_rejection_and_local_exemptions():
    with rig() as c:
        assert c.move_to("left", [-0.20, -0.1, 0.85], 60, 90)["ok"]
        goal = dict(arm="left", target_xyz=[0.06, -0.10, 0.85], pitch_down_deg=60, yaw_deg=90)
        surfels(c, grid([-0.075, -0.24, 0.78], [-0.065, 0.06, 0.905]))
        direct = c.move_to(**goal, route_over_scene=False, dry_run=True, include_path=True)
        assert direct["ok"]
        checker = Sweep(c, State.observe(c), "left", 0.008)
        assert checker.check(direct["joint_path"], -12)["kind"] == "surfel"
        d = c.move_to(**goal, dry_run=True, include_path=True)
        assert d["ok"] and d["scene_route"]["routed_over"]
        assert checker.check(d["joint_path"], -12) is None
        n = c.bridge.step_count
        r = c.move_to(**goal)
        assert r["path_id"] == d["path_id"] and c.bridge.step_count - n == d["estimated_steps"]
        wall = grid([-0.075, -0.30, 0.78], [-0.065, 0.20, 1.21])
        surfels(c, wall)
        before = c.bridge.step_count
        failed = c.move_to("left", [-0.2, -0.1, 0.85], 60, 90)
        assert not failed["ok"] and failed["reason"] == "BLOCKED_PATH"
        assert c.bridge.step_count == before


def test_thin_supported_surfaces_and_unknowns():
    with rig() as c:
        line = grid([-0.2, -0.1, 0.86], [-0.11, -0.1, 0.86], 0.002)
        surfels(c, np.vstack([line, [0.12, 0.1, 1.0]]))
        scene = snapshot(c)
        assert len(scene.xyz) > 10
        assert np.all(scene.xyz[:, 0] < 0)
        h = c.scene_model.height_field()
        assert h["cells_with_data"] > 10 and np.isnan(h["H"]).any()
        assert np.isclose(np.nanmax(h["H"]), 0.86)
        assert (h["last_step"][np.isnan(h["H"])] == -1).all()
        surfels(c, np.array([[0.1, 0.1, 0.91]]))
        assert not len(snapshot(c).xyz)


def test_insert_preserves_pitch_standoff():
    with rig() as c:
        kw = dict(
            arm="left",
            target_xyz=[-0.20, -0.16, 0.85],
            yaw_deg=75,
            pitch_down_deg=102,
            pre_standoff_m=0.007,
            insert_depth_m=0.027,
            release_after=False,
            probe_mobility=False,
        )
        r = c.insert(**kw, dry_run=True)
        assert r["ok"] and r["pre_standoff_m"] == 0.007 and r["advance"]["used_pitch_deg"] == 102
        assert c.bridge.step_count == 0
        r = c.insert(**kw)
        assert r["ok"] and r["seated"] and r["object_depth_verified"] is None
        assert abs(r["axial_progress_mm"] - 27) < 0.5 and not r["released"]


def test_malformed_motion_rejected_before_actuation():
    with rig() as c:
        for x in [3.0, np.nan]:
            assert not c.move_to("left", [x, 0.1, 0.8])["ok"]
        assert not c.insert("left", [0, 0, 0.8], axis_dir=[0, 0, 0])["ok"]
        assert not c.push_or_sweep("right", [0.2, -0.2, 0.8], [0.1, -0.2, 0.8], contact_ref="tool_tip")[
            "ok"
        ]
        assert not c.bridge.actions

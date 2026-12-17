"""Verification of dated sensor queries, plan display and contact observations."""

from contextlib import closing
import numpy as np
import cv2
import pytest

from tests.rig import rig, grid, surfels
from uni_mapx.demo_distiller import _contact_overview
from uni_mapx.api_reference import ACTIONS, QUERIES, PLAN_EDITS
from uni_mapx.notebook import EpisodeSandbox
from uni_mapx.perception_service import pack_mask
from uni_mapx.evidence import height_at_xy


def test_multiple_saved_observations_and_relations():
    with rig() as c:
        assert c.move_to("left", [-0.21, -0.13, 0.98], 60, 79)["ok"]
        q = c.get_tcp_pose("left")
        T = c.cal.get_tcp_T_world("left", q["q"])
        center = T[:3, 3] + T[:3, 0] * 0.04
        t = c.bridge.step_count
        features = {}
        for i, delta in enumerate([0, 0.01]):
            point = center + [0, 0, delta]
            features[str(i)] = [
                (t, cam, *c.cal.project_world_to_pixel(point, cam)[:2])
                for cam in ("cam_head", "cam_left_wrist")
            ]
            o, d = c.cal.pixel_ray_world(*features[str(i)][0][2:], "cam_head")
            est = height_at_xy(o, d, point[:2])
            assert est["z_m"] == pytest.approx(point[2], abs=0.0001)
        result = c.triangulate_feature(features)
        assert result["ok"] and result["height_span_mm"] == pytest.approx(10.0, abs=0.02)
        assert c.bridge.step_count == t


def test_history_mask_and_ranked_fallback():
    class Vision:
        def segment(self, **kw):
            assert "step_0000" in kw["image_path"]
            mask = np.zeros((480, 640), bool)
            mask[123:145, 256:287] = 1
            return {"masks": [dict(bits=pack_mask(mask))]}

    with rig(perception=Vision()) as c:
        c.open_gripper("left")
        m = c.get_mask("shape", step=0)
        assert m.sum() == 22 * 31 and not c._mask_store
        with pytest.raises(ValueError):
            c.get_mask("shape", step=10)
        # The head snapshot misses. A second live camera sees the target.
        calls = []
        original = c.locate

        def locate(prompt, **kwargs):
            calls.append(kwargs["cam"])
            return dict(count=int(len(calls) == 2), cam=calls[-1])

        c.locate = locate
        result = original("shape", cam="auto", step=c.bridge.step_count)
        assert result["count"] == 1 and len(set(calls)) == 2
        assert result["view"]["cam"] == calls[-1]


def test_demo_rotation_sign():
    with rig() as c:
        R = c.kin.axis_angle_to_R([1, 0, 0], 90)
        event = dict(kind="CLOSE", frame=1, settled_gap_mm=20.0)
        kin = {
            "right": dict(
                events=[event],
                tcp=np.array([[0.2, 0, 0.9], [0.0, 0, 0.8], [0.0, 0, 0.9]]),
                rot=np.array([np.eye(3), np.eye(3), R]),
            )
        }
        info = []
        board = _contact_overview(kin, c.cal, lambda *args: c.get_rgb(), rotations=info)
        assert board.shape == (329, 768, 3)
        np.testing.assert_allclose(info[0]["up_at_release_from"], [0.0, 1.0, 0.0], atol=1e-6)
        assert all("tcp" not in k for k in info[0])


def test_visual_uncovering_checked_by_both_arms():
    with rig() as c:
        arm = "left"
        c._latched_grip[arm] = 0.0
        watch = c._pad_model(arm, c.latest_obs())
        mask = watch.distal
        for k in range(4):
            im = c.latest_obs()["vision"]["cam_left_wrist"]["color"]
            im[mask] = [15, 22, 40]
            c._send_step(np.zeros(6), 0.0, np.zeros(6), 1.0)
        assert watch.ref_step
        im[mask] = 128
        r = c.bimanual_move(left_target=([-0.2, -0.16, 0.94], 64, 90, 0))
        assert not r["ok"] and r["reason"] == "CHECK_PINCH"
        assert r["steps"] == 2 and "left" in r["pads_uncovered"]
        assert c.pinch_evidence(arm)["capture_verified"] is None


def test_dry_home_contract():
    with rig() as c, closing(EpisodeSandbox(c)) as shell:
        assert c.move_to("left", [-0.18, -0.16, 0.82], 69, 73)["ok"]
        step = c.bridge.step_count
        p = c.finish(dry_run=True, include_path=True)
        assert p["ok"] and p["estimated_steps"] > 0
        with shell.decision():
            probe = shell.probe("python", dict(code="ctrl.finish(mode='open_only')"))
            assert not probe["isError"] and "'dry_run': True" in probe["content"][0]["text"]
        assert c.bridge.step_count == step and c.ledger.declared_terminal_mode is None
        actual = c.finish()
        assert actual["ok"] and actual["steps_used"] == p["estimated_steps"]
        assert p["path_id"] == actual["path_id"] and max(actual["max_q_err_rad"].values()) < 0.02


def test_plan_plot_and_changed_path():
    with rig() as c:
        item = dict(skill="move_to", arm="left", target_xyz=[-0.20, -0.16, 0.89])
        p = c.plan([item], show=True)
        assert p["ok"] and cv2.imread(c.pending_images[-1]).shape == (516, 1280, 3)
        p["actions"][0]["target_xyz"] = [-0.21, -0.16, 0.89]
        assert c.execute_plan(p)["reason"] == "PATH_CHANGED"
        assert not c.bridge.actions


def test_hold_geometry_and_separation():
    with rig() as c:
        arm = "left"
        assert c.move_to(arm, [-0.2, -0.11, 0.93], 80, 90)["ok"]
        points = grid([0, -0.012, -0.02], [0.1, 0.012, 0.02], 0.01)
        assert not c.bind_payload(arm, points, frame="tcp")["ok"]
        c._holding[arm] = "object"
        assert c.bind_payload(arm, points, frame="tcp")["ok"]
        surfels(c, grid([-0.13, -0.2, 0.78], [-0.095, 0.03, 0.86]))
        kw = dict(
            arm=arm,
            target_xyz=[-0.05, -0.11, 0.93],
            pitch_down_deg=80,
            yaw_deg=90,
            dry_run=True,
            cartesian=True,
        )
        blocked = c.move_to(**kw)
        assert not blocked["ok"] and blocked["first_conflict"]["link"] == "payload"
        c._note_in_hand_shift(arm, 9.0)
        ok = c.move_to(**kw)
        assert ok["ok"] and ok["checks"]["payload"] == "unknown"


def test_help_matches_exposed_calls():
    with rig() as c:
        for name in QUERIES | ACTIONS | PLAN_EDITS:
            assert name in c.help(name) and not c.help(name).startswith("Unknown")
        assert "body_secondary_init" in c.help("solve_pick_and_orient")
        assert "ctrl.bridge" not in c.help()
        assert c.help("ledger.wipe").startswith("Unknown")

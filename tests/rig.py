"""Synthetic observations and a deterministic encoder echo for contract tests."""

from contextlib import contextmanager
import numpy as np

from uni_mapx.calibration import Step0Calibrator
from uni_mapx.kinematics_gjk import ModeAKinematicsEngine
from uni_mapx.ledger_workspace import EpisodeWorkspaceLedger
from uni_mapx.primitives import ActionStepBridge, XingHanController


class Echo(ActionStepBridge):
    def __init__(self, obs):
        super().__init__(obs)
        self.actions = []

    def step(self, action, **kwargs):
        assert not self.query_only
        self.actions.append(action)
        self.update_obs(dict(self._obs, state=dict(self._obs["state"], **action)))
        return self.latest_obs()


@contextmanager
def rig(images=None, perception=None):
    obs = dict(state={}, vision={})
    for arm in ("left", "right"):
        obs["state"][arm + "_arm_joint_state"] = np.zeros(6)
        obs["state"][arm + "_ee_joint_state"] = np.ones(1)
    for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        img = images[cam] if images else np.full((480, 640, 3), 128, dtype=np.uint8)
        obs["vision"][cam] = {"color": img}
    ledger = EpisodeWorkspaceLedger()
    ledger.init_task("Inspect the scene", "Inspect the scene")
    cal = Step0Calibrator()
    cal.calibrate_from_step0(obs)
    try:
        ctrl = XingHanController(Echo(obs), cal, ModeAKinematicsEngine(cal), perception, ledger)
        ctrl._record_obs(obs, save_disk=True)
        yield ctrl
    finally:
        ledger.wipe()


def surfels(ctrl, points, counts=None, steps=None, sigma=None):
    """Inject a measured or synthetic surface for offline geometry tests."""
    model = ctrl.scene_model
    xyz = np.asarray(points, float)
    model.clear()
    keys, i = np.unique(model._pack_keys(xyz), return_index=True)
    model._keys = keys
    n = len(keys)
    model._w_sum = (
        np.ones(n) if sigma is None else 1.0 / np.maximum(0.01, np.asarray(sigma, float)[i] ** 2 - 1.0)
    )
    model._pos_wsum = xyz[i] * model._w_sum[:, None]
    model._rgb_wsum = np.ones((n, 3)) * 127 * model._w_sum[:, None]
    model._view_bits = np.full(n, 3, dtype=np.uint16)
    model._last_step = np.zeros(n, dtype=np.int32) if steps is None else steps[i]
    model._n_obs = np.full(n, 2, dtype=np.uint16) if counts is None else counts[i]
    model._at_rest = np.ones(n, dtype=bool)
    model.frames_fused += 1
    ctrl._swept_cache = None


def grid(lo, hi, step=0.004):
    return np.stack(
        np.meshgrid(*(np.arange(x, y + 1e-9, step) for x, y in zip(lo, hi)), indexing="ij"), axis=-1
    ).reshape(-1, 3)

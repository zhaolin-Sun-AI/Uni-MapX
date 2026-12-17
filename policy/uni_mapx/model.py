"""XPolicyLab model adapter: wires the benchmark's observation/action interface to the episode agent.

Uses only the public observation dictionary (camera images, joint states, instruction) and returns
joint-space actions; a new workspace and agent are created at every `reset()`.
"""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import ExitStack
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_batch_size, get_robot_action_dim_info

from .calibration import Step0Calibrator, find_robot_asset_dir
from .demo_distiller import distill_episode_demo_summary, extract_demo_keyframe_sheet
from .kinematics_gjk import ModeAKinematicsEngine
from .ledger_workspace import EpisodeWorkspaceLedger
from .perception_service import PerceptionClient
from .primitives import ActionStepBridge, XingHanController
from .repl_agent import ReplEpisodeAgent


class Model(ModelTemplate):
    """Standard XPolicyLab Model serving Uni-MapX over WebSocket with bounded poll_action keepalive."""

    def __init__(self, model_cfg: Dict[str, Any]):
        self.model_cfg = dict(model_cfg)
        env_cfg_type = self.model_cfg.get("env_cfg_type") or "arx_x5"
        action_type = self.model_cfg.get("action_type") or "joint"
        if env_cfg_type != "arx_x5" or action_type != "joint":
            raise ValueError(f"Uni-MapX supports arx_x5 / joint, got {env_cfg_type} / {action_type}")

        self.dims = get_robot_action_dim_info(env_cfg_type)
        self.batch_size = get_batch_size(env_cfg_type)
        self.debug = os.environ.get("EVAL_ENV_TYPE") == "debug"

        # 2:1 perception shard routing (env_idx // 2 -> base_port + shard)
        gpu_id = int(self.model_cfg.get("gpu_id") or os.environ.get("XINGHAN_ENV_IDX", "0"))
        base_port = int(os.environ.get("XINGHAN_PERCEPTION_BASE_PORT", self.model_cfg.get("perception_base_port", 19100)))
        num_shards = int(os.environ.get("XINGHAN_PERCEPTION_SHARDS", self.model_cfg.get("perception_num_shards", 4)))
        shard_idx = (gpu_id // 2) % max(1, num_shards)
        perc_host = os.environ.get("XINGHAN_PERCEPTION_HOST", self.model_cfg.get("perception_host", "127.0.0.1"))
        self.perception_url = os.environ.get("XINGHAN_PERCEPTION_URL", f"http://{perc_host}:{base_port + shard_idx}")

        self.gateway_url = os.environ.get(
            "XINGHAN_PLANNER_GATEWAY_URL",
            self.model_cfg.get("planner_gateway_url", "http://127.0.0.1:18933"),
        )
        self.planner_model = os.environ.get(
            "XINGHAN_PLANNER_MODEL",
            self.model_cfg.get("planner_model", "gpt-6.3-astra"),
        )
        self.poll_interval_s = float(os.environ.get("XINGHAN_POLL_SECONDS", self.model_cfg.get("poll_interval_s", 35.0)))
        self.max_repl_turns = int(os.environ.get("XINGHAN_MAX_TURNS", self.model_cfg.get("max_repl_turns", 45)))

        self.enable_demo_distill = bool(self.model_cfg.get("enable_demo_distill", False))
        self.demo_dataset_dir = os.environ.get("XINGHAN_DEMO_DATASET", self.model_cfg.get("demo_dataset_dir"))
        self.enable_demo_keyframes = bool(self.model_cfg.get("enable_demo_keyframes", False))
        self.ffmpeg_bin = os.environ.get("XINGHAN_FFMPEG_BIN", self.model_cfg.get("ffmpeg_bin"))
        print(f"[xinghan] robot description: {find_robot_asset_dir()}", flush=True)

        # Episode state (strictly wiped on every reset)
        self.bridge: Optional[ActionStepBridge] = None
        self._cancel = threading.Event()
        self._ready = Future()
        self.worker: Optional[threading.Thread] = None
        self.obs: Optional[dict] = None
        self._last_action: Optional[Dict[str, np.ndarray]] = None
        self.fresh: bool = False

    def reset(self) -> None:
        self._cancel.set()
        if self.bridge is not None:
            self.bridge.cancel()
        if self.worker is not None:
            self.worker.join(timeout=2.0)
        # A slow decoder can outlive reset. Its resources belong to that worker.
        self._cancel = threading.Event()
        self._ready = Future()
        self.bridge = None
        self.worker = None
        self.obs = None
        self._last_action = None
        self.fresh = False

    def on_trial_end(self, result=None) -> None:
        """Lifecycle cleanup notification; never reads or stores scoring data."""
        self.reset()

    def trial_end(self, obs=None) -> Dict[str, bool]:
        """RPC alias invoked by deploy.py on episode end."""
        self.reset()
        return {"ok": True}

    @staticmethod
    def _extract_hold_action(obs: dict) -> Dict[str, np.ndarray]:
        state = obs["state"]
        return {
            "left_arm_joint_state": np.asarray(state["left_arm_joint_state"], dtype=np.float32).reshape(-1)[:6].copy(),
            "left_ee_joint_state": np.asarray(state["left_ee_joint_state"], dtype=np.float32).reshape(-1)[:1].copy(),
            "right_arm_joint_state": np.asarray(state["right_arm_joint_state"], dtype=np.float32).reshape(-1)[:6].copy(),
            "right_ee_joint_state": np.asarray(state["right_ee_joint_state"], dtype=np.float32).reshape(-1)[:1].copy(),
        }

    def update_obs(self, obs: dict) -> None:
        if self.debug:
            self.obs = obs
            self.fresh = True
            return
        # The planner and all of its tools see the same restricted observation.
        detail = (obs.get("extra_info") or {}).get("detailed_instruction") or ""
        obs = {
            "extra_info": {"detailed_instruction": str(detail)},
            "vision": {cam: {"color": obs["vision"][cam]["color"]}
                       for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
            "state": {key: obs["state"][key] for arm in ("left", "right")
                      for key in (f"{arm}_arm_joint_state", f"{arm}_ee_joint_state", f"{arm}_ee_pose")
                      if key in obs["state"]},
        }
        self.obs = obs
        if self._last_action is None:
            self._last_action = self._extract_hold_action(obs)
        if self.bridge is None:
            self.bridge = ActionStepBridge(obs)
        else:
            self.bridge.update_obs(obs)
        self.fresh = True

    def _start_episode_worker(self) -> None:
        if self.worker is not None:
            return
        assert self.obs is not None and self.bridge is not None

        self.worker = threading.Thread(
            target=self._run_episode, args=(self.obs, self.bridge, self._cancel, self._ready),
            name="xinghan-episode", daemon=True,
        )
        self.worker.start()

    def _run_episode(self, obs, bridge, cancel, ready):
        # Video decoding and calibration must not block WebSocket polling.
        try:
            with ExitStack() as cleanup:
                agent = self._prepare_episode(obs, bridge, cleanup)
                cleanup.callback(agent.sandbox.close)
                agent.llm.cancel = cancel
                ready.set_result(None)
                if cancel.is_set():
                    agent.llm.close()
                    return
                agent.run()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            if not cancel.is_set():
                print(f"[xinghan] worker error: {exc!r}", flush=True)
        finally:
            bridge.mark_finished()

    def _prepare_episode(self, obs, bridge, cleanup):
        cal = Step0Calibrator()
        cal.calibrate_from_step0(obs)
        kin = ModeAKinematicsEngine(cal)

        ledger = EpisodeWorkspaceLedger(base_shm_dir="/dev/shm")
        cleanup.callback(ledger.wipe)
        extra = obs.get("extra_info") or {}
        detailed = str(extra.get("detailed_instruction", ""))
        instruction = detailed.split("## Scoring", 1)[0].strip()
        demo_summary = distill_episode_demo_summary(
            instruction, self.demo_dataset_dir, enabled=self.enable_demo_distill, cal=cal
        )
        ledger.init_task(instruction, detailed, demo_summary=demo_summary)
        try:
            ledger.demo_keyframes = extract_demo_keyframe_sheet(
                instruction,
                self.demo_dataset_dir,
                out_dir=str(ledger.root / "demo_ref"),
                enabled=(self.enable_demo_distill and self.enable_demo_keyframes),
                cal=cal,
                ffmpeg_bin=self.ffmpeg_bin,
            )
        except Exception as exc:
            ledger.demo_keyframes = None
            print(f"[xinghan] demo keyframe sheet skipped: {exc}", flush=True)

        perception = PerceptionClient(base_url=self.perception_url)
        cleanup.callback(perception.close)
        ctrl = XingHanController(
            bridge=bridge,
            cal=cal,
            kin=kin,
            perception=perception,
            ledger=ledger,
        )
        agent = ReplEpisodeAgent(
            ctrl=ctrl,
            ledger=ledger,
            gateway_url=self.gateway_url,
            model=self.planner_model,
            max_turns=self.max_repl_turns,
        )
        return agent

    def get_action(self) -> List[Dict[str, np.ndarray]]:
        if self.obs is None or not self.fresh:
            raise RuntimeError("A fresh update_obs is required before get_action")
        if self._ready.done():
            self._ready.result()  # propagate initialization errors to the caller
        self.fresh = False
        if self.debug:
            return [self._extract_hold_action(self.obs)]
        self._start_episode_worker()
        assert self.bridge is not None
        if (
            self.bridge.is_finished()
            or (self.worker is not None and not self.worker.is_alive())
        ) and not self.bridge.has_pending_action():
            hold = self._last_action if self._last_action is not None else self._extract_hold_action(self.obs)
            return [{k: v.copy() for k, v in hold.items()}]
        if not self.bridge.wait_action_ready(timeout_s=110.0):
            if self._ready.done():
                self._ready.result()
            if (
                self.bridge.is_finished()
                or (self.worker is not None and not self.worker.is_alive())
            ) and not self.bridge.has_pending_action():
                hold = self._last_action if self._last_action is not None else self._extract_hold_action(self.obs)
                return [{k: v.copy() for k, v in hold.items()}]
            raise TimeoutError("Episode worker did not produce an action in time")
        act = self.bridge.pop_action()
        self._last_action = {k: v.copy() for k, v in act.items()}
        return [act]

    def poll_action(self) -> Dict[str, Any]:
        """Bounded keepalive poll preventing client 120s timeout during multi-second VLM reasoning."""
        if self.obs is None or not self.fresh:
            raise RuntimeError("A fresh update_obs is required before poll_action")
        if self.debug:
            return {"ready": True, "actions": self.get_action()}
        self._start_episode_worker()
        assert self.bridge is not None
        if (
            self.bridge.is_finished()
            or (self.worker is not None and not self.worker.is_alive())
        ) and not self.bridge.has_pending_action():
            return {"ready": True, "actions": self.get_action()}
        if not self.bridge.wait_action_ready(timeout_s=self.poll_interval_s):
            if (
                self.bridge.is_finished()
                or (self.worker is not None and not self.worker.is_alive())
            ) and not self.bridge.has_pending_action():
                return {"ready": True, "actions": self.get_action()}
            return {"ready": False}
        return {"ready": True, "actions": self.get_action()}

    def update_obs_batch(self, obs_list: List[dict]) -> None:
        if len(obs_list) != 1:
            raise ValueError("Uni-MapX serves one environment per policy server instance")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list=None) -> List[List[Dict[str, np.ndarray]]]:
        if env_idx_list is not None and list(env_idx_list) != [0]:
            raise ValueError("Only environment index 0 is supported")
        return [self.get_action()]

"""Per-episode workspace directory and the structured action ledger shown to the planner.

A fresh `/dev/shm/xinghan_ep_<uuid>/` directory is created at every `reset()` and the previous one is
removed, so nothing persists from one episode to the next. The ledger records each executed action with
its expected and measured outcome, the tracked object beliefs, the plan checklist and the step budget,
and renders them as the state text of the next turn.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

# Opening of the per-turn state section this harness writes (the planner client also uses it to recognise harness text)
STATE_UPDATE_HEADER = "=== MRSL STATE UPDATE"


# ---------------------------------------------------------------------------
# Instruction parser: terminal posture requested by the instruction text
# ---------------------------------------------------------------------------

def parse_instruction_contract(detail_text: str) -> Dict[str, Any]:
    """Extract only generic robot-embodiment terminal homing vs open-only fallback defaults.

    Contains no task-specific sentence patterns; the planner may always declare or override
    the terminal posture explicitly via `ctrl.set_plan(..., terminal_mode=...)` or `ctrl.finish(mode=...)`.
    """
    text = re.sub(r"\s+", " ", str(detail_text or "")).strip()

    no_final_return = bool(re.search(r"returning both arms to their initial poses is not required", text, re.I))
    full_open_and_home = (not no_final_return) and bool(
        re.search(r"return both arms to their initial poses", text, re.I)
    )
    leave_grippers_open = bool(re.search(r"leave both grippers fully open", text, re.I))

    if full_open_and_home or not no_final_return:
        terminal_mode = "OPEN_AND_HOME"
    elif leave_grippers_open:
        terminal_mode = "OPEN_GRIPPERS_NO_HOME"
    else:
        terminal_mode = "HOLD_IN_PLACE_NO_HOME"

    return {
        "terminal_mode": terminal_mode,
        "full_open_and_home": bool(terminal_mode == "OPEN_AND_HOME"),
        "no_final_return": no_final_return,
    }


# ---------------------------------------------------------------------------
# MRSL Data Structures & Workspace Manager
# ---------------------------------------------------------------------------

@dataclass
class ObjectBelief:
    obj_id: str
    label: str
    center_m: List[float]
    obb_extents_m: List[float]
    yaw_deg: float
    sigma_xyz_mm: float
    last_step: int
    possibly_moved: bool = False
    mobility: str = "UNKNOWN"  # UNKNOWN | FIXED_RIGID | MOVABLE_LIGHT | BRACED_RIGID
    kinematic_state: str = "STATIC"  # STATIC | HELD_LEFT | HELD_RIGHT | INSERTED
    measured_top_z_m: Optional[float] = None
    measured_bottom_z_m: Optional[float] = None
    # what the fused 3D map holds for this object: "[N pts, k/8 view sectors, frames/pt=n, top_z=..m]", "none", or "" (not assessed)
    cloud_note: str = ""
    depth_source: str = ""

    @property
    def top_z_m(self) -> float:
        cz = float(self.center_m[2]) if len(self.center_m) >= 3 else 0.765
        hz = 0.5 * float(self.obb_extents_m[2]) if len(self.obb_extents_m) >= 3 else 0.015
        calc_top = cz + max(0.0, hz)
        if self.measured_top_z_m is not None:
            return round(max(float(self.measured_top_z_m), calc_top), 5)
        return round(calc_top, 5)

    @property
    def bottom_z_m(self) -> float:
        cz = float(self.center_m[2]) if len(self.center_m) >= 3 else 0.765
        hz = 0.5 * float(self.obb_extents_m[2]) if len(self.obb_extents_m) >= 3 else 0.015
        calc_bot = cz - max(0.0, hz)
        if self.measured_bottom_z_m is not None:
            return round(float(self.measured_bottom_z_m), 5)
        return round(calc_bot, 5)


@dataclass
class PlanStepItem:
    idx: int
    title: str
    status: str = "PENDING"  # DONE | IN_PROGRESS | RETRY | PENDING
    note: str = ""


@dataclass
class StepMetricEntry:
    turn: int
    step_start: int
    step_end: int
    action_summary: str
    expected_summary: str
    actual_summary: str
    delta_xyz_mm: List[float]
    delta_rpy_deg: float
    jaw_gap_mm: Dict[str, float]
    peak_lag_mm: float
    holding_status: Dict[str, str]
    verdict: str
    obj_visual_residual: str = ""


class EpisodeWorkspaceLedger:
    """Manages /dev/shm/xinghan_ep_<uuid> raw files + append-only MRSL text ledger + 12->3 image cache."""

    def __init__(self, base_shm_dir: str = "/dev/shm"):
        self.base_shm_dir = Path(base_shm_dir)
        self.ep_id = uuid.uuid4().hex[:12]
        self.root = self.base_shm_dir / f"xinghan_ep_{self.ep_id}"
        self.steps_dir = self.root / "steps"
        self.previews_dir = self.root / "previews"
        self.crops_dir = self.root / "crops"
        self.scratch_dir = self.root / "scratch"
        self.skills_dir = self.root / "skills"
        for d in (self.steps_dir, self.previews_dir, self.crops_dir, self.scratch_dir, self.skills_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._populate_readonly_skills()

        self.instruction: str = ""
        self.detailed_instruction: str = ""
        self.contract: Dict[str, Any] = {}
        self.declared_terminal_mode: Optional[str] = None
        self.typical_demo_steps: Optional[int] = None
        self.demo_max_steps: Optional[int] = None
        self.recent_motion_costs: List[int] = []
        self.reserved_finish_steps: int = 30
        self._last_formatted_step: int = 0
        self._last_turn_delta: int = 0
        self.plan_steps: List[str] = []
        self.plan_items: List[PlanStepItem] = []
        self.goal_criteria: str = ""
        self.objects: Dict[str, ObjectBelief] = {}
        self.object_aliases: Dict[str, str] = {}
        self.history: List[StepMetricEntry] = []
        self.step0_anchors: Dict[str, Any] = {}
        self.demo_summary: Optional[str] = None
        self.demo_keyframes: Optional[Dict[str, Any]] = None
        self.scene_map_summary: str = ""
        self.release_checks: List[str] = []

        # 12 -> 3 hysteresis inline-image tracker
        self._inline_image_count: int = 0
        self._inline_prune_threshold: int = 12
        self._inline_keep_recent: int = 3
        self.step_paths: Dict[int, Dict[str, str]] = {}

    def _populate_readonly_skills(self) -> None:
        """Populate /dev/shm/xinghan_ep_<uuid>/skills/ with read-only public skill & kinematics source + INDEX.md."""
        pkg_dir = Path(__file__).resolve().parent
        index_lines = [
            "# XingHan Skill & Kinematics Source Index (Read-Only Reference)",
            "Inspect specific line ranges only when you need exact internal coordinate frames or edge-case formulas.",
            "",
        ]
        for fname in ("primitives.py", "kinematics_gjk.py", "calibration.py", "scene_model.py", "evidence.py",
                      "motion.py", "observations.py", "swept.py", "contact.py", "grasp.py"):
            src = pkg_dir / fname
            if not src.is_file():
                continue
            dst = self.skills_dir / fname
            shutil.copyfile(str(src), str(dst))
            os.chmod(str(dst), 0o444)
            index_lines.append(f"## `skills/{fname}`")
            src_lines = src.read_text(encoding="utf-8").splitlines()
            n_ln = len(src_lines)
            i_ln = 0
            while i_ln < n_ln:
                raw_ln = src_lines[i_ln]
                m = re.match(r"^(\s*)(class|def)\s+([A-Za-z][A-Za-z0-9_]*)\s*\(", raw_ln)
                if m and not m.group(3).startswith("_"):
                    indent = "  " if len(m.group(1)) > 0 else ""
                    lineno = i_ln + 1
                    sig_parts = [raw_ln.strip()]
                    paren_depth = raw_ln.count("(") - raw_ln.count(")")
                    j_ln = i_ln + 1
                    while paren_depth > 0 and j_ln < min(n_ln, i_ln + 32):
                        nxt = src_lines[j_ln].strip()
                        if nxt and not nxt.startswith("#"):
                            sig_parts.append(nxt)
                        paren_depth += src_lines[j_ln].count("(") - src_lines[j_ln].count(")")
                        j_ln += 1
                    sig = re.sub(r"\s+", " ", " ".join(sig_parts)).rstrip(":")
                    if len(sig) > 260:
                        sig = sig[:257] + "..."
                    index_lines.append(f"- {indent}L{lineno}: `{sig}`")
                i_ln += 1
            index_lines.append("")
        idx_file = self.skills_dir / "INDEX.md"
        idx_file.write_text("\n".join(index_lines), encoding="utf-8")
        os.chmod(str(idx_file), 0o444)

    def wipe(self) -> None:
        """Strictly remove all episode-local files from /dev/shm."""
        try:
            if self.root.exists():
                for p in self.root.rglob("*"):
                    try:
                        os.chmod(str(p), 0o700)
                    except Exception:
                        pass
                shutil.rmtree(self.root, ignore_errors=True)
        except Exception:
            pass

    def init_task(self, instruction: str, detailed_instruction: str = "", demo_summary: Optional[str] = None) -> None:
        self.instruction = str(instruction or "").strip()
        self.detailed_instruction = str(detailed_instruction or "").strip()
        self.contract = parse_instruction_contract(self.detailed_instruction or self.instruction)
        self.demo_summary = demo_summary
        self.typical_demo_steps = None
        self.demo_max_steps = None
        self.recent_motion_costs.clear()
        self._last_formatted_step = self._last_turn_delta = 0
        if demo_summary:
            m = re.search(r"typical_demo_duration~(\d+)\s*steps", str(demo_summary))
            m_max = re.search(r"max_demo_duration~(\d+)\s*steps", str(demo_summary))
            if m:
                d_steps = int(m.group(1))
                d_max = int(m_max.group(1)) if m_max else d_steps
                if d_steps > 0:
                    self.typical_demo_steps = d_steps
                    self.demo_max_steps = max(d_steps, d_max)

    @staticmethod
    def normalize_terminal_mode(mode: Optional[str]) -> Optional[str]:
        if mode is None:
            return None
        s = str(mode).strip().upper().replace("-", "_").replace(" ", "_")
        if not s:
            return None
        alias_map = {
            "OPEN_AND_HOME": "OPEN_AND_HOME",
            "HOME": "OPEN_AND_HOME",
            "RETRACT_HOME": "OPEN_AND_HOME",
            "OPEN_HOME": "OPEN_AND_HOME",
            "OPEN_ONLY": "OPEN_GRIPPERS_NO_HOME",
            "OPEN_NO_HOME": "OPEN_GRIPPERS_NO_HOME",
            "OPEN_GRIPPERS": "OPEN_GRIPPERS_NO_HOME",
            "LEAVE_OPEN": "OPEN_GRIPPERS_NO_HOME",
            "OPEN_GRIPPERS_NO_HOME": "OPEN_GRIPPERS_NO_HOME",
            "HOLD": "HOLD_IN_PLACE_NO_HOME",
            "HOLD_ONLY": "HOLD_IN_PLACE_NO_HOME",
            "NO_HOME": "HOLD_IN_PLACE_NO_HOME",
            "KEEP_HOLDING": "HOLD_IN_PLACE_NO_HOME",
            "STAY_IN_PLACE": "HOLD_IN_PLACE_NO_HOME",
            "HOLD_IN_PLACE": "HOLD_IN_PLACE_NO_HOME",
            "HOLD_ALOFT": "HOLD_IN_PLACE_NO_HOME",
            "KEEP_CONTACT": "HOLD_IN_PLACE_NO_HOME",
            "HOLD_IN_PLACE_NO_HOME": "HOLD_IN_PLACE_NO_HOME",
            "HOLD_ALOFT_NO_HOME": "HOLD_IN_PLACE_NO_HOME",
            "UPRIGHT_CONTAINER_NO_HOME": "HOLD_IN_PLACE_NO_HOME",
        }
        return alias_map.get(s)

    def set_terminal_mode(self, mode: Optional[str]) -> Optional[str]:
        if mode is None or not str(mode).strip():
            return self.effective_terminal_mode()
        norm = self.normalize_terminal_mode(mode)
        if norm is None:
            raise ValueError(
                f"Unknown terminal_mode={mode!r}; expected one of 'open_and_home', 'open_only', or 'hold_in_place'."
            )
        self.declared_terminal_mode = norm
        self.contract["terminal_mode"] = norm
        return self.effective_terminal_mode()

    def effective_terminal_mode(self) -> str:
        if self.declared_terminal_mode is not None:
            return self.declared_terminal_mode
        return str(self.contract.get("terminal_mode", "OPEN_AND_HOME"))

    def update_dynamic_finish_reserve(self, steps: int) -> None:
        """Update estimated finish step reserve dynamically from live joint distances."""
        self.reserved_finish_steps = max(24, min(64, int(steps)))

    def budget_status(self, current_step: int) -> Dict[str, Any]:
        intervals = sorted(
            (max(0, int(h.step_start)), max(int(h.step_start), int(h.step_end)))
            for h in self.history
            if int(h.step_end) > int(h.step_start)
        )
        merged: List[List[int]] = []
        for s_i, e_i in intervals:
            if not merged or s_i > merged[-1][1]:
                merged.append([s_i, e_i])
            elif e_i > merged[-1][1]:
                merged[-1][1] = e_i
        logged_steps = sum(e_i - s_i for s_i, e_i in merged)
        unlogged = max(0, int(current_step) - logged_steps)
        mode = self.effective_terminal_mode()
        res_fin = int(self.reserved_finish_steps) if mode == "OPEN_AND_HOME" else 6
        # Neither demonstration durations nor elapsed steps reveal a deadline.
        # Retain deprecated keys for existing callers, explicitly unknown.
        return {
            "sim_step": int(current_step),
            "last_turn_steps": int(self._last_turn_delta),
            "logged_action_steps": int(logged_steps),
            "unlogged_steps": int(unlogged),
            "typical_demo_steps": self.typical_demo_steps,
            "demo_max_steps": self.demo_max_steps,
            "demo_pace_mean": self.typical_demo_steps,
            "demo_pace_max": self.demo_max_steps,
            "motion_turn_steps": self.recent_motion_costs.copy(),
            "est_step_budget": None,
            "est_remaining_steps": None,
            "reserved_finish_steps": res_fin,
            "est_usable_left": None,
            "est_usable_before_finish": None,
            "est_usable_steps_remaining": None,
            "terminal_mode": mode,
        }

    def save_step_obs(self, step_idx: int, obs: dict, fk_info: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        """Save lossless 3-camera RGB PNGs and proprioception JSON to /dev/shm/xinghan_ep_<uuid>/steps/."""
        sdir = self.steps_dir / f"step_{step_idx:04d}"
        sdir.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, str] = {}
        vision = obs.get("vision", {})
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if cam in vision and "color" in vision[cam]:
                rgb = np.asarray(vision[cam]["color"], dtype=np.uint8)
                p = sdir / f"{cam}.png"
                cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                paths[cam] = str(p)
        if fk_info is not None:
            p_fk = sdir / "fk_poses.json"
            p_fk.write_text(json.dumps(fk_info, indent=2), encoding="utf-8")
            paths["fk_poses"] = str(p_fk)
        self.step_paths[step_idx] = paths
        return paths

    def resolve_object(self, obj_id: Optional[str]) -> Optional[str]:
        """Resolve a detector's current handle to the belief that received its observation."""
        return self.object_aliases.get(obj_id, obj_id)

    def update_object(
        self,
        obj_id: str,
        label: str,
        center_m: Sequence[float],
        obb_extents_m: Sequence[float],
        yaw_deg: float,
        sigma_xyz_mm: float,
        step_idx: int,
        mobility: Optional[str] = None,
        kinematic_state: Optional[str] = None,
        top_z_m: Optional[float] = None,
        bottom_z_m: Optional[float] = None,
        depth_source: str = "",
    ) -> None:
        import numpy as _np

        new_c = _np.asarray(center_m, dtype=_np.float64).reshape(3)
        new_sig = max(float(sigma_xyz_mm), 0.10)
        observation_id = obj_id
        self.object_aliases.pop(observation_id, None)
        prev = self.objects.get(obj_id)
        if prev is None:
            for cand in self.objects.values():
                if (
                    cand.label == label
                    and (not cand.possibly_moved)
                    and cand.kinematic_state == "STATIC"
                    and float(_np.linalg.norm(_np.asarray(cand.center_m[:2]) - new_c[:2])) < 0.045
                ):
                    prev = cand
                    obj_id = cand.obj_id
                    break

        if obj_id != observation_id:
            self.object_aliases[observation_id] = obj_id
        mob = mobility or (prev.mobility if prev else "UNKNOWN")
        kstate = kinematic_state or (prev.kinematic_state if prev else "STATIC")
        fused_c = new_c
        fused_ext = [float(v) for v in obb_extents_m]
        fused_yaw = float(yaw_deg)
        fused_sig = new_sig
        meas_top = float(top_z_m) if top_z_m is not None else None
        meas_bot = float(bottom_z_m) if bottom_z_m is not None else None

        if meas_top is not None and meas_bot is not None and len(fused_ext) >= 3:
            span_z = max(0.010, meas_top - meas_bot)
            if span_z > fused_ext[2] + 0.004:
                fused_ext[2] = span_z

        if prev is not None and (not prev.possibly_moved) and kstate == "STATIC" and prev.kinematic_state == "STATIC":
            prev_c = _np.asarray(prev.center_m, dtype=_np.float64)
            if float(_np.linalg.norm(prev_c[:2] - new_c[:2])) < 0.065:
                prev_sig = max(float(prev.sigma_xyz_mm), 0.10)
                w_prev = 1.0 / (prev_sig * prev_sig)
                w_new = 1.0 / (new_sig * new_sig)
                fused_c = (w_prev * prev_c + w_new * new_c) / (w_prev + w_new)
                # Correlated observations can share a frame and a calibration bias.
                # Mixture variance keeps the better measurement's floor and
                # includes disagreement, even for a repeated segmentation.
                share = w_new / (w_prev + w_new)
                residual_sq = float(_np.mean(((prev_c - new_c) * 1000) ** 2))
                fused_sig = float(_np.sqrt((1-share)*prev_sig**2 + share*new_sig**2
                                           + share*(1-share)*residual_sq))
                if prev.depth_source != depth_source:
                    depth_source = "mixed"
                if prev_sig < 12.0 and new_sig >= 20.0:
                    fused_ext = list(prev.obb_extents_m)
                    fused_yaw = float(prev.yaw_deg)
                    if prev.measured_top_z_m is not None:
                        meas_top = prev.measured_top_z_m
                    if prev.measured_bottom_z_m is not None:
                        meas_bot = prev.measured_bottom_z_m

        self.objects[obj_id] = ObjectBelief(
            obj_id=obj_id,
            label=label,
            center_m=[round(float(v), 4) for v in fused_c],
            obb_extents_m=[round(float(v), 4) for v in fused_ext],
            yaw_deg=round(float(fused_yaw), 1),
            sigma_xyz_mm=round(float(fused_sig), 2),
            last_step=step_idx,
            depth_source=depth_source,
            possibly_moved=False,
            mobility=mob,
            kinematic_state=kstate,
            measured_top_z_m=round(float(meas_top), 5) if meas_top is not None else None,
            measured_bottom_z_m=round(float(meas_bot), 5) if meas_bot is not None else None,
        )

    def mark_nearby_possibly_moved(self, pos_m: Sequence[float], radius_m: float = 0.09, exclude_id: Optional[str] = None) -> None:
        p = np.asarray(pos_m, dtype=np.float64).reshape(3)
        for oid, node in self.objects.items():
            if oid == exclude_id or node.kinematic_state.startswith("HELD"):
                continue
            d = float(np.linalg.norm(np.asarray(node.center_m) - p))
            if d < radius_m:
                node.possibly_moved = True

    def append_step_record(self, rec: StepMetricEntry) -> None:
        self.history.append(rec)

    def encode_image_b64(self, path_or_rgb: str | np.ndarray, quality: int = 92) -> Dict[str, str]:
        if isinstance(path_or_rgb, str):
            bgr = cv2.imread(path_or_rgb)
            if bgr is None:
                raise FileNotFoundError(path_or_rgb)
        else:
            bgr = cv2.cvtColor(np.asarray(path_or_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode image")
        return {"data": base64.b64encode(buf.tobytes()).decode("ascii"), "mime_type": "image/jpeg"}

    def set_plan(
        self,
        steps: Sequence[str],
        goal_criteria: str = "",
        terminal_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register or replace the structured subgoal plan (Step 0 = IN_PROGRESS, others = PENDING)."""
        cleaned = [str(s).strip() for s in (steps or []) if str(s).strip()]
        self.plan_items = [
            PlanStepItem(idx=i, title=title, status=("IN_PROGRESS" if i == 0 else "PENDING"), note="")
            for i, title in enumerate(cleaned)
        ]
        self.plan_steps = [p.title for p in self.plan_items]
        if goal_criteria:
            self.goal_criteria = str(goal_criteria).strip()
        if terminal_mode is not None:
            self.set_terminal_mode(terminal_mode)
        return {
            "ok": True,
            "total_steps": len(self.plan_items),
            "current_idx": 0 if self.plan_items else None,
            "current_step": self.plan_items[0].title if self.plan_items else None,
            "goal_criteria": self.goal_criteria,
            "terminal_mode": self.effective_terminal_mode(),
        }

    def update_plan(
        self,
        done_idx: Any = None,
        current_idx: Optional[int] = None,
        note: str = "",
        retry_idx: Any = None,
    ) -> Dict[str, Any]:
        """Update subgoal statuses (DONE / IN_PROGRESS / RETRY / PENDING) and attach progress/deviation notes."""
        if not self.plan_items:
            return {"ok": False, "error": "No plan registered yet; call ctrl.set_plan([...]) first"}

        n = len(self.plan_items)

        def _to_indices(val: Any) -> List[int]:
            if val is None:
                return []
            if isinstance(val, (int, np.integer)):
                return [int(val)]
            if isinstance(val, (list, tuple, set)):
                return [int(x) for x in val]
            return []

        done_list = [i for i in _to_indices(done_idx) if 0 <= i < n]
        retry_list = [i for i in _to_indices(retry_idx) if 0 <= i < n]

        for i in done_list:
            self.plan_items[i].status = "DONE"
        for i in retry_list:
            self.plan_items[i].status = "RETRY"

        if current_idx is not None and 0 <= int(current_idx) < n:
            c_i = int(current_idx)
            for item in self.plan_items:
                if item.idx != c_i and item.status == "IN_PROGRESS":
                    item.status = "PENDING"
            if c_i not in retry_list:
                self.plan_items[c_i].status = "IN_PROGRESS"
            if note:
                self.plan_items[c_i].note = str(note).strip()
        else:
            # Auto-advance IN_PROGRESS to the next unfinished step
            has_active = any(p.status in ("IN_PROGRESS", "RETRY") and p.idx not in done_list for p in self.plan_items)
            if not has_active:
                for item in self.plan_items:
                    if item.status != "DONE":
                        item.status = "IN_PROGRESS"
                        break
            if note:
                active = next((p for p in self.plan_items if p.status in ("IN_PROGRESS", "RETRY")), None)
                if active is not None and not done_list:
                    active.note = str(note).strip()
                elif done_list:
                    self.plan_items[done_list[-1]].note = str(note).strip()

        active_item = next((p for p in self.plan_items if p.status in ("IN_PROGRESS", "RETRY")), None)
        return {
            "ok": True,
            "done_indices": [p.idx for p in self.plan_items if p.status == "DONE"],
            "current_idx": active_item.idx if active_item else None,
            "current_step": active_item.title if active_item else "ALL_STEPS_DONE",
            "remaining_count": sum(1 for p in self.plan_items if p.status != "DONE"),
        }

    def format_plan_checklist_block(self) -> str:
        """Render the explicit 【Task Plan & Progress Checklist】 block for every turn."""
        lines = ["=== 【Task Plan & Progress Checklist】 ==="]
        if not self.plan_items:
            lines.append(
                "Plan Status: [UNINITIALIZED] -> You MUST call `ctrl.set_plan([...], goal_criteria=...)` in this turn to register your step-by-step subgoal plan!"
            )
            return "\n".join(lines)

        total = len(self.plan_items)
        done_ids = [p.idx for p in self.plan_items if p.status == "DONE"]
        active_items = [p for p in self.plan_items if p.status in ("IN_PROGRESS", "RETRY")]
        rem_ids = [p.idx for p in self.plan_items if p.status not in ("DONE", "IN_PROGRESS")]

        lines.append("Planner claims below are provisional. Robot readings describe motion only.")
        if self.goal_criteria:
            lines.append(f"Planner goal summary: {self.goal_criteria}")
        active_str = (
            ", ".join(f"#{p.idx} ({p.status}): {p.title}" for p in active_items)
            if active_items
            else "No active step. Check original requirements against the current scene."
        )
        lines.append(
            f"Summary: {len(done_ids)}/{total} DONE | Completed={done_ids} | Current={active_str} | Remaining={rem_ids}"
        )
        if self.history:
            last = self.history[-1]
            obj_sfx = f" | OBJ_VISUAL_RESIDUAL=[{last.obj_visual_residual}]" if last.obj_visual_residual else ""
            lines.append(
                f"Just Executed: [T{last.turn} steps {last.step_start}->{last.step_end} | {last.verdict}] "
                f"{last.action_summary} | Expected: {last.expected_summary} => Actual: {last.actual_summary} "
                f"(wrist_tcp_err_mm={last.delta_xyz_mm}, jaw_mm={last.jaw_gap_mm}, lag={last.peak_lag_mm:.2f}mm){obj_sfx}"
            )
        mark_map = {"DONE": "x", "IN_PROGRESS": ">", "RETRY": "!", "PENDING": " "}
        for item in self.plan_items:
            mk = mark_map.get(item.status, " ")
            note_sfx = f"  [Planner note: {item.note}]" if item.note else ""
            lines.append(f"  [{mk}] Step {item.idx} ({item.status}): {item.title}{note_sfx}")
        return "\n".join(lines)

    def note_inline_images(self, n_added: int, can_prune: bool = True) -> bool:
        """Track inline image count; return True when 12->3 hysteresis prune boundary is crossed."""
        self._inline_image_count += int(n_added)
        if can_prune and self._inline_image_count >= self._inline_prune_threshold:
            self._inline_image_count = self._inline_keep_recent
            return True
        return False

    def format_turn_ledger_text(self, current_step: int, robot_state_summary: str, compact: bool = False) -> str:
        """Build structured MRSL text block with Step Budget + Task Plan Checklist + Recent History + 3D Objects."""
        cur_s = int(current_step)
        if cur_s != self._last_formatted_step:
            self._last_turn_delta = max(0, cur_s - self._last_formatted_step)
            self._last_formatted_step = cur_s
            self.recent_motion_costs.append(self._last_turn_delta)
        b = self.budget_status(cur_s)
        lines = [
            f"{STATE_UPDATE_HEADER} (sim_step={cur_s}, terminal={b['terminal_mode']}, "
            f"finish_cost~{b['reserved_finish_steps']} steps) ==="
        ]
        if b["demo_pace_mean"]:
            lines.append(f"Demo mean {b['demo_pace_mean']} steps, live elapsed {cur_s}. "
                         "Pace reference only. Remaining steps unknown.")
        if self.recent_motion_costs:
            lines.append(f"Steps per motion turn so far: {self.recent_motion_costs}.")
        lines.append(f"Robot: {robot_state_summary}")
        if compact:
            if self.history:
                lines.append(f"Latest robot reading: {self.history[-1].actual_summary}")
            lines.append("The terminal posture does not establish that scene requirements are met.")
            return "\n".join(lines)
        lines.append(self.format_plan_checklist_block())
        if len(self.history) > 1:
            recent = self.history[-7:-1]
            lines.append(
                "Earlier robot readings (before latest action, "
                f"attributed_steps={b['logged_action_steps']}/{current_step}):"
            )
            for h in recent:
                obj_sfx = f" | OBJ_VISUAL_RESIDUAL=[{h.obj_visual_residual}]" if h.obj_visual_residual else ""
                lines.append(
                    f"  - [T{h.turn} steps {h.step_start}->{h.step_end} | {h.verdict}] {h.action_summary} | "
                    f"Expected: {h.expected_summary} => Actual: {h.actual_summary} | "
                    f"wrist_tcp_err_mm={h.delta_xyz_mm}, jaw_mm={h.jaw_gap_mm}, "
                    f"lag={h.peak_lag_mm:.2f}mm, hold={h.holding_status}{obj_sfx}"
                )
        if self.objects:
            lines.append("Geometry estimates by step. Earlier records can refer to the same instance or be stale.")
            stale = []
            for oid, o in sorted(self.objects.items(), key=lambda kv: -kv[1].last_step):
                if o.possibly_moved or o.kinematic_state.startswith("HELD"):
                    stale.append(f"{oid}@{o.last_step}")
                    continue
                source = f", depth={o.depth_source}" if o.depth_source else ""
                cloud = f", 3d_map={o.cloud_note}" if o.cloud_note else ""
                lines.append(
                    f"  - {oid}@{o.last_step} ({o.label}): xyz={o.center_m}m, top_z={o.top_z_m}m, "
                    f"obb={o.obb_extents_m}m, yaw={o.yaw_deg}deg, sig={o.sigma_xyz_mm}mm{source}{cloud}"
                )
            if stale:
                lines.append("Pose uncertain after motion (remeasure before use): " + ", ".join(stale))
        if self.release_checks:
            lines.append("Changes near releases (patches may include neighbouring surfaces, depth is unknown without recent 3D points):")
            for chk in self.release_checks:
                lines.append(f"  - {chk}")
        if self.scene_map_summary:
            lines.append(f"Scene 3D Cloud: {self.scene_map_summary}")
        lines.append(f"Workspace Dir: {self.root} (saved steps: {sorted(self.step_paths.keys())[-5:]})")
        return "\n".join(lines)

    def format_initial_header(self) -> str:
        """Initial Turn-0 structured task & terminal contract header."""
        lines = ["=== EPISODE INSTRUCTION & TERMINAL CONTRACT ==="]
        if self.detailed_instruction:
            lines.append(f"Detailed Instructions:\n{self.detailed_instruction}")
        elif self.instruction:
            lines.append(f"Goal Instruction: {self.instruction}")
        if self.demo_summary:
            lines.append(f"Episode-Local Reference Demonstration Topology:\n{self.demo_summary}")
        kf = self.demo_keyframes
        if kf and kf.get("path") and kf.get("panel_labels"):
            try:
                rel = os.path.relpath(str(kf["path"]), str(self.root))
            except Exception:
                rel = str(kf["path"])
            lines.append(
                "Episode-Local Reference Demonstration Keyframes (one image sheet, sent with the first turn; "
                f"re-attach later with `ctrl.show_image('{rel}', label='demo_ref')`):\n"
                "- Recorded in a DIFFERENT episode of this same instruction: object positions, sides, instances and any "
                "episode-specific content (which item, colour, count, order or number) belong to that other episode, so take "
                "every coordinate and every such decision from the live scene. Read from it how the object is held, how it is posed "
                "at release, what a correct result looks like right after release, and what the finished scene looks like; "
                "compare your own post-release and final views against it.\n"
                + "\n".join(f"  * Panel {lbl}" for lbl in kf["panel_labels"])
            )
            if kf.get("contact_path"):
                lines.append(
                    "Additional reference contact views: selected intervals, numbered by closure order in this video. "
                    "Each row shows an earlier scene, closure, and the instant before opening or the final frame. "
                    "The first cross projects the later pad centre into the earlier view. The scene may move in between. "
                    "Segments show jaw direction. A blue arrow marks the direction at closure that would point "
                    "UP before opening under rigid attachment. Use ctrl.demo_rotations() for signed rotations. "
                    "An interval may be empty, compliant or part of a handover. Match contacts across views. "
                    "Choose contacts and orientation anew in live views."
                )
                for row in kf.get("rotations", []):
                    hint = row.get("possible_handoff")
                    if hint:
                        lines.append(
                            f"Possible transfer #{row['row']} to #{hint['receiver_row']}. "
                            f"If one rigid body, the direction {hint['up_from_first_grasp']} "
                            "at first closure points UP at the final release. "
                            f"Donor-to-receiver contact direction then has up cosine {hint['receiver_above_donor_cos']}. "
                            "Identify these sides by visible features and carry the relation to the live object. "
                            "Verify that this was a transfer, not just simultaneous contact."
                        )
        return "\n".join(lines)

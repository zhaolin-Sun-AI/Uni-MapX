"""Episode driver: the planner client, the Python sandbox its code runs in, and the turn loop.

  - `PlannerClient`: HTTP client of the planner gateway, with retry/backoff on transient errors and
    session recovery (a lost session is reopened and given the task header, the action ledger, the
    object table and the current camera view of the same episode).
  - `EpisodeSandbox`: a persistent isolated notebook with query and action capabilities.
  - `ReplEpisodeAgent`: sends the system prompt and the per-turn state, executes the single code block
    the planner returns, and feeds the output and updated state back until the planner is done.

`SYSTEM_PROMPT` is the same for every task; the only task-specific text is the episode's instruction.
"""

from __future__ import annotations

import ast
import os
import time
import threading
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

from .ledger_workspace import EpisodeWorkspaceLedger, STATE_UPDATE_HEADER
from .primitives import XingHanController
from .notebook import EpisodeSandbox

RETRY_BACKOFFS_S = (2.0, 4.0, 8.0, 15.0, 25.0, 40.0)
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


SYSTEM_PROMPT = """You are Uni-MapX V2.2, operating a dual-arm ARX-X5 robot at 25 Hz. Fulfil the live instruction, including preservation, intermediate and terminal conditions. Your only observations are the supplied RGB cameras, proprioception, instruction and optional reference demonstrations. Use measured evidence and physical reasoning.

Work within a decision
* Use python and skill autonomously to inspect images, compute, preview and compare options before committing motion. These calls advance zero steps. The skill tool takes name and kwargs, e.g. {"name":"help","kwargs":{"name":"pick"}}, and saves the return value in _result. Python has ctrl, np, math, cv2, state and WORK_DIR. The last expression displays. Variables persist until a notebook restart. After an interruption, follow the tool report and check partial results. Re-read live values after motion.
* The isolated notebook's WORK_DIR is a path string for saved images, fk_poses.json, scene_cloud.npz when available, demo_ref and controller sources indexed by skills/INDEX.md. Use /tmp for temporary files. ctrl is a proxy. Use ctrl.help() for names, ctrl.help("pick") or ctrl.help("kin.solve_ik") for signatures and notes. During a decision only actions listing dry_run can be previewed directly. Submit plan edits and live movements in the action program.
* Return ONE fenced Python program for actual actions. On the first decision use ctrl.set_plan(steps, goal_criteria=..., terminal_mode=...) with a list of intentions and checkable conditions. Use ctrl.update_plan(done_idx=...,current_idx=...,note=...,retry_idx=...) on later decisions. Print actual receipts. Stop a program at observations that could change the next physical choice. A failed action may interrupt the rest of your program. Inspect the resulting state before continuing. Reply DONE alone only after terminal posture and visual verification.
* ctrl.budget_status() gives elapsed steps, recent costs and the estimated cost of finish. The remaining steps are unknown. Demo duration is only a pace reference. Work efficiently from the beginning. Reserve a short safe withdrawal and the required terminal posture. Protect completed work. Once a relation is stable and meets the instruction, leave it alone. Correct a remaining error when there is evidence and a safe, useful action. Avoid an optional adjustment that risks verified progress.

Decide before acting
* Identify the first action that could leave no easy recovery. Before closing a grip, check access, orientation, transport, placement, release and departure with THAT grip. In clutter compare arms, order, and a narrow opening just wider than the local cross-section. Keep the swept volume of fingers, wrist housing, and any overhanging load clear. Anticipate changes in balance when a weight moves or a support loses contact. Work from hard-to-access sites outwards when that preserves access.
* Work backwards from the intended final pose BEFORE choosing a grasp. For a directional object identify two distinct ends using motion, asymmetry and the reference result. Put their signed roles in the plan. Infer which contact must remain exposed for seating. Carry this identity through closure, rotation, regrasp and recovery. After a flip identify the ends again. A long axis alone loses the sign. Use ctrl.demo_rotations() and the contact images. A handoff may be essential to free the leading end. If the accessible edge must go in first, plan the receiver grip on the opposite side before pickup. Preserve the demonstrated contact sequence when it resolves access or direction. Derive positions from live observations.
* For edge grasps, approach squarely with both pads well on material and the lower finger clear of support. Prefer a staged closure with ctrl.grasp and inspect a small lift. A path of move_to calls alone cannot check a grasp. Include dict(skill="grasp",arm=...,points=...) in ctrl.plan after the approach. points are observed convex solid vertices in world metres including both faces. For the final grip specify direction (a signed body vector in current world coordinates), final_pyr (intended hand pitch,yaw,roll at placement) and goal_axis (desired vector, default world up). Check orientation, pad coverage, unequal contacts, closure sweep and load. Change a shallow or one-sided approach before squeezing. Verify stable capture at handoff before opening the donor.
* Before filling a recess compare the body's projected span with the clear opening. A rounded object can bridge the rim indefinitely. For a round opening use ctrl.aperture_fit(direction,length_mm,diameter_mm,bore_mm,pick_pyr=...,release_pyr=...) on the measured long axis and candidate hand angles. Prefer generous clearance. If only the short width fits, grip across it with the long axis free to tip, rotate in transit and guide one end in first. Check the actual tilt, centre over the opening, allow room for the fingers and release close to support. Check the FIRST result against the rim and floor before repeating. A side view or triangulation can show how far the centre sank. Equal heights and a closing cover alone cannot establish seating.
* For a tight fit, reserve the free wrist for a side view of the actual leading edge and entry. Compare both ends with ctrl.fit_check(edge,slot,width_mm,thickness_mm,axis=(0,0,-1),sigma_mm=1.5), using pairs of measured XYZ points at mid-thickness. Allow for narrowing deeper inside. Recheck after rotation. A guard senses tracking error, not object travel. ctrl.object_progress(arm,before_step,before_xyz,after_xyz) compares matched observations with rigid motion. If the hand slides, stop advancing. When already supported at both ends, unload and remeasure. Otherwise obtain a fresh view, re-align and ctrl.bind_payload(...,observed_step=current_step) with new points before further contact.
* Use ordinary visual and physical reasoning for visible relations. Measure small margins. A free arm arriving, a jaw opening, an object moving, and the object staying in the requested relation are separate observations. For tight fits measure the actual distal feature and opening under the final orientation. Look for height, tilt, lateral error, or a shifted grip before releasing. A change in wrist appearance can invalidate rigid geometry even at a constant jaw gap. On early contact keep the grasp while checking support and alignment. After a miss change the responsible geometry before retrying.
* For a deformable or very thin surface, aim for enough material between the pads. Inspect each contact at a short initial lift before applying tension. Keep spacing compatible with slack and support the far side before unloading. A zero jaw reading alone is inconclusive. ctrl.pinch_evidence(arm,show=True) shows near-closure evidence. If fingers become uncovered during a carry, recheck both grips. Preserve any remaining anchor.
* For repeated transfers budget the whole cycle. After each release verify stability, adjacent items, the approach to the next item and BOTH hands. If a narrow opening was required, fully open the empty hand when clear of nearby surfaces. Recheck geometry after a bump or slip. Look for changes during withdrawal. Before obscuring the result compare each height and tilt to its support. Pass a dict of named observation lists to ctrl.triangulate_feature to measure differences. Preview withdrawal and cost with ctrl.finish(dry_run=True). Use ctrl.finish(mode=...) with open_and_home, open_only or hold_in_place as required. Check the resulting views, including objects required to stay unchanged.

Geometry and sensing
* World metres and degrees. Table z=0.765 m. Left/right bases at x=-.30/+.30, y=-.45. Use arm="left" or "right". TCP is the pad centre. Local +X points down the tool, Y is the closure axis, +Z towards the wrist camera. R=ctrl.kin.pyr_to_R(pitch_down_deg,yaw_deg,roll_deg) maps local to world. At roll=0, yaw=90 faces +Y with jaws closing along X. Pitch=90 is straight down. The fingertip lies 7.5 mm beyond TCP. The closed finger pair is about 18 mm across, maximum inner gap 88.82 mm. The transverse rail spans 174 mm. Wrist camera points 30 degrees below tool X. ctrl.get_tcp_pose(arm) returns tcp_m, q, pitch_down_deg, yaw_deg, roll_deg, jaw_mm and grip_cmd. Commands 0 and 1 mean closed and fully open.
* Images are 640x480 RGB. ctrl.get_rgb(cam,step=None) and ctrl.camera(cam,step=None) give arrays and calibration for cam_head, cam_left_wrist or cam_right_wrist. ctrl.show_image(rgb) and ctrl.load_crop(step,cam,[x0,y0,x1,y1],zoom=3) display immediately in a tool call. ctrl.views(focus_xyz,cam="auto",radius_m=.04,limit=5,show=True) ranks saved views by robot occlusion, recency and scale. Missing steps raise. An old view is only a prior after contact.
* ctrl.locate(prompt,cam="cam_head",box_xyxy=None,points=None,annotate=True) returns objects with obj_id, center_m, yaw_deg, obb_extents_m, sigma_xyz_mm and depth_source. Use cam="auto", step="best", focus_xyz=... to search the history. Historical IDs are not live tracks. ctrl.get_mask(target,cam,step=None) returns a boolean mask. ctrl.align_planar_masks and ctrl.detect_table_foreground also work without moving.
* ctrl.cal.project_world_to_pixel(pt_world,cam_name), ctrl.cal.intersect_pixel_with_plane_z(u,v,z_plane,cam_name), ctrl.cal.triangulate_two_rays_world(cam_a,uv_a,cam_b,uv_b) use current calibration. ctrl.triangulate_feature([(step,cam,u,v),...],held_by=None) fits the SAME physical point across saved views. Specify held_by for a rigid grasp. Check parallax and ray errors. Silhouette centres can change with viewpoint. Intersecting a ray with an assumed plane does not measure depth.
* ctrl.update_scene() fuses stored views. ctrl.get_pointcloud(target=None,bbox_xyz=None) returns pts_world_m, rgb and sigma_mm where available. ctrl.geometry_view(center_xyz,span_m,since_step=None,marks_xyz=None) shows orthographic views. Check coverage, source and timestamps. A sparse surface, a fitted box and unknown space have different meanings. If essential geometry is missing, ctrl.inspect_close(target_xyz,arm="auto",standoff_m=.20,prompt=None,look_dir=None,baseline_m=.060) is a physical wrist scan. ctrl.check_change(xyz,before_step,radius_m=.035,annotate=True) compares saved regions. ctrl.record_visual_residual(label,target_pos,measured_pos,note=...) records YOUR evidence.
* ctrl.plan(actions,show=True) shows path, pads, known load and the first detected obstruction in RGB and a side view. For an extended rigid load with missing geometry, use ctrl.bind_payload(arm,points,frame="world") with measured vertices or an outer envelope at the current pose. Use frame="tcp" for local offsets. Binding updates collision geometry and clears shift warnings without verifying the grasp. Re-measure after slip. A tip alone omits the load.

Motion contracts
* ctrl.solve_pose(target_xyz,arm="auto",pitch_tol_deg=18,...) searches orientations and may flip yaw by 180 degrees. Check returned angles. ctrl.kin.solve_ik(arm,target_xyz,...) returns IKSolution or None. ctrl.kin.explain_ik gives failure details. ctrl.kin.R_to_pyr(R), ctrl.kin.axis_angle_to_R(axis,deg), ctrl.cal.get_tcp_T_world(arm,q) and ctrl.kin.dual_arm_clearance_mm(q_left,q_right) assist geometry. ctrl.solve_pick_and_orient(arm,grasp_xyz,target_xyz,body_axis_init=...,body_axis_goal=...,body_secondary_init=...,body_secondary_goal=...,body_ref_init_xyz=...) couples grasp, orientation and reference point. Check the resulting trajectory separately.
* p=ctrl.plan(actions) chains open_gripper (one empty hand), move_to, follow_path (unchanged grip), grasp, pick and place in virtual state. Pass a nonempty list of dicts with skill and named arguments. Each stage inherits predicted joints, opening and load. Check p["ok"] first. On failure read p.get("failed_index"), p.get("reason") and p.get("first_conflict") at the top level. stages and estimated_steps cover only the successful prefix, possibly empty. Request joint samples with include_paths=True for plan, include_path=True for move_to or follow_path previews. Plans assume static geometry and rigid grasps. Contact, slip and unseen obstacles remain uncertain. Use ctrl.execute_plan(p) only when no intermediate observation is needed. Otherwise execute one stage and remeasure. grasp closes without lifting and pauses execution for confirmation.
* Free transfers use measured 3D surfaces and tracked volumes by default. The planner can lift or route sideways. If blocked inspect the reported link, location, uncertainty and age. Change the grasp, arm, staging point or orientation. ignore_obj_ids applies only to tracked boxes. Do not disable an obstacle check just to force movement. A payload flagged unknown has no verified collision envelope. Guarded and strike moves skip scene and track checks by default. Check the free approach separately. Cartesian segments start at the current pose. cartesian=True rejects joint fallback. Auto mode reports fallback and deviation. For move_to, allow_pitch_relax permits pitch changes. Check used_pitch_deg.
* ctrl.move_to(arm,target_xyz,pitch_down_deg=60,yaw_deg=90,roll_deg=0,speed="transit",guard_contact=False,via_xyz=None). ctrl.follow_path(arm,waypoints,speed="approach") takes ordered poses ([x,y,z],pitch,yaw,roll). Both use transit for free travel, loaded for rigid carries, open_container for gentle carries, approach for controlled contact, spiral for fine descent and strike for a brief impact without a speed ramp. guard_contact caps ramped moves at approach speed. ctrl.bimanual_move(left_target=None,right_target=None,left_gripper=None,right_gripper=None) and ctrl.bimanual_follow(left_waypoints,right_waypoints,left_grip=None,right_grip=None) synchronize paired poses. Gripper commands take effect BEFORE travel. flexible_timing=True is only for independent paths. Inspect reached, stalled, residuals and payload evidence.
* ctrl.open_gripper(arm,target_gap_mm=None) and ctrl.close_gripper(arm,target=0,target_gap_mm=None) also accept "both". Preview opening through ctrl.plan. ctrl.pick(arm,target_xyz,yaw_deg=90,pitch_down_deg=60,roll_deg=0,hover_dz=.085,lift_dz=.095,obj_id=None,pre_open_gap_mm=None,approach_dir=None) aims the pad centre. ctrl.jaw_closure_check checks the projected outline. ctrl.place(arm,target_xyz,yaw_deg=90,pitch_down_deg=60,roll_deg=0,hover_dz=.085,retract_dz=.090,release=True,release_gap_mm=None,via_xyz=None) targets the TCP. release=False stays there. An occupied hand requires deliberate release before another pick.
* ctrl.held_object(arm) projects stored grasp geometry. ctrl.measure_held_tip(arm,prompt,axis_dir=None,feature_mode="tip",annotate=True) uses images. ctrl.insert(arm,target_xyz,axis_dir=...,tool_offset_local_m=...,insert_depth_m=...,pre_standoff_m=...,release_after=True,probe_mobility=True,...) takes the opening mouth and inward axis. Choose probe_mobility=False for a fixed reference. Its preview checks approach and nominal axial stroke. Inspect released, seated, axial_progress_mm and grip shift. Object depth remains an inference. ctrl.pivot_held rotates about an offset feature. ctrl.handover transfers to another arm. Inspect the receiver's contact before moving again.
* ctrl.press(arm,start_xyz,travel_m,axis_dir=(0,0,-1),...) targets the resting surface with the fingertip and withdraws on resistance. ctrl.push_or_sweep(arm,start_xyz,end_xyz,...) slides the TCP by default. For a held tool use keep_tool_grip=True, contact_ref="tool_tip" and a measured tool_offset_local_m with either skill. Verify the effect after withdrawal. Measure the working edge, contact height and receiving boundary, including the other hand's load. Avoid undoing completed work on the way back. For other physics use ctrl.help for pivot_held, pour_tilt, turn_regrasp, strike, wait_quiescent or wait_for_scene_event.
"""

class PlannerClient:
    """Resilient HTTP client for the local persistent Astra High gateway."""

    def __init__(
        self,
        gateway_url: str = "http://127.0.0.1:18933",
        model: str = "gpt-6.3-astra",
        timeout_s: float = 1860.0,
        workspace_cwd: str = "/tmp",
    ):
        self.gateway_url = gateway_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.workspace_cwd = workspace_cwd
        self.notebook = None
        self.client = httpx.Client(timeout=timeout_s, trust_env=False)
        self.session_id: Optional[str] = None
        self.suspended_s = 0.0
        self.cancel = threading.Event()

    def _wait(self, seconds):
        if self.cancel.wait(seconds):
            raise RuntimeError("Episode cancelled")

    def _post(self, url, **kwargs):
        # A missing gateway can last longer than a whole RPC retry window during
        # credential rotation. Never turn an unavailable service into robot actions.
        delay = 2.0
        while not self.cancel.is_set():
            started = time.monotonic()
            try:
                response = self.client.post(url, **kwargs)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                reason = "unreachable"
            else:
                if response.status_code == 429 and "Retry-After" in response.headers:
                    delay = max(1.0, float(response.headers["Retry-After"]))
                    reason = "paused"
                elif response.status_code == 503 and url.endswith("/session"):
                    reason = "session unavailable"
                else:
                    return response
            print(f"[xinghan-llm] gateway {reason}, waiting {delay:g}s", flush=True)
            self._wait(delay)
            self.suspended_s += time.monotonic() - started
            delay = min(30.0, delay * 2)
        raise RuntimeError("Episode cancelled")

    def open_session(self) -> str:
        last_exc: Optional[Exception] = None
        for attempt in range(len(RETRY_BACKOFFS_S) + 1):
            try:
                r = self._post(
                    f"{self.gateway_url}/session",
                    json={"model": self.model, "cwd": self.workspace_cwd, "notebook": self.notebook},
                )
                if r.status_code in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                self.session_id = r.json()["session_id"]
                return self.session_id
            except Exception as exc:
                last_exc = exc
                if attempt < len(RETRY_BACKOFFS_S):
                    delay = RETRY_BACKOFFS_S[attempt]
                    print(f"[xinghan-llm] open_session retry {attempt+1}/{len(RETRY_BACKOFFS_S)} in {delay}s: {exc}", flush=True)
                    self._wait(delay)
        raise RuntimeError(f"Failed to open planner gateway session after retries: {last_exc}")

    def _close_remote_session(self) -> None:
        if self.session_id is not None:
            try:
                self.client.delete(f"{self.gateway_url}/session/{self.session_id}", timeout=10.0)
            except Exception:
                pass
            self.session_id = None

    def chat(
        self,
        text: str,
        images: Optional[List[Dict[str, str]]] = None,
        rebuild_context_fn=None,
    ) -> Dict[str, Any]:
        """Send chat turn with 6x exponential backoff + automatic MRSL session rebuild on failure."""
        if self.session_id is None:
            self.open_session()

        cur_text = text
        cur_images = images or []
        last_exc: Optional[Exception] = None

        for attempt in range(len(RETRY_BACKOFFS_S) + 1):
            try:
                if self.session_id is None:
                    self.open_session()
                    if rebuild_context_fn is not None:
                        cur_text, cur_images = rebuild_context_fn()

                payload = {
                    "text": cur_text,
                    "images": cur_images,
                    "timeout_s": min(1800.0, self.timeout_s - 15.0),
                }
                r = self._post(f"{self.gateway_url}/session/{self.session_id}/chat", json=payload)

                if r.status_code == 404:
                    # Session disappeared on gateway -> rebuild seamlessly using MRSL ledger
                    self.session_id = None
                    raise RuntimeError("Gateway session 404 (will seamlessly rebuild from MRSL ledger)")
                if r.status_code in RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}: {r.text[:200]}", request=r.request, response=r)
                r.raise_for_status()
                out = r.json()
                if not str(out.get("text") or "").strip():
                    # A turn that came back with no text at all is a backend failure (interrupted stream, refused
                    # request, exhausted quota), not an answer: wait and ask again instead of spending a planning turn.
                    raise RuntimeError("planner backend returned an empty reply")
                return out
            except Exception as exc:
                last_exc = exc
                if attempt < len(RETRY_BACKOFFS_S):
                    delay = RETRY_BACKOFFS_S[attempt]
                    print(
                        f"[xinghan-llm] chat retry {attempt+1}/{len(RETRY_BACKOFFS_S)} in {delay}s: {str(exc)[:180]}",
                        flush=True,
                    )
                    # After 2 failed attempts on the same session handle, force a fresh session rebuilt from MRSL
                    if attempt >= 1:
                        self._close_remote_session()
                    self._wait(delay)

        raise RuntimeError(f"planner gateway chat exhausted {len(RETRY_BACKOFFS_S)} retries: {last_exc}")

    def rotate_session(self) -> str:
        """Actively close an image-heavy gateway session and open a fresh lightweight ACP session."""
        self._close_remote_session()
        return self.open_session()

    def close(self) -> None:
        self._close_remote_session()
        self.client.close()


# Section headers that only this harness writes, at the top of each turn it sends.
REPL_OUTPUT_HEADER = "=== PREVIOUS REPL OUTPUT ==="
_HARNESS_TURN_HEADERS = (REPL_OUTPUT_HEADER, STATE_UPDATE_HEADER)


def strip_imagined_turns(response_text: str) -> str:
    """Cut a reply where it starts writing the harness's next turn.

    A language model can run on past the end of its own answer and continue the dialogue by itself: an imagined
    harness turn (with invented execution output and state), sometimes followed by further imagined answers.
    Nothing from that point on is the planner's answer to the turn it was actually given, and none of it has
    happened, so it must neither be executed nor read as a completion statement.
    """
    if not response_text:
        return ""
    cut = len(response_text)
    for header in _HARNESS_TURN_HEADERS:
        pos = response_text.find(header)
        if pos >= 0:
            cut = min(cut, pos)
    return response_text[:cut]


def extract_python_block(response_text: str) -> Optional[str]:
    """Return the code of the reply's last ```python block that parses (any other fenced block as a fallback).

    A fence line is a line that starts with three backticks. No Python statement starts with a backtick, so
    inside a block every fence line ends it whatever follows the backticks (stray characters after a closing
    fence are common in generated text); if what follows opens a python block, that block starts on the same
    line. A block still open when the reply ends is kept as well.
    """
    if not response_text:
        return None
    py_blocks: List[str] = []
    any_blocks: List[str] = []
    in_fence = False
    is_py = False
    buf: List[str] = []

    def _close_block() -> None:
        code_str = "\n".join(buf).strip()
        if code_str:
            (py_blocks if is_py else any_blocks).append(code_str)

    for raw_line in response_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            tag = stripped.lstrip("`").strip().lower()
            opens_py = tag in ("python", "py") or tag.startswith("python ") or tag.endswith(("```python", "```py"))
            if in_fence:
                _close_block()
                in_fence = opens_py
            else:
                in_fence = True
            is_py = opens_py
            buf = []
        elif in_fence:
            buf.append(raw_line)
    if in_fence:
        _close_block()

    # The last block that parses and holds at least one statement (a block of comments alone runs nothing)
    for group in (py_blocks, any_blocks):
        for cand in reversed(group):
            try:
                if ast.parse(cand).body:
                    return cand
            except SyntaxError:
                continue
    candidates = py_blocks + any_blocks
    return candidates[-1] if candidates else None


class ReplEpisodeAgent:
    """Drives one complete episode via Astra High + persistent REPL + MRSL ledger."""

    def __init__(
        self,
        ctrl: XingHanController,
        ledger: EpisodeWorkspaceLedger,
        gateway_url: str = "http://127.0.0.1:18933",
        model: str = "gpt-6.3-astra",
        max_turns: int = 45,
    ):
        self.ctrl = ctrl
        self.ledger = ledger
        self.llm = PlannerClient(gateway_url=gateway_url, model=model, workspace_cwd=str(ledger.root))
        self.sandbox = EpisodeSandbox(ctrl)
        self.max_turns = max_turns
        self.max_episode_wall_s = float(os.environ.get("XINGHAN_MAX_EP_WALL_S", "10800.0"))

    def _build_full_mrsl_recovery_prompt(self, last_repl_output: str, images: List[Dict[str, str]], img_labels: List[str]) -> Tuple[str, List[Dict[str, str]]]:
        """Build a self-contained MRSL prompt (with full Task Plan & Progress Checklist, recent quantitative
        deviations, 3D object belief table, and latest <=3 keyframes) after 12->3 image pruning or session recovery.
        """
        hist_lines = []
        for h in self.ledger.history[-8:]:
            obj_sfx = f" | OBJ_VISUAL_RESIDUAL=[{h.obj_visual_residual}]" if h.obj_visual_residual else ""
            hist_lines.append(
                f"  T{h.turn} [{h.step_start}->{h.step_end}|{h.verdict}]: {h.action_summary} | "
                f"Expected: {h.expected_summary} => Actual: {h.actual_summary} "
                f"(wrist_tcp_err_mm={h.delta_xyz_mm}, jaw_mm={h.jaw_gap_mm}, lag={h.peak_lag_mm:.2f}mm){obj_sfx}"
            )
        hist_block = "=== COMPACT EPISODE ACTION & RESIDUAL HISTORY (MRSL SNAPSHOT) ===\n" + (
            "\n".join(hist_lines) if hist_lines else "(none yet)"
        )
        parts = [
            SYSTEM_PROMPT,
            self.ledger.format_initial_header(),
            hist_block,
            self.sandbox.summarize_namespace(),
        ]
        anom = getattr(self.ctrl, "last_anomaly", None)
        if isinstance(anom, dict) and anom.get("anomaly"):
            parts.append(
                f"=== LATEST ANOMALY TELEMETRY ===\n"
                f"  anomaly={anom.get('anomaly')}, arm={anom.get('arm')}, "
                f"in_hand_rot_deg={anom.get('in_hand_rot_deg')}, jaw_mm={anom.get('jaw_mm')}, "
                f"holding_state={anom.get('holding_state')}"
            )
        if last_repl_output:
            parts.append(f"{REPL_OUTPUT_HEADER}\n{last_repl_output}")
        parts.append(self.ledger.format_turn_ledger_text(self.ctrl.bridge.step_count, self.ctrl.robot_state_summary()))
        parts.append(f"Attached latest keyframe images ({len(images)}): {', '.join(img_labels)}")
        parts.append(
            "Continue cleanly from the active step in 【Task Plan & Progress Checklist】 above, call `ctrl.update_plan(...)` "
            "as subgoals complete or adjust, and emit ONE ```python ... ``` block. "
            "Use the live notebook inventory above. Check state keys before reusing them."
        )
        return "\n\n".join(parts), images

    def _ensure_terminal_contract_once(self) -> None:
        """Execute `ctrl.finish()` once if the episode has not already finished at the current simulator step."""
        cur_step = self.ctrl.bridge.step_count
        if (
            self.ledger.history
            and self.ledger.history[-1].step_end == cur_step
            and self.ledger.history[-1].action_summary.startswith("finish(")
        ):
            return
        try:
            self.ctrl.begin_code_block()
            self.ctrl.finish()
        except Exception as exc:
            if "Episode cancelled" not in str(exc):
                print(f"[xinghan-repl] terminal finish skipped: {exc}", flush=True)

    def run(self) -> None:
        try:
            with self.sandbox.listening() as endpoint:
                self.llm.notebook = endpoint
                self._run()
        finally:
            self.sandbox.close()

    def _run(self) -> None:
        ep_t0 = time.monotonic()
        completed_done = False
        try:
            self.llm.open_session()
            last_repl_output = ""
            last_sent_head_step = -1
            prev_turn_step = -1
            zero_step_streak = 0
            for turn in range(self.max_turns):
                if (time.monotonic() - ep_t0 - getattr(self.llm, "suspended_s", 0.0)) >= self.max_episode_wall_s:
                    print(
                        f"[xinghan-repl] soft wall-clock budget ({self.max_episode_wall_s:.0f}s) reached at turn={turn} "
                        f"sim_step={self.ctrl.bridge.step_count}; committing terminal posture cleanly.",
                        flush=True,
                    )
                    self._ensure_terminal_contract_once()
                    completed_done = True
                    break

                obs = self.ctrl.bridge.latest_obs()
                paths = self.ctrl._record_obs(obs, save_disk=True)
                cur_step = self.ctrl.bridge.step_count
                if turn > 0:
                    if cur_step == prev_turn_step:
                        zero_step_streak += 1
                    else:
                        zero_step_streak = 0
                previous_view = prev_turn_step
                prev_turn_step = cur_step

                # Latest keyframe bundle (always used if session rotates/rebuilds)
                recovery_images: List[Dict[str, str]] = []
                recovery_labels: List[str] = []
                if "cam_head" in paths:
                    recovery_images.append(self.ledger.encode_image_b64(paths["cam_head"]))
                    recovery_labels.append(f"cam_head (step {cur_step})")

                images: List[Dict[str, str]] = []
                img_labels: List[str] = []
                if turn == 0:
                    for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                        if cam in paths:
                            images.append(self.ledger.encode_image_b64(paths[cam]))
                            img_labels.append(f"{cam} (step 0)")
                    last_sent_head_step = 0
                    demo_kf = getattr(self.ledger, "demo_keyframes", None)
                    if demo_kf and demo_kf.get("path"):
                        try:
                            images.append(self.ledger.encode_image_b64(str(demo_kf["path"])))
                            img_labels.append("demo_ref/demo_keyframes.jpg (reference demonstration keyframe sheet, NOT the live scene)")
                            if demo_kf.get("contact_path"):
                                images.append(self.ledger.encode_image_b64(str(demo_kf["contact_path"])))
                                img_labels.append("demo_ref/contact_views.jpg (reference only, independent zooms, "
                                                  "jaw slope is absolute elevation of the closing axis above horizontal)")
                        except Exception:
                            pass
                else:
                    step_advanced = (cur_step != last_sent_head_step)
                    added_paths: set = set()
                    # Avoid re-sending duplicate cam_head on 0-step computation/error turns where sim_step did not advance
                    if "cam_head" in paths and step_advanced:
                        images.append(recovery_images[0] if recovery_images else self.ledger.encode_image_b64(paths["cam_head"]))
                        img_labels.append(f"cam_head (step {cur_step})")
                        added_paths.add(os.path.realpath(paths["cam_head"]))
                        last_sent_head_step = cur_step

                    # Deduplicate user/primitive pending images (up to 4 most recent distinct attachments)
                    dedup_pending: List[str] = []
                    for p_raw in reversed(self.ctrl.pending_images):
                        rp_p = os.path.realpath(str(p_raw))
                        if rp_p not in added_paths and rp_p not in dedup_pending:
                            dedup_pending.append(rp_p)
                        if len(dedup_pending) >= 4:
                            break
                    dedup_pending.reverse()
                    for p in dedup_pending:
                        try:
                            b64 = self.ledger.encode_image_b64(p)
                            images.append(b64)
                            added_paths.add(p)
                            lbl = os.path.basename(p)
                            img_labels.append(lbl)
                            if len(recovery_images) < 3:
                                recovery_images.append(b64)
                                recovery_labels.append(lbl)
                        except Exception:
                            pass
                    self.ctrl.pending_images.clear()

                    # Event-driven active wrist camera auto-attachment when sim_step advanced:
                    # attach active wrist view on grasp/contact/drop/slip events, active holding, or close dual-arm proximity.
                    ev_cam = getattr(self.ctrl, "last_event_wrist_cam", None)
                    self.ctrl.last_event_wrist_cam = None
                    if step_advanced:
                        auto_wrist_cams: List[str] = []
                        if ev_cam in ("cam_left_wrist", "cam_right_wrist"):
                            auto_wrist_cams.append(ev_cam)
                        for arm_w in ("left", "right"):
                            wc = f"cam_{arm_w}_wrist"
                            if self.ctrl._holding.get(arm_w) is not None and wc not in auto_wrist_cams:
                                auto_wrist_cams.append(wc)
                        if not auto_wrist_cams:
                            try:
                                pL = np.asarray(self.ctrl.get_tcp_pose("left")["tcp_m"], dtype=np.float64)
                                pR = np.asarray(self.ctrl.get_tcp_pose("right")["tcp_m"], dtype=np.float64)
                                if float(np.linalg.norm(pL - pR)) < 0.22:
                                    auto_wrist_cams.append("cam_left_wrist")
                            except Exception:
                                pass
                        for wc in auto_wrist_cams:
                            if len(images) >= 4 or wc not in paths:
                                break
                            rp_w = os.path.realpath(paths[wc])
                            if rp_w in added_paths:
                                continue
                            try:
                                b64_w = self.ledger.encode_image_b64(rp_w)
                                images.append(b64_w)
                                added_paths.add(rp_w)
                                lbl_w = f"{wc} (step {cur_step})"
                                img_labels.append(lbl_w)
                                if len(recovery_images) < 3:
                                    recovery_images.append(b64_w)
                                    recovery_labels.append(lbl_w)
                            except Exception:
                                pass
                    else:
                        # Even on 0-step turns, include any active holding wrist camera in `recovery_images` in case of HTTP 404 rebuild
                        for arm_w in ("left", "right"):
                            wc = f"cam_{arm_w}_wrist"
                            if len(recovery_images) < 3 and self.ctrl._holding.get(arm_w) is not None and wc in paths:
                                try:
                                    recovery_images.append(self.ledger.encode_image_b64(paths[wc]))
                                    recovery_labels.append(f"{wc} (step {cur_step})")
                                except Exception:
                                    pass

                terminal_view = bool(self.ledger.history and self.ledger.history[-1].step_end == cur_step
                                     and self.ledger.history[-1].action_summary.startswith("finish("))
                parts: List[str] = []
                if turn == 0:
                    parts.append(SYSTEM_PROMPT)
                    parts.append(self.ledger.format_initial_header())
                if last_repl_output:
                    parts.append(f"{REPL_OUTPUT_HEADER} (includes your own printed claims)\n{last_repl_output}")
                self.ctrl.refresh_object_cloud_notes()
                comparison = self.ctrl.refresh_release_checks()
                if turn and previous_view != cur_step and len(images) < 4:
                    try:
                        if terminal_view and self.ledger.step_paths.get(0, {}).get("cam_head"):
                            images.append(self.ledger.encode_image_b64(self.ledger.step_paths[0]["cam_head"]))
                            img_labels.append("Initial live scene at step 0 for identity and preservation only")
                        elif comparison is None:
                            board = self.ctrl._scene_comparison(previous_view)
                            if board is not None:
                                images.append(self.ledger.encode_image_b64(board[:, :, ::-1]))
                                img_labels.append("Head crops ranked by visible change, earlier above current. "
                                                  "Use original pixel ranges on labels. Changes can include shadows.")
                    except Exception as exc:
                        print(f"[xinghan-repl] view comparison skipped: {type(exc).__name__}", flush=True)
                if comparison is not None and len(images) < 4:
                    images.append(self.ledger.encode_image_b64(comparison[:, :, ::-1]))
                    img_labels.append("Release regions, before and after (steps on each crop)")
                parts.append(self.ledger.format_turn_ledger_text(cur_step, self.ctrl.robot_state_summary(), compact=terminal_view))
                if turn and terminal_view:
                    parts.append("Re-read the original requirements before deciding whether to stop. "
                                 "Account for everything that must remain unchanged as well as everything moved. "
                                 "Find evidence in the final views, including any earlier progress since lost. "
                                 "If unresolved and a worthwhile correction is possible, continue from this posture.\n"
                                 + (self.ledger.detailed_instruction or self.ledger.instruction))
                elif turn:
                    parts.append("Live requirements including preservation conditions\n" +
                                 (self.ledger.detailed_instruction or self.ledger.instruction))
                if img_labels:
                    parts.append(f"Attached images ({len(images)}): {', '.join(img_labels)}")
                else:
                    parts.append("Attached images (0): (sim_step unchanged since previous turn — previous view still current)")
                if zero_step_streak and not terminal_view:
                    parts.append(
                        f"[PROGRESSION NOTICE] {zero_step_streak} consecutive 0-step turns have elapsed without advancing `sim_step`. "
                        "Use built-in deterministic solvers (`ctrl.solve_pose`, `ctrl.handover`, `ctrl.solve_pick_and_orient`, `ctrl.detect_table_foreground`) "
                        "to resolve uncertainty. Advance when geometry is supported. Avoid repeating equivalent queries."
                    )
                if terminal_view:
                    parts.append("Check independently of your previous labels. For each requested relation, "
                                 "distinguish visible facts, occlusions and assumptions. Recheck uncertain geometry "
                                 "using saved views before disturbing correct progress. Reply DONE alone if finished. "
                                 "Otherwise emit one Python block to check or correct.")
                elif turn == 0:
                    parts.append(
                        "Check the live scene and demonstration. For objects changing orientation, specify the signed final direction and how the chosen grasp or transfer will produce it. Then submit ONE ```python ... ``` block "
                        "that calls `ctrl.set_plan([...], goal_criteria=...)` and executes Step 0 of your plan."
                    )
                else:
                    parts.append(
                        "Assess progress against 【Task Plan & Progress Checklist】, update plan status via `ctrl.update_plan(...)`, "
                        "and use the notebook to resolve uncertainties before submitting ONE ```python ... ``` action block (or reply `DONE` once visually verified complete after `ctrl.finish()`)."
                    )
                prompt_text = "\n\n".join(parts)

                # The controller is idle while the planner thinks: fuse stored wrist frames into the 3D map
                bg_started = False
                try:
                    bg_started = bool(self.ctrl.start_background_fusion())
                except Exception as exc:
                    print(f"[xinghan-repl] turn={turn} background fusion not started: {exc}", flush=True)
                try:
                    with self.sandbox.decision():
                        reply = self.llm.chat(
                            prompt_text,
                            images=images,
                            rebuild_context_fn=lambda: self._build_full_mrsl_recovery_prompt(last_repl_output, recovery_images, recovery_labels),
                        )
                finally:
                    try:
                        bg = self.ctrl.stop_background_fusion()
                        if bg_started and (bg.get("frames") or bg.get("error")):
                            print(f"[xinghan-repl] turn={turn} background_fuse={bg}", flush=True)
                    except Exception as exc:
                        print(f"[xinghan-repl] turn={turn} background fusion stop failed: {exc}", flush=True)
                resp_text = strip_imagined_turns(reply.get("text", ""))
                lat = reply.get("latency_s", 0.0)
                code = extract_python_block(resp_text)
                print(
                    f"[xinghan-repl] turn={turn} sim_step={self.ctrl.bridge.step_count} "
                    f"llm_s={lat} tools={reply.get('tool_calls', 0)} retries={reply.get('retries_used', 0)} has_code={bool(code)} imgs={len(images)}",
                    flush=True,
                )

                if not code:
                    if resp_text.strip().strip("*` .").upper() == "DONE":
                        self._ensure_terminal_contract_once()
                        if not terminal_view and self.ctrl.bridge.step_count != cur_step:
                            last_repl_output = "Terminal posture executed. Check the resulting scene."
                            continue
                        completed_done = True
                        print(f"[xinghan-repl] episode DONE at turn={turn} sim_step={self.ctrl.bridge.step_count}", flush=True)
                        break
                    last_repl_output = "Reply with a single executable Python block, or DONE alone after visual verification."
                    continue

                step_before_exec = int(self.ctrl.bridge.step_count)
                ok, out = self.sandbox.execute(code)
                if int(self.ctrl.bridge.step_count) > step_before_exec:
                    # Whatever the arms just did moved the wrist cameras: fold those views into the 3D map now
                    fuse = self.ctrl.auto_fuse_scene()
                    if fuse.get("newly_harvested_frames") or not fuse.get("ok"):
                        print(f"[xinghan-repl] turn={turn} auto_fuse={fuse}", flush=True)
                status = "OK" if ok else "ERROR"
                out_log = out[:240] if ok else out[-420:]
                print(f"[xinghan-repl] turn={turn} exec={status} step_now={self.ctrl.bridge.step_count} out={out_log!r}", flush=True)
                last_repl_output = f"[{status}] {out}" if out else f"[{status}] (no stdout)"

            if not completed_done:
                self._ensure_terminal_contract_once()
        except Exception as exc:
            if "Episode cancelled" not in str(exc):
                print(f"[xinghan-repl] episode loop terminated with error: {exc}", flush=True)
        finally:
            self.ctrl.bridge.mark_finished()
            self.llm.close()

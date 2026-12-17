"""Test-time summary of an official demonstration, built inside the current episode.

After `reset()`, the episode's instruction is matched against the official demonstration dataset and up to
three matching demonstrations are read. From their joint trajectories only an abstract description is kept:
which arm(s) act and in what order, the bands of approach pitch, the sequence of gripper open/close
phases, and the kind of motion (transfer, handover, repeated wrist turns, pouring, striking, closed-jaw
pushing). No positions or action sequences are kept or replayed; every target is perceived live.
Nothing is cached between calls or episodes, and no task names appear in this module.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .calibration import PAD_CENTER_X, Step0Calibrator
from .kinematics_gjk import GRIPPER_MAX_OPEN_MM, estimated_jaw_gap_mm


# Live camera name -> dataset video feature key.
_DEMO_VIDEO_KEYS = {
    "cam_head": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}


def _tokenize_instruction(text: str) -> List[str]:
    clean = re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()
    stop = {"the", "a", "an", "to", "into", "onto", "on", "in", "of", "and", "then", "all", "from", "with", "by"}
    toks = [w for w in clean.split() if w and w not in stop]
    return toks or clean.split()


def _detect_gripper_events(cmd: np.ndarray, state_g: np.ndarray, min_change: float = 0.14) -> List[Dict[str, Any]]:
    """Detect settled gripper close/open transitions from normalized gripper command & state."""
    n = len(cmd)
    if n < 6:
        return []
    still = np.r_[True, np.abs(np.diff(cmd)) < 0.006]
    runs: List[Tuple[int, int, float]] = []
    t = 0
    while t < n:
        if still[t]:
            s = t
            while t < n and still[t]:
                t += 1
            if (t - s) >= 4 or s == 0 or t == n:
                runs.append((s, t - 1, float(np.median(cmd[s:t]))))
        else:
            t += 1

    # A command that swings to an extreme for fewer frames than a plateau (e.g. open for 2-3 frames to
    # drop a payload, then close again) is still a real transition: insert the turning point as a level.
    levels: List[Tuple[int, int, float, bool]] = []
    for idx, (s0, e0, lv0) in enumerate(runs):
        levels.append((s0, e0, lv0, False))
        if idx + 1 >= len(runs):
            break
        s1, _, lv1 = runs[idx + 1]
        if s1 - e0 >= 3:
            seg = cmd[e0 : s1 + 1]
            i_hi, i_lo = int(np.argmax(seg)), int(np.argmin(seg))
            # Only a substantial swing counts; small re-squeeze blips of the recorded command do not.
            brief_change = max(0.35, 2.0 * min_change)
            if float(seg[i_hi]) > max(lv0, lv1) + brief_change:
                levels.append((e0 + i_hi, e0 + i_hi, float(seg[i_hi]), True))
            elif float(seg[i_lo]) < min(lv0, lv1) - brief_change:
                levels.append((e0 + i_lo, e0 + i_lo, float(seg[i_lo]), True))

    raw_ev: List[Dict[str, Any]] = []
    for (_, e0, lv0, _), (s1, _, lv1, brief) in zip(levels, levels[1:]):
        if abs(lv1 - lv0) <= min_change:
            continue
        kind = "CLOSE" if lv1 < lv0 else "OPEN"
        w = state_g[s1 : min(n, s1 + 2)] if brief else state_g[min(n - 1, s1 + 3) : min(n, s1 + 14)]
        gap_mm = estimated_jaw_gap_mm(float(np.median(w)), g_cmd=float(lv1)) if len(w) else estimated_jaw_gap_mm(lv1, g_cmd=float(lv1))
        raw_ev.append({
            "frame": int(s1),
            "start_frame": int(e0),
            "kind": kind,
            "cmd": round(lv1, 2),
            "settled_gap_mm": round(gap_mm, 1),
        })

    merged: List[Dict[str, Any]] = []
    for e in raw_ev:
        if merged and merged[-1]["kind"] == e["kind"] and (e["start_frame"] - merged[-1]["frame"]) <= 10:
            merged[-1] = dict(e, start_frame=merged[-1]["start_frame"])
        else:
            merged.append(e)
    return merged


def _qualitative_workspace_zone(pt_xyz: np.ndarray) -> str:
    """Map a 3D TCP event location to a strictly coordinate-free qualitative workspace region label."""
    x = float(pt_xyz[0])
    y = float(pt_xyz[1])
    if x < -0.18:
        lat = "far-left"
    elif x < -0.05:
        lat = "mid-left"
    elif x <= 0.05:
        lat = "center"
    elif x <= 0.18:
        lat = "mid-right"
    else:
        lat = "far-right"

    if y < -0.04:
        dep = "proximal-near-base"
    elif y <= 0.07:
        dep = "table-midline"
    else:
        dep = "distal-far"
    return f"{lat}/{dep}"


def _analyze_single_demo(
    state: np.ndarray,
    action: np.ndarray,
    cal: Step0Calibrator,
) -> Dict[str, Any]:
    """Compute coordinate-free kinematic & phase topology from one (T, 14) LeRobot state/action array."""
    n = len(state)
    tcp: Dict[str, np.ndarray] = {}
    tool_ax: Dict[str, np.ndarray] = {}
    jaw_ax: Dict[str, np.ndarray] = {}
    pitch_deg: Dict[str, np.ndarray] = {}
    events: Dict[str, List[Dict[str, Any]]] = {}
    path_m: Dict[str, float] = {}
    peak_speed: Dict[str, float] = {}
    j6_cum_deg: Dict[str, float] = {}
    j6_net_deg: Dict[str, float] = {}

    for k, arm in enumerate(("left", "right")):
        q_traj = state[:, 7 * k : 7 * k + 6].astype(np.float64)
        g_state = state[:, 7 * k + 6].astype(np.float64)
        g_cmd = action[:, 7 * k + 6].astype(np.float64)

        pts = np.empty((n, 3), dtype=np.float64)
        axs = np.empty((n, 3), dtype=np.float64)
        jaws = np.empty((n, 3), dtype=np.float64)
        pitches = np.empty(n, dtype=np.float64)
        for i in range(n):
            T6 = cal.get_link6_T_world(arm, q_traj[i])
            R6 = T6[:3, :3]
            pts[i] = T6[:3, 3] + R6[:, 0] * PAD_CENTER_X
            axs[i] = R6[:, 0]
            jaws[i] = R6[:, 1]
            pitches[i] = math.degrees(math.asin(float(np.clip(-R6[2, 0], -1.0, 1.0))))

        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1) if n > 1 else np.zeros(1)
        tcp[arm] = pts
        tool_ax[arm] = axs
        jaw_ax[arm] = jaws
        pitch_deg[arm] = pitches
        path_m[arm] = float(diffs.sum())
        peak_speed[arm] = float(diffs.max() * 25.0) if len(diffs) else 0.0
        events[arm] = _detect_gripper_events(g_cmd, g_state)

        dj6 = np.diff(q_traj[:, 5]) if n > 1 else np.zeros(1)
        j6_cum_deg[arm] = float(np.degrees(np.abs(dj6).sum()))
        j6_net_deg[arm] = float(np.degrees(dj6.sum()))

    active_arms = [a for a in ("left", "right") if path_m[a] > 0.045]

    # Detect bimanual handover: arm A closes -> arms approach within <11cm -> arm B closes & arm A opens nearby
    handover_info: Optional[str] = None
    inter_tcp_dist = np.linalg.norm(tcp["left"] - tcp["right"], axis=1)
    min_inter_m = float(inter_tcp_dist.min()) if n > 0 else 1.0
    if len(active_arms) == 2 and min_inter_m < 0.12:
        all_ev = sorted(
            [(e["frame"], arm, e["kind"], e["settled_gap_mm"]) for arm in ("left", "right") for e in events[arm]],
            key=lambda x: x[0],
        )
        for idx in range(len(all_ev) - 1):
            f1, a1, k1, _ = all_ev[idx]
            f2, a2, k2, _ = all_ev[idx + 1]
            if a1 != a2 and abs(f2 - f1) <= 35:
                f_mid = (f1 + f2) // 2
                if float(inter_tcp_dist[min(n - 1, f_mid)]) < 0.12:
                    if k1 == "CLOSE" and k2 == "OPEN":
                        # Receiver closed, donor opened -> donor is a2, receiver is a1
                        donor, recv = a2, a1
                    elif k1 == "OPEN" and k2 == "CLOSE":
                        donor, recv = a1, a2
                    else:
                        continue
                    p_d = round(float(pitch_deg[donor][f_mid]), 0)
                    p_r = round(float(pitch_deg[recv][f_mid]), 0)
                    handover_info = (
                        f"ArmA(source_side)->handover->ArmB(target_side) "
                        f"(donor_pitch_at_handover~{p_d:.0f}deg, receiver_pitch~{p_r:.0f}deg; "
                        f"choose L/R from live object & target x-coordinates)"
                    )
                    break

    # Detect multi-stroke ratcheting rotation clustered by spatial engagement site (zero coordinates emitted!)
    ratchet_notes: List[str] = []
    for arm in ("left", "right"):
        evs = events[arm]
        close_frames = [e["frame"] for e in evs if e["kind"] == "CLOSE"]
        open_frames = [e["frame"] for e in evs if e["kind"] == "OPEN"]
        rot_strokes = 0
        signed_yaw_sum = 0.0
        dz_sum_m = 0.0
        sites_xy: List[np.ndarray] = []
        for cf in close_frames:
            nxt_opens = [of for of in open_frames if of > cf]
            ef = nxt_opens[0] if nxt_opens else (n - 1)
            if ef > cf + 3:
                # Measure jaw-axis azimuthal rotation in world XY while closed
                j0 = jaw_ax[arm][cf, :2]
                j1 = jaw_ax[arm][ef, :2]
                if np.linalg.norm(j0) > 0.2 and np.linalg.norm(j1) > 0.2:
                    ang = math.degrees(math.atan2(j0[0] * j1[1] - j0[1] * j1[0], j0[0] * j1[0] + j0[1] * j1[1]))
                else:
                    ang = 0.0
                xy_drift = float(np.linalg.norm(tcp[arm][ef, :2] - tcp[arm][cf, :2]))
                if abs(ang) > 35.0 and xy_drift < 0.025:
                    rot_strokes += 1
                    signed_yaw_sum += ang
                    dz_sum_m += float(tcp[arm][ef, 2] - tcp[arm][cf, 2])
                    cur_xy = tcp[arm][cf, :2]
                    if not any(float(np.linalg.norm(cur_xy - sxy)) < 0.045 for sxy in sites_xy):
                        sites_xy.append(cur_xy.copy())
        if rot_strokes >= 3 or (rot_strokes >= 1 and j6_cum_deg[arm] > 320.0):
            n_sites = max(1, len(sites_xy))
            deg_per_site = round((signed_yaw_sum / float(n_sites)) / 10.0) * 10.0
            dz_per_rev = (dz_sum_m / max(0.5, abs(signed_yaw_sum) / 360.0)) if abs(signed_yaw_sum) > 90.0 else 0.0
            dir_lbl = "CW_from_above(total_deg<0)" if signed_yaw_sum < 0 else "CCW_from_above(total_deg>0)"
            dz_note = f",dz_per_360_m~{dz_per_rev:+.003f}" if abs(dz_per_rev) >= 0.0005 else ""
            ratchet_notes.append(
                f"{arm}:{max(rot_strokes, 2)}_strokes_across_{n_sites}_site(s)"
                f"(net_total_deg_per_site~{deg_per_site:+.0f}deg{dz_note},{dir_lbl})"
            )

    # Detect grasp/engagement pitch bands (zero coordinates!)
    pitch_notes: List[str] = []
    for arm in active_arms:
        close_evs = [e for e in events[arm] if e["kind"] == "CLOSE"]
        open_evs = [e for e in events[arm] if e["kind"] == "OPEN"]
        c_pitches = [float(pitch_deg[arm][min(n - 1, e["frame"])]) for e in close_evs]
        if c_pitches:
            lo_p, hi_p = round(min(c_pitches), 0), round(max(c_pitches), 0)
            p_band = f"{lo_p:.0f}..{hi_p:.0f}deg" if abs(hi_p - lo_p) >= 6 else f"~{0.5*(lo_p+hi_p):.0f}deg"
            # Compute minimum pitch strictly during closed/holding intervals (excluding idle home return!)
            held_pitches: List[float] = []
            for ce in close_evs:
                cf = min(n - 1, int(ce["frame"]))
                nxt_o = [int(oe["frame"]) for oe in open_evs if int(oe["frame"]) > cf]
                ef = min(n, nxt_o[0] if nxt_o else n)
                if ef > cf + 1:
                    held_pitches.extend(pitch_deg[arm][cf:ef].tolist())
            min_act_p = round(float(np.percentile(held_pitches, 8)), 0) if len(held_pitches) >= 4 else lo_p
            extra = f" (reaches horizontal pitch~{min_act_p:.0f}deg while holding)" if min_act_p < 18.0 and hi_p > 30.0 else ""
            pitch_notes.append(f"{arm}_close_pitch={p_band}{extra}")
        else:
            med_p = round(float(np.median(pitch_deg[arm])), 0)
            pitch_notes.append(f"{arm}_non_prehensile_pitch~{med_p:.0f}deg")

    # Motion performed while the jaws stay closed (coordinate-free: angles, relative lengths, speeds).
    closed_motion_notes: List[str] = []
    closed_intervals = sorted(
        [(int(e["frame"]), arm, i_ev) for arm in ("left", "right") for i_ev, e in enumerate(events[arm]) if e["kind"] == "CLOSE"]
    )
    for seq_no, (cf_raw, arm, i_ev) in enumerate(closed_intervals, start=1):
        ev = events[arm][i_ev]
        nxt_open = next((e for e in events[arm][i_ev + 1 :] if e["kind"] == "OPEN"), None)
        cf = min(n - 1, cf_raw)
        ef = min(n - 1, int(nxt_open["frame"])) if nxt_open else n - 1
        if ef - cf < 6:
            continue
        k_arm = 0 if arm == "left" else 1
        z = tcp[arm][:, 2]
        vz = np.diff(z) * 25.0
        seg_p = pitch_deg[arm][cf : ef + 1]
        parts: List[str] = []
        if abs(float(seg_p[-1] - seg_p[0])) >= 25.0 or float(seg_p.max() - seg_p.min()) >= 35.0:
            parts.append(
                f"wrist pitch {float(seg_p[0]):.0f}->{float(seg_p[-1]):.0f}deg (range {float(seg_p.min()):.0f}..{float(seg_p.max()):.0f})"
            )
        j6_net = math.degrees(float(state[ef, 7 * k_arm + 5] - state[cf, 7 * k_arm + 5]))
        if abs(j6_net) >= 60.0:
            parts.append(f"flange roll net {j6_net:+.0f}deg")
        # Descending runs of the tool point inside the interval: (start, end, drop_m, peak_down_speed_mps)
        runs: List[Tuple[int, int, float, float]] = []
        f = cf
        while f < ef:
            if vz[f] < -0.02:
                s0 = f
                while f < ef and (vz[f] < -0.02 or (f + 1 < ef and vz[f + 1] < -0.02)):
                    f += 1
                runs.append((s0, f, float(z[s0] - z[f]), float(-vz[s0:f].min()) if f > s0 else 0.0))
            else:
                f += 1
        is_object_hold = float(ev["settled_gap_mm"]) > 1.5
        big_runs = [r for r in runs if r[2] >= 0.025]
        fast_runs = [r for r in big_runs if r[3] >= 0.25]
        if len(fast_runs) >= 2:
            parts.append(
                f"{len(fast_runs)} fast downward strokes (~{1000.0 * float(np.median([r[2] for r in fast_runs])):.0f}mm each, "
                f"peak ~{float(np.median([r[3] for r in fast_runs])):.2f}m/s)"
            )
        elif len(big_runs) >= 2 and not is_object_hold:
            low = z[cf : ef + 1] <= float(z[cf : ef + 1].min()) + 0.015
            parts.append(
                f"{len(big_runs)} descend-to-contact cycles with lifts in between (pitch ~{float(np.median(seg_p[low])):.0f}deg while low)"
            )
        elif big_runs:
            r_last = big_runs[-1]
            before_release = nxt_open is not None and ef - r_last[1] <= 15
            # An unhurried set-down just before opening is ordinary placing and carries no extra information.
            if parts or r_last[3] >= 0.25 or not before_release:
                when = " right before release" if before_release else ""
                parts.append(f"descent ~{1000.0 * r_last[2]:.0f}mm at peak {r_last[3]:.2f}m/s{when}")
        if parts:
            tag = "L" if arm == "left" else "R"
            kind = f"HOLD(gap~{float(ev['settled_gap_mm']):.0f}mm)" if is_object_hold else "CLOSED_JAW"
            closed_motion_notes.append(f"#{seq_no} {tag}_{kind} for {ef - cf} steps: " + "; ".join(parts))

    # Build compact coordinate-free phase sequence & qualitative workspace zone tags (zero numeric coordinates!)
    timeline = sorted(
        [(e["frame"], arm, e["kind"], e["settled_gap_mm"], round(float(pitch_deg[arm][min(n - 1, e["frame"])]), 0))
         for arm in ("left", "right") for e in events[arm]],
        key=lambda x: x[0],
    )
    phase_tokens: List[str] = []
    qualitative_event_zones: List[Tuple[str, str]] = []
    for f_ev, arm, kind, gap, p_at in timeline[:10]:
        tag = "L" if arm == "left" else "R"
        f_clamped = min(n - 1, max(0, int(f_ev)))
        q_zone = _qualitative_workspace_zone(tcp[arm][f_clamped])
        if kind == "CLOSE":
            has_later_open = any((f2 > f_ev and a2 == arm and k2 == "OPEN") for f2, a2, k2, _, _ in timeline)
            if gap <= 1.5 and not has_later_open:
                phase_tokens.append(f"{tag}_CLOSE_PUSHER(pitch~{p_at:.0f}deg)")
                qualitative_event_zones.append((f"{tag}_PUSHER", q_zone))
            elif gap <= 1.5:
                phase_tokens.append(f"{tag}_CLOSE_TIGHT_OR_PUSHER(pitch~{p_at:.0f}deg)")
                qualitative_event_zones.append((f"{tag}_CLOSE_TIGHT_OR_PUSHER", q_zone))
            else:
                phase_tokens.append(f"{tag}_GRASP(gap~{gap:.0f}mm,pitch~{p_at:.0f}deg)")
                qualitative_event_zones.append((f"{tag}_GRASP", q_zone))
        else:
            phase_tokens.append(f"{tag}_RELEASE(pitch~{p_at:.0f}deg)")
            qualitative_event_zones.append((f"{tag}_RELEASE", q_zone))
    if len(timeline) > 10:
        phase_tokens.append(f"...(+{len(timeline) - 10}_more_transitions)")
    if not phase_tokens:
        for arm in active_arms:
            tag = "L" if arm == "left" else "R"
            phase_tokens.append(f"{tag}_CONTINUOUS_CONTACT_OR_PUSH(peak_v={peak_speed[arm]:.2f}m/s)")

    if not active_arms:
        arm_mode = "STATIONARY"
    elif len(active_arms) == 1:
        arm_mode = "SINGLE_ARM (choose L/R from live target x-coordinate)"
    elif handover_info:
        arm_mode = "BIMANUAL_WITH_HANDOVER"
    else:
        arm_mode = "BIMANUAL_COOPERATIVE"

    return {
        "length_steps": n,
        "arm_mode": arm_mode,
        "handover": handover_info,
        "pitch_notes": pitch_notes,
        "ratchet_notes": ratchet_notes,
        "closed_motion_notes": closed_motion_notes,
        "phase_tokens": phase_tokens,
        "qualitative_event_zones": qualitative_event_zones,
        "max_peak_speed_mps": round(max(peak_speed.values()), 2),
    }


def _caption_match(instruction, captions):
    """Rank distinct official captions using only the current description.

    Weight terms by how distinctive they are in the caption corpus. The
    leading phrase often gives the objective, with constraints later on.
    Long instructions should not be rejected for having extra words.
    """
    def words(text):
        skip = set("it its them their this that which for after when before as an other while at "
                   "one only through by both using each from during than same over under without "
                   "also ensure if".split())
        return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
                for w in _tokenize_instruction(text) if w not in skip]

    captions = list(dict.fromkeys(captions))
    query = words(instruction)
    if not query or not captions:
        return None
    terms = {c: set(words(c)) for c in captions}
    df = Counter(w for bag in terms.values() for w in bag)
    weight = {w: (1 + math.log((1 + len(terms)) / (1 + n))) ** 2 for w, n in df.items()}
    counts = Counter(query)
    lead = words(re.split(r"[.!?\n]", instruction.strip(), maxsplit=1)[0])
    if not lead:
        lead = query
    importance = {w: math.log1p(n) + 1 / (1 + query.index(w))
                  + (1 if w in lead else 0) for w, n in counts.items() if w in df}
    if not importance:
        return None
    norm = math.sqrt(sum(weight[w] * v**2 for w, v in importance.items()))
    def similarity(c):
        bag = terms[c]
        if not bag:
            return 0.
        return sum(weight[w] * importance.get(w, 0.) for w in sorted(bag)) / (
            norm * math.sqrt(sum(weight[w] for w in sorted(bag))))
    ranked = sorted(((similarity(c), c) for c in captions), reverse=True)
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return None
    return ranked[0] if ranked[0][0] > 0 else None


def _match_demo_rows(
    instruction: str,
    dataset_dir: Optional[str],
) -> Optional[Tuple[Path, Any, List[int], float]]:
    """Match the live public instruction against the dataset's episode table.

    Returns `(root, episodes_df, matched_row_indices, best_score)` or None. Nothing is cached.
    """
    if not dataset_dir or not instruction:
        return None
    root = Path(dataset_dir)
    ep_parquet = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    if not ep_parquet.is_file():
        return None
    try:
        import pandas as pd
        import pyarrow.parquet as pq

        want = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"]
        have = set(pq.read_schema(str(ep_parquet)).names)
        for cam in _DEMO_VIDEO_KEYS.values():
            for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                col = f"videos/{cam}/{suffix}"
                if col in have:
                    want.append(col)
        eps_df = pd.read_parquet(ep_parquet, columns=want, engine="pyarrow")
    except Exception:
        return None

    captions = [str(v[0]) if not isinstance(v, str) and hasattr(v, "__len__") and len(v)
                else str(v) for v in eps_df["tasks"].values]
    match = _caption_match(re.sub(r"(?m)^#+[^\n]*", "", instruction).strip(), captions)
    if match is None:
        return None
    top_sc, caption = match
    matched_indices = [idx for idx, c in enumerate(captions) if c == caption]
    return root, eps_df, matched_indices, float(top_sc)


def distill_episode_demo_summary(
    instruction: str,
    dataset_dir: Optional[str],
    enabled: bool = False,
    cal: Optional[Step0Calibrator] = None,
) -> Optional[str]:
    """Read up to three official LeRobot v3.0 parquet episodes matching `instruction` after reset() and
    return a compact, zero-coordinate topological manipulation summary (zero cross-episode cache).
    """
    if not enabled or not dataset_dir or not instruction:
        return None

    matched = _match_demo_rows(instruction, dataset_dir)
    if matched is None:
        return None
    root, eps_df, matched_indices, top_sc = matched
    # Sample up to 3 diverse official demo episodes for this instruction (first, middle, last)
    pick_rows = [matched_indices[0]]
    if len(matched_indices) >= 3:
        mid_i = len(matched_indices) // 2
        if matched_indices[mid_i] not in pick_rows:
            pick_rows.append(matched_indices[mid_i])
        if matched_indices[-1] not in pick_rows:
            pick_rows.append(matched_indices[-1])
    elif len(matched_indices) == 2:
        pick_rows.append(matched_indices[1])

    import pandas as pd

    local_cal = cal if cal is not None else Step0Calibrator()
    analyses: List[Dict[str, Any]] = []

    for r_idx in pick_rows[:3]:
        row = eps_df.iloc[r_idx]
        ep_id = int(row["episode_index"])
        c_idx = int(row["data/chunk_index"])
        f_idx = int(row["data/file_index"])
        d_file = root / "data" / f"chunk-{c_idx:03d}" / f"file-{f_idx:03d}.parquet"
        if not d_file.is_file():
            continue
        try:
            df = pd.read_parquet(
                d_file,
                columns=["frame_index", "observation.state", "action"],
                filters=[("episode_index", "==", ep_id)],
                engine="pyarrow",
            ).sort_values("frame_index")
            if len(df) < 5:
                continue
            st = np.stack(df["observation.state"].values)
            ac = np.stack(df["action"].values)
            analyses.append(_analyze_single_demo(st, ac, local_cal))
        except Exception:
            continue

    if not analyses:
        return None

    a0 = analyses[0]
    # The episode table contains lengths even when only a subset of videos is installed.
    lengths = np.asarray(eps_df.iloc[matched_indices]["length"], float)
    lengths = lengths[np.isfinite(lengths) & (lengths > 0)]
    if not len(lengths):
        lengths = np.array([a["length_steps"] for a in analyses])
    mean_steps = round(float(lengths.mean()))
    max_steps = round(float(lengths.max()))
    quartiles = np.percentile(lengths, [25, 50, 75]).round().astype(int).tolist()
    modes = sorted({a["arm_mode"] for a in analyses})
    handovers = [a["handover"] for a in analyses if a["handover"]]
    ratchets = sorted({r for a in analyses for r in a["ratchet_notes"]})

    lines = [
        f"- Distilled from {len(analyses)} official LeRobot demo(s) (match={top_sc:.2f}, pace across {len(lengths)} recordings at 25Hz: typical_demo_duration~{mean_steps} steps, max_demo_duration~{max_steps} steps, quartiles={quartiles}; ZERO coordinates — perceive all live 3D targets visually):",
        f"  * Arm Coordination Mode: {' / '.join(modes)}" + (f" [{handovers[0]}]" if handovers else ""),
        f"  * Reference Wrist Pitch Profile: {'; '.join(a0['pitch_notes'])}",
    ]
    if a0.get("phase_tokens"):
        lines.append(f"  * Gripper & Contact Phase Topology: {' -> '.join(a0['phase_tokens'])}")

    if a0.get("closed_motion_notes"):
        lines.append(
            "  * Motion While Jaws Closed (same demo, numbered in closing order): " + " | ".join(a0["closed_motion_notes"][:6])
        )

    if ratchets:
        lines.append(
            f"  * Multi-Turn Rotation Signature: {', '.join(ratchets)} (use `ctrl.turn_regrasp()` for high step efficiency)."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Episode-local reference keyframe sheet (visual counterpart of the topology summary)
# ---------------------------------------------------------------------------


def _demo_arm_kinematics(state: np.ndarray, action: np.ndarray, cal: Step0Calibrator) -> Dict[str, Dict[str, Any]]:
    """Per-arm pad-centre TCP track, path length and settled gripper transitions of one demo."""
    n = len(state)
    out: Dict[str, Dict[str, Any]] = {}
    for k, arm in enumerate(("left", "right")):
        q_traj = state[:, 7 * k : 7 * k + 6].astype(np.float64)
        pts = np.empty((n, 3), dtype=np.float64)
        rot = np.empty((n, 3, 3), dtype=np.float64)
        for i in range(n):
            T6 = cal.get_link6_T_world(arm, q_traj[i])
            rot[i] = T6[:3, :3]
            pts[i] = T6[:3, 3] + T6[:3, 0] * PAD_CENTER_X
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1) if n > 1 else np.zeros(1)
        out[arm] = {
            "tcp": pts,
            "rot": rot,
            "path_m": float(diffs.sum()),
            "events": _detect_gripper_events(
                action[:, 7 * k + 6].astype(np.float64), state[:, 7 * k + 6].astype(np.float64)
            ),
        }
    return out


def _select_demo_key_instants(kin: Dict[str, Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Choose <=8 event-driven key instants: first grasp, first/last release (pose + result), up to two
    further grasp sites, final state.

    Selection uses only gripper transitions and TCP motion, so it applies to any manipulation demo.
    """
    transfers: List[Tuple[int, str, int, Optional[int], Optional[int], int, bool]] = []
    for arm in ("left", "right"):
        evs = kin[arm]["events"]
        for i, ev in enumerate(evs):
            if ev["kind"] != "CLOSE":
                continue
            nxt_open = next((e for e in evs[i + 1 :] if e["kind"] == "OPEN"), None)
            # The post-release view may run until this arm next closes on an object (a bare closed-jaw
            # phase in between does not hide the released object behind a new grasp).
            nxt_close = next(
                (e for e in evs[i + 1 :] if e["kind"] == "CLOSE" and float(e["settled_gap_mm"]) > 1.5), None
            )
            f_close = int(ev["frame"])
            f_pre = int(nxt_open["start_frame"]) if nxt_open else None
            f_open = int(nxt_open["frame"]) if nxt_open else None
            f_lim = int(nxt_close["start_frame"]) if (nxt_close and nxt_open and nxt_close["frame"] > nxt_open["frame"]) else n - 1
            if float(ev["settled_gap_mm"]) <= 1.5 and nxt_open is None:
                continue  # closed-jaw pusher that never re-opens: not a pick/release cycle
            transfers.append((f_close, arm, f_close, f_pre, f_open, f_lim, float(ev["settled_gap_mm"]) > 1.5))
    transfers.sort(key=lambda t: t[0])

    last = max(0, n - 1)
    picks: List[Dict[str, Any]] = []

    def _release_panels(tr: Tuple[int, str, int, Optional[int], Optional[int], int, bool], which: str, f_min: int) -> None:
        _, arm, _, f_pre, f_open, f_lim, _ = tr
        if f_pre is None or f_open is None:
            return
        tcp = kin[arm]["tcp"]
        picks.append({
            "frame": max(f_min, f_pre), "cam": f"cam_{arm}_wrist",
            "label": f"{arm} wrist view: just before the jaws open ({which} release pose)",
        })
        # First later instant at which the releasing gripper has cleared the release site.
        p_rel = tcp[min(last, f_open)]
        f_hi = min(last, max(f_open + 4, f_lim))
        f_hi = min(f_hi, f_open + 60)
        f_clear = f_hi
        for f in range(min(last, f_open + 4), f_hi + 1):
            if float(np.linalg.norm(tcp[f] - p_rel)) >= 0.08:
                f_clear = f
                break
        picks.append({
            "frame": f_clear, "cam": "cam_head", "zoom_world": p_rel.copy(),
            "label": f"head view zoomed on the {which} release site after the gripper moved away (result of that release)",
        })

    if transfers:
        first = transfers[0]
        _, arm, f_close, f_pre, _, _, _ = first
        f_grasp = min(last, f_close + 6) if f_pre is None else min(f_close + 6, max(f_close, f_pre - 1))
        picks.append({"frame": f_grasp, "cam": f"cam_{arm}_wrist", "label": f"{arm} wrist view: jaws closed on the object (first grasp)"})
        _release_panels(first, "first", f_grasp + 1)
        # Last release of a held object (a closed-jaw pusher re-opening is not an object release).
        released = [t for t in transfers if t[4] is not None and t[6]] or [t for t in transfers if t[4] is not None]
        if released:
            last_tr = max(released, key=lambda t: int(t[4]))
            if last_tr[4] != first[4]:
                _release_panels(last_tr, "last", 0)
        # Context of further object grasps at other sites (which item of a group is taken): a head view from
        # before that arm reaches the site, zoomed on it, with the later jaw-closing point marked.
        shown_sites = [kin[first[1]]["tcp"][min(last, first[2])]]
        extra = 0
        for tr in transfers[1:]:
            if extra >= 2 or not tr[6]:
                continue
            arm_x, f_cx = tr[1], int(tr[2])
            tcp_x = kin[arm_x]["tcp"]
            p_site = tcp_x[min(last, f_cx)]
            if any(float(np.linalg.norm(p_site - p_s)) < 0.04 for p_s in shown_sites):
                continue
            f_before = None
            for f in range(max(0, f_cx - 3), max(0, f_cx - 90), -1):
                if float(np.linalg.norm(tcp_x[f] - p_site)) >= 0.12:
                    f_before = f
                    break
            if f_before is None:
                continue
            shown_sites.append(p_site)
            extra += 1
            picks.append({
                "frame": f_before, "cam": "cam_head", "zoom_world": p_site.copy(), "mark_world": p_site.copy(),
                "label": f"head view zoomed on a later grasp site before the {arm_x} gripper arrives; the cross marks where its jaws then close",
            })
    else:
        active = max(("left", "right"), key=lambda a: kin[a]["path_m"])
        if kin[active]["path_m"] > 0.045 and n > 12:
            tcp = kin[active]["tcp"]
            f_low = int(np.argmin(tcp[:, 2]))
            picks.append({"frame": f_low, "cam": f"cam_{active}_wrist", "label": f"{active} wrist view at the lowest tool position (contact phase)"})
            picks.append({"frame": int(0.5 * last), "cam": "cam_head", "label": "head view, mid-demonstration"})
    picks.sort(key=lambda pk: int(pk["frame"]))
    picks.append({"frame": last, "cam": "cam_head", "label": "head view: final state when the demonstration ends"})
    return picks[:8]


def _find_ffmpeg_binary(hint: Optional[str] = None) -> Optional[str]:
    import os
    import shutil

    for cand in (hint, os.environ.get("XINGHAN_FFMPEG_BIN"), shutil.which("ffmpeg")):
        if cand and os.path.isfile(str(cand)) and os.access(str(cand), os.X_OK):
            return str(cand)
    return None


def _read_demo_video_frame(
    video_path: Path,
    frame_no: int,
    fps: float = 25.0,
    ffmpeg_bin: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Decode one BGR frame from a concatenated demo video file (None on any failure).

    An external `ffmpeg` binary is preferred (the demo videos are AV1, which many OpenCV builds
    cannot software-decode); OpenCV's bundled decoder is the fallback.
    """
    try:
        import cv2
    except Exception:
        return None
    target = int(max(0, frame_no))
    ff = _find_ffmpeg_binary(ffmpeg_bin)
    if ff is not None:
        try:
            import subprocess

            # Input seeking returns the first frame whose timestamp is >= the requested time.
            t_s = max(0.0, (target - 0.5) / float(max(1.0, fps)))
            proc = subprocess.run(
                [ff, "-v", "error", "-nostdin", "-ss", f"{t_s:.4f}", "-i", str(video_path),
                 "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=40.0, check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                frame = cv2.imdecode(np.frombuffer(proc.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None and frame.size > 0:
                    return frame
        except Exception:
            pass
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target if total <= 0 else min(target, total - 1))
            ok, frame = cap.read()
            return frame if ok and frame is not None else None
        finally:
            cap.release()
    except Exception:
        return None


def _handoff_direction(kin, events, i):
    """Check for a nearby overlapping hold, then compose at one common instant.

    This is a hypothesis. Simultaneous support or two different loads can look
    like a transfer. Report only directions and the contact order.
    """
    start, arm, _, end, _, _ = events[i]
    donor = kin[arm]
    for j in range(i + 1, len(events)):
        capture, other, _, release, _, _ = events[j]
        if capture > end:
            break
        if arm == other or release <= end or end - capture > 35:
            continue
        receiver = kin[other]
        baseline = receiver["tcp"][capture] - donor["tcp"][capture]
        distance = np.linalg.norm(baseline)
        if not 0.01 < distance < 0.12:
            continue
        # World direction at donor closure that maps to up just before final opening.
        recv = receiver["rot"][release] @ receiver["rot"][capture].T
        give = donor["rot"][capture] @ donor["rot"][start].T
        return dict(
            receiver_row=j + 1,
            up_from_first_grasp=(recv @ give)[2].round(4).tolist(),
            receiver_above_donor_cos=round(float(recv[2] @ baseline / distance), 3),
        )
    return None


def _contact_overview(kin, cal, decode, row_capacity=6, rotations=None):
    """Photographic context of closure intervals, with no replayable poses.

    Rank examples by diversity of the observed contact geometry. Sample the
    approach image before the selected hand occludes the site. Nearest other
    hand matters too, so the image may show a previous supporting hand.
    """
    import cv2

    events = []
    for arm, data in kin.items():
        transitions = data["events"]
        for j, ev in enumerate(transitions):
            if ev["kind"] != "CLOSE":
                continue
            start = ev["frame"]
            end = next((e["start_frame"] for e in transitions[j+1:] if e["kind"] == "OPEN"),
                       len(data["tcp"])-1)
            end = max(start, end)
            prev = transitions[j-1]["frame"] if j else 0
            target = data["tcp"][start]
            dist = np.linalg.norm(data["tcp"][prev:start+1]-target, axis=1)
            # Trade recency for visual separation, in units of one gripper span.
            span = GRIPPER_MAX_OPEN_MM/1000
            before = prev + int(np.argmax(np.minimum(1, dist/span) * np.linspace(1, 2, len(dist))))
            r0, r1 = data["rot"][start], data["rot"][end]
            gap = ev["settled_gap_mm"]
            desc = np.r_[arm == "left", gap/GRIPPER_MAX_OPEN_MM,
                         r0[2], r1[2], (r0.T @ r1).ravel()]
            events.append((start, arm, before, end, gap, desc))
    if not events:
        return None
    events.sort(key=lambda e: e[0])
    selected = {0}
    while len(selected) < min(row_capacity, len(events)):
        others = [i for i in range(len(events)) if i not in selected]
        selected.add(max(others, key=lambda i: min(np.linalg.norm(events[j][-1]-events[i][-1])
                                                   for j in selected)))

    rows = []
    for i in sorted(selected):
        start, arm, before, end, gap, _ = events[i]
        data = kin[arm]
        panels = []
        for frame, pose_frame, title in [(before, start, "earlier"), (start, start, "closure"),
                                         (end, end, "before opening / end")]:
            image = decode("cam_head", frame)
            point = data["tcp"][pose_frame]
            rotation = data["rot"][pose_frame]
            uv = cal.project_world_to_pixel(point, "cam_head")
            if image is None or uv is None:
                break
            h, w = image.shape[:2]
            if not (0 <= uv[0] < w and 0 <= uv[1] < h):
                break
            side = min(h, w, max(1, round(3*span*cal.intr_head.fx/uv[2])))
            origin = np.clip(np.rint(uv[:2]).astype(int)-side//2, 0, [w-side, h-side])
            x, y = origin
            patch = cv2.resize(image[y:y+side, x:x+side], (256,256), interpolation=cv2.INTER_CUBIC)
            if title == "earlier":
                # The cross is the projected TCP, the marks show jaw direction, not pad width.
                def projected(pt):
                    p = cal.project_world_to_pixel(pt, "cam_head")
                    return tuple(np.rint((np.array(p[:2])-origin+.5)*256/side-.5).astype(int))
                for color, width in [((0,0,0),3), ((30,255,220),1)]:
                    cv2.drawMarker(patch, projected(point), color, cv2.MARKER_CROSS, 12, width)
                    for sign in (-1, 1):
                        a = rotation[:,1] * span * sign
                        cv2.line(patch, projected(point+a/4), projected(point+a/2), color, width, cv2.LINE_AA)
                # Pull the upward direction back into the frame at closure.
                # This resolves the half-turn ambiguity only for a rigid hold.
                relative=data["rot"][end] @ data["rot"][start].T
                up=relative[2]
                if np.linalg.norm(up[:2])>.45:
                    for color,width in [((0,0,0),4),((255,200,50),2)]:
                        cv2.arrowedLine(patch,projected(point),projected(point+.56*span*up),
                                        color,width,cv2.LINE_AA,tipLength=.24)
            pitch = math.degrees(math.asin(float(np.clip(-rotation[2,0],-1,1))))
            slope = math.degrees(math.asin(float(np.clip(abs(rotation[2,1]),0,1))))
            lines = [f"#{i+1} {arm}  {title}", f"t={frame}"]
            if title == "earlier":
                lines[1] += f"   later gap ~{gap:.1f} mm"
            else:
                lines[1] += f"   pitch {pitch:.0f}   jaw slope {slope:.0f}"
            bar = np.full((43,256,3), 25, np.uint8)
            for k, line in enumerate(lines):
                cv2.putText(bar, line, (4,16+20*k), cv2.FONT_HERSHEY_SIMPLEX,
                            .45, (245,245,245), 1, cv2.LINE_AA)
            panels.append(np.vstack([bar,patch]))
        if len(panels) == 3:
            rows.append(np.hstack(panels))
            if rotations is not None:
                handoff = _handoff_direction(kin, events, i)
                rotations.append(dict(row=i+1,arm=arm,gap_mm=round(float(gap),1),
                                      world_rotation=relative.round(4).tolist(),
                                      up_at_release_from=up.round(3).tolist(), possible_handoff=handoff))
    if not rows:
        return None
    header = np.full((30,rows[0].shape[1],3), 12, np.uint8)
    cv2.putText(header, "DEMO   + grip   lines = jaw axis   arrow = up at release if rigid",
                (6,21), cv2.FONT_HERSHEY_SIMPLEX, .5, (30,230,240), 1, cv2.LINE_AA)
    return np.vstack([header]+rows)


def extract_demo_keyframe_sheet(
    instruction: str,
    dataset_dir: Optional[str],
    out_dir: Optional[str],
    enabled: bool = False,
    cal: Optional[Step0Calibrator] = None,
    ffmpeg_bin: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build one labelled image sheet with <=8 keyframes of ONE official demo of the live instruction.

    Called once after `reset()` (same rule as `distill_episode_demo_summary`: no cross-episode cache,
    no coordinates emitted). The frames come from a different episode of the same instruction, so they
    convey HOW the manipulation looks (grasp configuration, release pose, resulting and final state),
    never WHERE things are in the live scene. Returns `{"path", "panel_labels", "demo_steps"}` or None.
    """
    if not enabled or not dataset_dir or not instruction or not out_dir:
        return None
    try:
        import cv2
        import pandas as pd
    except Exception:
        return None

    matched = _match_demo_rows(instruction, dataset_dir)
    if matched is None:
        return None
    root, eps_df, matched_indices, _ = matched
    head_key = _DEMO_VIDEO_KEYS["cam_head"]
    if f"videos/{head_key}/file_index" not in eps_df.columns:
        return None

    def _video_ref(row: Any, cam: str) -> Optional[Tuple[Path, float]]:
        key = _DEMO_VIDEO_KEYS[cam]
        try:
            path = root / "videos" / key / f"chunk-{int(row[f'videos/{key}/chunk_index']):03d}" / f"file-{int(row[f'videos/{key}/file_index']):03d}.mp4"
            return (path, float(row[f"videos/{key}/from_timestamp"])) if path.is_file() else None
        except Exception:
            return None

    # First matched episode whose head video is present locally (bounded scan).
    row = None
    for r_idx in matched_indices[:60]:
        cand = eps_df.iloc[r_idx]
        if _video_ref(cand, "cam_head") is not None:
            row = cand
            break
    if row is None:
        return None

    try:
        info_fps = 25.0
        info_path = root / "meta" / "info.json"
        if info_path.is_file():
            import json

            info_fps = float(json.loads(info_path.read_text(encoding="utf-8")).get("fps", 25.0))
        ep_id = int(row["episode_index"])
        d_file = root / "data" / f"chunk-{int(row['data/chunk_index']):03d}" / f"file-{int(row['data/file_index']):03d}.parquet"
        df = pd.read_parquet(
            d_file,
            columns=["frame_index", "observation.state", "action"],
            filters=[("episode_index", "==", ep_id)],
            engine="pyarrow",
        ).sort_values("frame_index")
        if len(df) < 5:
            return None
        st = np.stack(df["observation.state"].values)
        ac = np.stack(df["action"].values)
    except Exception:
        return None

    local_cal = cal if cal is not None else Step0Calibrator()
    n = len(st)
    kin = _demo_arm_kinematics(st, ac, local_cal)
    picks = _select_demo_key_instants(kin, n)
    decoded = {}

    def decode(cam, frame):
        key = (cam, frame)
        if key not in decoded:
            ref = _video_ref(row, cam)
            if ref is None:
                return None
            path, start = ref
            decoded[key] = _read_demo_video_frame(
                path, int(round(start * info_fps)) + int(frame), fps=info_fps, ffmpeg_bin=ffmpeg_bin
            )
        return decoded[key]

    panel_w, panel_h, bar_h = 640, 480, 30
    panels: List[np.ndarray] = []
    labels: List[str] = []
    for pk in picks:
        cam = str(pk["cam"])
        ref = _video_ref(row, cam)
        if ref is None and cam != "cam_head":
            cam, ref = "cam_head", _video_ref(row, "cam_head")
            pk = dict(pk, label="head view at the same instant (" + str(pk["label"]).split(":", 1)[-1].strip() + ")")
            pk.pop("zoom_world", None)
            pk.pop("mark_world", None)
        if ref is None:
            continue
        frame = decode(cam, pk["frame"])
        if frame is None:
            continue
        zoom_pt = pk.get("zoom_world")
        mark_pt = pk.get("mark_world")
        if mark_pt is not None and cam == "cam_head":
            uvm = local_cal.project_world_to_pixel(mark_pt, "cam_head")
            if uvm is not None:
                frame = frame.copy()
                cv2.drawMarker(frame, (int(round(uvm[0])), int(round(uvm[1]))), (0, 0, 0), cv2.MARKER_CROSS, 16, 3, cv2.LINE_AA)
                cv2.drawMarker(frame, (int(round(uvm[0])), int(round(uvm[1]))), (60, 255, 60), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        if zoom_pt is not None and cam == "cam_head":
            uvz = local_cal.project_world_to_pixel(zoom_pt, "cam_head")
            fh, fw = frame.shape[:2]
            if uvz is not None and 0.0 <= uvz[0] < fw and 0.0 <= uvz[1] < fh:
                cw, ch = int(round(fw / 2.5)), int(round(fh / 2.5))
                x0 = int(np.clip(round(uvz[0] - cw / 2.0), 0, fw - cw))
                y0 = int(np.clip(round(uvz[1] - ch / 2.0), 0, fh - ch))
                frame = frame[y0 : y0 + ch, x0 : x0 + cw]
            else:
                pk = dict(pk, label=str(pk["label"]).replace("zoomed on", "(not zoomed) of"))
        frame = cv2.resize(frame, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC)
        tag = chr(ord("A") + len(panels))
        bar = np.full((bar_h, panel_w, 3), 24, dtype=np.uint8)
        cv2.putText(bar, f"{tag}  demo step {int(pk['frame'])}/{n - 1}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 255), 2, cv2.LINE_AA)
        panels.append(np.vstack([bar, frame]))
        labels.append(f"{tag} = {pk['label']} (demo step {int(pk['frame'])} of {n - 1})")
    if not panels:
        return None

    if len(panels) % 2 == 1 and len(panels) > 1:
        panels.append(np.full_like(panels[0], 24))
    rows = [np.hstack(panels[i : i + 2]) for i in range(0, len(panels), 2)] if len(panels) > 1 else [panels[0]]
    body = np.vstack(rows)
    banner = np.full((34, body.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(
        banner, "REFERENCE DEMONSTRATION (earlier recording, different layout) - NOT the live scene",
        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA,
    )
    sheet = np.vstack([banner, body])
    try:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        out_path = out_root / "demo_keyframes.jpg"
        if not cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            return None
    except Exception:
        return None
    result = {"path": str(out_path), "panel_labels": labels, "demo_steps": int(n)}
    try:
        rotations=[]
        overview = _contact_overview(kin, local_cal, decode, rotations=rotations)
        contact_path = out_root / "contact_views.jpg"
        if overview is not None and cv2.imwrite(str(contact_path), overview):
            result["contact_path"] = str(contact_path)
            result["rotations"] = rotations
    except Exception as exc:
        print(f"[xinghan] optional contact views unavailable: {type(exc).__name__}", flush=True)
    return result

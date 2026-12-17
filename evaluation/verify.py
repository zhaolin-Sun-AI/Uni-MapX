"""Validate the released data and recompute both means using only the standard library."""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_files():
    manifest = ROOT / "SHA256SUMS"
    listed = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT) and path not in listed, name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Digest mismatch in {name}")
        listed.add(path)
    actual = {p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    require(listed == actual - {manifest}, "The file set differs from SHA256SUMS")


def check_panel(folder, panel):
    rows = [r for r in table(folder / "episodes.csv") if r["id"].startswith(panel + "/")]
    by_id = {r["id"]: r for r in rows}
    require(len(rows) == len(by_id) and rows, f"{panel} has missing or duplicate IDs")
    raw = {}
    for path in (folder / "raw" / panel).glob("*.json"):
        result = json.loads(path.read_bytes())
        details = result["details"]
        require(len(details) == result["eval_time"] > 0, path)
        avg = mean(x["score"] for x in details.values())
        require(abs(100 * avg - result["score"]) < 1e-6, path)
        require(
            abs(mean(int(x["success"]) for x in details.values()) - result["success_rate"]) < 1e-6, path
        )
        for key, record in details.items():
            raw[path.relative_to(folder).as_posix(), key] = record

    for r in rows:
        ident = r["id"]
        require(ident == f"{panel}/{r['task']}/{r['layout_id']}" and r["seed"] == "0", ident)
        source = raw.pop((r["source"], r["detail"]))
        require(type(source["success"]) is bool and r["success"] in ("0", "1"), ident)
        require(0 <= source["score"] <= 1, ident)
        require(
            source
            == {
                "layout_id": int(r["layout_id"]),
                "score": float(r["score_raw"]),
                "success": bool(int(r["success"])),
            },
            ident,
        )
        require(0 < int(r["steps"]) <= int(r["step_limit"]), ident)
        require(int(r["frames_per_camera"]) == int(r["steps"]) + 1, ident)
    require(not raw, f"{panel} has unindexed raw scores")

    counts, timeouts, next_step = Counter(), Counter(), Counter()
    with gzip.open(folder / f"{panel}.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            turn = json.loads(line)
            key = turn["id"]
            row = by_id[key]
            require(turn["turn"] == counts[key], key)
            require(turn["step"] == next_step[key] <= int(row["steps"]), key)
            require(
                row["first_request"] <= turn["requested"] <= turn["answered"] <= row["last_reply"], key
            )
            require(turn["program"].strip() and turn["latency_s"] >= 0, key)
            require(re.fullmatch(r"[a-f0-9]{64}", turn["reply_sha256"]), key)
            log = dict(re.findall(r"(\w+)=(\S+)", turn["log"]))
            require(int(log["sim_step"]) == turn["step"] and int(log["turn"]) == counts[key], key)
            require(int(log["tools"]) == len(turn["tools"]) and int(log["imgs"]) == turn["images"], key)
            counts[key] += 1
            timeouts[key] += sum(tool[2] for tool in turn["tools"])
            if counts[key] < int(row["turns"]):
                receipt = re.search(r"turn=(\d+) exec=\w+ step_now=(\d+)", turn["receipt"] or "")
                require(receipt and int(receipt[1]) == turn["turn"], key)
                next_step[key] = int(receipt[2])
                require(next_step[key] >= turn["step"], key)
            else:
                require(turn["answered"] == row["last_reply"], key)
    for key, r in by_id.items():
        require(counts[key] == int(r["turns"]) > 0 and timeouts[key] == int(r["tool_timeouts"]), key)
    return rows


def layout_key(row):
    return row["model"], row["task"], row["seed"], row["layout_id"]


def scoring_index(originals, repeats):
    """Map each original layout to one verified record, keeping both IDs for audit."""
    replacements = {layout_key(r): r for r in repeats}
    require(len(replacements) == len(repeats), "Duplicate follow-up layout")
    result = []
    for original in originals:
        row = replacements.pop(layout_key(original), original)
        panel = original["id"].split("/")[0]
        record = row["id"].split("/")[0]
        base = Path("recheck") if record == "recheck" else Path()
        require(row["group"] == original["group"], original["id"])
        result.append(
            {
                "panel": panel,
                "original_id": original["id"],
                "id": row["id"],
                **{
                    k: row[k]
                    for k in (
                        "task",
                        "seed",
                        "layout_id",
                        "group",
                        "score_raw",
                        "success",
                        "turns",
                        "steps",
                    )
                },
                "source": (base / row["source"]).as_posix(),
                "detail": row["detail"],
                "trajectory": (base / f"{record}.jsonl.gz").as_posix(),
            }
        )
    require(not replacements, "Unmatched follow-up layout")
    return result


def score_panel(panel, rows, tasks, exclusions):
    groups = defaultdict(list)
    layouts = defaultdict(set)
    skipped = defaultdict(set)
    for e in exclusions:
        if e["panel"] == panel:
            skipped[e["task"]].add(int(e["layout_id"]))
    for r in rows:
        layouts[r["task"]].add(int(r["layout_id"]))
    require(set(layouts) == set(tasks) and set(skipped) <= set(tasks), panel)
    for task, layout_ids in layouts.items():
        blocked = skipped[task]
        require(len(layout_ids) == 5 and not blocked & layout_ids, task)
        require(layout_ids | blocked == set(range(max(layout_ids) + 1)), task)
        subset = [r for r in rows if r["task"] == task]
        group = tasks[task]["group"]
        require(all(r["group"] == group for r in subset), task)
        val = 100 * mean(float(r["score_raw"]) for r in subset)
        require(abs(val - float(tasks[task][f"{panel}_score"])) < 1e-6, task)
        require(sum(int(r["success"]) for r in subset) == int(tasks[task][f"{panel}_successes"]), task)
        groups[group].append(val)
    require(
        {k: len(v) for k, v in groups.items()}
        == {"gen_clean": 12, "gen_random": 12, "precision": 8, "long_horizon": 8, "memory": 6},
        panel,
    )
    gen = mean([mean(groups["gen_clean"]), mean(groups["gen_random"])])
    dims = [gen, mean(groups["precision"]), mean(groups["long_horizon"]), mean(groups["memory"])]
    print(f"{panel}    {len(rows)} episodes    {sum(int(r['turns']) for r in rows)} decisions")
    print("  Generalization, precision, long-horizon, memory   ", "  ".join(f"{x:.2f}" for x in dims))
    print(
        f"  Four-dimension mean {mean(dims):.2f}    Episode mean {mean(float(r['score_raw']) for r in rows) * 100:.2f}"
        f"    Successes {sum(int(r['success']) for r in rows)}"
    )
    return layouts


def main():
    check_files()
    tasks = {r["task"]: r for r in table(ROOT / "tasks.csv")}
    exclusions = table(ROOT / "exclusions.csv")
    require(len(table(ROOT / "episodes.csv")) == 460 and len(tasks) == 46, "Panel size")
    astra = check_panel(ROOT, "astra")
    neon = check_panel(ROOT, "neon")
    require(len(astra) == len(neon) == 230, "Original episode count")
    follow_up = ROOT / "recheck"
    extra = check_panel(follow_up, "recheck")
    affected = {layout_key(r) for r in astra if r["success"] == "0" and r["stereo_gap"] == "inside"}
    require(len(extra) == 4 and set(map(layout_key, extra)) == affected, "Recheck coverage")
    requests = table(follow_up / "service.csv")
    require({q["id"] for q in requests} == {r["id"] for r in extra}, "Service coverage")
    require(
        all(q["http_status"] == "200" and q["endpoint"] == "/stereo_locate" for q in requests),
        "Service status",
    )
    require(all(int(r["auto_fused"]) > 0 for r in extra), "No automatic fusion in a follow-up")
    scored = scoring_index(astra + neon, extra)
    require(scored == table(ROOT / "scored.csv"), "Scored index differs from the underlying records")
    require(len({r["id"] for r in scored}) == 460, "Duplicate scored record")
    layouts = {}
    for panel in ("astra", "neon"):
        rows = [r for r in scored if r["panel"] == panel]
        layouts[panel] = score_panel(panel, rows, tasks, exclusions)
    for task in tasks:
        both = layouts["astra"][task] & layouts["neon"][task]
        require(len(both) == int(tasks[task]["shared_layouts"]), task)


if __name__ == "__main__":
    main()

# RoboDojo Agent evaluation data

[Scored episodes](scored.csv) · [Task means](tasks.csv) · [Astra trajectories](astra.jsonl.gz) · [Astra repeats](recheck/recheck.jsonl.gz) · [Neon trajectories](neon.jsonl.gz) · [Integrity manifest](SHA256SUMS)

The reported results cover **460 episodes and 5,657 planner decisions**.
Both planners used the same frozen controller. Each row in [scored.csv](scored.csv)
links one scored layout to its simulator record and decision sequence.

| Planner | Episodes | Decisions | Simulation steps | Episode mean | Four-dimension mean |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra High | 230 | 3,459 | 113,327 | 98.78 | **98.58** |
| Gemini 4 Neon High | 230 | 2,198 | 129,808 | 88.98 | **92.36** |

## Score records

[Original score files](raw/) · [Original episode index](episodes.csv) · [Repeat score files](recheck/raw/recheck/) · [Side-by-side results](recheck/)

During a [stereo service interruption](#service-conditions), 138 of the
142 Astra episodes fully inside the interruption succeeded. We repeated
only the four unsuccessful episodes, once each on the same layouts.
The reported scores use all four repeats, including both zero scores.
The other 226 Astra results and all 230 Neon results are unchanged.
The first Astra run scored **97.46** with 225 successes. The reported set
scored **98.58** with 227 successes.

In [scored.csv](scored.csv), `original_id` identifies the first attempt.
The `id` field selects the decision sequence in `trajectory`, and `source`
and `detail` select its raw score. Both paths are relative to this directory.
The original index and all original records remain available for independent analysis.

## Reproduce the scores

From the repository root, run `python evaluation/verify.py` with Python 3.11
or later. Only the standard library is needed. The script verifies file
hashes, indexes each raw score once, checks layout coverage and decision
order, and recomputes the scores. It reads the action programs as text.
Treat recorded programs as untrusted data.

RoboDojo supplied the simulator and scoring code at
[revision a2bf7a7](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13).
The policy was `uni_mapx` on `arx_x5` with joint actions, three RGB cameras,
robot state and official demonstration references. The [evaluated file
hashes](evaluated.SHA256SUMS) match the [current manifest](../SHA256SUMS)
for every listed executable file. Only the adapter guide changed. The Neon
run used an ACP transport with a cluster quota monitor. The
[portable Neon gateway](../services/neon_gateway.py) is tracked separately in Git.

For each planner we used seed 0 and the first five valid layouts of each
of 46 task configurations. This is a subset of the 1,700-episode seed.
The simulator can exclude unstable or PhysX-abandoned layouts. Those
[exclusions](exclusions.csv) advance the layout index. An ordinary task
failure counts toward the five. Infrastructure attempts that produced no
valid simulator result are outside the scored sample.

1. For each row of [scored.csv](scored.csv), read `details[detail].score` in the file identified by `source`.
   Multiply the raw fraction by 100. The top-level `score` in that file
   is already the mean on a 100-point scale for its original batch.
2. Average the five episodes within each task configuration.
3. For generalization, average the 12 standard tasks and the 12 randomized
   tasks separately, then give these two means equal weight. Average the
   eight precision, eight long-horizon and six memory tasks within their
   respective dimensions.
4. Average the four dimensions with equal weights. Round only at the end.
   The separate episode mean assigns equal weight to each of the 230 trials.

For a paired comparison join on `task`, `seed` and `layout_id`.
There are **229 shared layouts**. In `store_laptop_and_headphones_random`
Neon skipped layout 4 after a PhysX event and used layout 5. Astra used
layout 4. Both original scores remain in the table for their respective runs.

## Read one trajectory

The gzip files each contain one JSON object per decision, sorted by
episode ID and zero-based turn. This example finds the simulator record and
the first decision for the first Astra episode.

```python
import csv
import gzip
import json
from pathlib import Path

root = Path("evaluation")
with (root / "scored.csv").open(encoding="utf-8") as f:
    row = next(r for r in csv.DictReader(f) if r["panel"] == "astra")
batch = json.loads((root / row["source"]).read_bytes())
print(batch["details"][row["detail"]])

with gzip.open(root / row["trajectory"], "rt", encoding="utf-8") as f:
    turn = next(t for t in map(json.loads, f) if t["id"] == row["id"])
print(turn["step"], turn["robot"], turn["program"])
```

| Field | Interpretation |
| :--- | :--- |
| `id` | Record key of the form `run/task/layout_id`. The run is `astra`, `neon` or `recheck`. |
| `step`, `turn` | Simulation step before the decision and its index in the episode. Several decisions may share one step. |
| `robot` | Original state summary supplied to the planner. TCP positions are in metres. Gripper widths are in millimetres. Hold labels are controller estimates. |
| `program` | Python block selected by the frozen parser, or `DONE`. Object names and numerical targets here belong to that particular rollout. |
| `log`, `receipt` | Original decision log line and the logged execution summary. The controller truncates long outputs. The last decision can reach termination before a receipt is logged. |
| `tools` | Ordered triples of tool name, reported status and timeout flag. These are the notebook calls within the completed decision. |
| `images`, `latency_s` | Number of attached input images and gateway latency of the returned decision. |
| `requested`, `answered` | Gateway file timestamps with UTC offset. These are host times, independent of simulation time. |
| `reply_sha256` | Digest of the original local gateway reply. |
| `auto_fused`, `background_fused` | Episode totals of newly fused frames reported by the two automatic fusion paths. These counts exclude explicit planner operations. |
| `head_sha256`, `left_wrist_sha256`, `right_wrist_sha256` | Digests of the original MP4 files. `frames_per_camera` includes the initial frame. |

The [raw JSON files](raw/) are byte-for-byte copies of the original
simulator results, with the run ID as the filename. One batch can contain
several episodes. The traces are compact decision-level extracts. They omit
full camera streams, private session logs, intermediate notebook contents,
and per-tick joint targets. They support decision analysis and rescoring
of the recorded outcomes. Exact action replay requires additional state.
The hashes of omitted files allow later comparison with the original files.

## Service conditions

The Astra stereo relay recorded no successful stereo response between
**12:34:09 and 14:07:27 on 17 December 2026** on the evaluation host
(UTC+8). A failed background fusion can leave a frame pending without a
visible tool error. The [service counters](service.csv) count requests
per minute. A retry can have both a primary error and a backup outcome.
These counters do not contain request-to-episode identifiers.

The `stereo_gap` column in [the original index](episodes.csv) compares the interval from the first request to the
last reply with the observed gap. Of the 230 Astra episodes, 142 were
entirely inside, 35 overlapped and 53 were outside. All 142 inside had zero
logged automatic or background fusions. Of those, 138 succeeded. The other
four were `play_Xylophone` layouts 0, 2 and 3 and `deposit_coin` layout 0.
Seven successful episodes logged explicit perception read timeouts.
The [repeats](recheck/) used a dedicated local perception GPU. The different
service conditions and the choice of episodes to repeat limit comparisons between planners.

For Neon, the client retried 58 network requests across 49 scored episodes.
Three quota refusals occurred in one episode at the same simulation step.
Six notebook calls reached the outer tool timeout across five episodes.
The recovered decisions retained their original scores. The failed attempts
before a completed decision are excluded from `tools`. The earlier network
loss on one simulation host required eight unfinished episodes to restart.
Previously committed valid episodes were retained.

## Selected observations

These images illustrate the original runs. The first image column contains the head-camera JPEG received at the
start of the Astra episode. The other columns show the final video frames,
encoded as JPEG. Each row uses a common task and layout. Final frames alone
cannot establish dynamic contact or the order of actions. See the
[image index](images.csv) for exact steps and the [score files](raw/) for outcomes.

| Task and layout | Initial view | Astra final view | Neon final view |
| :--- | :---: | :---: | :---: |
| Pack objects into box · 4 | ![Initial box](examples/astra-pack_objects_into_box-4-start.jpg) | ![Astra box](examples/astra-pack_objects_into_box-4-end.jpg) | ![Neon box](examples/neon-pack_objects_into_box-4-end.jpg) |
| Play xylophone · 0 | ![Initial xylophone](examples/astra-play_Xylophone-0-start.jpg) | ![Astra xylophone](examples/astra-play_Xylophone-0-end.jpg) | ![Neon xylophone](examples/neon-play_Xylophone-0-end.jpg) |
| Fill egg holder · 1 | ![Initial egg holder](examples/astra-fill_egg_holder-1-start.jpg) | ![Astra egg holder](examples/astra-fill_egg_holder-1-end.jpg) | ![Neon egg holder](examples/neon-fill_egg_holder-1-end.jpg) |
| Cover blocks · 0 | ![Initial blocks](examples/astra-cover_blocks-0-start.jpg) | ![Astra blocks](examples/astra-cover_blocks-0-end.jpg) | ![Neon blocks](examples/neon-cover_blocks-0-end.jpg) |

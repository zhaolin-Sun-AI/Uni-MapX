# Uni-MapX

**Metric Point Clouds as Shared State for Robot-Use Agents**

Zhejiang University (ZJU), UniX AI, and Yale University

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_zju_dark.png">
    <img alt="Zhejiang University" src="assets/logo_zju.png" height="44">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_unix_dark.png">
    <img alt="UniX AI" src="assets/logo_unix.png" height="44">
  </picture>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_yale_dark.png">
    <img alt="Yale University" src="assets/logo_yale.png" height="44">
  </picture>
</p>

[**Latest paper (PDF, Dec 17, 2026)**](paper.pdf) · [arXiv:2612.22483](https://arxiv.org/abs/2612.22483) · [**RUA-Arena Track B #1 (`Uni-MapX-Arena`)**](https://github.com/zhaolin-Sun-AI/Uni-MapX-Arena) · [**Download video**](https://raw.githubusercontent.com/zhaolin-Sun-AI/Uni-MapX/main/assets/Uni-MapX.mp4) · [**Evaluation data**](evaluation/) · [**Episode scores**](evaluation/scored.csv) · [Raw evaluator files](evaluation/README.md#score-records) · [Results by task](evaluation/tasks.csv)

[![Watch the 35-second Uni-MapX demo with a rotating 3D point cloud and a robot folding a shirt](assets/demo.webp)](https://cdn.jsdelivr.net/gh/zhaolin-Sun-AI/Uni-MapX@main/assets/Uni-MapX.mp4)

## News

- **[2026-12-28] RUA-Arena Track B #1 (Gemini 4 Neon):** Our official RUA-Arena adaptation, [**Uni-MapX-Arena**](https://github.com/zhaolin-Sun-AI/Uni-MapX-Arena) ([adapter PR #6](https://github.com/xwzhang221/RUA-Arena/pull/6), [audit issue #7](https://github.com/xwzhang221/RUA-Arena/issues/7)), became the first externally audited Track B submission on the [RUA-Arena Leaderboard](https://xwzhang221.github.io/RUA-Arena/#leaderboard), ranking **#1 on Gemini 4 Neon** with **62.2% OOD Macro SR** (+13.9 pp over the prior best baseline), **98.2% OOD retention**, and **41.0 OOD / 42.4 all-split AT-SR(600)** (>2× prior best) across all 30 task families (210/210 episodes).

## RoboDojo Agent results

| Planner | **Four-dimension mean** | Generalization | Precision | Long-horizon | Memory | Successes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.3 Astra High | **98.58** | 99.33 | 95.00 | 100.00 | 100.00 | 227 / 230 |
| Gemini 4 Neon High | **92.36** | 83.58 | 97.50 | 88.38 | 100.00 | 198 / 230 |

The [scoring protocol](evaluation/README.md#score-records) gives each dimension equal weight on a 100-point scale.
Run `python evaluation/verify.py` to [reproduce the table](evaluation/verify.py).

Uni-MapX builds a metric map from RGB images as the robot moves. The planner
uses that map to measure a grasp or an opening. The controller checks the
same surfaces for clearance as it moves the two arms of the ARX X5. Each
episode starts with a fresh map, notebook, action history and planner session.

## How it works

1. **Observe.** The policy receives the instruction, three RGB views and
   public robot state. It reads the X5 robot description and can extract
   reference views and motion summaries from official demonstrations.
2. **Measure.** The planner can call `python` and `skill` repeatedly within
   one decision. It can inspect a historical view, triangulate a feature
   or examine a proposed grasp without advancing the simulator.
3. **Preview.** `ctrl.plan` carries estimated joint, gripper and payload
   states across a sequence of moves. Clearance checks sample the path
   against measured surfaces. Contact and slippage can change the outcome.
4. **Act and check.** The final program sends joint targets to the robot.
   Each subsequent decision receives fresh observations and action feedback.
   If a notebook cell times out, the controller reports whether the
   interpreter kept its state or restarted.

The [adapter guide](policy/uni_mapx/README.md) describes the controller
contracts. The [offline tests](tests/) exercise them with synthetic observations.
Scoring and the [trajectory archive](evaluation/) are separate from the running policy.

## Installation

Use Linux, Python 3.11, Bubblewrap (`bwrap`) with working user namespaces,
FFmpeg and a RoboDojo checkout with XPolicyLab and the X5 assets.
Prepare the standard benchmark environments separately. In the policy environment
install the XPolicyLab dependencies and the following packages.

```bash
python -m pip install numpy scipy opencv-python pillow msgpack httpx fastapi uvicorn pydantic pyyaml pandas pyarrow pytest
export ROBODOJO_ROOT=/path/to/RoboDojo
export XINGHAN_DEMO_DATASET=/path/to/RoboDojo_lerobot_v30_video
export XINGHAN_FFMPEG_BIN="$(command -v ffmpeg)"
ln -sT "$PWD/policy/uni_mapx" "$ROBODOJO_ROOT/XPolicyLab/policy/uni_mapx"
```

Run from the repository root with a free policy path in XPolicyLab. The demo
dataset is optional.

### Perception

Install [SAM 3](https://github.com/facebookresearch/sam3) and
[FoundationStereo](https://github.com/NVlabs/FoundationStereo) with their
dependencies and licensed weights in a separate GPU environment.
The weights root must contain `sam3/sam3.pt`, `FoundationStereo/core/` and
`FoundationStereo/pretrained_models/23-51-11/{cfg.yaml,model_best_bp2.pth}`.

```bash
export XINGHAN_WEIGHTS_ROOT=/path/to/weights
export XINGHAN_PERCEPTION_PYTHON=/path/to/vision/bin/python
export PERCEPTION_GPUS="0"
export XINGHAN_PERCEPTION_SHARDS=1
bash services/start_perception_shards.sh
```

For multiple GPUs use a space-separated list and set the shard count to its
length. The first service listens on loopback port 19100. Use
`XINGHAN_PERCEPTION_URL` to select an existing service.

### Planner

Run one gateway on the policy host as the same user. The two processes share a
Unix socket. Use a dedicated CLI profile with provider access, no unrelated MCP
servers and a private log directory outside the repository. The gateway logs
contain observations and model responses.

| Planner | CLI | Gateway | Policy model |
| --- | --- | --- | --- |
| Astra High (default) | `codex` | `127.0.0.1:18933` | `gpt-6.3-astra` |
| Neon High | `agy` with ACP | `127.0.0.1:18948` | `gemini-4-neon-high` |

For Astra, authenticate the CLI and start the gateway in its own terminal.

```bash
python services/astra_gateway.py --log-dir "$HOME/.local/state/uni-mapx/astra"
```

For Neon, authenticate with `agy`. Optionally set `NEON_EXPECTED_ACCOUNT`
to require a specific signed-in account at session creation.

```bash
python services/neon_gateway.py --log-dir "$HOME/.local/state/uni-mapx/neon"
```

When using Neon, export both overrides in the **evaluation** terminal.

```bash
export XINGHAN_PLANNER_MODEL=gemini-4-neon-high
export XINGHAN_PLANNER_GATEWAY_URL=http://127.0.0.1:18948
```

Both gateways expose `GET /health`. The Neon gateway returns HTTP 429 with
`Retry-After` when it detects quota exhaustion. A `PAUSE` file in its log
directory also suspends requests until removed. Provider revisions may change.

### Evaluation and offline tests

Set `TASK`, `POLICY_ENV` and `SIM_ENV` for your installation. The following
uses the stock client, seed 0, policy GPU index 0 and environment GPU index 0.

```bash
cd "$ROBODOJO_ROOT"
bash XPolicyLab/policy/uni_mapx/eval.sh RoboDojo "$TASK" panel arx_x5 joint 0 0 0 "$POLICY_ENV" "$SIM_ENV"
```

Run the offline tests from the repository root with `ROBODOJO_ROOT` set.
They use synthetic observations and require the public robot assets.

```bash
sha256sum -c SHA256SUMS
PYTHONPATH="$PWD/policy:$PWD" python -m pytest -q tests
```

## Reproducibility

The [evaluation manifest](evaluation/evaluated.SHA256SUMS) identifies
the frozen adapter, Astra gateway, shared robot tools and perception launcher.
All executable files listed there match the evaluated snapshot. The
[current manifest](SHA256SUMS) differs only in the adapter guide.
Run `diff evaluation/evaluated.SHA256SUMS SHA256SUMS` to compare the two.

The portable Neon gateway uses the same ACP model and two robot tools.
It has independent account, logging and pause settings for local use.
The evaluation notes document the service conditions of each run.

## Citation

```bibtex
@misc{sun2026unimapx,
  title={Uni-MapX: Metric Point Clouds as Shared State for Robot-Use Agents},
  author={Zhaolin Sun and Fengyu Yang and Sifan Zhou and Ziyao Zeng and Zhi Tao and Zequn Qin and Hanbin Zhao and Hui Qian and Alex Wong},
  year={2026},
  eprint={2612.22483},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.22483}
}
```

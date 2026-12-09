# RMR-VLA: Recurrent Memory Reasoning for Vision-Language-Action Models

[![arXiv](https://img.shields.io/badge/arXiv-2611.30145-b31b1b.svg)](https://arxiv.org/abs/2611.30145)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Official **inference code, released checkpoints, and evaluation suite** (RoboMME & LIBERO-Mem) for:

> **RMR-VLA: Recurrent Memory Reasoning for Vision-Language-Action Models**  
> Yiheng Du\*, Jingqi Tian\*, Xu Jiang, Jiexuan Zhang, Shuyu Wang, Zecheng Tang, Jian Zhang  
> [arXiv:2611.30145](https://arxiv.org/abs/2611.30145)

*Note: This repository provides model inference and benchmark evaluation code only.*

---

## Overview

RMR-VLA performs explicit recurrent memory reasoning inside a single $\pi_{0.5}$ vision-language-action model, without an external reasoning model. On both **RoboMME** (16 tasks) and **LIBERO-Mem** (10 tasks), inference runs two passes sharing the same weights at every 16-step decision cycle:

1. **Write pass**: Reads the task instruction, the current third-person view, the episode's first frame, the visual history covering the preceding 32 frames (16 mean-pooled tokens per frame, 512 tokens in total), recent discretized end-effector/gripper proprioception, and the previous maintained state and subgoal. Generates a structured four-field reasoning trace:
   ```text
   Observation: ... | Event: ... | Memory: ... | Subgoal: ...
   ```
2. **Act pass**: Conditions the shared VLM and action expert on the task instruction, the current third-person and wrist views, the discretized robot state, and the generated grounded subgoal, then samples a 20-step continuous action chunk with 10-step flow matching (16 steps are executed per cycle).

Only the maintained state and subgoal cross a cycle boundary, so the context length stays constant however long the episode runs.

---

## Benchmark Results (arXiv:2611.30145)

All numbers below are the results reported in Tables 2, 3, and 6 of [arXiv:2611.30145](https://arxiv.org/abs/2611.30145), under the official protocols: 50 episodes per task on RoboMME and 40 on LIBERO-Mem, averaged over tasks and three evaluation runs.

| Benchmark | RMR-VLA (supervised) | RMR-VLA + GRPO | Category averages (+ GRPO) |
|---|---:|---:|---|
| **RoboMME** (16 tasks) | 59.71% | **66.46%** | Counting 67.67% · Permanence 67.33% · Reference **79.83%** · Imitation 51.00% |
| **LIBERO-Mem** (10 tasks) | 89.17% | **90.08%** | Motion 95.84% · Sequence 95.63% · Relation 63.75% · Occlusion 99.59% |

66.46% is the best overall RoboMME result among the compared methods, 7.92 points above the best method without an external reasoning model and above the best system with one. 79.83% is the highest reported Reference average.

*Note: the released `model.safetensors` checkpoints are provided for community inference and evaluation. A single evaluation run of a released checkpoint will differ slightly from the averages above; this is expected and the paper's numbers remain the reference.*

---

## Installation

RMR-VLA runs on top of the public [RoboMME policy](https://github.com/RoboMME/robomme_policy_learning) (`mme_vla_suite` + `openpi`) and benchmark simulators ([RoboMME](https://github.com/RoboMME/robomme_benchmark), [LIBERO-Mem](https://github.com/libero-mem/libero-mem)) with **no upstream source modifications required**.

Because JAX/Flax (`openpi`) and simulator environments (`robomme` / `libero`) typically live in separate Python environments, we provide both a **client/server** evaluation workflow and a **single-process** Python API.

### 1. Policy environment (JAX / Flax / `mme_vla_suite`)

Install [`RoboMME/robomme_policy_learning`](https://github.com/RoboMME/robomme_policy_learning) following its official instructions (Python 3.11, JAX + CUDA, `openpi`, `mme_vla_suite`), then install this package into the policy environment:

```bash
pip install -e ".[policy]"
# Optional: if loading weights directly from a Hugging Face Hub repo ID
pip install -e ".[policy,hub]"
```

### 2. Simulator environment (`robomme` or `libero_mem`)

Install the target simulator ([`RoboMME/robomme_benchmark`](https://github.com/RoboMME/robomme_benchmark) or [`libero-mem/libero-mem`](https://github.com/libero-mem/libero-mem)), then install the lightweight client dependencies into that simulator environment:

```bash
pip install -e .
# Optional: for LIBERO-Mem HDF5 demos and rollout video saving
pip install -e ".[libero,video]"
```

---

## Weights

Each benchmark checkpoint is a single `model.safetensors` (~6.71 GB in `bfloat16`):

| Benchmark | Hugging Face repository |
|---|---|
| RoboMME | [`Ideny/RMR-VLA-RoboMME`](https://huggingface.co/Ideny/RMR-VLA-RoboMME) |
| LIBERO-Mem | [`Ideny/RMR-VLA-LIBERO-Mem`](https://huggingface.co/Ideny/RMR-VLA-LIBERO-Mem) |

Pass either a local path or the repository ID to `--checkpoint`; a repository ID is downloaded on first use and cached (requires the `hub` extra).

The public PaliGemma SentencePiece tokenizer (`paligemma_tokenizer.model`) is located automatically from `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`, or downloaded on first run from Google Cloud Storage (you can also specify `--tokenizer /path/to/paligemma_tokenizer.model`).

Normalization statistics (`assets/norm_stats.json`, `assets/state_norm.json`, and `assets/libero_mem_norm.json`) are bundled in this repository.

---

## Quickstart

### Python API (RoboMME)

```python
import numpy as np
from rmr_vla import InferenceConfig, RMRPolicy

policy = RMRPolicy(
    checkpoint="/path/to/robomme/model.safetensors",
    config=InferenceConfig.for_benchmark("robomme", dtype="bfloat16"),
)
policy.reset()

# Feed observed front-camera RGB frames (N, 256, 256, 3) uint8
# and joint+gripper states (N, 8) float32 since the previous decision.
policy.add_frames(front_rgb_frames, states)

# Run write pass (when due) + act pass.
out = policy.infer(
    front_image=current_front_rgb,   # (256, 256, 3) uint8
    wrist_image=current_wrist_rgb,   # (256, 256, 3) uint8
    state=current_state,             # (8,) float32: 7 joints + gripper
    instruction="pick up the container that hides the red cube",
)

action_chunk = out["actions"]        # (20, 8) float32; execute first 16 steps
subgoal = out["subgoal"]             # grounded subgoal string
trace_lines = out["trace_lines"]     # newly generated trace updates
```

### Python API (LIBERO-Mem)

```python
from rmr_vla import (
    InferenceConfig,
    RMRPolicy,
    libero_executor_state,
    libero_writer_state,
    rotate_180,
)

policy = RMRPolicy(
    checkpoint="/path/to/libero_mem/model.safetensors",
    config=InferenceConfig.for_benchmark("libero_mem", dtype="bfloat16"),
)
policy.reset()

# Rotate renders 180 deg to match the LIBERO camera convention.
front = rotate_180(obs["agentview_image"])
wrist = rotate_180(obs["robot0_eye_in_hand_image"])
ee = libero_writer_state(obs["robot0_eef_pos"], obs["robot0_gripper_qpos"])
exec_state = libero_executor_state(
    obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
)

policy.add_frames(front[None], ee[None])
out = policy.infer(front, wrist, exec_state, instruction)
action_chunk = out["actions"]        # (20, 7) float32 OSC_POSE; execute first 16 steps
```

---

## Evaluating on RoboMME

### Client / Server Mode

1. Start the inference server in the **policy environment**:
   ```bash
   python -m rmr_vla.server \
       --benchmark robomme \
       --checkpoint /path/to/robomme/model.safetensors \
       --host 127.0.0.1 \
       --port 8000
   ```

2. Run the 16-task official RoboMME test evaluation (50 episodes per task, 800 episodes total) in the **simulator environment**:
   ```bash
   python scripts/eval_robomme.py \
       --host 127.0.0.1 \
       --port 8000 \
       --split test \
       --shader minimal \
       --num-episodes 50 \
       --out results/robomme_test
   ```

`--max-steps` defaults to RoboMME's own limit of 10000 environment steps per episode. An episode that never succeeds runs to that limit, so a few unlucky rollouts dominate the wall-clock time of a full sweep; lower it only if you are willing to score those rollouts as timeouts.

### Multi-GPU Sharded Evaluation

Launch one server per GPU on distinct ports (`8000`, `8001`, ...) with `CUDA_VISIBLE_DEVICES=<i>`, and run one evaluation client per shard:
```bash
python scripts/eval_robomme.py \
    --host 127.0.0.1 --port $((8000 + i)) \
    --shard $i --num-shards 4 \
    --out results/robomme_test
```

### In-Process Mode

```bash
python scripts/eval_robomme.py \
    --checkpoint /path/to/robomme/model.safetensors \
    --out results/robomme_test
```

---

## Evaluating on LIBERO-Mem

### Client / Server Mode

1. Start the inference server in the **policy environment**:
   ```bash
   python -m rmr_vla.server \
       --benchmark libero_mem \
       --checkpoint /path/to/libero_mem/model.safetensors \
       --host 127.0.0.1 \
       --port 8000
   ```

2. Run the 10-task official LIBERO-Mem evaluation (20 seen + 20 unseen layouts per task = 400 episodes) in the **LIBERO-Mem simulator environment**:
   ```bash
   MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
   python scripts/eval_libero_mem.py \
       --host 127.0.0.1 \
       --port 8000 \
       --raw /path/to/libero_mem_raw \
       --out results/libero_mem_eval
   ```

For multi-GPU sharded evaluation, pass `--shard $i --num-shards $N` against servers on ports `$((8000 + i))`. To evaluate a subset of tasks or save rollout videos, pass `--tasks 1 7 8 --save-video`.

---

## Repository Layout

```text
RMR-VLA/
├── assets/
│   ├── norm_stats.json         # RoboMME state/action quantile normalization statistics
│   ├── state_norm.json         # RoboMME proprioception binning quantiles
│   └── libero_mem_norm.json    # LIBERO-Mem state/action quantile normalization statistics
├── rmr_vla/
│   ├── config.py               # InferenceConfig and benchmark task definitions
│   ├── proprioception.py       # Franka FK, quaternion helpers, and state/action normalizers
│   ├── prompts.py              # Write/act prompts, trace parser, and update scheduler
│   ├── weights.py              # Checkpoint (.safetensors / .pkl / HF Hub) & tokenizer loader
│   ├── model.py                # Single-copy JAX/Flax model (write pass + act pass)
│   ├── policy.py               # High-level RMRPolicy & EpisodeSession API
│   ├── wire.py                 # MessagePack + NumPy serialization
│   ├── server.py               # WebSocket inference server (RoboMME & LIBERO-Mem)
│   ├── eval_robomme.py         # Official 16-task RoboMME evaluation runner
│   └── eval_libero_mem.py      # Official 10-task LIBERO-Mem evaluation runner
├── scripts/
│   ├── eval_robomme.py         # RoboMME CLI entrypoint
│   └── eval_libero_mem.py      # LIBERO-Mem CLI entrypoint
├── MODEL_CARD.md               # Model card for the released safetensors checkpoints
└── tests/
    └── test_inference_cpu.py   # CPU unit tests
```

The project page, including the interactive closed-loop rollout inspector, lives in a separate repository.

---

## Running Unit Tests

```bash
pytest -q
```

---

## Citation

If you find this code or checkpoint useful, please cite:

```bibtex
@article{du2026rmrvla,
  title   = {RMR-VLA: Recurrent Memory Reasoning for Vision-Language-Action Models},
  author  = {Du, Yiheng and Tian, Jingqi and Jiang, Xu and Zhang, Jiexuan and Wang, Shuyu and Tang, Zecheng and Zhang, Jian},
  journal = {arXiv preprint arXiv:2611.30145},
  year    = {2026}
}
```

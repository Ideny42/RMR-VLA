# RMR-VLA: Recurrent Memory Reasoning for Vision-Language-Action Models

[![arXiv](https://img.shields.io/badge/arXiv-2611.30145-b31b1b.svg)](https://arxiv.org/abs/2611.30145)
[![Project Page](https://img.shields.io/badge/Project_Page-RMR--VLA-1d4ed8.svg)](https://ideny42.github.io/RMR-VLA-page/)
[![Hugging Face RoboMME](https://img.shields.io/badge/Hugging_Face-RoboMME-ffd21e.svg)](https://huggingface.co/Ideny/RMR-VLA-RoboMME)
[![Hugging Face LIBERO-Mem](https://img.shields.io/badge/Hugging_Face-LIBERO--Mem-ffd21e.svg)](https://huggingface.co/Ideny/RMR-VLA-LIBERO-Mem)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Official **inference code, released checkpoints, and evaluation suite** (RoboMME & LIBERO-Mem) for:

> **RMR-VLA: Recurrent Memory Reasoning for Vision-Language-Action Models**  
> Yiheng Du<sup>1,*</sup>, Jingqi Tian<sup>2,*</sup>, Xu Jiang<sup>1,*</sup>, Jiexuan Zhang<sup>1</sup>, Shuyu Wang<sup>1</sup>, Zecheng Tang<sup>1</sup>, Jian Zhang<sup>1</sup>  
> <sup>1</sup>Peking University &nbsp;&nbsp; <sup>2</sup>Tsinghua University &nbsp;&nbsp; (<sup>*</sup>Equal contribution)  
> [Paper (arXiv:2611.30145)](https://arxiv.org/abs/2611.30145) · [Project Page](https://ideny42.github.io/RMR-VLA-page/) · [RoboMME Checkpoint](https://huggingface.co/Ideny/RMR-VLA-RoboMME) · [LIBERO-Mem Checkpoint](https://huggingface.co/Ideny/RMR-VLA-LIBERO-Mem)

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

Tables 2 and 3 of [arXiv:2611.30145](https://arxiv.org/abs/2611.30145), restricted to methods that use no reasoning model outside the VLA backbone. RMR-VLA follows the official protocols: 50 episodes per task on RoboMME and 40 on LIBERO-Mem, averaged over tasks and three evaluation runs. Published baselines keep the task scores and overall average of their original report, under their own evaluation protocols. A dash marks an unreported score. The paper additionally compares against systems built on an external reasoning model.

### RoboMME success by task (%, ↑)

| Method | BF | PX | SX | SC | VU | BU | VUS | BUS | PH | VR | VPB | VPO | MC | IP | PL | RS | Avg. ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| π<sub>0.5</sub> | 30.00 | 42.89 | 35.56 | 6.67 | 20.44 | 22.22 | 18.67 | 6.67 | 11.33 | 0.44 | 31.11 | 25.78 | 26.00 | 1.56 | 2.89 | 4.67 | 17.93 |
| MemoryVLA ∗ | 10.00 | 17.33 | 1.33 | 0.00 | 16.00 | 8.00 | 4.67 | 4.67 | 7.33 | 0.00 | 13.33 | 4.00 | 14.00 | 0.00 | 12.00 | 1.33 | 7.12 |
| SAM2Act+ ∗ | 40.00 | 76.00 | 25.33 | 0.00 | 27.33 | 32.00 | 18.00 | 26.67 | 17.33 | 5.33 | 24.67 | 20.00 | 29.33 | 0.00 | 0.00 | 0.00 | 21.37 |
| FrameSamp+Modul | 39.56 | 87.33 | 92.00 | 42.00 | 32.67 | 25.11 | 24.44 | 18.22 | 22.89 | 30.44 | 60.00 | 32.00 | 77.78 | 7.56 | 53.56 | 66.67 | 44.51 |
| D&R (256 tokens) | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 50.11 |
| Dual-Stream Memory | 42.00 | 93.33 | 92.67 | 55.33 | 35.00 | 28.00 | 23.00 | 25.00 | 32.67 | 35.00 | 74.00 | 39.56 | 83.33 | 8.00 | 52.00 | 68.67 | 49.22 |
| T²Mem | 60.67 | 91.33 | 90.67 | 70.00 | 88.00 | 59.33 | 29.33 | 20.00 | 50.67 | 38.67 | 35.33 | 30.00 | 80.67 | 36.00 | 50.00 | 78.67 | 56.83 |
| LTM-π (DreamDojo) | 66.00 | 99.33 | 96.00 | 100.00 | 72.67 | 86.67 | 34.00 | 36.00 | 38.67 | 42.67 | 38.00 | 30.67 | 77.33 | 20.00 | 60.00 | 38.67 | 58.54 |
| TacitVLA | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 48.1 |
| RMR-VLA (supervised) | 66.67 | 100.00 | 82.00 | 12.67 | 78.67 | 81.33 | 31.33 | 38.00 | 63.33 | 54.00 | 86.67 | 87.33 | 82.67 | 8.67 | 34.67 | 47.33 | 59.71 |
| **RMR-VLA + GRPO** | 73.33 | 99.33 | 92.00 | 6.00 | 94.67 | 93.33 | 30.67 | 50.67 | 69.33 | 72.67 | 86.67 | 90.67 | 90.67 | 5.33 | 56.67 | 51.33 | **66.46** |

Counting is BinFill, PickXtimes, SwingXtimes, StopCube; Permanence is VideoUnmask, ButtonUnmask, VideoUnmaskSwap, ButtonUnmaskSwap; Reference is PickHighlight, VideoRepick, VideoPlaceButton, VideoPlaceOrder; Imitation is MoveCube, InsertPeg, PatternLock, RouteStick. ∗ marks evaluations run by the RoboMME authors.

RMR-VLA + GRPO leads this group by 7.92 points and reaches the best overall result in Table 2 of the paper, which also covers systems with an external reasoning model. Its 79.83% Reference average is the highest reported there.

### LIBERO-Mem success by task (%, ↑)

| Method | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 | Avg. ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| π<sub>0</sub> (reproduced by 2AM) † | 71.67 | 91.67 | 52.50 | 40.00 | 42.50 | 54.17 | 6.67 | 9.17 | 0.00 | 5.83 | 37.42 |
| π<sub>0.5</sub> | 76.70 | 90.00 | 51.70 | 40.00 | 81.70 | 35.00 | 25.00 | 51.70 | 100.00 | 100.00 | 65.2 |
| MemoryVLA | 98.30 | 88.30 | 15.00 | 20.00 | 3.30 | 0.00 | 33.30 | 53.30 | 91.70 | 91.70 | 49.5 |
| GMP | 85.00 | 45.00 | 20.00 | 5.00 | 40.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 19.5 |
| MemoryVAM (UNet) | 85.00 | 65.00 | 90.00 | 10.00 | 35.00 | 0.00 | 25.00 | 5.00 | 40.00 | 70.00 | 42.5 |
| MemoryVAM (DiT) | 75.00 | 65.00 | 65.00 | 15.00 | 55.00 | 35.00 | 10.00 | 10.00 | 25.00 | 50.00 | 40.5 |
| LTM-π (CD-LAM) | 95.00 | 75.00 | 90.00 | 70.00 | 70.00 | 45.00 | 80.00 | 20.00 | 100.00 | 100.00 | 74.5 |
| LTM-π (DreamDojo) | 95.00 | 75.00 | 100.00 | 90.00 | 90.00 | 65.00 | 65.00 | 25.00 | 100.00 | 100.00 | 80.5 |
| ActMem-VLA | 93.30 | 92.80 | 81.10 | 85.60 | 95.00 | 75.60 | 33.30 | 55.00 | 97.20 | 98.90 | 80.8 |
| SmoLSTM | — | — | — | — | — | — | — | — | — | — | 77.5 |
| STVLA | 95.00 | 0.00 | 90.00 | 0.00 | 70.00 | 40.00 | 5.00 | 5.00 | 25.00 | 80.00 | 41.0 |
| RMR-VLA (supervised) | 95.83 | 95.00 | 100.00 | 85.83 | 95.83 | 95.00 | 72.50 | 51.67 | 100.00 | 100.00 | 89.17 |
| **RMR-VLA + GRPO** | 99.17 | 92.50 | 99.17 | 87.50 | 98.33 | 97.50 | 64.17 | 63.33 | 99.17 | 100.00 | **90.08** |

T1–T2 are object motion, T3–T6 sequence, T7–T8 relation, T9–T10 occlusion; task definitions are in Appendix C of the paper. Each method is listed at its best reported average, with task scores from the same report. † marks relaxed success, which accepts completing the full ordered goal before further repetition.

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

`--max-steps` defaults to RoboMME's official limit of 10000 environment steps per episode. Because unsuccessful episodes run until this horizon, they can dominate wall-clock time across a full sweep; lower `--max-steps` only if shorter timeout horizons are acceptable.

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

Interactive closed-loop rollouts with synchronized reasoning traces are available on the [project page](https://ideny42.github.io/RMR-VLA-page/).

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

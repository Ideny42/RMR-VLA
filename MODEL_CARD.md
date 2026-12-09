---
license: apache-2.0
pipeline_tag: robotics
tags:
  - robotics
  - vision-language-action
  - embodied-ai
  - memory
  - pi0.5
---

# RMR-VLA Checkpoints

Official inference weights for **RMR-VLA: Recurrent Memory Reasoning for Vision-Language-Action Models** ([arXiv:2611.30145](https://arxiv.org/abs/2611.30145)).

*Note: This release contains inference weights and evaluation instructions only.*

## Released Checkpoints

Both checkpoints share the same single-model two-pass inference protocol: a 16-step write/execution cycle, a visual history covering the preceding 32 frames at 16 pooled tokens per frame, and a 20-step action chunk sampled with 10-step flow matching in the act pass.

Each benchmark checkpoint is published as its own repository, with `model.safetensors` at the repository root:
[`Ideny/RMR-VLA-RoboMME`](https://huggingface.co/Ideny/RMR-VLA-RoboMME) and [`Ideny/RMR-VLA-LIBERO-Mem`](https://huggingface.co/Ideny/RMR-VLA-LIBERO-Mem).

| Benchmark | Parameters | Size | Paper result ([arXiv:2611.30145](https://arxiv.org/abs/2611.30145)) |
|---|---:|---:|---:|
| **RoboMME** (16 tasks) | 3.35B (`bfloat16`) | 6.71 GB | **66.46%** overall, **79.83%** on Reference |
| **LIBERO-Mem** (10 tasks) | 3.35B (`bfloat16`) | 6.71 GB | **90.08%** overall, $\ge 97.50\%$ on 1×/3×/5×/7× bowl returns |

The paper evaluates 50 episodes per task on RoboMME and 40 on LIBERO-Mem, averaged over tasks and three evaluation runs.

*Note: a single evaluation run of a released checkpoint will differ slightly from the averages reported in the paper. This is expected; the paper's numbers remain the reference.*

## Usage

Install the inference package from the RMR-VLA repository, then pass either a local path to
`model.safetensors` or this repository's ID, which downloads the checkpoint on first use
(`pip install -e ".[policy,hub]"`):

```python
from rmr_vla import InferenceConfig, RMRPolicy

# RoboMME
policy = RMRPolicy(
    "Ideny/RMR-VLA-RoboMME",
    config=InferenceConfig.for_benchmark("robomme", dtype="bfloat16"),
)

# LIBERO-Mem
policy = RMRPolicy(
    "Ideny/RMR-VLA-LIBERO-Mem",
    config=InferenceConfig.for_benchmark("libero_mem", dtype="bfloat16"),
)
```

See the repository `README.md` for full client/server evaluation commands on RoboMME and LIBERO-Mem.

## Citation

```bibtex
@article{du2026rmrvla,
  title   = {RMR-VLA: Recurrent Memory Reasoning for Vision-Language-Action Models},
  author  = {Du, Yiheng and Tian, Jingqi and Jiang, Xu and Zhang, Jiexuan and Wang, Shuyu and Tang, Zecheng and Zhang, Jian},
  journal = {arXiv preprint arXiv:2611.30145},
  year    = {2026}
}
```

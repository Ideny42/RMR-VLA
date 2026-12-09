"""Inference configuration and benchmark task definitions for RMR-VLA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

BenchmarkName = Literal["robomme", "libero_mem"]

ROBOMME_TASKS: tuple[str, ...] = (
    "BinFill",
    "PickXtimes",
    "SwingXtimes",
    "StopCube",
    "VideoUnmask",
    "ButtonUnmask",
    "VideoUnmaskSwap",
    "ButtonUnmaskSwap",
    "PickHighlight",
    "VideoRepick",
    "VideoPlaceButton",
    "VideoPlaceOrder",
    "MoveCube",
    "InsertPeg",
    "PatternLock",
    "RouteStick",
)

ROBOMME_CATEGORIES: dict[str, tuple[str, ...]] = {
    "Counting": ("BinFill", "PickXtimes", "SwingXtimes", "StopCube"),
    "Permanence": ("VideoUnmask", "ButtonUnmask", "VideoUnmaskSwap", "ButtonUnmaskSwap"),
    "Reference": ("PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder"),
    "Imitation": ("MoveCube", "InsertPeg", "PatternLock", "RouteStick"),
}

LIBERO_MEM_TASKS: tuple[int, ...] = tuple(range(1, 11))

LIBERO_MEM_TASK_LENGTHS: dict[str, int] = {
    "pick up the bowl and place it back on the plate": 200,
    "lift the bottle and put it down on the plate": 290,
    "lift the bowl and place it back on the plate 3 times": 320,
    "pick up the bottle and put it down the plate 3 times": 370,
    "lift the bowl and place it back on the plate 5 times": 450,
    "pick up the bowl and place it on the plate 7 times": 655,
    "swap the 2 bowls on their plates using the empty plate": 480,
    "rotate the 3 bowls on their plates from left to right using the empty plate": 675,
    "put the cream cheese in the nearest basket and place that basket in the center": 390,
    "put the cream cheese in the nearest basket and place the empty basket in the center": 390,
}

LIBERO_MEM_SEEN_LAYOUTS: tuple[int, ...] = tuple(range(0, 20))
LIBERO_MEM_UNSEEN_LAYOUTS: tuple[int, ...] = tuple(range(100, 120))


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for two-pass RMR-VLA inference on RoboMME and LIBERO-Mem."""

    benchmark: BenchmarkName = "robomme"
    history_frames: int = 32
    tokens_per_history_frame: int = 16
    visual_dim: int = 2048
    update_interval: int = 16
    action_horizon: int = 20
    exec_steps: int = 16
    action_dim: int = 8
    num_flow_steps: int = 10
    write_prompt_max_tokens: int = 320
    write_target_max_tokens: int = 192
    act_prompt_max_tokens: int = 192
    max_episode_frames: int = 8192
    encode_batch_size: int = 16
    dtype: Literal["bfloat16", "float32", "auto"] = "bfloat16"

    @classmethod
    def for_benchmark(cls, benchmark: BenchmarkName, **overrides: Any) -> "InferenceConfig":
        """Create a benchmark-specific InferenceConfig with default inference parameters."""
        if benchmark == "robomme":
            defaults: dict[str, Any] = dict(benchmark="robomme", action_dim=8)
        elif benchmark == "libero_mem":
            defaults = dict(benchmark="libero_mem", action_dim=7)
        else:
            raise ValueError(f"Unsupported benchmark {benchmark!r}; expected 'robomme' or 'libero_mem'")
        defaults.update(overrides)
        return cls(**defaults)

    @property
    def history_token_budget(self) -> int:
        return self.history_frames * self.tokens_per_history_frame

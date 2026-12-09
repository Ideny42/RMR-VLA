"""High-level stateful RMR-VLA inference API."""

from __future__ import annotations

import secrets
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_ASSETS_DIR, InferenceConfig
from .model import RMRModel
from .prompts import (
    TraceTracker,
    due_update_frames,
    format_write_prompt,
    parse_trace,
    strip_completion_clause,
)


class EpisodeSession:
    """Stateful per-episode closed-loop inference session sharing one GPU model."""

    def __init__(self, model: RMRModel) -> None:
        self.model = model
        self.cfg = model.cfg
        self._writer_state_dim = 4 if self.cfg.benchmark == "libero_mem" else 8
        self.reset()

    def reset(self) -> None:
        """Reset all episode history buffers, trace state, and action sampler state."""
        import jax

        self.frames: int = 0
        self.exec_start: int | None = 0 if self.cfg.benchmark == "libero_mem" else None
        self.history = np.zeros(
            (self.cfg.max_episode_frames, self.cfg.tokens_per_history_frame, self.cfg.visual_dim),
            dtype=np.float16,
        )
        self.states = np.zeros((self.cfg.max_episode_frames, self._writer_state_dim), dtype=np.float32)
        self.scheduled_images: dict[int, np.ndarray] = {}
        self.last_image: np.ndarray | None = None
        self.anchor_feature: np.ndarray | None = None
        self.trace_lines: list[dict[str, Any]] = []
        self.instruction: str | None = None
        self.tracker = TraceTracker()
        self.last_sent_subgoal: str = ""
        self._rng = jax.random.key(secrets.randbits(32))
        self._np_rng = np.random.default_rng()

    def add_frames(self, front_images: np.ndarray, states: np.ndarray) -> int:
        """Append front-camera frames (N, H, W, 3) uint8 and writer states (N, D) float32.

        `D = 8` (7 joints + gripper) for RoboMME, `D = 4` (ee_x, ee_y, ee_z, finger_opening) for LIBERO-Mem.
        """
        imgs = np.asarray(front_images, dtype=np.uint8)
        if imgs.ndim == 3:
            imgs = imgs[None]
        if imgs.ndim != 4 or imgs.shape[-1] != 3:
            raise ValueError(f"Expected front_images of shape (N, H, W, 3) uint8, got {imgs.shape}")
        n = len(imgs)
        if n == 0:
            return self.frames
        if self.frames + n > self.cfg.max_episode_frames:
            raise ValueError(f"Episode exceeded max_episode_frames={self.cfg.max_episode_frames}")

        st = np.asarray(states, dtype=np.float32)
        if st.ndim == 1:
            st = st[None]
        if st.shape != (n, self._writer_state_dim) or not np.isfinite(st).all():
            raise ValueError(
                f"Expected finite states of shape ({n}, {self._writer_state_dim}), got {st.shape}"
            )

        start = self.frames
        self.states[start : start + n] = st
        self.history[start : start + n] = self.model.encode_history(imgs)

        interval = self.cfg.update_interval
        for i, image in enumerate(imgs):
            frame = start + i
            if self.exec_start is None:
                keep = frame % interval == 0
            else:
                keep = frame >= self.exec_start and (frame - self.exec_start) % interval == 0
            if keep and frame not in self.scheduled_images:
                self.scheduled_images[frame] = np.array(image, copy=True)
            if frame == 0:
                self.anchor_feature = self.model.encode_current(image)

        self.last_image = np.array(imgs[-1], copy=True)
        self.frames += n
        return self.frames

    def _select_previous_trace(self, instruction: str, state_text: str, phase: str | None) -> dict[str, str] | None:
        parsed_lines = [parse_trace(line["text"]) for line in self.trace_lines if line["parsed"]]
        for prev in reversed(parsed_lines):
            candidate = format_write_prompt(instruction, prev, state_text, phase)
            if self.model.write_prompt_fits(candidate):
                return prev
        return None

    def update_trace(self, instruction: str) -> list[dict[str, Any]]:
        """Run any due write-pass updates up to the latest observed frame."""
        if self.frames <= 0:
            raise RuntimeError("Call add_frames() with at least one observation before infer().")
        if self.instruction is None:
            self.instruction = instruction
        elif instruction != self.instruction:
            raise ValueError("Instruction changed mid-episode; call reset() between episodes.")

        if self.exec_start is None:
            self.exec_start = self.frames - 1
            assert self.last_image is not None
            self.scheduled_images[self.exec_start] = np.array(self.last_image, copy=True)

        written = [line["frame"] for line in self.trace_lines]
        due = due_update_frames(self.frames, written, self.exec_start, interval=self.cfg.update_interval)
        new_lines: list[dict[str, Any]] = []
        for frame in due:
            phase: str | None = (
                None if self.cfg.benchmark == "libero_mem" else ("act" if frame >= self.exec_start else "watch")
            )
            t0 = time.perf_counter()
            current = self.model.encode_current(self.scheduled_images[frame])
            anchor = self.anchor_feature
            state_text = self.model.state_norm.format_write_state(self.states[: self.frames], frame)
            prev_trace = self._select_previous_trace(instruction, state_text, phase)
            prompt_text = format_write_prompt(instruction, prev_trace, state_text, phase)
            text = self.model.write_trace(self.history, frame, current, anchor, prompt_text)
            subgoal, parsed = self.tracker.observe(text)
            record = {
                "frame": frame,
                "phase": phase,
                "text": text,
                "fields": parse_trace(text),
                "subgoal": subgoal if parsed else None,
                "parsed": parsed,
                "seconds": time.perf_counter() - t0,
            }
            self.trace_lines.append(record)
            new_lines.append(record)
        return new_lines

    def infer(
        self,
        front_image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        instruction: str,
    ) -> dict[str, Any]:
        """Run any due write-pass updates, then predict a 20-step continuous action chunk."""
        import jax

        t_write = time.perf_counter()
        new_lines = self.update_trace(instruction)
        write_seconds = time.perf_counter() - t_write

        sent = strip_completion_clause(self.tracker.subgoal or ("done" if self.cfg.benchmark == "libero_mem" else ""))
        if not self.model.act_prompt_fits(instruction, sent, state):
            sent = self.last_sent_subgoal
        self.last_sent_subgoal = sent

        noise: np.ndarray | None = None
        if self.cfg.benchmark == "libero_mem":
            noise = self._np_rng.standard_normal(
                (1, self.cfg.action_horizon, self.model._model_action_dim)
            ).astype(np.float32)
            sample_rng = self._rng
        else:
            self._rng, sample_rng = jax.random.split(self._rng)

        t_act = time.perf_counter()
        actions = self.model.sample_actions(
            front_image, wrist_image, state, instruction, sent, sample_rng, noise=noise
        )
        act_seconds = time.perf_counter() - t_act

        return {
            "actions": actions,
            "subgoal": sent,
            "trace_lines": new_lines,
            "write_seconds": write_seconds,
            "act_seconds": act_seconds,
            "parse_failures": len(self.tracker.failures),
        }


class RMRPolicy:
    """Convenience wrapper combining `RMRModel` with a default `EpisodeSession`.

    Example (RoboMME):
        policy = RMRPolicy("/path/to/robomme_model.safetensors")
        policy.reset()
        policy.add_frames(front_rgb_history, joint_gripper_states)
        out = policy.infer(front_rgb, wrist_rgb, state, instruction)
        actions = out["actions"][:16]  # execute 16 steps per decision

    Example (LIBERO-Mem):
        cfg = InferenceConfig.for_benchmark("libero_mem")
        policy = RMRPolicy("/path/to/libero_mem_model.safetensors", config=cfg)
        policy.reset()
        policy.add_frames(agentview_frames_rot180, ee_writer_states)
        out = policy.infer(agentview_rot180, wrist_rot180, executor_state, instruction)
        actions = out["actions"][:16]  # execute 16 OSC_POSE steps per decision
    """

    def __init__(
        self,
        checkpoint: str | Path,
        config: InferenceConfig | None = None,
        *,
        tokenizer_path: str | Path | None = None,
        assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    ) -> None:
        self.model = RMRModel(
            checkpoint=checkpoint,
            config=config,
            tokenizer_path=tokenizer_path,
            assets_dir=assets_dir,
        )
        self.cfg = self.model.cfg
        self._session = EpisodeSession(self.model)

    def new_session(self) -> EpisodeSession:
        """Create an independent episode session sharing the loaded GPU weights."""
        return EpisodeSession(self.model)

    def reset(self) -> None:
        self._session.reset()

    def add_frames(self, front_images: np.ndarray, states: np.ndarray) -> int:
        return self._session.add_frames(front_images, states)

    def infer(
        self,
        front_image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        instruction: str,
    ) -> dict[str, Any]:
        return self._session.infer(front_image, wrist_image, state, instruction)

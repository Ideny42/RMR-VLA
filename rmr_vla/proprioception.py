"""Proprioception utilities, forward kinematics, and discretization for RMR-VLA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

WRITE_STATE_OFFSETS = np.asarray([-16, -12, -8, -4, 0], dtype=np.int64)

_FRANKA_DH: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
    (0.0, 0.107, 0.0),
)
_TCP_Z_OFFSET = 0.1034


def franka_fk(joints: np.ndarray, tcp: bool = True) -> np.ndarray:
    """Compute end-effector XYZ position from 7-DoF Franka Panda joint angles."""
    q = np.asarray(joints, dtype=np.float64)
    if q.shape[-1] != 7 or not np.isfinite(q).all():
        raise ValueError(f"Expected finite (..., 7) joint angles, got shape={q.shape}")
    shape = q.shape[:-1]
    transform = np.broadcast_to(np.eye(4, dtype=np.float64), (*shape, 4, 4)).copy()
    for i, (a, d, alpha) in enumerate(_FRANKA_DH):
        theta = q[..., i] if i < 7 else np.zeros(shape, dtype=np.float64)
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        mat = np.zeros((*shape, 4, 4), dtype=np.float64)
        mat[..., 0, 0], mat[..., 0, 1], mat[..., 0, 3] = c, -s, a
        mat[..., 1, 0], mat[..., 1, 1], mat[..., 1, 2], mat[..., 1, 3] = s * ca, c * ca, -sa, -d * sa
        mat[..., 2, 0], mat[..., 2, 1], mat[..., 2, 2], mat[..., 2, 3] = s * sa, c * sa, ca, d * ca
        mat[..., 3, 3] = 1.0
        transform = transform @ mat
    pos = transform[..., :3, 3]
    return pos + _TCP_Z_OFFSET * transform[..., :3, 2] if tcp else pos


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert (..., 4) xyzw unit quaternions to 3D axis-angle rotation vectors."""
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = np.clip(q[..., 3], -1.0, 1.0)
    den = np.sqrt(np.maximum(1.0 - w * w, 0.0))
    angle = 2.0 * np.arccos(w)
    scale = np.where(den > 1e-8, angle / np.maximum(den, 1e-8), 0.0)
    return q[..., :3] * scale[..., None]


def libero_executor_state(ee_pos: np.ndarray, ee_quat: np.ndarray, gripper_qpos: np.ndarray) -> np.ndarray:
    """Build LIBERO-Mem 8-DoF executor state: (ee_pos[3], axis_angle[3], gripper_qpos[2])."""
    return np.concatenate(
        [
            np.asarray(ee_pos, dtype=np.float64),
            quat2axisangle(ee_quat),
            np.asarray(gripper_qpos, dtype=np.float64),
        ],
        axis=-1,
    ).astype(np.float32)


def libero_writer_state(ee_pos: np.ndarray, gripper_qpos: np.ndarray) -> np.ndarray:
    """Build LIBERO-Mem 4-DoF writer state: (ee_pos[3], finger_opening[1])."""
    g = np.asarray(gripper_qpos, dtype=np.float64)
    return np.concatenate([np.asarray(ee_pos, dtype=np.float64), g[..., :1] - g[..., 1:2]], axis=-1).astype(
        np.float32
    )


def rotate_180(image: np.ndarray) -> np.ndarray:
    """Rotate an RGB image 180 degrees (standard LIBERO camera orientation)."""
    return np.ascontiguousarray(np.asarray(image)[::-1, ::-1])


def _discretize_256(values: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite proprioceptive state")
    span = np.where(hi > lo, hi - lo, 1.0)
    scaled = np.clip(2.0 * (x - lo) / span - 1.0, -1.0, 1.0)
    edges = np.linspace(-1.0, 1.0, 257)[:-1]
    return np.digitize(scaled, edges) - 1


class StateNormalizer:
    """Discretizes RoboMME robot proprioception into 256-bin integer tokens."""

    def __init__(self, stats: str | Path | dict):
        if isinstance(stats, (str, Path)):
            record = json.loads(Path(stats).read_text(encoding="utf-8"))
        else:
            record = stats
        self.low = np.asarray(record["q01"], dtype=np.float64)
        self.high = np.asarray(record["q99"], dtype=np.float64)
        if self.low.shape != (11,) or self.high.shape != (11,) or np.any(self.high < self.low):
            raise ValueError("State normalization statistics must provide 11-dim q01 <= q99")

    def discretize(self, values: np.ndarray, dims: Sequence[int]) -> np.ndarray:
        """Map continuous values along `dims` to integer bin indices in [0, 255]."""
        idx = list(dims)
        return _discretize_256(values, self.low[idx], self.high[idx])

    def format_write_state(self, states: np.ndarray, frame: int) -> str:
        """Format 5 recent moments of (tcp_x, tcp_y, tcp_z, gripper) for the write pass."""
        arr = np.asarray(states, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 8 or not 0 <= frame < len(arr):
            raise ValueError(f"Expected (N, 8) states covering frame={frame}, got shape={arr.shape}")
        indices = np.maximum(0, int(frame) + WRITE_STATE_OFFSETS)
        take = arr[indices]
        tcp_and_gripper = np.concatenate([franka_fk(take[:, :7]), take[:, 7:8]], axis=-1)
        bins = self.discretize(tcp_and_gripper, (8, 9, 10, 7))
        return " | ".join(" ".join(str(int(v)) for v in row) for row in bins)

    def format_act_state(self, state: np.ndarray) -> str:
        """Format the current 8-DoF (7 joints + gripper) state for the act pass."""
        arr = np.asarray(state, dtype=np.float64)
        if arr.shape != (8,):
            raise ValueError(f"Expected (8,) robot state, got shape={arr.shape}")
        bins = self.discretize(arr, range(8))
        return " ".join(str(int(v)) for v in bins)


class LiberoMemNormalizer:
    """State discretization and OSC_POSE action normalization for LIBERO-Mem."""

    def __init__(self, stats: str | Path | dict):
        if isinstance(stats, (str, Path)):
            record = json.loads(Path(stats).read_text(encoding="utf-8"))
        else:
            record = stats
        self.ee_lo = np.asarray(record["ee"]["q01"], dtype=np.float64)
        self.ee_hi = np.asarray(record["ee"]["q99"], dtype=np.float64)
        self.state_lo = np.asarray(record["state"]["q01"], dtype=np.float64)
        self.state_hi = np.asarray(record["state"]["q99"], dtype=np.float64)
        self.act_lo = np.asarray(record["actions"]["q01"], dtype=np.float64)
        self.act_hi = np.asarray(record["actions"]["q99"], dtype=np.float64)
        self.order = tuple(int(i) for i in record.get("order", (0, 1, 2, 6, 3, 4, 5)))
        if self.ee_lo.shape != (4,) or self.state_lo.shape != (8,) or self.act_lo.shape != (7,):
            raise ValueError("LIBERO-Mem norm stats must provide 4-dim ee, 8-dim state, and 7-dim actions quantiles")

    def format_write_state(self, ee_states: np.ndarray, frame: int) -> str:
        """Format 5 recent moments of (ee_x, ee_y, ee_z, gripper_opening) for the write pass."""
        arr = np.asarray(ee_states, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 4 or not 0 <= frame < len(arr):
            raise ValueError(f"Expected (N, 4) ee_states covering frame={frame}, got shape={arr.shape}")
        indices = np.maximum(0, int(frame) + WRITE_STATE_OFFSETS)
        bins = _discretize_256(arr[indices], self.ee_lo, self.ee_hi)
        return " | ".join(" ".join(str(int(v)) for v in row) for row in bins)

    def format_act_state(self, state: np.ndarray) -> str:
        """Format the current 8-DoF (ee_pos, axis_angle, gripper_qpos) state for the act pass."""
        arr = np.asarray(state, dtype=np.float64)
        if arr.shape != (8,):
            raise ValueError(f"Expected (8,) LIBERO-Mem executor state, got shape={arr.shape}")
        bins = _discretize_256(arr, self.state_lo, self.state_hi)
        return " ".join(str(int(v)) for v in bins)

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        """Normalize continuous 8-DoF executor state to [-1, 1] using 1%/99% quantiles."""
        x = np.asarray(state, dtype=np.float64)
        return (2.0 * (x - self.state_lo) / np.maximum(self.state_hi - self.state_lo, 1e-6) - 1.0).astype(np.float32)

    def postprocess_actions(self, model_actions: np.ndarray) -> np.ndarray:
        """Unnormalize model-layout (..., 7) actions and map back to 7-DoF LIBERO OSC_POSE layout."""
        y = np.asarray(model_actions, dtype=np.float64)[..., :7]
        unnorm = (y + 1.0) / 2.0 * np.maximum(self.act_hi - self.act_lo, 1e-6) + self.act_lo
        osc = np.zeros(unnorm.shape[:-1] + (7,), dtype=np.float64)
        osc[..., list(self.order)] = unnorm
        osc[..., 3:6] = 0.0
        osc[..., 6] = np.where(osc[..., 6] > 0.0, 1.0, -1.0)
        return osc.astype(np.float32)

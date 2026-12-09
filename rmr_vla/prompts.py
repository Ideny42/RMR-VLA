"""Prompt formatting, trace parsing, and update-schedule helpers for RMR-VLA."""

from __future__ import annotations

import re
from typing import Mapping, Sequence

import numpy as np

_TRACE_PATTERN = re.compile(
    r"\s*(?:(?:O|Observation):\s*(?P<observation>[^|]*?)\s*\|\s*"
    r"(?:E|Event):\s*(?P<event>[^|]*?)\s*\|\s*)?"
    r"(?:S|Memory):\s*(?P<memory>[^|]*?)\s*"
    r"(?:\|\s*(?:G|Subgoal):\s*(?P<subgoal>.*?))?\s*$"
)
_COORD_PAIR = re.compile(r"<\s*(-?\d+)\s*,\s*(-?\d+)\s*>")


def parse_trace(text: str | None) -> dict[str, str]:
    """Parse a four-field reasoning trace into observation, event, memory, and subgoal."""
    first_line = (text or "").split("\n", 1)[0]
    match = _TRACE_PATTERN.match(first_line)
    if not match:
        return {"observation": "", "event": "", "memory": "", "subgoal": ""}
    return {k: (match.group(k) or "").strip() for k in ("observation", "event", "memory", "subgoal")}


def is_usable_trace(text: str | None) -> bool:
    """Return True if the generated trace contains a single non-empty subgoal field."""
    subgoal = parse_trace(text)["subgoal"]
    return bool(subgoal) and "|" not in subgoal


def strip_completion_clause(subgoal: str) -> str:
    """Strip the trailing completion condition (' until ...') before passing the subgoal to control."""
    return str(subgoal).split(" until ", 1)[0]


def format_write_prompt(
    instruction: str,
    previous_trace: Mapping[str, str] | None = None,
    state_text: str | None = None,
    phase: str | None = None,
) -> str:
    """Build the VLM prompt for the write pass."""
    cleaned = str(instruction).strip().rstrip(".")
    phase_part = "" if phase is None else f" Phase: {phase}."
    state_part = "" if state_text is None else f" Robot state: {state_text}."
    if previous_trace is not None:
        memory = previous_trace.get("memory", "")
        subgoal = previous_trace.get("subgoal", "")
        context_part = f" Previous memory: {memory} | Previous subgoal: {subgoal}"
    else:
        context_part = " Previous: none."
    return f"Task: {cleaned}.{phase_part}{state_part}{context_part} Next:"


def format_act_prompt(
    instruction: str,
    subgoal: str,
    state_text: str | None = None,
) -> str:
    """Build the grounded-subgoal prompt for the act pass."""
    clean = lambda s: str(s).strip().replace("_", " ").replace("\n", " ")
    tight_subgoal = _COORD_PAIR.sub(r"<\1,\2>", strip_completion_clause(subgoal))
    text = f"Task: {clean(instruction)};\nCurrent Subgoal: {clean(tight_subgoal)};\n"
    if state_text is not None:
        text += f"State: {state_text};\n"
    return text + "Action: "


def due_update_frames(
    num_frames: int,
    written_frames: Sequence[int],
    exec_start: int,
    interval: int = 16,
) -> list[int]:
    """Return all scheduled trace-update frame indices strictly after the last written frame.

    Viewing frames are aligned to 0, interval, 2*interval, ... before `exec_start`.
    Execution frames are aligned to exec_start, exec_start + interval, ...
    """
    last = int(written_frames[-1]) if written_frames else -1
    watch_due = {u for u in range(0, int(exec_start), int(interval)) if u > last}
    act_due = {u for u in range(int(exec_start), int(num_frames), int(interval)) if u > last}
    return sorted(watch_due | act_due)


def history_window_indices(frame: int, history_frames: int = 32) -> np.ndarray:
    """Return the indices of the `history_frames` frames preceding and including `frame`."""
    if history_frames < 1:
        raise ValueError(f"history_frames must be >= 1, got {history_frames}")
    lo = max(0, int(frame) - int(history_frames) + 1)
    return np.arange(lo, int(frame) + 1, dtype=np.int64)


class TraceTracker:
    """Maintains the latest valid generated subgoal across updates within an episode."""

    def __init__(self) -> None:
        self.subgoal: str = ""
        self.failures: list[dict[str, str]] = []

    def observe(self, text: str) -> tuple[str, bool]:
        if is_usable_trace(text):
            self.subgoal = parse_trace(text)["subgoal"]
            return self.subgoal, True
        self.failures.append({"text": text, "kept": self.subgoal})
        return self.subgoal, False

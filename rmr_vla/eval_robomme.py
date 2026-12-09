"""Official RoboMME 16-task closed-loop evaluation script for RMR-VLA.

Supports two execution modes:
  1. Client/server (recommended when policy and simulator use separate virtual environments):
       python -m rmr_vla.server --checkpoint /path/to/model.safetensors --port 8000
       python -m rmr_vla.eval_robomme --host 127.0.0.1 --port 8000 --out results/robomme
  2. In-process (when mme_vla_suite/openpi and robomme share one Python environment):
       python -m rmr_vla.eval_robomme --checkpoint /path/to/model.safetensors --out results/robomme
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_ASSETS_DIR, ROBOMME_CATEGORIES, ROBOMME_TASKS, InferenceConfig
from .wire import pack, unpack


class RemotePolicyClient:
    """Synchronous WebSocket client speaking to `rmr_vla.server`."""

    def __init__(self, host: str, port: int) -> None:
        from websockets.sync.client import connect

        self._ws = connect(
            f"ws://{host}:{port}",
            compression=None,
            max_size=None,
            open_timeout=30,
            ping_timeout=600,
            close_timeout=10,
        )
        self.metadata = unpack(self._ws.recv(timeout=600))

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ws.send(pack(payload))
        reply = unpack(self._ws.recv(timeout=900))
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def reset(self) -> None:
        self._call({"op": "reset"})

    def add_frames(self, front_images: np.ndarray, states: np.ndarray) -> int:
        return int(self._call({"op": "add_frames", "images": front_images, "states": states})["frames"])

    def infer(
        self,
        front_image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        instruction: str,
    ) -> dict[str, Any]:
        return self._call(
            {
                "op": "infer",
                "front_image": front_image,
                "wrist_image": wrist_image,
                "state": state,
                "instruction": instruction,
            }
        )

    def close(self) -> None:
        self._ws.close()


def _unpack_obs(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    front = np.asarray(obs["front_rgb_list"][-1], dtype=np.uint8)
    wrist = np.asarray(obs["wrist_rgb_list"][-1], dtype=np.uint8)
    state = np.concatenate(
        [obs["joint_state_list"][-1], obs["gripper_state_list"][-1][:1]],
        dtype=np.float32,
    )
    return front, wrist, state


def _make_env(builder: Any, episode: int, shader: str, render_backend: str | None) -> Any:
    import gymnasium as gym

    original_make = gym.make

    def patched_make(env_id: str, *args: Any, **kwargs: Any) -> Any:
        if env_id == builder.env_id:
            if render_backend:
                kwargs["render_backend"] = render_backend
            kwargs["sensor_configs"] = {**(kwargs.get("sensor_configs") or {}), "shader_pack": shader}
        return original_make(env_id, *args, **kwargs)

    gym.make = patched_make
    try:
        return builder.make_env_for_episode(episode)
    finally:
        gym.make = original_make


def run_episode(
    policy: Any,
    task: str,
    episode: int,
    *,
    split: str = "test",
    shader: str = "minimal",
    max_steps: int = 10000,
    exec_steps: int = 16,
    render_backend: str | None = None,
    video_path: Path | None = None,
) -> dict[str, Any]:
    """Run one RoboMME evaluation episode and return its result summary."""
    import robomme.robomme_env  # noqa: F401
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    builder = BenchmarkEnvBuilder(
        task,
        dataset=split,
        action_space="joint_angle",
        gui_render=False,
        max_steps=max_steps,
    )
    _, difficulty = builder.resolve_episode(episode)
    env = _make_env(builder, episode, shader=shader, render_backend=render_backend)

    video = None
    if video_path is not None:
        import imageio.v2 as imageio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        video = imageio.get_writer(video_path, fps=30, codec="libx264", quality=6)

    t0 = time.perf_counter()
    steps = 0
    decisions = 0
    trace_lines_total = 0
    outcome = "unknown"

    try:
        policy.reset()
        obs, info = env.reset()
        raw_goal = info["task_goal"]
        instruction = raw_goal[0] if isinstance(raw_goal, list) else str(raw_goal)

        fronts = [np.asarray(f, dtype=np.uint8).copy() for f in obs["front_rgb_list"]]
        states = [
            np.concatenate([j, g[:1]], dtype=np.float32)
            for j, g in zip(obs["joint_state_list"], obs["gripper_state_list"])
        ]
        front, wrist, state = _unpack_obs(obs)

        if video is not None:
            for f, w in zip(obs["front_rgb_list"], obs["wrist_rgb_list"]):
                video.append_data(np.concatenate([f, w], axis=1))

        action_queue: deque[np.ndarray] = deque()
        while True:
            if not action_queue:
                if fronts:
                    policy.add_frames(np.stack(fronts, axis=0), np.stack(states, axis=0))
                    fronts.clear()
                    states.clear()
                reply = policy.infer(front, wrist, state, instruction)
                actions = np.asarray(reply["actions"], dtype=np.float32)
                trace_lines_total += len(reply.get("trace_lines", ()))
                action_queue.extend(actions[:exec_steps])
                decisions += 1

            obs, _, terminated, truncated, info = env.step(action_queue.popleft())
            steps += 1
            if steps > max_steps:
                outcome = "timeout"
                break
            front, wrist, state = _unpack_obs(obs)
            fronts.append(front.copy())
            states.append(state.copy())
            if video is not None:
                video.append_data(np.concatenate([front, wrist], axis=1))
            if bool(terminated) or bool(truncated):
                outcome = str(info.get("status", "unknown"))
                break
    finally:
        if video is not None:
            video.close()
        env.close()

    return {
        "task": task,
        "split": split,
        "episode": int(episode),
        "difficulty": str(difficulty),
        "success": outcome == "success",
        "outcome": outcome,
        "steps": int(steps),
        "decisions": int(decisions),
        "trace_updates": int(trace_lines_total),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-task, per-category, and overall RoboMME success rates."""
    per_task: dict[str, dict[str, Any]] = {}
    for task in ROBOMME_TASKS:
        rows = [r for r in records if r["task"] == task]
        if not rows:
            continue
        wins = sum(bool(r["success"]) for r in rows)
        per_task[task] = {
            "episodes": len(rows),
            "successes": wins,
            "rate_pct": round(100.0 * wins / len(rows), 2),
        }

    categories: dict[str, float] = {}
    for cat, tasks in ROBOMME_CATEGORIES.items():
        present = [per_task[t]["rate_pct"] for t in tasks if t in per_task]
        if present:
            categories[cat] = round(float(np.mean(present)), 2)

    overall = round(float(np.mean([v["rate_pct"] for v in per_task.values()])), 2) if per_task else 0.0
    return {
        "episodes": len(records),
        "overall_pct": overall,
        "categories_pct": categories,
        "tasks": per_task,
    }


def _load_completed(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            done[(rec["task"], int(rec["episode"]))] = rec
    return done


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate RMR-VLA on RoboMME.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", help="In-process mode: path to checkpoint or HF repo ID.")
    mode.add_argument("--port", type=int, help="Client mode: port of running rmr_vla.server.")
    p.add_argument("--host", default="127.0.0.1", help="Server host (used with --port).")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to paligemma_tokenizer.model.")
    p.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR, help="Assets directory.")
    p.add_argument("--dtype", choices=["bfloat16", "float32", "auto"], default="bfloat16")
    p.add_argument("--tasks", nargs="+", default=["all"], help="Task names or 'all' (16 RoboMME tasks).")
    p.add_argument("--split", choices=["test", "val"], default="test", help="RoboMME evaluation split.")
    p.add_argument("--num-episodes", type=int, default=50, help="Episodes per task (official test has 50).")
    p.add_argument("--shader", choices=["minimal", "default"], default="minimal", help="ManiSkill shader pack.")
    p.add_argument("--max-steps", type=int, default=10000, help="Maximum environment steps per episode (RoboMME default).")
    p.add_argument("--exec-steps", type=int, default=16, help="Actions executed per decision cycle.")
    p.add_argument("--shard", type=int, default=0, help="Shard index for multi-process evaluation.")
    p.add_argument("--num-shards", type=int, default=1, help="Total number of shards.")
    p.add_argument("--render-backend", default=os.environ.get("ROBOMME_RENDER_BACKEND"), help="Optional Vulkan render backend.")
    p.add_argument("--save-video", action="store_true", help="Save rollout MP4 videos.")
    p.add_argument("--out", type=Path, required=True, help="Output directory for episodes.jsonl and summary.json.")
    args = p.parse_args(argv)

    tasks = list(ROBOMME_TASKS) if args.tasks == ["all"] else args.tasks
    for t in tasks:
        if t not in ROBOMME_TASKS:
            raise ValueError(f"Unknown RoboMME task {t!r}. Valid tasks: {', '.join(ROBOMME_TASKS)}")

    # Interleave tasks so shards have balanced task coverage.
    schedule = [
        (task, ep)
        for ep in range(args.num_episodes)
        for task in tasks
        if (ep + ROBOMME_TASKS.index(task)) % args.num_shards == args.shard
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / (f"episodes_shard{args.shard}.jsonl" if args.num_shards > 1 else "episodes.jsonl")
    completed = _load_completed(log_path)

    client: Any = None
    if args.port is not None:
        policy = client = RemotePolicyClient(args.host, args.port)
    else:
        from .policy import RMRPolicy

        cfg = InferenceConfig.for_benchmark("robomme", dtype=args.dtype, exec_steps=args.exec_steps)
        policy = RMRPolicy(
            checkpoint=args.checkpoint,
            config=cfg,
            tokenizer_path=args.tokenizer,
            assets_dir=args.assets_dir,
        )

    try:
        with log_path.open("a", encoding="utf-8") as f:
            for idx, (task, ep) in enumerate(schedule, 1):
                if (task, ep) in completed:
                    continue
                vid = args.out / "videos" / task / f"ep_{ep:04d}.mp4" if args.save_video else None
                rec = run_episode(
                    policy,
                    task,
                    ep,
                    split=args.split,
                    shader=args.shader,
                    max_steps=args.max_steps,
                    exec_steps=args.exec_steps,
                    render_backend=args.render_backend,
                    video_path=vid,
                )
                completed[(task, ep)] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"[{idx}/{len(schedule)}] {task} ep={ep:02d} ({rec['difficulty']}) "
                    f"outcome={rec['outcome']} steps={rec['steps']} time={rec['wall_seconds']}s",
                    flush=True,
                )
    finally:
        if client is not None:
            client.close()

    summary = summarize_results(list(completed.values()))
    summary_path = args.out / (f"summary_shard{args.shard}.json" if args.num_shards > 1 else "summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nOverall ({summary['episodes']} episodes): {summary['overall_pct']:.2f}%")
    for cat, val in summary["categories_pct"].items():
        print(f"  {cat:12s}: {val:5.2f}%")


if __name__ == "__main__":
    main()

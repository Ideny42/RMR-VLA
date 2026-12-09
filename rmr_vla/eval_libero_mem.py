"""Official LIBERO-Mem 10-task (400-episode) closed-loop evaluation script for RMR-VLA.

Follows the official LIBERO-Mem evaluation protocol (DeterministicInitWrapper, 20 no-op
settle steps, per-task horizon = max(TASK_LENGTHS[task], demo_len + 20), 20 seen layouts
0..19 and 20 unseen layouts 100..119 per task = 400 episodes).

Supports two execution modes:
  1. Client/server (recommended when policy and simulator use separate virtual environments):
       python -m rmr_vla.server --benchmark libero_mem --checkpoint /path/to/model.safetensors --port 8000
       python -m rmr_vla.eval_libero_mem --host 127.0.0.1 --port 8000 --raw /path/to/libero_mem_raw --out results/libero_mem
  2. In-process (when mme_vla_suite/openpi and libero share one Python environment):
       python -m rmr_vla.eval_libero_mem --checkpoint /path/to/model.safetensors --raw /path/to/libero_mem_raw --out results/libero_mem
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    DEFAULT_ASSETS_DIR,
    LIBERO_MEM_SEEN_LAYOUTS,
    LIBERO_MEM_TASK_LENGTHS,
    LIBERO_MEM_TASKS,
    LIBERO_MEM_UNSEEN_LAYOUTS,
    InferenceConfig,
)
from .eval_robomme import RemotePolicyClient
from .proprioception import libero_executor_state, libero_writer_state, rotate_180

_NOOP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
_CAMERAS = ("agentview", "robot0_eye_in_hand")
_RES = 256


def _natural_key(s: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", s)]


def _remove_initial_noops(actions: np.ndarray, threshold: float = 1e-4) -> np.ndarray:
    arr = np.asarray(actions)
    for i, a in enumerate(arr):
        if np.linalg.norm(a[:-1]) >= threshold:
            return arr[i:]
    return arr[:0]


def _task_description(task: Any) -> str:
    words = str(task.language).split(" ")
    return " ".join(words[1:]) if words and words[0].isdigit() else str(task.language)


def _suite_tasks() -> dict[int, Any]:
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_mem"]()
    tasks = [suite.get_task(i) for i in range(suite.n_tasks)]
    return {int(t.name.split("_")[2]): t for t in tasks}


def _make_env(task: Any) -> Any:
    import libero.libero.envs.bddl_utils as bddl_utils
    from libero.libero import get_libero_path
    from libero.libero.envs import TASK_MAPPING
    from robosuite import load_controller_config

    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    problem = bddl_utils.get_problem_info(bddl)["problem_name"]
    env = TASK_MAPPING[problem](
        bddl_file_name=bddl,
        robots=["Panda"],
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        camera_names=list(_CAMERAS),
        camera_heights=_RES,
        camera_widths=_RES,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="agentview",
        ignore_done=True,
        use_camera_obs=True,
        reward_shaping=True,
        control_freq=20,
    )
    return env


def _deterministic_reset(env: Any) -> None:
    env.reset()
    xml = env.sim.model.get_xml()
    state = np.array(env.sim.get_state().flatten())
    env.reset_from_xml_string(xml)
    env.sim.reset()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()


def _set_init_state(env: Any, init_state: np.ndarray) -> dict[str, Any]:
    env.sim.set_state_from_flattened(init_state)
    env.sim.forward()
    env._check_success()
    env._post_process()
    env._update_observables(force=True)
    return env._get_observations()


def run_episode(
    policy: Any,
    task: Any,
    task_number: int,
    layout: int,
    raw_dir: str | Path,
    *,
    env: Any | None = None,
    exec_steps: int = 16,
    video_path: Path | None = None,
) -> dict[str, Any]:
    """Run one official LIBERO-Mem evaluation episode and return its result summary."""
    import h5py

    desc = _task_description(task)
    demo_path = Path(raw_dir) / f"{task.name}_demo.hdf5"
    with h5py.File(demo_path, "r") as f:
        keys = sorted(f["data"].keys(), key=_natural_key)
        demo = f["data"][keys[layout]]
        init_state = demo["init_state"][()] if "init_state" in demo else demo["states"][()][0]
        demo_actions = _remove_initial_noops(demo["actions"][()])

    horizon = max(LIBERO_MEM_TASK_LENGTHS[desc], len(demo_actions) + 20)
    split = "seen" if layout < 100 else "unseen"

    owns_env = env is None
    if owns_env:
        env = _make_env(task)

    video = None
    if video_path is not None:
        import imageio.v2 as imageio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        video = imageio.get_writer(video_path, fps=20, codec="libx264", quality=6)

    t0 = time.perf_counter()
    decisions = 0
    trace_updates = 0
    done = False

    try:
        _deterministic_reset(env)
        obs = _set_init_state(env, init_state)
        env.reset_subgoal_progress()
        for _ in range(20):
            obs, _, done, _ = env.step(_NOOP)

        policy.reset()
        action_plan = np.zeros((exec_steps, 7), dtype=np.float32)

        for step in range(horizon):
            env._check_success(inc=True)
            front = rotate_180(obs["agentview_image"])
            wrist = rotate_180(obs["robot0_eye_in_hand_image"])
            ee = libero_writer_state(obs["robot0_eef_pos"], obs["robot0_gripper_qpos"])

            policy.add_frames(front[None], ee[None])
            if step % exec_steps == 0:
                exec_state = libero_executor_state(
                    obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
                )
                reply = policy.infer(front, wrist, exec_state, desc)
                action_plan = np.asarray(reply["actions"], dtype=np.float32)[:exec_steps]
                trace_updates += len(reply.get("trace_lines", ()))
                decisions += 1

            if video is not None:
                video.append_data(np.concatenate([front, wrist], axis=1))

            action = action_plan[step % exec_steps]
            obs, _, done, _ = env.step(action.tolist())

        satisfied = env.get_satisfied_subgoals(desc)
        goal_len = int(env.get_goal_sequence_len())
        tiered = float(len(satisfied)) / float(goal_len) if goal_len > 0 else 0.0
    finally:
        if video is not None:
            video.close()
        if owns_env:
            env.close()

    return {
        "task_number": int(task_number),
        "task": str(task.name),
        "description": desc,
        "layout": int(layout),
        "split": split,
        "success": bool(done),
        "tiered": round(tiered, 4),
        "horizon": int(horizon),
        "decisions": int(decisions),
        "trace_updates": int(trace_updates),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-task, seen/unseen, tiered, and overall LIBERO-Mem success rates."""
    per_task: dict[str, dict[str, Any]] = {}
    for num in LIBERO_MEM_TASKS:
        rows = [r for r in records if int(r["task_number"]) == num]
        if not rows:
            continue
        wins = sum(bool(r["success"]) for r in rows)
        seen_rows = [r for r in rows if r["split"] == "seen"]
        unseen_rows = [r for r in rows if r["split"] == "unseen"]
        per_task[f"t{num:02d}"] = {
            "episodes": len(rows),
            "successes": wins,
            "rate_pct": round(100.0 * wins / len(rows), 2),
            "tiered_pct": round(100.0 * float(np.mean([r["tiered"] for r in rows])), 2),
            "seen": f"{sum(bool(r['success']) for r in seen_rows)}/{len(seen_rows)}",
            "unseen": f"{sum(bool(r['success']) for r in unseen_rows)}/{len(unseen_rows)}",
        }

    overall = round(float(np.mean([v["rate_pct"] for v in per_task.values()])), 2) if per_task else 0.0
    tiered = round(100.0 * float(np.mean([r["tiered"] for r in records])), 2) if records else 0.0
    seen_all = [r for r in records if r["split"] == "seen"]
    unseen_all = [r for r in records if r["split"] == "unseen"]
    return {
        "episodes": len(records),
        "overall_pct": overall,
        "tiered_pct": tiered,
        "seen": f"{sum(bool(r['success']) for r in seen_all)}/{len(seen_all)}",
        "unseen": f"{sum(bool(r['success']) for r in unseen_all)}/{len(unseen_all)}",
        "tasks": per_task,
    }


def _load_completed(path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    done: dict[tuple[int, int], dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            done[(int(rec["task_number"]), int(rec["layout"]))] = rec
    return done


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate RMR-VLA on LIBERO-Mem.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", help="In-process mode: path to checkpoint or HF repo ID.")
    mode.add_argument("--port", type=int, help="Client mode: port of running rmr_vla.server (--benchmark libero_mem).")
    p.add_argument("--host", default="127.0.0.1", help="Server host (used with --port).")
    p.add_argument("--raw", type=Path, required=True, help="Path to LIBERO-Mem raw demo HDF5 directory.")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to paligemma_tokenizer.model.")
    p.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR, help="Assets directory.")
    p.add_argument("--dtype", choices=["bfloat16", "float32", "auto"], default="bfloat16")
    p.add_argument("--tasks", type=int, nargs="+", default=list(LIBERO_MEM_TASKS), help="Task numbers 1..10.")
    p.add_argument("--split", choices=["all", "seen", "unseen"], default="all", help="Evaluation layout split.")
    p.add_argument("--exec-steps", type=int, default=16, help="Actions executed per decision cycle.")
    p.add_argument("--shard", type=int, default=0, help="Shard index for multi-process evaluation.")
    p.add_argument("--num-shards", type=int, default=1, help="Total number of shards.")
    p.add_argument("--save-video", action="store_true", help="Save rollout MP4 videos.")
    p.add_argument("--out", type=Path, required=True, help="Output directory for episodes.jsonl and summary.json.")
    args = p.parse_args(argv)

    for num in args.tasks:
        if num not in LIBERO_MEM_TASKS:
            raise ValueError(f"Unknown LIBERO-Mem task {num}; expected 1..10.")

    if args.split == "seen":
        layouts = LIBERO_MEM_SEEN_LAYOUTS
    elif args.split == "unseen":
        layouts = LIBERO_MEM_UNSEEN_LAYOUTS
    else:
        layouts = LIBERO_MEM_SEEN_LAYOUTS + LIBERO_MEM_UNSEEN_LAYOUTS

    all_jobs = [(num, k) for num in args.tasks for k in layouts]
    schedule = [job for idx, job in enumerate(all_jobs) if idx % args.num_shards == args.shard]

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / (f"episodes_shard{args.shard}.jsonl" if args.num_shards > 1 else "episodes.jsonl")
    completed = _load_completed(log_path)

    client: Any = None
    if args.port is not None:
        policy = client = RemotePolicyClient(args.host, args.port)
    else:
        from .policy import RMRPolicy

        cfg = InferenceConfig.for_benchmark("libero_mem", dtype=args.dtype, exec_steps=args.exec_steps)
        policy = RMRPolicy(
            checkpoint=args.checkpoint,
            config=cfg,
            tokenizer_path=args.tokenizer,
            assets_dir=args.assets_dir,
        )

    tasks_map = _suite_tasks()
    env_cache: dict[int, Any] = {}
    try:
        with log_path.open("a", encoding="utf-8") as f:
            for idx, (num, layout) in enumerate(schedule, 1):
                if (num, layout) in completed:
                    continue
                if num not in env_cache:
                    while len(env_cache) >= 2:
                        _, old_env = env_cache.popitem()
                        old_env.close()
                    env_cache[num] = _make_env(tasks_map[num])
                vid = args.out / "videos" / f"t{num:02d}" / f"layout_{layout:03d}.mp4" if args.save_video else None
                rec = run_episode(
                    policy,
                    tasks_map[num],
                    num,
                    layout,
                    args.raw,
                    env=env_cache[num],
                    exec_steps=args.exec_steps,
                    video_path=vid,
                )
                completed[(num, layout)] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"[{idx}/{len(schedule)}] t{num:02d} layout={layout:03d} ({rec['split']}) "
                    f"success={rec['success']} tiered={rec['tiered']:.3f} time={rec['wall_seconds']}s",
                    flush=True,
                )
    finally:
        for env in env_cache.values():
            env.close()
        if client is not None:
            client.close()

    summary = summarize_results(list(completed.values()))
    summary_path = args.out / (f"summary_shard{args.shard}.json" if args.num_shards > 1 else "summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nOverall ({summary['episodes']} episodes): {summary['overall_pct']:.2f}% "
        f"(tiered={summary['tiered_pct']:.2f}%, seen={summary['seen']}, unseen={summary['unseen']})"
    )


if __name__ == "__main__":
    main()

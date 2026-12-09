"""WebSocket inference server for RMR-VLA.

Allows running the policy (JAX/Flax environment) and the simulator (RoboMME/ManiSkill
or LIBERO-Mem/MuJoCo environment) in separate virtual environments.

Usage:
    # RoboMME
    python -m rmr_vla.server --benchmark robomme --checkpoint /path/to/model.safetensors --port 8000

    # LIBERO-Mem
    python -m rmr_vla.server --benchmark libero_mem --checkpoint /path/to/model.safetensors --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import traceback
from pathlib import Path

from .config import DEFAULT_ASSETS_DIR, InferenceConfig
from .policy import RMRPolicy
from .wire import pack, unpack


async def serve_forever(policy: RMRPolicy, host: str, port: int) -> None:
    from websockets.asyncio.server import serve

    gpu_lock = asyncio.Lock()

    async def handler(socket) -> None:
        session = policy.new_session()
        await socket.send(
            pack(
                {
                    "model": "RMR-VLA",
                    "benchmark": policy.cfg.benchmark,
                    "history_frames": policy.cfg.history_frames,
                    "update_interval": policy.cfg.update_interval,
                    "action_horizon": policy.cfg.action_horizon,
                    "exec_steps": policy.cfg.exec_steps,
                }
            )
        )
        async for message in socket:
            try:
                req = unpack(message)
                op = req.get("op")
                if op == "reset":
                    session.reset()
                    resp = {"ok": True}
                elif op == "add_frames":
                    async with gpu_lock:
                        frames = session.add_frames(req["images"], req["states"])
                    resp = {"frames": frames}
                elif op == "infer":
                    async with gpu_lock:
                        resp = session.infer(
                            req["front_image"],
                            req["wrist_image"],
                            req["state"],
                            req["instruction"],
                        )
                else:
                    raise ValueError(f"Unknown operation: {op!r}")
            except Exception:
                resp = {"error": traceback.format_exc()}
            await socket.send(pack(resp))

    async with serve(handler, host, port, max_size=None, compression=None, ping_timeout=600):
        print(f"RMR_VLA_SERVER_READY benchmark={policy.cfg.benchmark} ws://{host}:{port}", flush=True)
        await asyncio.Future()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Start the RMR-VLA WebSocket inference server.")
    p.add_argument("--benchmark", choices=["robomme", "libero_mem"], default="robomme", help="Target benchmark.")
    p.add_argument("--checkpoint", required=True, help="Path to model.safetensors/.pkl, directory, or HF repo ID.")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to paligemma_tokenizer.model.")
    p.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR, help="Directory with normalization JSONs.")
    p.add_argument("--dtype", choices=["bfloat16", "float32", "auto"], default="bfloat16", help="Parameter precision.")
    p.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p.add_argument("--port", type=int, default=8000, help="Bind port.")
    args = p.parse_args(argv)

    cfg = InferenceConfig.for_benchmark(args.benchmark, dtype=args.dtype)
    policy = RMRPolicy(
        checkpoint=args.checkpoint,
        config=cfg,
        tokenizer_path=args.tokenizer,
        assets_dir=args.assets_dir,
    )
    asyncio.run(serve_forever(policy, args.host, args.port))


if __name__ == "__main__":
    main()

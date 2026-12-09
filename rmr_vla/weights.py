"""Checkpoint loading and tokenizer resolution for RMR-VLA inference."""

from __future__ import annotations

import os
import pickle
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
DEFAULT_SAFETENSORS_NAME = "model.safetensors"


def unflatten_params(flat: dict[str, Any], sep: str = "/") -> dict[str, Any]:
    """Reconstruct a nested parameter dictionary from slash-separated tensor keys."""
    root: dict[str, Any] = {}
    for key, value in flat.items():
        parts = key.split(sep)
        cur = root
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = value
    return root


def flatten_params(tree: dict[str, Any], prefix: str = "", sep: str = "/") -> dict[str, Any]:
    """Flatten a nested parameter dictionary into slash-separated tensor keys."""
    out: dict[str, Any] = {}
    for key, value in tree.items():
        full_key = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten_params(value, full_key, sep=sep))
        else:
            out[full_key] = value
    return out


def _resolve_checkpoint_file(checkpoint: str | Path, filename: str = DEFAULT_SAFETENSORS_NAME) -> Path:
    path = Path(checkpoint).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        candidate = path / filename
        if candidate.is_file():
            return candidate
        safetensors_files = sorted(path.glob("*.safetensors"))
        if len(safetensors_files) == 1:
            return safetensors_files[0]
        pkl_files = sorted(path.glob("*.pkl"))
        if len(pkl_files) == 1:
            return pkl_files[0]
        raise FileNotFoundError(f"No unique checkpoint file found under directory: {path}")

    # Treat non-local 'org/repo' string as a Hugging Face Hub repository ID.
    text = str(checkpoint)
    if "/" in text and not text.startswith(("/", ".", "~")):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise FileNotFoundError(
                f"Checkpoint path '{text}' does not exist locally and huggingface_hub is not installed."
            ) from exc
        return Path(hf_hub_download(repo_id=text, filename=filename))

    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")


def load_params(checkpoint: str | Path, dtype: str = "bfloat16") -> dict[str, Any]:
    """Load model parameters from a safetensors file, checkpoint directory, HF repo ID, or pickle."""
    import jax
    import jax.numpy as jnp

    ckpt_path = _resolve_checkpoint_file(checkpoint)

    if ckpt_path.suffix == ".safetensors":
        try:
            from safetensors.flax import load_file as load_safetensors
        except ImportError:
            from safetensors.numpy import load_file as load_safetensors
        params = unflatten_params(load_safetensors(str(ckpt_path)))
    elif ckpt_path.suffix in (".pkl", ".pickle"):
        with ckpt_path.open("rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, dict) and "PaliGemma" not in payload:
            nested = [v for v in payload.values() if isinstance(v, dict) and "PaliGemma" in v]
            if len(nested) == 1:
                payload = nested[0]
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported checkpoint payload type: {type(payload)}")
        params = payload
    else:
        raise ValueError(f"Unsupported checkpoint extension '{ckpt_path.suffix}': {ckpt_path}")

    if dtype == "auto":
        return jax.tree.map(lambda x: jnp.asarray(x), params)
    if dtype == "bfloat16":
        target = jnp.bfloat16
    elif dtype == "float32":
        target = jnp.float32
    else:
        raise ValueError(f"Unsupported dtype '{dtype}'; expected 'bfloat16', 'float32', or 'auto'")

    def _cast(x: Any) -> Any:
        arr = jnp.asarray(x)
        return arr.astype(target) if jnp.issubdtype(arr.dtype, jnp.floating) else arr

    return jax.tree.map(_cast, params)


def resolve_tokenizer(tokenizer_path: str | Path | None = None) -> Path:
    """Locate or download the public PaliGemma SentencePiece tokenizer model."""
    if tokenizer_path is not None:
        p = Path(tokenizer_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer model not found: {p}")
        return p

    env_home = Path(os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser()
    candidates = [
        env_home / "big_vision" / "paligemma_tokenizer.model",
        Path("~/.cache/rmr_vla/paligemma_tokenizer.model").expanduser(),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    dest = candidates[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".model.part")
    urllib.request.urlretrieve(TOKENIZER_URL, tmp)
    tmp.replace(dest)
    return dest

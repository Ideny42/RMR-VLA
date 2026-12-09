"""Lightweight MessagePack serialization with NumPy array support for client/server inference."""

from __future__ import annotations

from typing import Any

import numpy as np


def _encode(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
            b"data": obj.tobytes(),
        }
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _decode(obj: Any) -> Any:
    if isinstance(obj, dict) and b"__ndarray__" in obj:
        return np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"dtype"])).reshape(obj[b"shape"]).copy()
    return obj


def pack(value: Any) -> bytes:
    """Serialize a Python/NumPy payload into bytes."""
    import msgpack

    return msgpack.packb(value, default=_encode, use_bin_type=True)


def unpack(payload: bytes) -> Any:
    """Deserialize bytes produced by `pack`."""
    import msgpack

    return msgpack.unpackb(payload, object_hook=_decode, raw=False)

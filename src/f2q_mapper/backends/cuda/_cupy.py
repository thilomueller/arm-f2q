"""Centralized CuPy import for CUDA-only paths."""

from __future__ import annotations

try:
    import cupy as cp
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError(
        "The f2q_mapper CUDA backend requires CuPy. Install the optional "
        "dependency matching the local CUDA runtime, for example "
        "`f2q_mapper[cuda12]`."
    ) from exc


__all__ = ["cp"]
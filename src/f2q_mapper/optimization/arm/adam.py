from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass
class AdamState:
    """First- and second-moment state for an Adam update sequence."""

    m: FloatArray
    v: FloatArray
    step: int = 0


def make_adam_state(shape: tuple[int, ...]) -> AdamState:
    """Create zero-initialized Adam moments for ``shape``."""

    return AdamState(
        m=np.zeros(shape, dtype=np.float64),
        v=np.zeros(shape, dtype=np.float64),
    )


def adam_update_(
    params: FloatArray,
    grad: object,
    state: AdamState,
    *,
    learning_rate: float | FloatArray,
    beta1: float,
    beta2: float,
    eps: float,
) -> None:
    """Apply one bias-corrected Adam update to ``params`` in place."""

    if not isinstance(params, np.ndarray) or not np.issubdtype(
        params.dtype,
        np.floating,
    ):
        raise TypeError("params must be a floating-point NumPy array.")
    gradient = np.asarray(grad, dtype=np.float64)
    if gradient.shape != params.shape:
        raise ValueError(
            f"grad has shape {gradient.shape}; expected {params.shape}."
        )
    if state.m.shape != params.shape or state.v.shape != params.shape:
        raise ValueError("Adam state shape must match params shape.")
    if not np.all(np.isfinite(params)) or not np.all(np.isfinite(gradient)):
        raise ValueError("params and grad must contain only finite values.")

    state.step += 1
    state.m[...] = beta1 * state.m + (1.0 - beta1) * gradient
    state.v[...] = beta2 * state.v + (1.0 - beta2) * (
        gradient * gradient
    )

    m_hat = state.m / (1.0 - beta1**state.step)
    v_hat = state.v / (1.0 - beta2**state.step)
    params[...] = params - learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    if not np.all(np.isfinite(params)):
        raise ValueError("Adam update produced non-finite parameter values.")


__all__ = ["AdamState", "adam_update_", "make_adam_state"]

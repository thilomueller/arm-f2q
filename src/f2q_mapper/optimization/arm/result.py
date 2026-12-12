from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral
import math

import numpy as np
from numpy.typing import NDArray


def _copy_mask(name: str, value: object) -> NDArray[np.uint8]:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if not np.all(np.isin(raw, (0, 1))):
        raise ValueError(f"{name} values must be binary.")
    return np.array(raw, dtype=np.uint8, copy=True)


def _copy_finite_vector(name: str, value: object) -> NDArray[np.float64]:
    try:
        result = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must contain real values.") from error
    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")
    return result


def _finite_float(name: str, value: object) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a real scalar.") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _optional_nonnegative_float(name: str, value: object | None) -> float | None:
    if value is None:
        return None
    result = _finite_float(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return result


@dataclass
class ARMOptimizationResult:
    """Diagnostics and the best discrete mask observed in an ARM run."""

    best_mask: NDArray[np.uint8]
    best_loss: float
    final_logits: NDArray[np.float64]
    final_probabilities: NDArray[np.float64]
    best_logits: NDArray[np.float64] | None = None
    final_mask: NDArray[np.uint8] | None = None
    final_deterministic_loss: float | None = None
    best_step: int | None = None
    best_time_sec: float | None = None
    total_wall_time_sec: float | None = None
    stopped_early: bool = False
    stopping_reason: str | None = None
    reference_loss: float | None = None
    completed_optimizer_steps: int = 0
    completed_objective_evaluations: int = 0
    distinct_evaluated_masks: int = 0
    deadline_seconds: float | None = None
    deadline_semantics: str = "none"
    thresholded_candidates: list[dict[str, object]] = field(default_factory=list)
    history: list[dict[str, object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.best_mask = _copy_mask("best_mask", self.best_mask)
        self.final_logits = _copy_finite_vector(
            "final_logits",
            self.final_logits,
        )
        self.final_probabilities = _copy_finite_vector(
            "final_probabilities",
            self.final_probabilities,
        )
        expected_shape = self.final_logits.shape
        if self.best_mask.shape != expected_shape:
            raise ValueError(
                "best_mask, final_logits, and final_probabilities must have "
                "the same shape."
            )
        if self.final_probabilities.shape != expected_shape:
            raise ValueError(
                "best_mask, final_logits, and final_probabilities must have "
                "the same shape."
            )
        if np.any(self.final_probabilities < 0.0) or np.any(
            self.final_probabilities > 1.0
        ):
            raise ValueError("final_probabilities must lie in [0, 1].")

        if self.best_logits is not None:
            self.best_logits = _copy_finite_vector(
                "best_logits",
                self.best_logits,
            )
            if self.best_logits.shape != expected_shape:
                raise ValueError(
                    "best_logits must have the same shape as final_logits."
                )

        if self.final_mask is None:
            self.final_mask = (self.final_probabilities >= 0.5).astype(np.uint8)
        else:
            self.final_mask = _copy_mask("final_mask", self.final_mask)
            if self.final_mask.shape != expected_shape:
                raise ValueError(
                    "final_mask must have the same shape as final_logits."
                )

        self.best_loss = _finite_float("best_loss", self.best_loss)
        if self.final_deterministic_loss is None:
            self.final_deterministic_loss = self.best_loss
        else:
            self.final_deterministic_loss = _finite_float(
                "final_deterministic_loss",
                self.final_deterministic_loss,
            )
        if self.reference_loss is not None:
            self.reference_loss = _finite_float(
                "reference_loss",
                self.reference_loss,
            )

        if self.best_step is not None:
            if (
                isinstance(self.best_step, (bool, np.bool_))
                or not isinstance(self.best_step, Integral)
            ):
                raise TypeError("best_step must be an integer when provided.")
            if int(self.best_step) < 0:
                raise ValueError("best_step must be nonnegative.")
            self.best_step = int(self.best_step)
        self.best_time_sec = _optional_nonnegative_float(
            "best_time_sec",
            self.best_time_sec,
        )
        self.total_wall_time_sec = _optional_nonnegative_float(
            "total_wall_time_sec",
            self.total_wall_time_sec,
        )

        if not isinstance(self.stopped_early, (bool, np.bool_)):
            raise TypeError("stopped_early must be a boolean.")
        self.stopped_early = bool(self.stopped_early)
        if self.stopping_reason is None:
            self.stopping_reason = (
                "early_stopping" if self.stopped_early else "completed"
            )
        elif not isinstance(self.stopping_reason, str):
            raise TypeError("stopping_reason must be a string when provided.")

        copied_history: list[dict[str, object]] = []
        for record in self.history:
            if not isinstance(record, dict):
                raise TypeError("history entries must be dictionaries.")
            copied_history.append(deepcopy(record))
        self.history = copied_history
        for name in ("completed_optimizer_steps", "completed_objective_evaluations", "distinct_evaluated_masks"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer.")
            if int(value) < 0:
                raise ValueError(f"{name} must be nonnegative.")
            setattr(self, name, int(value))
        self.deadline_seconds = _optional_nonnegative_float("deadline_seconds", self.deadline_seconds)
        if self.deadline_semantics not in ("none", "cooperative", "hard"):
            raise ValueError("deadline_semantics must be none, cooperative, or hard.")
        self.thresholded_candidates = deepcopy(list(self.thresholded_candidates))

    @property
    def best_deterministic_loss(self) -> float:
        """Compatibility alias for the best observed loss."""

        return self.best_loss


__all__ = ["ARMOptimizationResult"]

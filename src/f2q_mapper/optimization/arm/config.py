from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from typing import Callable, Literal

import numpy as np


HistoryCallback = Callable[[dict[str, object]], None]
CheckpointCallback = Callable[[int, np.ndarray, np.ndarray], None]


def _validate_bool(name: str, value: object) -> None:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean.")


def _validate_integer(
    name: str,
    value: object,
    *,
    minimum: int,
) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if int(value) < minimum:
        qualifier = "nonnegative" if minimum == 0 else f"at least {minimum}"
        raise ValueError(f"{name} must be {qualifier}.")


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _validate_nonnegative_real(name: str, value: object) -> None:
    if _finite_real(name, value) < 0.0:
        raise ValueError(f"{name} must be nonnegative.")


def _validate_positive_real(name: str, value: object) -> None:
    if _finite_real(name, value) <= 0.0:
        raise ValueError(f"{name} must be positive.")


@dataclass(frozen=True)
class LearningRateSchedulerConfig:
    """Optional exponential learning-rate decay.

    On one-indexed optimization update ``step``, the effective rate is
    ``initial_lr * decay_rate ** ((step - 1) / decay_steps)``.  Consequently,
    the first Adam update always uses the configured initial learning rate.
    """

    enabled: bool = False
    decay_rate: float = 0.95
    decay_steps: int = 100
    min_learning_rate: float | None = None

    def __post_init__(self) -> None:
        _validate_bool("enabled", self.enabled)
        decay_rate = _finite_real("decay_rate", self.decay_rate)
        if not 0.0 < decay_rate <= 1.0:
            raise ValueError("decay_rate must be in (0, 1].")
        _validate_integer("decay_steps", self.decay_steps, minimum=1)
        if self.min_learning_rate is not None:
            _validate_nonnegative_real(
                "min_learning_rate",
                self.min_learning_rate,
            )


@dataclass
class ARMOptimizationConfig:
    """Configuration for ARM optimization of a binary mask objective."""

    steps: int = 200
    samples_per_step: int = 8
    learning_rate: float = 0.05
    seed: int = 0

    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8

    init_logit_value: float = 0.0
    init_logit_noise_std: float = 0.0
    # Optional contiguous named slices of the same ARM/Adam vector. Each entry
    # has name, size and optional initial_logit / learning_rate overrides.
    parameter_blocks: tuple[dict[str, object], ...] = ()

    logit_clip: float | tuple[float, float] | None = (-5.0, 5.0)
    gradient_clip_norm: float | None = 6.0
    deadline_seconds: float | None = 3600.0
    deadline_semantics: Literal["cooperative", "none"] = "cooperative"

    evaluate_deterministic_every: int = 1
    deterministic_min_delta: float = 0.0
    early_stopping_patience: int | None = None

    print_every: int = 25
    log_to_terminal: bool = False

    lr_scheduler: LearningRateSchedulerConfig = field(
        default_factory=LearningRateSchedulerConfig
    )

    checkpoint_logits_every: int = 0
    saturation_threshold_low: float = 0.05
    saturation_threshold_high: float = 0.95

    history_callback: HistoryCallback | None = None
    checkpoint_callback: CheckpointCallback | None = None

    def __post_init__(self) -> None:
        blocks = []
        for raw in self.parameter_blocks:
            if not isinstance(raw, dict) or set(raw) - {"name", "size", "initial_logit", "learning_rate"}:
                raise ValueError("invalid ARM parameter block")
            block = dict(raw)
            name = block.get("name")
            if not isinstance(name, str) or not name.isidentifier() or name in [item["name"] for item in blocks]:
                raise ValueError("parameter block names must be unique identifiers")
            _validate_integer("parameter block size", block.get("size"), minimum=0)
            if "initial_logit" in block:
                _finite_real("parameter block initial_logit", block["initial_logit"])
            if "learning_rate" in block:
                _validate_positive_real("parameter block learning_rate", block["learning_rate"])
            blocks.append(block)
        self.parameter_blocks = tuple(blocks)
        _validate_integer("steps", self.steps, minimum=0)
        _validate_integer(
            "samples_per_step",
            self.samples_per_step,
            minimum=1,
        )
        _validate_positive_real("learning_rate", self.learning_rate)
        _validate_integer("seed", self.seed, minimum=0)

        beta1 = _finite_real("adam_beta1", self.adam_beta1)
        beta2 = _finite_real("adam_beta2", self.adam_beta2)
        if not 0.0 <= beta1 < 1.0:
            raise ValueError("adam_beta1 must be in [0, 1).")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError("adam_beta2 must be in [0, 1).")
        _validate_positive_real("adam_eps", self.adam_eps)

        _finite_real("init_logit_value", self.init_logit_value)
        _validate_nonnegative_real(
            "init_logit_noise_std",
            self.init_logit_noise_std,
        )

        if self.logit_clip is not None:
            if isinstance(self.logit_clip, tuple):
                if len(self.logit_clip) != 2:
                    raise ValueError("logit_clip bounds must contain two values.")
                lower = _finite_real("logit_clip[0]", self.logit_clip[0])
                upper = _finite_real("logit_clip[1]", self.logit_clip[1])
                if lower >= upper:
                    raise ValueError("logit_clip lower bound must be below upper bound.")
            else:
                _validate_positive_real("logit_clip", self.logit_clip)
        if self.gradient_clip_norm is not None:
            _validate_positive_real(
                "gradient_clip_norm",
                self.gradient_clip_norm,
            )
        if self.deadline_seconds is not None:
            _validate_positive_real("deadline_seconds", self.deadline_seconds)
        if self.deadline_semantics not in ("cooperative", "none"):
            raise ValueError("deadline_semantics must be 'cooperative' or 'none'.")
        if self.deadline_semantics == "none" and self.deadline_seconds is not None:
            raise ValueError("deadline_seconds must be None when deadline_semantics='none'.")

        _validate_integer(
            "evaluate_deterministic_every",
            self.evaluate_deterministic_every,
            minimum=0,
        )
        _validate_nonnegative_real(
            "deterministic_min_delta",
            self.deterministic_min_delta,
        )
        if self.early_stopping_patience is not None:
            _validate_integer(
                "early_stopping_patience",
                self.early_stopping_patience,
                minimum=1,
            )

        _validate_integer("print_every", self.print_every, minimum=0)
        _validate_bool("log_to_terminal", self.log_to_terminal)
        if not isinstance(self.lr_scheduler, LearningRateSchedulerConfig):
            raise TypeError(
                "lr_scheduler must be a LearningRateSchedulerConfig."
            )
        minimum_rate = self.lr_scheduler.min_learning_rate
        if (
            minimum_rate is not None
            and float(minimum_rate) > float(self.learning_rate)
        ):
            raise ValueError(
                "lr_scheduler.min_learning_rate must not exceed learning_rate."
            )

        _validate_integer(
            "checkpoint_logits_every",
            self.checkpoint_logits_every,
            minimum=0,
        )
        low = _finite_real(
            "saturation_threshold_low",
            self.saturation_threshold_low,
        )
        high = _finite_real(
            "saturation_threshold_high",
            self.saturation_threshold_high,
        )
        if not 0.0 <= low < high <= 1.0:
            raise ValueError(
                "saturation thresholds must satisfy 0 <= low < high <= 1."
            )

        if self.history_callback is not None and not callable(
            self.history_callback
        ):
            raise TypeError("history_callback must be callable when provided.")
        if self.checkpoint_callback is not None and not callable(
            self.checkpoint_callback
        ):
            raise TypeError(
                "checkpoint_callback must be callable when provided."
            )
        if self.checkpoint_logits_every > 0 and self.checkpoint_callback is None:
            raise ValueError(
                "checkpoint_callback is required when "
                "checkpoint_logits_every is positive."
            )
        if (
            self.early_stopping_patience is not None
            and self.evaluate_deterministic_every == 0
        ):
            raise ValueError(
                "early stopping requires deterministic evaluation."
            )


__all__ = ["ARMOptimizationConfig", "LearningRateSchedulerConfig"]

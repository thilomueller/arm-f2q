from __future__ import annotations

import numpy as np
import pytest

from f2q_mapper.optimization.arm.adam import adam_update_, make_adam_state
from f2q_mapper.optimization.arm.config import (
    ARMOptimizationConfig,
    LearningRateSchedulerConfig,
)
from f2q_mapper.optimization.arm.estimators import (
    arm_step_estimate,
    normalized_bernoulli_entropy,
    sigmoid,
)


class _FixedRng:
    def __init__(self, samples: np.ndarray) -> None:
        self.samples = samples

    def random(self, shape: tuple[int, int]) -> np.ndarray:
        assert shape == self.samples.shape
        return self.samples.copy()


class _SumObjective:
    n_parameters = 2

    def __init__(self, *, constant: bool = False) -> None:
        self.constant = constant
        self.calls: list[np.ndarray] = []

    def evaluate_mask(self, mask: object) -> float:
        return float(np.sum(mask))

    def evaluate_masks(self, masks: object) -> np.ndarray:
        batch = np.asarray(masks)
        self.calls.append(batch.copy())
        if self.constant:
            return np.full(batch.shape[0], 3.0)
        return np.sum(batch, axis=1, dtype=np.float64)


def test_sigmoid_is_stable_for_extreme_finite_logits() -> None:
    actual = sigmoid(np.asarray([-1e300, 0.0, 1e300]))
    assert np.array_equal(actual, np.asarray([0.0, 0.5, 1.0]))


def test_normalized_bernoulli_entropy_endpoints_and_midpoint() -> None:
    actual = normalized_bernoulli_entropy(np.asarray([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(actual, [0.0, 1.0, 0.0], atol=1e-15)


def test_fixed_sample_arm_gradient_uses_one_antithetic_batch() -> None:
    samples = np.asarray([[0.1, 0.8], [0.6, 0.3]])
    objective = _SumObjective()

    info = arm_step_estimate(
        logits=np.zeros(2),
        objective=objective,
        rng=_FixedRng(samples),  # type: ignore[arg-type]
        samples_per_step=2,
    )

    plus = (samples > 0.5).astype(np.uint8)
    minus = (samples < 0.5).astype(np.uint8)
    plus_loss = np.sum(plus, axis=1)
    minus_loss = np.sum(minus, axis=1)
    expected = np.mean(
        (plus_loss - minus_loss)[:, None] * (samples - 0.5),
        axis=0,
    )
    assert len(objective.calls) == 1
    assert objective.calls[0].shape == (4, 2)
    assert np.array_equal(
        objective.calls[0],
        np.concatenate((plus, minus), axis=0),
    )
    assert np.allclose(info["grad"], expected)
    contributions = (plus_loss - minus_loss)[:, None] * (samples - 0.5)
    expected_variance = np.var(contributions, axis=0, ddof=1)
    expected_se = np.sqrt(expected_variance / samples.shape[0])
    np.testing.assert_allclose(info["gradient_sample_variance"], expected_variance)
    np.testing.assert_allclose(info["gradient_standard_error"], expected_se)
    assert info["gradient_estimator_se_norm"] == pytest.approx(
        np.linalg.norm(expected_se)
    )


def test_one_sample_has_no_variance_derived_diagnostics() -> None:
    info = arm_step_estimate(
        logits=np.zeros(2),
        objective=_SumObjective(),
        rng=_FixedRng(np.asarray([[0.2, 0.7]])),  # type: ignore[arg-type]
        samples_per_step=1,
    )
    assert info["gradient_sample_variance"] is None
    assert info["gradient_standard_error"] is None
    assert info["gradient_estimator_se_norm"] is None
    assert info["gradient_relative_standard_error"] is None
    assert info["gradient_signal_to_noise_ratio"] is None


def test_zero_pair_difference_fraction_uses_documented_tolerance() -> None:
    info = arm_step_estimate(
        logits=np.zeros(2),
        objective=_SumObjective(constant=True),
        rng=np.random.default_rng(2),
        samples_per_step=4,
    )
    assert info["pair_diff_abs_mean"] == 0.0
    assert info["fraction_zero_pair_differences"] == 1.0


def test_constant_loss_has_zero_arm_gradient() -> None:
    objective = _SumObjective(constant=True)
    info = arm_step_estimate(
        logits=np.asarray([3.0, -2.0]),
        objective=objective,
        rng=np.random.default_rng(12),
        samples_per_step=5,
    )
    assert np.array_equal(info["grad"], np.zeros(2))


def test_adam_one_and_two_step_reference_values() -> None:
    params = np.asarray([1.0, -2.0])
    state = make_adam_state(params.shape)
    adam_update_(
        params,
        np.asarray([2.0, -4.0]),
        state,
        learning_rate=0.1,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
    )
    assert np.allclose(params, np.asarray([0.9, -1.9]))

    adam_update_(
        params,
        np.asarray([2.0, -4.0]),
        state,
        learning_rate=0.1,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
    )
    assert np.allclose(params, np.asarray([0.8, -1.8]))
    assert state.step == 2


@pytest.mark.parametrize(
    ("keyword", "value", "error"),
    [
        ("steps", 1.5, TypeError),
        ("steps", -1, ValueError),
        ("samples_per_step", 0, ValueError),
        ("learning_rate", np.nan, ValueError),
        ("adam_beta1", 1.0, ValueError),
        ("adam_eps", np.inf, ValueError),
        ("init_logit_value", np.nan, ValueError),
        ("logit_clip", 0.0, ValueError),
        ("evaluate_deterministic_every", 1.0, TypeError),
        ("deterministic_min_delta", -0.1, ValueError),
        ("print_every", True, TypeError),
        ("saturation_threshold_low", np.nan, ValueError),
    ],
)
def test_arm_config_validates_types_finiteness_and_ranges(
    keyword: str,
    value: object,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        ARMOptimizationConfig(**{keyword: value})


def test_scheduler_validation_and_quiet_default() -> None:
    assert ARMOptimizationConfig().log_to_terminal is False
    assert ARMOptimizationConfig(
        log_to_terminal=True,
        print_every=0,
    ).print_every == 0
    with pytest.raises(TypeError):
        LearningRateSchedulerConfig(decay_steps=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LearningRateSchedulerConfig(decay_rate=np.inf)
    with pytest.raises(ValueError, match="decay_rate"):
        LearningRateSchedulerConfig(decay_rate=1.01)
    assert LearningRateSchedulerConfig(decay_rate=1.0).decay_rate == 1.0
    with pytest.raises(
        ValueError,
        match="min_learning_rate.*learning_rate",
    ):
        ARMOptimizationConfig(
            learning_rate=0.05,
            lr_scheduler=LearningRateSchedulerConfig(
                enabled=True,
                min_learning_rate=0.06,
            ),
        )
    ARMOptimizationConfig(
        learning_rate=0.05,
        lr_scheduler=LearningRateSchedulerConfig(
            enabled=True,
            min_learning_rate=0.05,
        ),
    )
    with pytest.raises(ValueError, match="deterministic evaluation"):
        ARMOptimizationConfig(
            evaluate_deterministic_every=0,
            early_stopping_patience=1,
        )

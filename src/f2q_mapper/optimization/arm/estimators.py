from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from f2q_mapper.objectives import BinaryMaskObjective


FloatArray = NDArray[np.float64]
MaskArray = NDArray[np.uint8]

# Loss differences smaller than this absolute tolerance are treated as zero
# for the antithetic-pair degeneracy diagnostic.
PAIR_DIFFERENCE_ZERO_TOLERANCE = 1.0e-12
GRADIENT_NOISE_EPSILON = 1.0e-12


def sigmoid(logits: object) -> FloatArray:
    """Return the element-wise sigmoid without overflow for large logits."""

    values = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("logits must contain only finite values.")

    result = np.empty_like(values)
    nonnegative = values >= 0.0
    negative = ~nonnegative
    result[nonnegative] = 1.0 / (1.0 + np.exp(-values[nonnegative]))
    exp_values = np.exp(values[negative])
    result[negative] = exp_values / (1.0 + exp_values)
    return result


def normalized_bernoulli_entropy(probabilities: object) -> FloatArray:
    '''Return normalized element-wise Bernoulli entropy in [0, 1].'''

    values = np.asarray(probabilities, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError('probabilities must contain only finite values.')
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError('probabilities must lie in [0, 1].')
    entropy = np.zeros_like(values)
    interior = (values > 0.0) & (values < 1.0)
    interior_values = values[interior]
    entropy[interior] = -(
        interior_values * np.log(interior_values)
        + (1.0 - interior_values) * np.log1p(-interior_values)
    ) / np.log(2.0)
    np.clip(entropy, 0.0, 1.0, out=entropy)
    return entropy


def sample_arm_batches(
    *,
    logits: object,
    rng: np.random.Generator,
    samples_per_step: int,
) -> tuple[MaskArray, MaskArray, FloatArray, FloatArray]:
    """Sample the two antithetic Bernoulli masks used by ARM."""

    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("logits must be a one-dimensional array.")
    if (
        isinstance(samples_per_step, (bool, np.bool_))
        or not isinstance(samples_per_step, (int, np.integer))
    ):
        raise TypeError("samples_per_step must be an integer.")
    if int(samples_per_step) <= 0:
        raise ValueError("samples_per_step must be positive.")

    probabilities = sigmoid(values)
    uniform_samples = np.asarray(
        rng.random((int(samples_per_step), values.size)),
        dtype=np.float64,
    )
    mask_plus_batch = (
        uniform_samples > (1.0 - probabilities)[None, :]
    ).astype(np.uint8, copy=False)
    mask_minus_batch = (
        uniform_samples < probabilities[None, :]
    ).astype(np.uint8, copy=False)

    return (
        mask_plus_batch,
        mask_minus_batch,
        uniform_samples,
        probabilities,
    )


def _validated_losses(
    raw_losses: object,
    *,
    expected_size: int,
) -> FloatArray:
    try:
        losses = np.asarray(raw_losses, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(
            "objective.evaluate_masks must return real-valued losses."
        ) from error
    expected_shape = (expected_size,)
    if losses.shape != expected_shape:
        raise ValueError(
            "objective.evaluate_masks returned losses with shape "
            f"{losses.shape}; expected {expected_shape}."
        )
    if not np.all(np.isfinite(losses)):
        raise ValueError(
            "objective.evaluate_masks returned non-finite loss values."
        )
    return losses


def arm_step_estimate(
    *,
    logits: object,
    objective: BinaryMaskObjective,
    rng: np.random.Generator,
    samples_per_step: int,
) -> dict[str, Any]:
    """Estimate one ARM gradient with exactly one batched objective call."""

    (
        mask_plus_batch,
        mask_minus_batch,
        uniform_samples,
        probabilities,
    ) = sample_arm_batches(
        logits=logits,
        rng=rng,
        samples_per_step=samples_per_step,
    )
    sample_count = int(samples_per_step)
    paired_masks = np.concatenate(
        (mask_plus_batch, mask_minus_batch),
        axis=0,
    )
    paired_losses = _validated_losses(
        objective.evaluate_masks(paired_masks),
        expected_size=2 * sample_count,
    )
    plus_loss_batch = paired_losses[:sample_count]
    minus_loss_batch = paired_losses[sample_count:]

    with np.errstate(over="ignore", invalid="ignore"):
        difference_batch = plus_loss_batch - minus_loss_batch
        centered_uniforms = uniform_samples - 0.5
        gradient = np.einsum(
            's,sj->j',
            difference_batch,
            centered_uniforms,
            dtype=np.float64,
            optimize=True,
        ) / float(sample_count)
        if sample_count >= 2:
            contribution_sum_squares = np.einsum(
                's,sj->j',
                np.square(difference_batch),
                np.square(centered_uniforms),
                dtype=np.float64,
                optimize=True,
            )
            gradient_sample_variance = (
                contribution_sum_squares
                - float(sample_count) * np.square(gradient)
            ) / float(sample_count - 1)
            np.maximum(
                gradient_sample_variance,
                0.0,
                out=gradient_sample_variance,
            )
            gradient_standard_error = np.sqrt(
                gradient_sample_variance / float(sample_count)
            )
            gradient_estimator_se_norm = float(
                np.linalg.norm(gradient_standard_error)
            )
            gradient_signal_norm = float(np.linalg.norm(gradient))
            gradient_relative_standard_error = float(
                gradient_estimator_se_norm
                / (gradient_signal_norm + GRADIENT_NOISE_EPSILON)
            )
            gradient_signal_to_noise_ratio = float(
                gradient_signal_norm
                / (gradient_estimator_se_norm + GRADIENT_NOISE_EPSILON)
            )
        else:
            gradient_sample_variance = None
            gradient_standard_error = None
            gradient_estimator_se_norm = None
            gradient_relative_standard_error = None
            gradient_signal_to_noise_ratio = None
        stochastic_objective = np.mean(
            0.5 * (plus_loss_batch + minus_loss_batch),
            dtype=np.float64,
        )
    if (
        not np.all(np.isfinite(difference_batch))
        or not np.all(np.isfinite(gradient))
        or not np.isfinite(stochastic_objective)
        or (
            gradient_sample_variance is not None
            and not np.all(np.isfinite(gradient_sample_variance))
        )
        or (
            gradient_standard_error is not None
            and not np.all(np.isfinite(gradient_standard_error))
        )
    ):
        raise ValueError("ARM arithmetic produced non-finite values.")

    return {
        "grad": gradient,
        "probabilities": probabilities,
        "paired_masks": paired_masks,
        "paired_losses": paired_losses,
        "mask_plus_batch": mask_plus_batch,
        "mask_minus_batch": mask_minus_batch,
        "plus_loss_batch": plus_loss_batch,
        "minus_loss_batch": minus_loss_batch,
        "diff_batch": difference_batch,
        "stochastic_objective": float(stochastic_objective),
        "pair_diff_mean": float(np.mean(difference_batch)),
        "pair_diff_abs_mean": float(np.mean(np.abs(difference_batch))),
        "fraction_zero_pair_differences": float(
            np.mean(np.abs(difference_batch) <= PAIR_DIFFERENCE_ZERO_TOLERANCE)
        ),
        "gradient_sample_variance": gradient_sample_variance,
        "gradient_standard_error": gradient_standard_error,
        "gradient_estimator_se_norm": gradient_estimator_se_norm,
        "gradient_relative_standard_error": gradient_relative_standard_error,
        "gradient_signal_to_noise_ratio": gradient_signal_to_noise_ratio,
    }


__all__ = [
    "GRADIENT_NOISE_EPSILON",
    "PAIR_DIFFERENCE_ZERO_TOLERANCE",
    "arm_step_estimate",
    "normalized_bernoulli_entropy",
    "sample_arm_batches",
    "sigmoid",
]

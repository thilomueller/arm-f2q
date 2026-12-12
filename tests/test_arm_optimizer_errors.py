from __future__ import annotations

import numpy as np
import pytest

from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


class _RaisingScalarObjective:
    n_parameters = 1

    def evaluate_mask(self, _mask: object) -> float:
        raise ValueError("hardware topology is disconnected")

    def evaluate_masks(self, masks: object) -> np.ndarray:
        return np.zeros(np.asarray(masks).shape[0])


class _HugeGradientObjective:
    n_parameters = 2

    def evaluate_mask(self, _mask: object) -> float:
        return 0.0

    def evaluate_masks(self, _masks: object) -> np.ndarray:
        return np.asarray([1e308, 0.0])


def test_objective_errors_propagate_without_conversion_wrapping() -> None:
    with pytest.raises(ValueError, match="topology is disconnected"):
        ARMOptimizer(
            _RaisingScalarObjective(),
            ARMOptimizationConfig(steps=0),
        ).optimize()


def test_nonfinite_gradient_norm_is_rejected_before_clipping() -> None:
    with pytest.raises(ValueError, match="gradient norm is non-finite"):
        ARMOptimizer(
            _HugeGradientObjective(),
            ARMOptimizationConfig(
                steps=1,
                samples_per_step=1,
                gradient_clip_norm=1.0,
                seed=0,
            ),
        ).optimize()


"""Retain the optimizer-only contract from the former run-lifecycle tests."""
import time
import numpy as np
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


class SlowObjective:
    n_parameters = 2
    def evaluate_mask(self, mask):
        return float(np.sum(mask))
    def evaluate_masks(self, masks):
        time.sleep(.01)
        return np.sum(masks, axis=1, dtype=np.float64)


def test_cooperative_deadline_returns_reference_incumbent():
    result = ARMOptimizer(SlowObjective(), ARMOptimizationConfig(steps=20, samples_per_step=2,
        deadline_seconds=.001, deadline_semantics='cooperative')).optimize()
    assert result.stopping_reason == 'deadline_exceeded'
    assert result.completed_optimizer_steps < 20
    assert result.completed_objective_evaluations >= 2
    np.testing.assert_array_equal(result.best_mask, [0, 0])

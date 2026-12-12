"""Independent exact enumeration of a small ARM gradient."""
from itertools import product
import numpy as np
from f2q_mapper.optimization.arm.estimators import arm_step_estimate


class Objective:
    n_parameters = 3

    def evaluate_masks(self, masks):
        b = np.asarray(masks, dtype=float)
        return b[:, 0] - 2*b[:, 1] + 3*b[:, 0]*b[:, 2] - b[:, 1]*b[:, 2]


def test_arm_gradient_matches_exact_bernoulli_expectation():
    objective = Objective()
    phi = np.array([-.8, .2, 1.1])
    p = 1 / (1 + np.exp(-phi))
    b = np.array(list(product([0, 1], repeat=3)))
    probs = np.prod(np.where(b, p, 1-p), axis=1)
    exact = np.sum((probs*objective.evaluate_masks(b))[:, None] * (b-p), axis=0)
    estimate = arm_step_estimate(logits=phi, objective=objective, rng=np.random.default_rng(42), samples_per_step=100_000)
    # Fixed-seed, six-standard-error bound with a numerical floor.
    assert np.all(np.abs(estimate['grad']-exact) <= 6*estimate['gradient_standard_error']+1e-10)

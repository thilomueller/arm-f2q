from dataclasses import replace

import numpy as np
import pytest

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.hardware import QubitPlacement, line_topology
from f2q_mapper.hardware.permutation import PermutationNetwork
from f2q_mapper.mappings import CNOTMapping
from f2q_mapper.mappings.placement import permute_operator, reconstruct_placement_mapping
from f2q_mapper.metrics import MSTCNOTCost
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


def problem(n=7):
    rng = np.random.default_rng(13)
    op = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=rng.integers(0, 2, (29, n)).astype(bool),
        z_bits=rng.integers(0, 2, (29, n)).astype(bool), coefficients=rng.normal(size=29))
    return rng, op, LineBrickwallCNOTAnsatz.build(n, rounds=2), PermutationNetwork.build(n)


def test_placement_only_preserves_coefficients_axes_and_each_weight():
    rng, op, _, network = problem()
    axes = op.x_bits.astype(int) + 2 * op.z_bits.astype(int)
    for bits in rng.integers(0, 2, (15, network.n_switches)):
        p = network.decode(bits)
        placed = permute_operator(op, p)
        np.testing.assert_array_equal(placed.coefficients, op.coefficients)
        np.testing.assert_array_equal(placed.x_bits[:, p], op.x_bits)
        np.testing.assert_array_equal(placed.z_bits[:, p], op.z_bits)
        np.testing.assert_array_equal(np.sort(placed.x_bits.astype(int) + 2 * placed.z_bits.astype(int), axis=1), np.sort(axes, axis=1))
        original_weights = np.count_nonzero(axes, axis=1)
        weights = np.count_nonzero(placed.x_bits | placed.z_bits, axis=1)
        np.testing.assert_array_equal(weights, original_weights)
        assert weights.mean() == original_weights.mean()
        assert weights.max() == original_weights.max()


@pytest.mark.parametrize("mode", ["placement_only", "joint"])
def test_exact_reconstruction_and_identity_with_nontrivial_active_labels(mode):
    rng, op, ansatz, network = problem()
    base = rng.integers(0, 2, ansatz.n_parameters, dtype=np.uint8)
    current = QubitPlacement(np.array([8, 3, 6, 1, 4, 0, 7]), 9)
    metric = MSTCNOTCost(line_topology(9), coefficient_power=0, aggregation="total")
    fixed = CNOTMapping(ansatz, base).transform(op)
    objective = CircuitMetricObjective(pack_pauli_operator(fixed if mode == "placement_only" else op),
        ansatz, metric, CPUBackend(), current, network, mode == "placement_only",
        base if mode == "joint" else None)
    bits = rng.integers(0, 2, (8, objective.n_parameters), dtype=np.uint8)
    bits[0] = 0
    losses = objective.evaluate_masks(bits)
    assert losses[0] == CPUBackend().evaluate_metric(pack_pauli_operator(fixed), metric, placement=current)
    for mask, loss in zip(bits, losses):
        mapping, p, encoding = reconstruct_placement_mapping(ansatz, mask, network=network, mode=mode, base_encoding_mask=base)
        logical = mapping.transform(op)
        physical = permute_operator(logical, p)
        direct = (permute_operator(fixed, p) if mode == "placement_only" else
                  CNOTMapping(ansatz, encoding).transform(permute_operator(op, p)))
        assert physical.structurally_equal(direct)  # includes all Y phase signs
        final_placement = QubitPlacement(current.logical_to_physical[p], current.n_physical)
        assert loss == CPUBackend().evaluate_metric(pack_pauli_operator(logical), metric, placement=final_placement)
        assert set(final_placement.logical_to_physical) == set(current.logical_to_physical)


def test_named_blocks_share_arm_adam_with_separate_rates_and_initialization():
    class Objective:
        n_parameters = 2
        def evaluate_mask(self, mask):
            return float(np.sum(mask))
        def evaluate_masks(self, masks):
            return np.sum(masks, axis=1, dtype=float)
    config = ARMOptimizationConfig(steps=1, samples_per_step=128, seed=3, logit_clip=None,
        init_logit_value=-1, learning_rate=.5, parameter_blocks=(
            {"name": "encoding", "size": 1},
            {"name": "placement", "size": 1, "initial_logit": -2, "learning_rate": .1}))
    result = ARMOptimizer(Objective(), config).optimize()
    np.testing.assert_allclose(result.final_logits, [-1.5, -2.1], atol=1e-7)
    assert result.history[0]["encoding_gradient_norm"] > 0
    assert result.history[0]["placement_gradient_norm"] > 0
    assert result.best_loss == 0  # exact zero reference is preserved
    with pytest.raises(ValueError, match="sum"):
        ARMOptimizer(Objective(), replace(config, parameter_blocks=({"name": "bad", "size": 3},)))


def test_best_exact_joint_sample_keeps_both_blocks():
    # The winning sample has both bits set, while final thresholding selects 00.
    class Objective:
        n_parameters = 2
        def evaluate_mask(self, mask):
            return float(2 - np.sum(mask))
        def evaluate_masks(self, masks):
            return 2 - np.sum(masks, axis=1, dtype=float)
    config = ARMOptimizationConfig(steps=1, samples_per_step=100, init_logit_value=-.5,
        learning_rate=.001, seed=4, parameter_blocks=(
            {"name": "encoding", "size": 1}, {"name": "placement", "size": 1}))
    result = ARMOptimizer(Objective(), config).optimize()
    np.testing.assert_array_equal(result.best_mask, [1, 1])
    np.testing.assert_array_equal(result.final_mask, [0, 0])
    assert result.best_loss == 0

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import (
    LineBrickwallCNOTAnsatz,
    ParameterizedCNOTAnsatz,
)
from f2q_mapper.hardware import identity_placement
from f2q_mapper.interop.qiskit import to_sparse_pauli_op
from f2q_mapper.mappings import (
    CNOTMapping,
    LearnedCNOTMappingResult,
    apply_cnot_mask,
)
from f2q_mapper.optimization import ARMOptimizationResult


def _single_cnot_ansatz() -> ParameterizedCNOTAnsatz:
    return ParameterizedCNOTAnsatz(
        n_qubits=2,
        layer_offsets=np.asarray([0, 1], dtype=np.int32),
        controls=np.asarray([0], dtype=np.int32),
        targets=np.asarray([1], dtype=np.int32),
    )


def _qiskit_conjugated_matrix(
    operator: SymplecticPauliOperator,
    ansatz: ParameterizedCNOTAnsatz,
    mask: np.ndarray,
) -> np.ndarray:
    circuit = QuantumCircuit(ansatz.n_qubits)
    for parameter in range(ansatz.n_parameters):
        if int(mask[parameter]) != 0:
            circuit.cx(
                int(ansatz.controls[parameter]),
                int(ansatz.targets[parameter]),
            )
    unitary = Operator(circuit).data
    matrix = to_sparse_pauli_op(operator, simplify=False).to_matrix()
    return unitary @ matrix @ unitary.conj().T


@pytest.mark.parametrize(
    "label",
    ["".join(paulis) for paulis in product("IXYZ", repeat=2)],
)
def test_single_cnot_matches_qiskit_for_every_two_qubit_pauli(label: str):
    operator = SymplecticPauliOperator.from_pauli_strings(
        [(label, 1.0 + 0.25j)],
        simplify=False,
    )
    ansatz = _single_cnot_ansatz()
    mask = np.asarray([1], dtype=np.uint8)

    transformed = apply_cnot_mask(operator, ansatz, mask)

    np.testing.assert_allclose(
        to_sparse_pauli_op(transformed, simplify=False).to_matrix(),
        _qiskit_conjugated_matrix(operator, ansatz, mask),
        atol=1e-12,
    )


def test_single_cnot_tracks_the_x_control_z_target_sign_flip():
    operator = SymplecticPauliOperator.from_pauli_strings(
        [("XZ", 1.0 + 2.0j)],
        simplify=False,
    )

    transformed = apply_cnot_mask(operator, _single_cnot_ansatz(), [1])
    labels, coefficients = transformed.to_pauli_strings()

    assert labels == ["YY"]
    np.testing.assert_array_equal(coefficients, [-1.0 - 2.0j])


@pytest.mark.parametrize("seed", range(6))
def test_random_multilayer_mapping_matches_qiskit_and_preserves_spectrum(
    seed: int,
):
    rng = np.random.default_rng(seed)
    n_qubits = 4
    n_terms = 11
    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=rng.integers(0, 2, size=(n_terms, n_qubits), dtype=np.uint8),
        z_bits=rng.integers(0, 2, size=(n_terms, n_qubits), dtype=np.uint8),
        coefficients=rng.normal(size=n_terms),
    )
    ansatz = LineBrickwallCNOTAnsatz.build(
        n_qubits,
        rounds=3,
        include_reverse=True,
    )
    mask = rng.integers(0, 2, size=ansatz.n_parameters, dtype=np.uint8)
    x_before = operator.x_bits.copy()
    z_before = operator.z_bits.copy()
    coefficients_before = operator.coefficients.copy()

    transformed = apply_cnot_mask(operator, ansatz, mask)
    transformed_matrix = to_sparse_pauli_op(
        transformed,
        simplify=False,
    ).to_matrix()
    reference_matrix = to_sparse_pauli_op(operator, simplify=False).to_matrix()

    assert transformed.n_terms == operator.n_terms
    assert transformed.n_qubits == operator.n_qubits
    for term in range(n_terms):
        single_term = SymplecticPauliOperator.from_binary_symplectic(
            x_bits=operator.x_bits[term : term + 1],
            z_bits=operator.z_bits[term : term + 1],
            coefficients=operator.coefficients[term : term + 1],
        )
        single_transformed = apply_cnot_mask(single_term, ansatz, mask)
        np.testing.assert_array_equal(
            transformed.x_bits[term],
            single_transformed.x_bits[0],
        )
        np.testing.assert_array_equal(
            transformed.z_bits[term],
            single_transformed.z_bits[0],
        )
        np.testing.assert_array_equal(
            transformed.coefficients[term],
            single_transformed.coefficients[0],
        )
    np.testing.assert_allclose(
        transformed_matrix,
        _qiskit_conjugated_matrix(operator, ansatz, mask),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(transformed_matrix),
        np.linalg.eigvalsh(reference_matrix),
        atol=1e-10,
    )
    np.testing.assert_allclose(transformed_matrix, transformed_matrix.conj().T)
    np.testing.assert_array_equal(operator.x_bits, x_before)
    np.testing.assert_array_equal(operator.z_bits, z_before)
    np.testing.assert_array_equal(operator.coefficients, coefficients_before)


def test_zero_mask_returns_an_independent_structurally_equal_operator():
    operator = SymplecticPauliOperator.from_pauli_strings(
        [("XI", 1.0), ("YZ", -0.5j)],
        simplify=False,
    )
    ansatz = _single_cnot_ansatz()

    transformed = apply_cnot_mask(operator, ansatz, [0])

    assert transformed is not operator
    assert transformed.structurally_equal(operator)
    assert not transformed.x_bits.flags.writeable
    assert not transformed.z_bits.flags.writeable
    assert not transformed.coefficients.flags.writeable


def test_zero_parameter_and_zero_term_operators_are_supported():
    ansatz = LineBrickwallCNOTAnsatz.build(2, rounds=0)
    operator = SymplecticPauliOperator.zero(2)

    transformed = apply_cnot_mask(operator, ansatz, [])

    assert transformed.n_qubits == 2
    assert transformed.n_terms == 0
    assert transformed.structurally_equal(operator)


def test_cnot_mapping_copies_mask_lists_enabled_pairs_and_is_reusable():
    ansatz = LineBrickwallCNOTAnsatz.build(
        3,
        rounds=1,
        include_reverse=True,
    )
    source_mask = np.zeros(ansatz.n_parameters, dtype=np.uint8)
    source_mask[[0, -1]] = 1
    mapping = CNOTMapping(ansatz, source_mask)
    source_mask[:] = 0

    first = SymplecticPauliOperator.from_pauli_strings([("XZI", 1.0)])
    second = SymplecticPauliOperator.from_pauli_strings([("IYX", -0.5)])

    assert mapping.enabled_cnot_pairs == (
        (int(ansatz.controls[0]), int(ansatz.targets[0])),
        (int(ansatz.controls[-1]), int(ansatz.targets[-1])),
    )
    assert int(mapping.mask.sum()) == 2
    assert not mapping.mask.flags.writeable
    assert mapping.transform(first).n_qubits == 3
    assert mapping.transform(second).n_qubits == 3


def test_learned_result_uses_best_mask_and_retains_context():
    operator = SymplecticPauliOperator.from_pauli_strings([("XZ", 2.0)])
    ansatz = _single_cnot_ansatz()
    optimization_result = ARMOptimizationResult(
        best_mask=np.asarray([1], dtype=np.uint8),
        best_loss=1.0,
        final_logits=np.asarray([-2.0]),
        final_probabilities=np.asarray([0.1]),
        final_mask=np.asarray([0], dtype=np.uint8),
        final_deterministic_loss=2.0,
    )
    placement = identity_placement(2)

    learned = LearnedCNOTMappingResult.from_optimization(
        operator,
        ansatz,
        optimization_result,
        placement,
    )

    assert learned.reference_operator is operator
    assert learned.optimization_result is optimization_result
    assert learned.placement is placement
    np.testing.assert_array_equal(learned.mapping.mask, [1])
    assert learned.operator.to_pauli_strings()[0] == ["YY"]
    np.testing.assert_array_equal(
        CNOTMapping(ansatz, optimization_result.final_mask).transform(
            operator
        ).coefficients,
        operator.coefficients,
    )


@pytest.mark.parametrize(
    ("mask", "message"),
    [
        ([0, 1], "shape"),
        ([[1]], "shape"),
        ([0.5], "binary"),
        ([2], "binary"),
    ],
)
def test_apply_cnot_mask_rejects_invalid_masks(mask: object, message: str):
    with pytest.raises(ValueError, match=message):
        apply_cnot_mask(
            SymplecticPauliOperator.from_pauli_strings([("XI", 1.0)]),
            _single_cnot_ansatz(),
            mask,
        )


def test_mapping_rejects_invalid_types_and_qubit_counts():
    ansatz = _single_cnot_ansatz()
    operator = SymplecticPauliOperator.from_pauli_strings([("XII", 1.0)])

    with pytest.raises(TypeError, match="operator"):
        apply_cnot_mask(object(), ansatz, [1])
    with pytest.raises(TypeError, match="ansatz"):
        apply_cnot_mask(operator, object(), [1])
    with pytest.raises(ValueError, match="n_qubits"):
        apply_cnot_mask(operator, ansatz, [1])
    with pytest.raises(TypeError, match="ansatz"):
        CNOTMapping(object(), [1])


def test_learned_result_rejects_incompatible_placement():
    operator = SymplecticPauliOperator.from_pauli_strings([("XZ", 1.0)])
    ansatz = _single_cnot_ansatz()
    optimization_result = ARMOptimizationResult(
        best_mask=np.asarray([0], dtype=np.uint8),
        best_loss=1.0,
        final_logits=np.asarray([0.0]),
        final_probabilities=np.asarray([0.5]),
    )

    with pytest.raises(ValueError, match="placement.n_logical"):
        LearnedCNOTMappingResult.from_optimization(
            operator,
            ansatz,
            optimization_result,
            placement=identity_placement(3),
        )

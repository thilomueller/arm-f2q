from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit.circuit import Parameter
from qiskit.quantum_info import PauliList, SparsePauliOp

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.interop.qiskit import (
    canonical_sparse_pauli_op,
    from_pauli_list,
    from_sparse_pauli_op,
    to_pauli_list,
    to_sparse_pauli_op,
)


def test_canonical_cutoff_combines_globally_and_keeps_equality_boundary():
    source = SparsePauliOp.from_list([
        ("X", 0.6e-8), ("X", 0.4e-8),
        ("Y", 1.6e-8), ("Y", -0.7e-8),
        ("Z", 1.0e-8),
    ])
    result = canonical_sparse_pauli_op(source, cutoff=1e-8)
    assert result.to_list() == [("X", 1e-8 + 0j), ("Z", 1e-8 + 0j)]


def test_from_sparse_pauli_op_uses_qiskit_symplectic_arrays_directly():
    source = SparsePauliOp.from_list([("ZX", 1.0)])
    operator = from_sparse_pauli_op(source, simplify=False)

    assert operator.x_bits.tolist() == [[True, False]]
    assert operator.z_bits.tolist() == [[False, True]]
    assert operator.to_pauli_strings()[0] == ["XZ"]


def test_sparse_pauli_roundtrip_preserves_symplectic_arrays_without_simplify():
    x_bits = np.array(
        [
            [True, False, True],
            [False, True, False],
            [True, True, False],
        ],
        dtype=np.bool_,
    )
    z_bits = np.array(
        [
            [False, True, False],
            [True, True, False],
            [True, False, True],
        ],
        dtype=np.bool_,
    )
    coefficients = np.array([1.0, -0.5j, 3.0], dtype=np.complex128)
    source = SparsePauliOp(
        PauliList.from_symplectic(z_bits, x_bits),
        coeffs=coefficients,
    )

    internal = from_sparse_pauli_op(source, simplify=False)
    restored = to_sparse_pauli_op(internal, simplify=False)

    assert np.array_equal(restored.paulis.x, source.paulis.x)
    assert np.array_equal(restored.paulis.z, source.paulis.z)
    assert np.array_equal(restored.coeffs, source.coeffs)


def test_from_sparse_pauli_op_simplifies_by_default():
    source = SparsePauliOp.from_list(
        [
            ("XI", 1.0),
            ("XI", 2.0),
            ("ZZ", 1.0e-9),
        ]
    )

    operator = from_sparse_pauli_op(source, atol=1.0e-6)

    assert operator.n_terms == 1
    assert operator.coefficients.tolist() == [3.0 + 0.0j]


def test_qiskit_zero_simplification_preserves_qubit_count():
    source = SparsePauliOp.from_list([("II", 0.0)])

    operator = from_sparse_pauli_op(source, simplify=True)
    restored = to_sparse_pauli_op(operator, simplify=False)

    assert operator.n_terms == 0
    assert operator.n_qubits == 2
    assert int(restored.num_qubits) == 2
    assert len(restored) == 0


def test_pauli_list_conversion_and_default_unit_coefficients():
    paulis = PauliList.from_symplectic(
        z=np.array([[False, True], [True, True]], dtype=np.bool_),
        x=np.array([[True, False], [False, True]], dtype=np.bool_),
    )

    operator = from_pauli_list(paulis, simplify=False)
    restored = to_pauli_list(operator)

    assert np.array_equal(operator.coefficients, np.ones(2, dtype=np.complex128))
    assert np.array_equal(restored.x, paulis.x)
    assert np.array_equal(restored.z, paulis.z)


def test_pauli_list_conversion_accepts_coefficients():
    paulis = PauliList(["X", "Z"])
    operator = from_pauli_list(paulis, coefficients=[2.0, -1.0j], simplify=False)

    assert np.array_equal(
        operator.coefficients,
        np.array([2.0, -1.0j], dtype=np.complex128),
    )


@pytest.mark.parametrize(
    "factory, error",
    [
        (lambda: from_sparse_pauli_op(object()), TypeError),
        (lambda: to_sparse_pauli_op(object()), TypeError),
        (lambda: from_pauli_list(object()), TypeError),
        (lambda: to_pauli_list(object()), TypeError),
        (lambda: from_pauli_list(PauliList(["X", "Z"]), coefficients=[1.0]), ValueError),
        (lambda: from_sparse_pauli_op(SparsePauliOp.from_list([("X", np.nan)])), ValueError),
        (lambda: from_sparse_pauli_op(SparsePauliOp.from_list([("X", Parameter("theta"))])), TypeError),
        (lambda: from_sparse_pauli_op(SparsePauliOp.from_list([("X", 1.0)]), atol=-1.0), ValueError),
    ],
)
def test_qiskit_interop_rejects_invalid_inputs(factory, error):
    with pytest.raises(error):
        factory()


def test_string_to_pack_to_qiskit_smoke_path():
    operator = SymplecticPauliOperator.from_pauli_strings(
        [("XI", 1.0), ("ZZ", -0.25)],
    )

    qiskit_operator = to_sparse_pauli_op(operator, simplify=False)
    restored = from_sparse_pauli_op(qiskit_operator, simplify=False)

    assert restored.structurally_equal(operator)

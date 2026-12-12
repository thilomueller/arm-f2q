from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from f2q_mapper import SymplecticPauliOperator


def test_constructs_immutable_term_major_value_object():
    x = np.array([[1, 0], [1, 1], [1, 0]], dtype=np.uint8)
    z = np.array([[0, 0], [1, 1], [0, 0]], dtype=np.uint8)
    coefficients = np.array([1.0, -0.5j, 0.0], dtype=np.complex128)

    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=x,
        z_bits=z,
        coefficients=coefficients,
    )

    x[0, 0] = 0
    coefficients[0] = 99.0

    assert operator.n_terms == 3
    assert operator.n_qubits == 2
    assert operator.symplectic_shape == (3, 2)
    assert operator.x_bits.dtype == np.bool_
    assert operator.z_bits.dtype == np.bool_
    assert operator.coefficients.dtype == np.complex128
    assert operator.x_bits.flags.c_contiguous
    assert operator.z_bits.flags.c_contiguous
    assert operator.coefficients.flags.c_contiguous
    assert not operator.x_bits.flags.writeable
    assert not operator.z_bits.flags.writeable
    assert not operator.coefficients.flags.writeable
    assert operator.x_bits[0, 0]
    assert operator.coefficients[0] == 1.0

    with pytest.raises(ValueError):
        operator.x_bits[0, 0] = False

    with pytest.raises(FrozenInstanceError):
        operator._x_bits = np.zeros((3, 2), dtype=np.bool_)


def test_zero_operator_preserves_qubit_count_without_terms():
    operator = SymplecticPauliOperator.zero(n_qubits=5)

    assert operator.n_terms == 0
    assert operator.n_qubits == 5
    assert operator.x_bits.shape == (0, 5)
    assert operator.z_bits.shape == (0, 5)
    assert operator.coefficients.shape == (0,)


def test_structural_equality_preserves_order_duplicates_and_zero_coefficients():
    left = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=[[1], [1], [0]],
        z_bits=[[0], [0], [0]],
        coefficients=[1.0, -1.0, 0.0],
    )
    same = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=[[1], [1], [0]],
        z_bits=[[0], [0], [0]],
        coefficients=[1.0, -1.0, 0.0],
    )
    reordered = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=[[1], [0], [1]],
        z_bits=[[0], [0], [0]],
        coefficients=[1.0, 0.0, -1.0],
    )

    assert left.structurally_equal(same)
    assert not left.structurally_equal(reordered)
    assert not left.structurally_equal(object())


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (
            {"x_bits": [1, 0], "z_bits": [[0, 0]], "coefficients": [1.0]},
            ValueError,
        ),
        (
            {"x_bits": [[1, 0]], "z_bits": [0, 0], "coefficients": [1.0]},
            ValueError,
        ),
        (
            {"x_bits": [[1, 0]], "z_bits": [[0, 0]], "coefficients": [[1.0]]},
            ValueError,
        ),
        (
            {
                "x_bits": [[1, 0]],
                "z_bits": [[0, 0]],
                "coefficients": [1.0, 2.0],
            },
            ValueError,
        ),
        (
            {"x_bits": [[1]], "z_bits": [[0], [0]], "coefficients": [1.0]},
            ValueError,
        ),
        (
            {
                "x_bits": np.zeros((1, 0)),
                "z_bits": np.zeros((1, 0)),
                "coefficients": [1.0],
            },
            ValueError,
        ),
        (
            {"x_bits": [[1]], "z_bits": [[0]], "coefficients": [np.inf]},
            ValueError,
        ),
    ],
)
def test_constructor_rejects_malformed_inputs(kwargs, error):
    with pytest.raises(error):
        SymplecticPauliOperator.from_binary_symplectic(**kwargs)


def test_zero_rejects_invalid_qubit_count():
    with pytest.raises(TypeError):
        SymplecticPauliOperator.zero(1.5)

    with pytest.raises(ValueError):
        SymplecticPauliOperator.zero(0)

def test_from_single_pauli_string_uses_q0_first_order():
    operator = SymplecticPauliOperator.from_pauli_strings("ZX")

    assert operator.n_terms == 1
    assert operator.n_qubits == 2
    assert operator.x_bits.tolist() == [[False, True]]
    assert operator.z_bits.tolist() == [[True, False]]
    assert operator.coefficients.tolist() == [1.0 + 0.0j]


def test_from_pauli_strings_accepts_coefficients_and_pairs():
    from_arrays = SymplecticPauliOperator.from_pauli_strings(
        ["XI", "ZZ"],
        coefficients=[2.0, -0.5j],
        simplify=False,
    )
    from_pairs = SymplecticPauliOperator.from_pauli_strings(
        [("XI", 2.0), ("ZZ", -0.5j)],
        simplify=False,
    )

    assert from_arrays.structurally_equal(from_pairs)
    assert from_pairs.to_pauli_strings()[0] == ["XI", "ZZ"]


def test_from_pauli_strings_simplifies_in_first_seen_order():
    operator = SymplecticPauliOperator.from_pauli_strings(
        [
            ("XI", 1.0),
            ("IZ", 2.0),
            ("XI", -0.25),
            ("ZZ", 1.0e-8),
        ],
        simplify=True,
        atol=1.0e-6,
    )

    labels, coefficients = operator.to_pauli_strings()

    assert labels == ["XI", "IZ"]
    assert np.array_equal(coefficients, np.array([0.75, 2.0], dtype=np.complex128))


def test_from_pauli_strings_can_preserve_duplicates_and_zero_coefficients():
    operator = SymplecticPauliOperator.from_pauli_strings(
        [("X", 1.0), ("X", -1.0), ("I", 0.0)],
        simplify=False,
    )

    labels, coefficients = operator.to_pauli_strings()

    assert labels == ["X", "X", "I"]
    assert np.array_equal(coefficients, np.array([1.0, -1.0, 0.0]))


def test_from_pauli_strings_zero_simplification_preserves_qubit_count():
    operator = SymplecticPauliOperator.from_pauli_strings(
        [("XX", 1.0), ("XX", -1.0)],
        simplify=True,
    )

    assert operator.n_terms == 0
    assert operator.n_qubits == 2
    assert operator.x_bits.shape == (0, 2)
    assert operator.z_bits.shape == (0, 2)


def test_to_pauli_strings_returns_independent_coefficient_copy():
    operator = SymplecticPauliOperator.from_pauli_strings(
        ["YI"],
        coefficients=[3.0],
    )

    labels, coefficients = operator.to_pauli_strings()
    coefficients[0] = 99.0

    assert labels == ["YI"]
    assert operator.coefficients[0] == 3.0


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"terms": {}}, TypeError),
        ({"terms": []}, ValueError),
        ({"terms": ""}, ValueError),
        ({"terms": ["X", "XX"]}, ValueError),
        ({"terms": ["x"]}, ValueError),
        ({"terms": ["XA"]}, ValueError),
        ({"terms": ["X", "Z"], "coefficients": [1.0]}, ValueError),
        ({"terms": [("X", 1.0)], "coefficients": [1.0]}, TypeError),
        ({"terms": ["X"], "coefficients": [[1.0]]}, ValueError),
        ({"terms": ["X"], "coefficients": [np.nan]}, ValueError),
        ({"terms": ["X"], "atol": -1.0}, ValueError),
    ],
)
def test_from_pauli_strings_rejects_malformed_inputs(kwargs, error):
    with pytest.raises(error):
        SymplecticPauliOperator.from_pauli_strings(**kwargs)
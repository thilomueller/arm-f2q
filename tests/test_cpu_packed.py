from __future__ import annotations

import numpy as np
import pytest

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.backends.cpu import (
    WORD_BITS,
    CpuPackedPauliOperator,
    pack_pauli_operator,
    unpack_pauli_operator,
)


def test_deterministic_pack_uses_qubit_major_term_bits():
    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=[
            [1, 0, 1],
            [1, 1, 0],
            [0, 0, 1],
        ],
        z_bits=[
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
        ],
        coefficients=[1.0, 2.0, 3.0],
    )

    packed = pack_pauli_operator(operator)

    assert packed.x_words.shape == (3, 1)
    assert packed.z_words.shape == (3, 1)
    assert packed.x_words[:, 0].tolist() == [0b011, 0b010, 0b101]
    assert packed.z_words[:, 0].tolist() == [0b010, 0b011, 0b100]
    assert np.array_equal(packed.coefficients, operator.coefficients)
    assert not packed.x_words.flags.writeable
    assert not packed.z_words.flags.writeable
    assert not packed.coefficients.flags.writeable


@pytest.mark.parametrize("n_terms", [0, 1, 63, 64, 65, 130])
def test_random_pack_unpack_roundtrip_crosses_word_boundaries(n_terms):
    rng = np.random.default_rng(20260716 + n_terms)
    n_qubits = 7
    x_bits = rng.integers(0, 2, size=(n_terms, n_qubits), dtype=np.uint8).astype(
        np.bool_
    )
    z_bits = rng.integers(0, 2, size=(n_terms, n_qubits), dtype=np.uint8).astype(
        np.bool_
    )
    coefficients = (
        rng.normal(size=n_terms) + 1j * rng.normal(size=n_terms)
    ).astype(np.complex128)
    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=x_bits,
        z_bits=z_bits,
        coefficients=coefficients,
        copy=False,
    )

    packed = pack_pauli_operator(operator)
    restored = unpack_pauli_operator(packed)

    assert packed.x_words.shape == (n_qubits, (n_terms + WORD_BITS - 1) // WORD_BITS)
    assert packed.z_words.shape == packed.x_words.shape
    assert restored.structurally_equal(operator)

    if packed.n_words and n_terms % WORD_BITS:
        valid_mask = (1 << (n_terms % WORD_BITS)) - 1
        invalid_mask = np.uint64(((1 << WORD_BITS) - 1) ^ valid_mask)
        assert not np.any(packed.x_words[:, -1] & invalid_mask)
        assert not np.any(packed.z_words[:, -1] & invalid_mask)


def test_zero_operator_packs_to_zero_words_with_qubit_rows():
    packed = pack_pauli_operator(SymplecticPauliOperator.zero(4))

    assert packed.n_terms == 0
    assert packed.n_qubits == 4
    assert packed.n_words == 0
    assert packed.x_words.shape == (4, 0)
    assert packed.z_words.shape == (4, 0)
    assert packed.coefficients.shape == (0,)
    assert unpack_pauli_operator(packed).structurally_equal(
        SymplecticPauliOperator.zero(4)
    )


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (
            {
                "x_words": np.zeros((2, 1), dtype=np.uint32),
                "z_words": np.zeros((2, 1), dtype=np.uint64),
                "coefficients": np.ones(1, dtype=np.complex128),
            },
            TypeError,
        ),
        (
            {
                "x_words": np.zeros((2, 2), dtype=np.uint64),
                "z_words": np.zeros((2, 2), dtype=np.uint64),
                "coefficients": np.ones(1, dtype=np.complex128),
            },
            ValueError,
        ),
        (
            {
                "x_words": np.zeros((2, 1), dtype=np.uint64),
                "z_words": np.zeros((3, 1), dtype=np.uint64),
                "coefficients": np.ones(1, dtype=np.complex128),
            },
            ValueError,
        ),
        (
            {
                "x_words": np.zeros((2, 2), dtype=np.uint64)[:, :1],
                "z_words": np.zeros((2, 1), dtype=np.uint64),
                "coefficients": np.ones(1, dtype=np.complex128),
            },
            ValueError,
        ),
        (
            {
                "x_words": np.zeros((2, 1), dtype=np.uint64),
                "z_words": np.zeros((2, 1), dtype=np.uint64),
                "coefficients": np.array([np.nan], dtype=np.complex128),
            },
            ValueError,
        ),
    ],
)
def test_packed_storage_rejects_malformed_buffers(kwargs, error):
    with pytest.raises(error):
        CpuPackedPauliOperator(**kwargs)


def test_packed_storage_rejects_nonzero_padding_bits():
    x_words = np.zeros((1, 1), dtype=np.uint64)
    x_words[0, 0] = np.uint64(1 << 63)

    with pytest.raises(ValueError, match="padding"):
        CpuPackedPauliOperator(
            x_words=x_words,
            z_words=np.zeros_like(x_words),
            coefficients=np.ones(1, dtype=np.complex128),
        )


def test_packing_functions_reject_wrong_types():
    with pytest.raises(TypeError):
        pack_pauli_operator(object())

    with pytest.raises(TypeError):
        unpack_pauli_operator(object())


def test_cpu_copy_returns_independent_read_only_storage():
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_binary_symplectic(
            x_bits=[[1, 0]],
            z_bits=[[0, 1]],
            coefficients=[1j],
        )
    )
    copied = packed.copy()

    assert copied is not packed
    assert np.array_equal(copied.x_words, packed.x_words)
    assert np.array_equal(copied.z_words, packed.z_words)
    assert np.array_equal(copied.coefficients, packed.coefficients)
    assert not np.shares_memory(copied.x_words, packed.x_words)
    assert not copied.x_words.flags.writeable

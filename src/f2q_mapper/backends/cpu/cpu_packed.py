from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from f2q_mapper.operator_representation import SymplecticPauliOperator


UInt64Array = NDArray[np.uint64]
ComplexArray = NDArray[np.complex128]

WORD_BITS = 64
FULL_WORD_MASK = (1 << WORD_BITS) - 1


def _word_count(n_terms: int) -> int:
    return (n_terms + WORD_BITS - 1) // WORD_BITS


@dataclass(frozen=True, slots=True, eq=False)
class CpuPackedPauliOperator:
    """Read-only CPU storage in qubit-major, term-bit-packed layout.

    ``x_words[q, k]`` stores up to 64 Pauli terms for qubit ``q``.
    Term ``t`` is stored in word ``t // 64`` and bit ``t % 64``.
    Bit zero is the least significant bit.
    """

    x_words: UInt64Array
    z_words: UInt64Array
    coefficients: ComplexArray

    def __post_init__(self) -> None:
        self._validate()
        self.x_words.setflags(write=False)
        self.z_words.setflags(write=False)
        self.coefficients.setflags(write=False)

    @property
    def n_qubits(self) -> int:
        return int(self.x_words.shape[0])

    @property
    def n_terms(self) -> int:
        return int(self.coefficients.shape[0])

    @property
    def n_words(self) -> int:
        return int(self.x_words.shape[1])

    @property
    def final_word_mask(self) -> np.uint64:
        if self.n_words == 0:
            return np.uint64(0)

        valid_bits = self.n_terms % WORD_BITS
        if valid_bits == 0:
            return np.uint64(FULL_WORD_MASK)

        return np.uint64((1 << valid_bits) - 1)

    @property
    def nbytes(self) -> int:
        return int(
            self.x_words.nbytes
            + self.z_words.nbytes
            + self.coefficients.nbytes
        )

    def copy(self) -> "CpuPackedPauliOperator":
        return type(self)(
            x_words=np.ascontiguousarray(self.x_words.copy(), dtype=np.uint64),
            z_words=np.ascontiguousarray(self.z_words.copy(), dtype=np.uint64),
            coefficients=np.ascontiguousarray(
                self.coefficients.copy(),
                dtype=np.complex128,
            ),
        )

    def _validate(self) -> None:
        if not isinstance(self.x_words, np.ndarray):
            raise TypeError("x_words must be a numpy.ndarray.")

        if not isinstance(self.z_words, np.ndarray):
            raise TypeError("z_words must be a numpy.ndarray.")

        if not isinstance(self.coefficients, np.ndarray):
            raise TypeError("coefficients must be a numpy.ndarray.")

        if self.x_words.ndim != 2:
            raise ValueError(
                f"x_words must be two-dimensional; got ndim={self.x_words.ndim}."
            )

        if self.z_words.ndim != 2:
            raise ValueError(
                f"z_words must be two-dimensional; got ndim={self.z_words.ndim}."
            )

        if self.coefficients.ndim != 1:
            raise ValueError(
                "coefficients must be one-dimensional; "
                f"got ndim={self.coefficients.ndim}."
            )

        if self.x_words.dtype != np.uint64:
            raise TypeError(f"x_words must have dtype uint64; got {self.x_words.dtype}.")

        if self.z_words.dtype != np.uint64:
            raise TypeError(f"z_words must have dtype uint64; got {self.z_words.dtype}.")

        if self.coefficients.dtype != np.complex128:
            raise TypeError(
                "coefficients must have dtype complex128; "
                f"got {self.coefficients.dtype}."
            )

        if self.x_words.shape != self.z_words.shape:
            raise ValueError(
                "x_words and z_words must have identical shapes; "
                f"received {self.x_words.shape} and {self.z_words.shape}."
            )

        if self.n_qubits <= 0:
            raise ValueError("packed operators must contain at least one qubit.")

        expected_shape = (self.n_qubits, _word_count(self.n_terms))
        if self.x_words.shape != expected_shape:
            raise ValueError(
                f"x_words and z_words must have shape {expected_shape}; "
                f"got {self.x_words.shape}."
            )

        if not self.x_words.flags.c_contiguous:
            raise ValueError("x_words must be C-contiguous.")

        if not self.z_words.flags.c_contiguous:
            raise ValueError("z_words must be C-contiguous.")

        if not self.coefficients.flags.c_contiguous:
            raise ValueError("coefficients must be C-contiguous.")

        if not np.all(np.isfinite(self.coefficients)):
            raise ValueError("coefficients must contain only finite values.")

        self._validate_padding_bits()

    def _validate_padding_bits(self) -> None:
        if self.n_words == 0:
            return

        invalid_mask = np.uint64(FULL_WORD_MASK ^ int(self.final_word_mask))
        if invalid_mask == 0:
            return

        if np.any(self.x_words[:, -1] & invalid_mask):
            raise ValueError("x_words contains nonzero padding bits.")

        if np.any(self.z_words[:, -1] & invalid_mask):
            raise ValueError("z_words contains nonzero padding bits.")


def pack_pauli_operator(
    operator: SymplecticPauliOperator,
) -> CpuPackedPauliOperator:
    """Pack a public symplectic operator for CPU kernels."""

    if not isinstance(operator, SymplecticPauliOperator):
        raise TypeError("operator must be a SymplecticPauliOperator.")

    x_words = _pack_term_axis(operator.x_bits)
    z_words = _pack_term_axis(operator.z_bits)
    coefficients = np.ascontiguousarray(
        operator.coefficients.copy(),
        dtype=np.complex128,
    )
    return CpuPackedPauliOperator(
        x_words=x_words,
        z_words=z_words,
        coefficients=coefficients,
    )


def unpack_pauli_operator(
    packed: CpuPackedPauliOperator,
) -> SymplecticPauliOperator:
    """Unpack CPU packed storage into the public symplectic representation."""

    if not isinstance(packed, CpuPackedPauliOperator):
        raise TypeError("packed must be a CpuPackedPauliOperator.")

    n_terms = packed.n_terms
    n_qubits = packed.n_qubits

    if n_terms == 0:
        x_bits = np.zeros((0, n_qubits), dtype=np.bool_)
        z_bits = np.zeros((0, n_qubits), dtype=np.bool_)
    else:
        term_indices = np.arange(n_terms, dtype=np.int64)
        word_indices = term_indices // WORD_BITS
        shifts = (term_indices % WORD_BITS).astype(np.uint64, copy=False)
        one = np.uint64(1)

        x_bits = np.bitwise_and(
            np.right_shift(packed.x_words[:, word_indices], shifts),
            one,
        ).T.astype(np.bool_, copy=False)
        z_bits = np.bitwise_and(
            np.right_shift(packed.z_words[:, word_indices], shifts),
            one,
        ).T.astype(np.bool_, copy=False)

        x_bits = np.ascontiguousarray(x_bits, dtype=np.bool_)
        z_bits = np.ascontiguousarray(z_bits, dtype=np.bool_)

    coefficients = np.ascontiguousarray(
        packed.coefficients.copy(),
        dtype=np.complex128,
    )

    return SymplecticPauliOperator.from_binary_symplectic(
        x_bits=x_bits,
        z_bits=z_bits,
        coefficients=coefficients,
        copy=False,
    )


def _pack_term_axis(bits: NDArray[np.bool_]) -> UInt64Array:
    n_terms, n_qubits = bits.shape
    n_words = _word_count(n_terms)
    packed = np.zeros((n_qubits, n_words), dtype=np.uint64)

    for word_index in range(n_words):
        start = word_index * WORD_BITS
        stop = min(start + WORD_BITS, n_terms)
        width = stop - start
        shifts = np.arange(width, dtype=np.uint64)
        weights = np.left_shift(np.ones(width, dtype=np.uint64), shifts)
        block = bits[start:stop].T.astype(np.uint64, copy=False)
        packed[:, word_index] = np.sum(
            block * weights,
            axis=1,
            dtype=np.uint64,
        )

    return np.ascontiguousarray(packed, dtype=np.uint64)
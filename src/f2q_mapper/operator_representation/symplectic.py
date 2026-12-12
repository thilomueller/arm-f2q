from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray


BoolArray = NDArray[np.bool_]
ComplexArray = NDArray[np.complex128]

_PAULI_TO_BITS = {
    "I": (False, False),
    "X": (True, False),
    "Y": (True, True),
    "Z": (False, True),
}
_BITS_TO_PAULI = {
    (False, False): "I",
    (True, False): "X",
    (True, True): "Y",
    (False, True): "Z",
}


@dataclass(frozen=True, slots=True, eq=False, init=False)
class SymplecticPauliOperator:
    """Ordered Pauli sum in term-major binary-symplectic form.

    ``x_bits`` and ``z_bits`` have shape ``(n_terms, n_qubits)``.
    Column ``q`` always represents integer qubit index ``q``.
    """

    _x_bits: BoolArray
    _z_bits: BoolArray
    _coefficients: ComplexArray

    @classmethod
    def from_binary_symplectic(
        cls,
        *,
        x_bits: ArrayLike,
        z_bits: ArrayLike,
        coefficients: ArrayLike,
        copy: bool = True,
    ) -> Self:
        x = np.asarray(x_bits, dtype=np.bool_)
        z = np.asarray(z_bits, dtype=np.bool_)
        coeffs = np.asarray(coefficients, dtype=np.complex128)

        if x.ndim != 2:
            raise ValueError(
                f"x_bits must be two-dimensional; received shape {x.shape}."
            )

        if z.ndim != 2:
            raise ValueError(
                f"z_bits must be two-dimensional; received shape {z.shape}."
            )

        if x.shape != z.shape:
            raise ValueError(
                "x_bits and z_bits must have identical shapes; "
                f"received {x.shape} and {z.shape}."
            )

        if coeffs.ndim != 1:
            raise ValueError(
                "coefficients must be one-dimensional; "
                f"received shape {coeffs.shape}."
            )

        if coeffs.shape[0] != x.shape[0]:
            raise ValueError(
                "The number of coefficients must equal the number of terms; "
                f"received {coeffs.shape[0]} coefficients and {x.shape[0]} terms."
            )

        if x.shape[1] <= 0:
            raise ValueError("A Pauli operator must contain at least one qubit.")

        if not np.all(np.isfinite(coeffs)):
            raise ValueError("coefficients must contain only finite values.")

        if copy:
            x = np.array(x, dtype=np.bool_, order="C", copy=True)
            z = np.array(z, dtype=np.bool_, order="C", copy=True)
            coeffs = np.array(
                coeffs,
                dtype=np.complex128,
                order="C",
                copy=True,
            )
        else:
            x = np.ascontiguousarray(x)
            z = np.ascontiguousarray(z)
            coeffs = np.ascontiguousarray(coeffs)

        x.setflags(write=False)
        z.setflags(write=False)
        coeffs.setflags(write=False)

        instance = object.__new__(cls)
        object.__setattr__(instance, "_x_bits", x)
        object.__setattr__(instance, "_z_bits", z)
        object.__setattr__(instance, "_coefficients", coeffs)
        return instance

    @classmethod
    def from_pauli_strings(
        cls,
        terms: object,
        coefficients: ArrayLike | None = None,
        *,
        simplify: bool = True,
        atol: float = 0.0,
    ) -> Self:
        """Construct from q0-first Pauli labels and coefficients.

        Character ``label[q]`` acts on integer qubit ``q``. This is the
        internal string convention and intentionally differs from Qiskit's
        displayed label order.
        """

        threshold = _validated_atol(atol)
        labels, coeffs = _normalize_pauli_string_input(
            terms,
            coefficients,
        )
        n_qubits = _validate_pauli_labels(labels)

        if simplify:
            labels, coeffs = _simplify_pauli_terms(
                labels,
                coeffs,
                atol=threshold,
            )

        if len(labels) == 0:
            return cls.zero(n_qubits)

        x_bits, z_bits = _labels_to_symplectic(labels, n_qubits)
        return cls.from_binary_symplectic(
            x_bits=x_bits,
            z_bits=z_bits,
            coefficients=coeffs,
            copy=False,
        )

    @classmethod
    def zero(cls, n_qubits: int) -> Self:
        if not isinstance(n_qubits, int):
            raise TypeError("n_qubits must be an integer.")

        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive.")

        return cls.from_binary_symplectic(
            x_bits=np.zeros((0, n_qubits), dtype=np.bool_),
            z_bits=np.zeros((0, n_qubits), dtype=np.bool_),
            coefficients=np.zeros(0, dtype=np.complex128),
            copy=False,
        )

    @property
    def x_bits(self) -> BoolArray:
        return self._x_bits

    @property
    def z_bits(self) -> BoolArray:
        return self._z_bits

    @property
    def coefficients(self) -> ComplexArray:
        return self._coefficients

    @property
    def n_terms(self) -> int:
        return int(self._x_bits.shape[0])

    @property
    def n_qubits(self) -> int:
        return int(self._x_bits.shape[1])

    @property
    def symplectic_shape(self) -> tuple[int, int]:
        return self._x_bits.shape

    def to_pauli_strings(self) -> tuple[list[str], ComplexArray]:
        """Return q0-first Pauli labels and an independent coefficient copy."""

        labels: list[str] = []

        for term in range(self.n_terms):
            chars = [
                _BITS_TO_PAULI[
                    (
                        bool(self._x_bits[term, qubit]),
                        bool(self._z_bits[term, qubit]),
                    )
                ]
                for qubit in range(self.n_qubits)
            ]
            labels.append("".join(chars))

        return labels, self._coefficients.copy()

    def structurally_equal(self, other: object) -> bool:
        """Return whether two objects have exactly the same stored terms."""

        if not isinstance(other, SymplecticPauliOperator):
            return False

        return (
            np.array_equal(self._x_bits, other._x_bits)
            and np.array_equal(self._z_bits, other._z_bits)
            and np.array_equal(self._coefficients, other._coefficients)
        )


def _validated_atol(atol: float) -> float:
    value = float(atol)

    if not np.isfinite(value) or value < 0.0:
        raise ValueError("atol must be a finite, non-negative number.")

    return value


def _normalize_pauli_string_input(
    terms: object,
    coefficients: ArrayLike | None,
) -> tuple[list[str], ComplexArray]:
    if isinstance(terms, Mapping):
        raise TypeError(
            "mapping inputs are not supported because they collapse duplicate terms."
        )

    if isinstance(terms, str):
        labels = [terms]
        coeffs = (
            np.ones(1, dtype=np.complex128)
            if coefficients is None
            else _coefficient_array(coefficients, expected_terms=1)
        )
        return labels, coeffs

    try:
        raw_terms = list(terms)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(
            "terms must be a Pauli string, a sequence of strings, or a "
            "sequence of (label, coefficient) pairs."
        ) from exc

    if len(raw_terms) == 0:
        raise ValueError("at least one Pauli string is required.")

    if coefficients is not None:
        labels = _labels_from_sequence(raw_terms)
        coeffs = _coefficient_array(
            coefficients,
            expected_terms=len(labels),
        )
        return labels, coeffs

    labels: list[str] = []
    coeff_values: list[complex] = []

    for term in raw_terms:
        if isinstance(term, str):
            labels.append(term)
            coeff_values.append(1.0 + 0.0j)
            continue

        if _is_label_coefficient_pair(term):
            label, coeff = term
            labels.append(label)
            coeff_values.append(complex(coeff))
            continue

        raise TypeError(
            "terms must contain only Pauli strings or "
            "(label, coefficient) pairs."
        )

    coeffs = _coefficient_array(coeff_values, expected_terms=len(labels))
    return labels, coeffs


def _labels_from_sequence(raw_terms: list[object]) -> list[str]:
    labels: list[str] = []

    for term in raw_terms:
        if not isinstance(term, str):
            raise TypeError(
                "when coefficients are provided separately, terms must contain "
                "only Pauli strings."
            )
        labels.append(term)

    return labels


def _coefficient_array(
    coefficients: ArrayLike,
    *,
    expected_terms: int,
) -> ComplexArray:
    try:
        coeffs = np.asarray(coefficients, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise TypeError("coefficients must be numeric.") from exc

    if coeffs.ndim == 0:
        coeffs = coeffs.reshape(1)

    if coeffs.ndim != 1:
        raise ValueError(
            "coefficients must be one-dimensional; "
            f"received shape {coeffs.shape}."
        )

    if coeffs.shape[0] != expected_terms:
        raise ValueError(
            "The number of coefficients must equal the number of Pauli "
            f"strings; received {coeffs.shape[0]} coefficients and "
            f"{expected_terms} strings."
        )

    if not np.all(np.isfinite(coeffs)):
        raise ValueError("coefficients must contain only finite values.")

    return np.ascontiguousarray(coeffs, dtype=np.complex128)


def _is_label_coefficient_pair(term: object) -> bool:
    try:
        first, second = term  # type: ignore[misc]
    except (TypeError, ValueError):
        return False

    return isinstance(first, str) and not isinstance(second, str)


def _validate_pauli_labels(labels: list[str]) -> int:
    if len(labels) == 0:
        raise ValueError("at least one Pauli string is required.")

    n_qubits = len(labels[0])
    if n_qubits <= 0:
        raise ValueError("Pauli strings must contain at least one qubit.")

    for label in labels:
        if not isinstance(label, str):
            raise TypeError("Pauli labels must be strings.")

        if len(label) != n_qubits:
            raise ValueError(
                "all Pauli strings must have the same length; "
                f"expected {n_qubits}, got {len(label)} for {label!r}."
            )

        invalid = sorted(set(label) - set(_PAULI_TO_BITS))
        if invalid:
            raise ValueError(
                "Pauli strings may contain only I, X, Y, and Z; "
                f"found {invalid!r} in {label!r}."
            )

    return n_qubits


def _simplify_pauli_terms(
    labels: list[str],
    coefficients: ComplexArray,
    *,
    atol: float,
) -> tuple[list[str], ComplexArray]:
    index_by_label: dict[str, int] = {}
    simplified_labels: list[str] = []
    simplified_coeffs: list[complex] = []

    for label, coeff in zip(labels, coefficients, strict=True):
        existing_index = index_by_label.get(label)

        if existing_index is None:
            index_by_label[label] = len(simplified_labels)
            simplified_labels.append(label)
            simplified_coeffs.append(complex(coeff))
        else:
            simplified_coeffs[existing_index] += complex(coeff)

    kept_labels: list[str] = []
    kept_coeffs: list[complex] = []

    for label, coeff in zip(simplified_labels, simplified_coeffs, strict=True):
        if abs(coeff) > atol:
            kept_labels.append(label)
            kept_coeffs.append(coeff)

    return kept_labels, np.asarray(kept_coeffs, dtype=np.complex128)


def _labels_to_symplectic(
    labels: list[str],
    n_qubits: int,
) -> tuple[BoolArray, BoolArray]:
    x_bits = np.zeros((len(labels), n_qubits), dtype=np.bool_)
    z_bits = np.zeros((len(labels), n_qubits), dtype=np.bool_)

    for term, label in enumerate(labels):
        for qubit, pauli in enumerate(label):
            x_bit, z_bit = _PAULI_TO_BITS[pauli]
            x_bits[term, qubit] = x_bit
            z_bits[term, qubit] = z_bit

    return (
        np.ascontiguousarray(x_bits, dtype=np.bool_),
        np.ascontiguousarray(z_bits, dtype=np.bool_),
    )
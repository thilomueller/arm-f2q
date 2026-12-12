from __future__ import annotations

import numpy as np

from f2q_mapper.operator_representation import SymplecticPauliOperator

try:
    from qiskit.quantum_info import PauliList, SparsePauliOp
except ImportError as exc:  # pragma: no cover - dependency/environment specific
    raise ImportError(
        "f2q_mapper.interop.qiskit requires Qiskit. Install the package "
        "with its project dependencies."
    ) from exc


def from_sparse_pauli_op(
    operator: SparsePauliOp,
    *,
    simplify: bool = True,
    atol: float = 0.0,
) -> SymplecticPauliOperator:
    """Convert a Qiskit SparsePauliOp to the internal representation."""

    if not isinstance(operator, SparsePauliOp):
        raise TypeError(
            "operator must be a qiskit.quantum_info.SparsePauliOp; "
            f"got {type(operator).__name__}."
        )

    if int(operator.num_qubits) <= 0:
        raise ValueError("SparsePauliOp must act on at least one qubit.")

    threshold = _validated_atol(atol)
    _numeric_sparse_coefficients(operator)
    working = canonical_sparse_pauli_op(operator, cutoff=threshold) if simplify else operator
    coefficients = _numeric_sparse_coefficients(working)

    if coefficients.shape[0] == 0 or not np.any(
        (np.abs(coefficients) >= threshold) & (np.abs(coefficients) > 0.0)
    ):
        return SymplecticPauliOperator.zero(int(working.num_qubits))

    x_bits = np.asarray(working.paulis.x, dtype=np.bool_)
    z_bits = np.asarray(working.paulis.z, dtype=np.bool_)
    expected_shape = (coefficients.shape[0], int(working.num_qubits))

    if x_bits.shape != expected_shape or z_bits.shape != expected_shape:
        raise ValueError("SparsePauliOp symplectic arrays have inconsistent shapes.")

    return SymplecticPauliOperator.from_binary_symplectic(
        x_bits=x_bits,
        z_bits=z_bits,
        coefficients=coefficients,
        copy=True,
    )


def canonical_sparse_pauli_op(
    operator: SparsePauliOp,
    *,
    cutoff: float = 1.0e-8,
) -> SparsePauliOp:
    """Globally combine canonical unsigned Paulis, then apply an inclusive cutoff.

    Qiskit's ``simplify(atol=...)`` uses a strict-greater retention test and may
    simplify intermediate expressions.  The paper contract instead combines
    every contribution first and retains the equality boundary
    ``abs(alpha) >= cutoff``.  Pauli phases are absorbed into coefficients by
    ``SparsePauliOp``; the resulting keys are therefore one unsigned X/Z basis.
    """

    if not isinstance(operator, SparsePauliOp):
        raise TypeError("operator must be a qiskit.quantum_info.SparsePauliOp.")
    threshold = _validated_atol(cutoff)
    coefficients = _numeric_sparse_coefficients(operator)
    combined: dict[tuple[bytes, bytes], complex] = {}
    representatives: dict[tuple[bytes, bytes], object] = {}
    for pauli, coefficient in zip(operator.paulis, coefficients, strict=True):
        key = (np.asarray(pauli.x, dtype=np.bool_).tobytes(), np.asarray(pauli.z, dtype=np.bool_).tobytes())
        combined[key] = combined.get(key, 0.0j) + complex(coefficient)
        representatives.setdefault(key, pauli)
    retained = [
        (representatives[key], coefficient)
        for key, coefficient in combined.items()
        if abs(coefficient) >= threshold and abs(coefficient) > 0.0
    ]
    retained.sort(key=lambda item: item[0].to_label())
    if not retained:
        return SparsePauliOp.from_list([], num_qubits=int(operator.num_qubits))
    return SparsePauliOp(
        [item[0] for item in retained],
        coeffs=np.asarray([item[1] for item in retained], dtype=np.complex128),
    )


def to_sparse_pauli_op(
    operator: SymplecticPauliOperator,
    *,
    simplify: bool = True,
    atol: float = 0.0,
) -> SparsePauliOp:
    """Convert the internal representation to a Qiskit SparsePauliOp."""

    if not isinstance(operator, SymplecticPauliOperator):
        raise TypeError("operator must be a SymplecticPauliOperator.")

    threshold = _validated_atol(atol)
    paulis = to_pauli_list(operator)
    sparse = SparsePauliOp(
        paulis,
        coeffs=operator.coefficients.copy(),
    )

    if simplify:
        sparse = sparse.simplify(atol=threshold, rtol=0.0)

    return sparse


def from_pauli_list(
    paulis: PauliList,
    coefficients=None,
    *,
    simplify: bool = True,
    atol: float = 0.0,
) -> SymplecticPauliOperator:
    """Convert a Qiskit PauliList with optional coefficients."""

    if not isinstance(paulis, PauliList):
        raise TypeError(
            "paulis must be a qiskit.quantum_info.PauliList; "
            f"got {type(paulis).__name__}."
        )

    if int(paulis.num_qubits) <= 0:
        raise ValueError("PauliList must act on at least one qubit.")

    if coefficients is None:
        coeffs = np.ones(len(paulis), dtype=np.complex128)
    else:
        coeffs = _coefficient_array(
            coefficients,
            expected_terms=len(paulis),
        )

    sparse = SparsePauliOp(paulis, coeffs=coeffs)
    return from_sparse_pauli_op(
        sparse,
        simplify=simplify,
        atol=atol,
    )


def to_pauli_list(operator: SymplecticPauliOperator) -> PauliList:
    """Convert the internal representation to a Qiskit PauliList."""

    if not isinstance(operator, SymplecticPauliOperator):
        raise TypeError("operator must be a SymplecticPauliOperator.")

    return PauliList.from_symplectic(
        operator.z_bits,
        operator.x_bits,
    )


def _validated_atol(atol: float) -> float:
    value = float(atol)

    if not np.isfinite(value) or value < 0.0:
        raise ValueError("atol must be a finite, non-negative number.")

    return value


def _numeric_sparse_coefficients(operator: SparsePauliOp) -> np.ndarray:
    if getattr(operator, "parameters", None):
        raise TypeError("parameterized SparsePauliOp coefficients are not supported.")

    return _coefficient_array(
        operator.coeffs,
        expected_terms=len(operator),
        label="SparsePauliOp coefficients",
    )


def _coefficient_array(
    coefficients,
    *,
    expected_terms: int,
    label: str = "coefficients",
) -> np.ndarray:
    try:
        coeffs = np.asarray(coefficients, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{label} must be numeric.") from exc

    if coeffs.ndim == 0:
        coeffs = coeffs.reshape(1)

    if coeffs.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional.")

    if coeffs.shape[0] != expected_terms:
        raise ValueError(
            f"{label} length must match the number of Pauli terms; "
            f"received {coeffs.shape[0]} coefficients and {expected_terms} terms."
        )

    if not np.all(np.isfinite(coeffs)):
        raise ValueError(f"{label} must be finite.")

    return np.ascontiguousarray(coeffs, dtype=np.complex128)


__all__ = [
    "canonical_sparse_pauli_op",
    "from_pauli_list",
    "from_sparse_pauli_op",
    "to_pauli_list",
    "to_sparse_pauli_op",
]

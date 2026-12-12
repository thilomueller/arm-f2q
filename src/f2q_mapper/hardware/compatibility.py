from __future__ import annotations

from .placement import QubitPlacement
from .topology import HardwareTopology


def validate_hardware_mapping(
    topology: HardwareTopology,
    placement: QubitPlacement,
    *,
    operator_n_qubits: int | None = None,
    ansatz_n_qubits: int | None = None,
) -> None:
    """Validate logical and physical sizes for hardware-aware metrics.

    Args:
        topology: Physical hardware topology that provides the physical qubit
            count and distance matrix.
        placement: Logical-to-physical placement used to interpret logical
            operator or ansatz qubits on the hardware.
        operator_n_qubits: Optional number of logical qubits in the operator.
        ansatz_n_qubits: Optional number of logical qubits in the CNOT ansatz.

    Returns:
        `None` when the mapping is compatible.

    Raises:
        ValueError: If the placement references qubits outside the topology, if
            its declared physical capacity exceeds the topology, or if supplied
            logical qubit counts disagree with `placement.n_logical`.
    """

    if int(placement.logical_to_physical.max()) >= topology.n_qubits:
        raise ValueError("placement references a qubit outside the topology.")
    if placement.n_physical > topology.n_qubits:
        raise ValueError("placement.n_physical cannot exceed topology.n_qubits.")

    expected_logical = placement.n_logical
    normalized_operator_n_qubits = _optional_qubit_count(
        operator_n_qubits,
        name="operator_n_qubits",
    )
    normalized_ansatz_n_qubits = _optional_qubit_count(
        ansatz_n_qubits,
        name="ansatz_n_qubits",
    )

    if (
        normalized_operator_n_qubits is not None
        and normalized_operator_n_qubits != expected_logical
    ):
        raise ValueError("operator_n_qubits must equal placement.n_logical.")
    if (
        normalized_ansatz_n_qubits is not None
        and normalized_ansatz_n_qubits != expected_logical
    ):
        raise ValueError("ansatz_n_qubits must equal placement.n_logical.")
    if (
        normalized_operator_n_qubits is not None
        and normalized_ansatz_n_qubits is not None
        and normalized_operator_n_qubits != normalized_ansatz_n_qubits
    ):
        raise ValueError("operator_n_qubits must equal ansatz_n_qubits.")


def _optional_qubit_count(value: int | None, *, name: str) -> int | None:
    """Normalize an optional logical qubit count.

    Args:
        value: Optional qubit count supplied by a caller.
        name: Parameter name used in validation errors.

    Returns:
        Positive integer count, or `None` when no count was supplied.

    Raises:
        ValueError: If a supplied count is not positive.
    """

    if value is None:
        return None
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


__all__ = ["validate_hardware_mapping"]

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def coefficient_weights(
    coefficients: ArrayLike,
    coefficient_power: float,
) -> NDArray[np.float64]:
    """Compute nonnegative coefficient weights for metric reductions.

    Args:
        coefficients: Pauli-term coefficients.
        coefficient_power: Exponent applied to absolute coefficient values.
            A value of zero assigns unit weight to every term.

    Returns:
        `float64` vector with one weight per coefficient.

    Raises:
        ValueError: If `coefficient_power` is negative.
    """

    power = float(coefficient_power)
    if power < 0.0:
        raise ValueError("coefficient_power must be nonnegative.")

    coefficients_array = np.asarray(coefficients, dtype=np.complex128)
    if power == 0.0:
        return np.ones(coefficients_array.shape[0], dtype=np.float64)
    return np.asarray(np.abs(coefficients_array) ** power, dtype=np.float64)


def weighted_mean(
    values: ArrayLike,
    coefficients: ArrayLike,
    *,
    coefficient_power: float,
    included: ArrayLike | None = None,
) -> float:
    """Compute a coefficient-weighted mean over selected terms.

    Args:
        values: Per-term metric values.
        coefficients: Per-term coefficients used to derive weights.
        coefficient_power: Exponent applied by `coefficient_weights`.
        included: Optional boolean selection mask.

    Returns:
        Weighted mean as a Python float. If no selected weight remains, returns
        `0.0`.

    Raises:
        ValueError: If the value, coefficient, or selection lengths disagree.
    """

    values_array = np.asarray(values, dtype=np.float64)
    coefficients_array = np.asarray(coefficients, dtype=np.complex128)
    if values_array.ndim != 1:
        raise ValueError("values must be one-dimensional.")
    if coefficients_array.ndim != 1:
        raise ValueError("coefficients must be one-dimensional.")
    if values_array.shape[0] != coefficients_array.shape[0]:
        raise ValueError("values and coefficients must have the same length.")
    if values_array.size == 0:
        return 0.0

    if included is None:
        selected = np.ones(values_array.shape[0], dtype=np.bool_)
    else:
        selected = np.asarray(included, dtype=np.bool_)
        if selected.shape != values_array.shape:
            raise ValueError("included must have the same shape as values.")

    weights = coefficient_weights(coefficients_array, coefficient_power)
    denominator = float(np.sum(weights[selected]))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(weights[selected], values_array[selected]) / denominator)


def mst_weight(
    distances: ArrayLike,
    terminals: ArrayLike,
) -> float:
    """Compute the shortest-path MST weight over selected physical terminals.

    Args:
        distances: Dense all-pairs physical shortest-path matrix.
        terminals: Physical qubit indices in one Pauli support.

    Returns:
        Minimum spanning-tree weight. Returns `inf` when the selected terminals
        are disconnected.

    Raises:
        ValueError: If the distance matrix is not square or a terminal is out
            of bounds.
    """

    distance_array = np.asarray(distances, dtype=np.float64)
    if distance_array.ndim != 2 or distance_array.shape[0] != distance_array.shape[1]:
        raise ValueError("distances must be a square matrix.")

    terminal_array = np.asarray(terminals, dtype=np.int64)
    if terminal_array.ndim != 1:
        raise ValueError("terminals must be one-dimensional.")
    if terminal_array.size == 0:
        return 0.0
    if (
        np.any(terminal_array < 0)
        or np.any(terminal_array >= distance_array.shape[0])
    ):
        raise ValueError("terminals contain out-of-range indices.")

    count = int(terminal_array.size)
    if count <= 1:
        return 0.0

    selected = np.zeros(count, dtype=np.bool_)
    minimum = np.full(count, np.inf, dtype=np.float64)
    selected[0] = True
    minimum[1:] = distance_array[terminal_array[0], terminal_array[1:]]
    total = 0.0

    for _ in range(count - 1):
        available = np.where(~selected, minimum, np.inf)
        best = int(np.argmin(available))
        best_distance = float(available[best])
        if not np.isfinite(best_distance):
            return float("inf")

        selected[best] = True
        total += best_distance
        minimum = np.minimum(
            minimum,
            distance_array[terminal_array[best], terminal_array],
        )

    return total


def mst_cnot_term_cost(mst: float, support_size: int) -> float:
    """Convert an MST weight into the per-term CNOT routing proxy.

    Args:
        mst: Minimum spanning-tree weight over the term's physical support.
        support_size: Number of qubits in the Pauli support.

    Returns:
        `2 * (2 * mst - support_size + 1)` for nontrivial supports, otherwise
        `0.0`.
    """

    if int(support_size) <= 1:
        return 0.0
    return 2.0 * (2.0 * float(mst) - int(support_size) + 1.0)


__all__ = [
    "coefficient_weights",
    "mst_cnot_term_cost",
    "mst_weight",
    "weighted_mean",
]

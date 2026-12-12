from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from f2q_mapper.ansatzes import ParameterizedCNOTAnsatz
from f2q_mapper.hardware import QubitPlacement, validate_hardware_mapping
from f2q_mapper.metrics import (
    MaxPauliWeight,
    MeanPauliWeight,
    MSTCNOTCost,
    TotalPauliWeight,
)
from f2q_mapper.metrics._math import (
    coefficient_weights,
    mst_cnot_term_cost,
    mst_weight,
    weighted_mean,
)

from .cpu_packed import WORD_BITS, CpuPackedPauliOperator


def _evaluate_metric(
    packed: CpuPackedPauliOperator,
    metric: object,
    *,
    ansatz: ParameterizedCNOTAnsatz | None = None,
    mask: object | None = None,
    placement: QubitPlacement | None = None,
) -> float:
    """Evaluate a metric on CPU packed Pauli storage.

    Args:
        packed: CPU packed Pauli operator.
        metric: Metric specification from `f2q_mapper.metrics`.
        ansatz: Optional parameterized CNOT search space. When supplied, the
            enabled CNOTs in `mask` are applied before reduction.
        mask: Optional binary vector with one entry per ansatz parameter. If
            omitted with an ansatz, an all-zero mask is used.
        placement: Required only for hardware-aware metrics such as
            `MSTCNOTCost`.

    Returns:
        Metric value as a Python float.

    Raises:
        TypeError: If `packed`, `ansatz`, or `metric` has an unsupported type.
        ValueError: If shapes, masks, placements, or qubit counts are invalid.
    """

    _validate_packed(packed)
    _validate_metric(metric)
    x_words, z_words = _transformed_workspace(packed, ansatz=ansatz, mask=mask)
    _validate_metric_context(
        packed,
        metric,
        ansatz=ansatz,
        placement=placement,
    )

    if isinstance(metric, (MeanPauliWeight, TotalPauliWeight, MaxPauliWeight)):
        return _evaluate_pauli_metric(packed, metric, x_words=x_words, z_words=z_words)

    if isinstance(metric, MSTCNOTCost):
        return _evaluate_mst_metric(
            packed,
            metric,
            x_words=x_words,
            z_words=z_words,
            ansatz=ansatz,
            placement=placement,
        )

    raise TypeError(f"Unsupported metric type: {type(metric)!r}.")


def _evaluate_metric_batch(
    packed: CpuPackedPauliOperator,
    metric: object,
    *,
    ansatz: ParameterizedCNOTAnsatz | None,
    masks: object,
    placement: QubitPlacement | None = None,
) -> NDArray[np.float64]:
    """Evaluate a metric for a batch of binary CNOT masks.

    Args:
        packed: CPU packed Pauli operator.
        metric: Metric specification from `f2q_mapper.metrics`.
        ansatz: Parameterized CNOT search space.
        masks: Binary array with shape `(batch, ansatz.n_parameters)`.
        placement: Required only for hardware-aware metrics.

    Returns:
        `float64` vector containing one metric value per mask.

    Raises:
        TypeError: If `packed` or `ansatz` has an unsupported type.
        ValueError: If `masks` has invalid shape or non-binary values.
    """

    _validate_packed(packed)
    _validate_metric(metric)
    if ansatz is not None:
        _validate_ansatz(packed, ansatz)
    validated_masks = _validate_masks(masks, 0 if ansatz is None else ansatz.n_parameters)
    _validate_metric_context(
        packed,
        metric,
        ansatz=ansatz,
        placement=placement,
    )

    values = np.empty(validated_masks.shape[0], dtype=np.float64)
    for index, row in enumerate(validated_masks):
        values[index] = _evaluate_metric(
            packed,
            metric,
            ansatz=ansatz,
            mask=None if ansatz is None else row,
            placement=placement,
        )
    return values


def _validate_packed(packed: object) -> None:
    """Validate that a caller supplied CPU packed storage.

    Args:
        packed: Candidate packed operator.

    Raises:
        TypeError: If `packed` is not a `CpuPackedPauliOperator`.
    """

    if not isinstance(packed, CpuPackedPauliOperator):
        raise TypeError("packed must be a CpuPackedPauliOperator.")


def _validate_metric(metric: object) -> None:
    """Reject metric specifications unsupported by this backend."""

    if not isinstance(
        metric,
        (MeanPauliWeight, TotalPauliWeight, MaxPauliWeight, MSTCNOTCost),
    ):
        raise TypeError(f"Unsupported metric type: {type(metric)!r}.")


def _validate_metric_context(
    packed: CpuPackedPauliOperator,
    metric: object,
    *,
    ansatz: ParameterizedCNOTAnsatz | None,
    placement: QubitPlacement | None,
) -> None:
    """Validate data required by hardware-aware metric specifications."""

    if not isinstance(metric, MSTCNOTCost):
        return
    if placement is None:
        raise ValueError("MSTCNOTCost requires an explicit placement.")
    validate_hardware_mapping(
        metric.topology,
        placement,
        operator_n_qubits=packed.n_qubits,
        ansatz_n_qubits=(packed.n_qubits if ansatz is None else ansatz.n_qubits),
    )


def _validate_ansatz(
    packed: CpuPackedPauliOperator,
    ansatz: object,
) -> ParameterizedCNOTAnsatz:
    """Validate an ansatz against the packed operator qubit count.

    Args:
        packed: CPU packed Pauli operator.
        ansatz: Candidate parameterized CNOT ansatz.

    Returns:
        The validated `ParameterizedCNOTAnsatz`.

    Raises:
        TypeError: If `ansatz` has the wrong type.
        ValueError: If ansatz and operator qubit counts disagree.
    """

    if not isinstance(ansatz, ParameterizedCNOTAnsatz):
        raise TypeError("ansatz must be a ParameterizedCNOTAnsatz.")
    if packed.n_qubits != ansatz.n_qubits:
        raise ValueError("packed.n_qubits must equal ansatz.n_qubits.")
    ansatz.validate()
    ansatz.validate_matching_layers()
    return ansatz


def _transformed_workspace(
    packed: CpuPackedPauliOperator,
    *,
    ansatz: ParameterizedCNOTAnsatz | None,
    mask: object | None,
) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    """Return packed support words after optional CNOT propagation.

    Args:
        packed: CPU packed Pauli operator.
        ansatz: Optional CNOT ansatz.
        mask: Optional binary CNOT activation vector.

    Returns:
        Pair `(x_words, z_words)`. If no ansatz is supplied, these are the
        original read-only packed arrays. If an ansatz is supplied, they are
        mutable workspace copies after enabled CNOTs have been applied.

    Raises:
        ValueError: If a mask is supplied without an ansatz.
    """

    if ansatz is None:
        if mask is not None:
            raise ValueError("mask requires an ansatz.")
        return packed.x_words, packed.z_words

    validated_ansatz = _validate_ansatz(packed, ansatz)
    validated_mask = _validate_mask(mask, validated_ansatz.n_parameters)
    x_words = np.ascontiguousarray(packed.x_words.copy(), dtype=np.uint64)
    z_words = np.ascontiguousarray(packed.z_words.copy(), dtype=np.uint64)
    _apply_ansatz_mask_inplace(
        x_words=x_words,
        z_words=z_words,
        ansatz=validated_ansatz,
        mask=validated_mask,
    )
    return x_words, z_words


def _validate_mask(
    mask: object | None,
    n_parameters: int,
) -> NDArray[np.uint8]:
    """Validate one binary activation mask.

    Args:
        mask: Candidate mask. `None` creates an all-zero mask.
        n_parameters: Expected mask length.

    Returns:
        Contiguous `uint8` vector containing only zero and one.

    Raises:
        ValueError: If shape or values are invalid.
    """

    expected_shape = (int(n_parameters),)
    if mask is None:
        return np.zeros(expected_shape, dtype=np.uint8)

    raw = np.asarray(mask)
    if raw.shape != expected_shape:
        raise ValueError(f"mask must have shape {expected_shape}.")
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError("mask values must be binary.")
    return np.ascontiguousarray(raw, dtype=np.uint8)


def _validate_masks(
    masks: object,
    n_parameters: int,
) -> NDArray[np.uint8]:
    """Validate a batch of binary activation masks.

    Args:
        masks: Candidate batch mask array.
        n_parameters: Expected number of parameters per row.

    Returns:
        Contiguous `uint8` array with shape `(batch, n_parameters)`.

    Raises:
        ValueError: If shape or values are invalid.
    """

    raw = np.asarray(masks)
    if raw.ndim != 2 or raw.shape[1] != int(n_parameters):
        raise ValueError(f"masks must have shape (batch, {int(n_parameters)}).")
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError("mask values must be binary.")
    return np.ascontiguousarray(raw, dtype=np.uint8)


def _apply_ansatz_mask_inplace(
    *,
    x_words: NDArray[np.uint64],
    z_words: NDArray[np.uint64],
    ansatz: ParameterizedCNOTAnsatz,
    mask: NDArray[np.uint8],
) -> None:
    """Apply enabled CNOTs to packed symplectic workspace words.

    Args:
        x_words: Mutable packed X support words.
        z_words: Mutable packed Z support words.
        ansatz: Parameterized CNOT ansatz.
        mask: Binary activation vector.

    Returns:
        `None`. The workspace arrays are modified in place.
    """

    for layer in range(ansatz.n_layers):
        start = int(ansatz.layer_offsets[layer])
        stop = int(ansatz.layer_offsets[layer + 1])
        for parameter in range(start, stop):
            if int(mask[parameter]) == 0:
                continue
            control = int(ansatz.controls[parameter])
            target = int(ansatz.targets[parameter])
            x_words[target, :] ^= x_words[control, :]
            z_words[control, :] ^= z_words[target, :]


def _evaluate_pauli_metric(
    packed: CpuPackedPauliOperator,
    metric: MeanPauliWeight | TotalPauliWeight | MaxPauliWeight,
    *,
    x_words: NDArray[np.uint64],
    z_words: NDArray[np.uint64],
) -> float:
    """Evaluate a topology-free Pauli-support metric.

    Args:
        packed: CPU packed Pauli operator.
        metric: Pauli-support metric specification.
        x_words: Packed X support words after optional propagation.
        z_words: Packed Z support words after optional propagation.

    Returns:
        Metric value as a Python float.
    """

    term_weights = _support_term_weights(
        x_words=x_words,
        z_words=z_words,
        n_terms=packed.n_terms,
    )

    if isinstance(metric, MeanPauliWeight):
        included = (
            np.ones(packed.n_terms, dtype=np.bool_)
            if metric.include_identity
            else term_weights > 0
        )
        return weighted_mean(
            term_weights,
            packed.coefficients,
            coefficient_power=metric.coefficient_power,
            included=included,
        )

    if isinstance(metric, TotalPauliWeight):
        weights = coefficient_weights(
            packed.coefficients,
            metric.coefficient_power,
        )
        return float(np.dot(weights, term_weights))

    if isinstance(metric, MaxPauliWeight):
        return float(term_weights.max(initial=0))

    raise TypeError(f"Unsupported Pauli metric type: {type(metric)!r}.")


def _evaluate_mst_metric(
    packed: CpuPackedPauliOperator,
    metric: MSTCNOTCost,
    *,
    x_words: NDArray[np.uint64],
    z_words: NDArray[np.uint64],
    ansatz: ParameterizedCNOTAnsatz | None,
    placement: QubitPlacement | None,
) -> float:
    """Evaluate the MST CNOT proxy after optional CNOT propagation.

    Args:
        packed: CPU packed Pauli operator.
        metric: Hardware-aware MST metric specification.
        x_words: Packed X support words after optional propagation.
        z_words: Packed Z support words after optional propagation.
        ansatz: Optional ansatz used for logical-size validation.
        placement: Logical-to-physical qubit placement.

    Returns:
        Weighted total MST CNOT proxy as a Python float.

    Raises:
        ValueError: If `placement` is missing or incompatible.
    """

    if placement is None:  # Guarded by _validate_metric_context.
        raise RuntimeError("validated MST metric is missing placement.")

    logical_supports = _support_term_indices(
        x_words=x_words,
        z_words=z_words,
        n_terms=packed.n_terms,
    )
    values = np.zeros(packed.n_terms, dtype=np.float64)
    support_costs = {}

    for term, logical_terminals in enumerate(logical_supports):
        support_size = int(logical_terminals.size)
        if support_size <= 1:
            continue
        physical_terminals = placement.logical_to_physical[logical_terminals]
        key = tuple(int(q) for q in physical_terminals)
        if key not in support_costs:
            tau = mst_weight(metric.topology.distances, physical_terminals)
            support_costs[key] = mst_cnot_term_cost(tau, support_size)
        values[term] = support_costs[key]

    weights = coefficient_weights(packed.coefficients, metric.coefficient_power)
    positive_weight_infinite = np.isinf(values) & (weights > 0.0)
    if np.any(positive_weight_infinite):
        return float("inf")

    finite = np.isfinite(values)
    total = float(np.dot(weights[finite], values[finite]))
    if metric.aggregation == 'mean':
        denominator = float(sum(weights[index] for index, support in enumerate(logical_supports) if support.size))
        return total / denominator if denominator else 0.0
    return total


def _support_term_weights(
    *,
    x_words: NDArray[np.uint64],
    z_words: NDArray[np.uint64],
    n_terms: int,
) -> NDArray[np.int32]:
    """Compute Pauli support size for each packed term.

    Args:
        x_words: Packed X support words.
        z_words: Packed Z support words.
        n_terms: Number of valid Pauli terms.

    Returns:
        `int32` vector where entry `t` is the support size of term `t`.
    """

    support = np.bitwise_or(x_words, z_words)
    weights = np.zeros(int(n_terms), dtype=np.int32)
    for qubit in range(support.shape[0]):
        for word_index in range(support.shape[1]):
            word = _masked_word(
                int(support[qubit, word_index]),
                word_index=word_index,
                n_words=support.shape[1],
                n_terms=int(n_terms),
            )
            base = WORD_BITS * word_index
            while word:
                lowest_set_bit = word & -word
                bit = lowest_set_bit.bit_length() - 1
                term = base + bit
                if term < n_terms:
                    weights[term] += 1
                word ^= lowest_set_bit
    return weights


def _support_term_indices(
    *,
    x_words: NDArray[np.uint64],
    z_words: NDArray[np.uint64],
    n_terms: int,
) -> list[NDArray[np.int32]]:
    """Extract logical support qubit indices for each packed term.

    Args:
        x_words: Packed X support words.
        z_words: Packed Z support words.
        n_terms: Number of valid Pauli terms.

    Returns:
        List whose entry `t` contains the logical qubits on which term `t` acts
        nontrivially.
    """

    support = np.bitwise_or(x_words, z_words)
    supports: list[list[int]] = [[] for _ in range(int(n_terms))]
    for qubit in range(support.shape[0]):
        for word_index in range(support.shape[1]):
            word = _masked_word(
                int(support[qubit, word_index]),
                word_index=word_index,
                n_words=support.shape[1],
                n_terms=int(n_terms),
            )
            base = WORD_BITS * word_index
            while word:
                lowest_set_bit = word & -word
                bit = lowest_set_bit.bit_length() - 1
                term = base + bit
                if term < n_terms:
                    supports[term].append(qubit)
                word ^= lowest_set_bit

    return [
        np.asarray(term_support, dtype=np.int32)
        for term_support in supports
    ]


def _masked_word(
    word: int,
    *,
    word_index: int,
    n_words: int,
    n_terms: int,
) -> int:
    """Mask padding bits from the final packed word.

    Args:
        word: Raw packed word as a Python integer.
        word_index: Index of the word within the term axis.
        n_words: Total number of words in each qubit row.
        n_terms: Number of valid terms.

    Returns:
        Word with invalid padding bits cleared.
    """

    if n_words == 0 or word_index != n_words - 1:
        return word
    valid_bits = int(n_terms) % WORD_BITS
    if valid_bits == 0:
        return word
    return word & ((1 << valid_bits) - 1)


class CPUBackend:
    """Metric evaluator for CPU packed Pauli storage."""

    name = "cpu"

    def evaluate_metric(
        self,
        packed: CpuPackedPauliOperator,
        metric: object,
        *,
        ansatz: ParameterizedCNOTAnsatz | None = None,
        mask: object | None = None,
        placement: QubitPlacement | None = None,
    ) -> float:
        """Evaluate one metric value on CPU packed storage."""

        return _evaluate_metric(
            packed,
            metric,
            ansatz=ansatz,
            mask=mask,
            placement=placement,
        )

    def evaluate_metric_batch(
        self,
        packed: CpuPackedPauliOperator,
        metric: object,
        *,
        ansatz: ParameterizedCNOTAnsatz | None,
        masks: object,
        placement: QubitPlacement | None = None,
        permutation_network=None,
        placement_masks: object | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate one metric value per binary mask row on the CPU."""

        if permutation_network is not None:
            _validate_packed(packed)
            _validate_metric(metric)
            if permutation_network.n_qubits != packed.n_qubits:
                raise ValueError("permutation network width must match packed operator")
            if ansatz is not None:
                _validate_ansatz(packed, ansatz)
            _validate_metric_context(packed, metric, ansatz=ansatz, placement=placement)
            bits = _validate_masks(masks, 0 if ansatz is None else ansatz.n_parameters)
            placement_bits = _validate_masks(placement_masks, permutation_network.n_switches)
            if len(bits) != len(placement_bits):
                raise ValueError("placement and encoding batch sizes must match")
            permutations = permutation_network.decode(placement_bits)
            values = np.empty(len(bits), dtype=np.float64)
            for index, p in enumerate(permutations):
                # Gather packed qubit rows once; no Hamiltonian remapping.
                inverse = np.argsort(p)
                placed = CpuPackedPauliOperator(packed.x_words[inverse], packed.z_words[inverse], packed.coefficients)
                values[index] = _evaluate_metric(placed, metric, ansatz=ansatz,
                                                mask=None if ansatz is None else bits[index], placement=placement)
            return values
        if placement_masks is not None:
            raise ValueError("placement_masks requires a permutation_network")
        return _evaluate_metric_batch(
            packed,
            metric,
            ansatz=ansatz,
            masks=masks,
            placement=placement,
        )


__all__ = ["CPUBackend"]

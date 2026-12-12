from __future__ import annotations

from dataclasses import dataclass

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

from ._cupy import cp

# CuPy's bitwise_or ufunc has no reduce method. Reduce the existing packed
# words directly on the device, without unpacking a qubits-by-terms matrix.
_support_word_union = cp.ReductionKernel(
    'uint64 x, uint64 z', 'uint64 y', 'x | z', 'a | b', 'y = a', '0',
    'f2q_support_word_union',
)
from .cuda_packed import CudaPackedPauliOperator
from .permutation import CudaPermutationNetwork, initialize_placed_batch
from .kernels import (
    apply_cnot_layers,
    initialize_batch,
    max_mst_qubits_for_device,
    mst_cnot_costs_batch,
    reduce_pauli_metric_batch,
    support_term_weights_batch,
)


@dataclass(slots=True)
class _CudaAnsatz:
    source: ParameterizedCNOTAnsatz
    controls: cp.ndarray
    targets: cp.ndarray


@dataclass(slots=True)
class _BatchWorkspace:
    capacity: int
    n_qubits: int
    n_words: int
    n_terms: int
    x_words: cp.ndarray
    z_words: cp.ndarray
    term_weights: cp.ndarray
    metric_values: cp.ndarray
    mst_term_costs: cp.ndarray | None = None
    logical_to_slot: cp.ndarray | None = None


@dataclass(slots=True)
class _MSTData:
    topology: object
    placement: QubitPlacement
    logical_distances: cp.ndarray


class CUDABackend:
    """Stateful CUDA metric evaluator with reusable private workspaces.

    Instances are intentionally not thread-safe. Packed operators remain
    caller-owned and immutable; every transformed batch is initialized in a
    backend-owned workspace before CNOT propagation.
    """

    name = "cuda"

    def __init__(
        self,
        device: int | None = None,
        *,
        max_workspace_bytes: int | None = None,
    ) -> None:
        if max_workspace_bytes is not None and int(max_workspace_bytes) <= 0:
            raise ValueError("max_workspace_bytes must be positive.")

        self.device_id = (
            int(cp.cuda.Device().id) if device is None else int(device)
        )
        self.max_workspace_bytes = (
            None
            if max_workspace_bytes is None
            else int(max_workspace_bytes)
        )
        self._workspace: _BatchWorkspace | None = None
        self._cuda_ansatz: _CudaAnsatz | None = None
        self._mst_data: _MSTData | None = None
        self._permutation_network: CudaPermutationNetwork | None = None

    def evaluate_metric(
        self,
        packed: CudaPackedPauliOperator,
        metric: object,
        *,
        ansatz: ParameterizedCNOTAnsatz | None = None,
        mask: object | None = None,
        placement: QubitPlacement | None = None,
    ) -> float:
        """Evaluate one metric value on CUDA packed storage."""

        self._validate_packed(packed)
        self._validate_metric(metric)

        if ansatz is not None:
            validated_ansatz = self._validate_ansatz(packed, ansatz)
            validated_mask = self._validate_mask(
                mask,
                validated_ansatz.n_parameters,
            )
            values = self.evaluate_metric_batch(
                packed,
                metric,
                ansatz=validated_ansatz,
                masks=validated_mask[None, :],
                placement=placement,
            )
            return float(values[0])

        if mask is not None:
            raise ValueError("mask requires an ansatz.")

        self._validate_metric_context(
            packed,
            metric,
            ansatz=None,
            placement=placement,
        )
        if packed.n_terms == 0:
            return 0.0

        with cp.cuda.Device(self.device_id):
            workspace = self._get_workspace(
                capacity=1,
                packed=packed,
                requires_mst=isinstance(metric, MSTCNOTCost),
            )
            coefficient_weights = self._coefficient_weights(packed, metric)
            mst_data = self._mst_data_for(metric, placement)
            values = self._metric_values_on_device(
                packed=packed,
                metric=metric,
                x_words=packed.x_words[None, :, :],
                z_words=packed.z_words[None, :, :],
                workspace=workspace,
                coefficient_weights=coefficient_weights,
                mst_data=mst_data,
            )
            return float(values[0].item())

    def evaluate_metric_batch(
        self,
        packed: CudaPackedPauliOperator,
        metric: object,
        *,
        ansatz: ParameterizedCNOTAnsatz | None,
        masks: object,
        placement: QubitPlacement | None = None,
        permutation_network=None,
        placement_masks: object | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate a metric for a genuinely batched set of CNOT masks."""

        self._validate_packed(packed)
        self._validate_metric(metric)
        validated_ansatz = None if ansatz is None else self._validate_ansatz(packed, ansatz)
        n_parameters = 0 if validated_ansatz is None else validated_ansatz.n_parameters
        validated_masks = self._validate_masks(
            masks,
            n_parameters,
        )
        if permutation_network is not None:
            if permutation_network.n_qubits != packed.n_qubits:
                raise ValueError("permutation network width must match packed operator")
            placement_masks = self._validate_masks(placement_masks, permutation_network.n_switches)
            if len(placement_masks) != len(validated_masks):
                raise ValueError("placement and encoding batch sizes must match")
        elif placement_masks is not None:
            raise ValueError("placement_masks requires a permutation_network")
        self._validate_metric_context(
            packed,
            metric,
            ansatz=validated_ansatz,
            placement=placement,
        )

        batch_size = int(validated_masks.shape[0])
        if batch_size == 0 or packed.n_terms == 0:
            return np.zeros(batch_size, dtype=np.float64)

        results = np.empty(batch_size, dtype=np.float64)
        with cp.cuda.Device(self.device_id):
            cuda_ansatz = None if validated_ansatz is None else self._ansatz_on_device(validated_ansatz)
            decoder = None
            if permutation_network is not None:
                if self._permutation_network is None or self._permutation_network.source is not permutation_network:
                    self._permutation_network = CudaPermutationNetwork(permutation_network)
                decoder = self._permutation_network
            coefficient_weights = self._coefficient_weights(packed, metric)
            mst_data = self._mst_data_for(metric, placement)
            chunk_size = self._chunk_size(
                batch_size=batch_size,
                packed=packed,
                n_parameters=n_parameters,
                requires_mst=isinstance(metric, MSTCNOTCost),
                extra_bytes_per_sample=(0 if decoder is None else permutation_network.n_switches + packed.n_qubits * 4),
            )

            for start in range(0, batch_size, chunk_size):
                stop = min(start + chunk_size, batch_size)
                active_batch = stop - start
                workspace = self._get_workspace(
                    capacity=active_batch,
                    packed=packed,
                    requires_mst=isinstance(metric, MSTCNOTCost),
                )
                x_words = workspace.x_words[:active_batch]
                z_words = workspace.z_words[:active_batch]
                masks_device = cp.asarray(
                    validated_masks[start:stop],
                    dtype=cp.uint8,
                )

                if decoder is None:
                    initialize_batch(x_source=packed.x_words, z_source=packed.z_words,
                                     x_batch=x_words, z_batch=z_words)
                else:
                    if workspace.logical_to_slot is None:
                        workspace.logical_to_slot = cp.empty((workspace.capacity, packed.n_qubits), dtype=cp.int32)
                    permutations = workspace.logical_to_slot[:active_batch]
                    decoder.decode(cp.asarray(placement_masks[start:stop], dtype=cp.uint8), permutations)
                    initialize_placed_batch(packed, permutations, x_words, z_words)
                if cuda_ansatz is not None:
                    apply_cnot_layers(
                        x_batch=x_words, z_batch=z_words, masks=masks_device,
                        controls=cuda_ansatz.controls, targets=cuda_ansatz.targets,
                        layer_offsets=validated_ansatz.layer_offsets,
                    )
                values = self._metric_values_on_device(
                    packed=packed,
                    metric=metric,
                    x_words=x_words,
                    z_words=z_words,
                    workspace=workspace,
                    coefficient_weights=coefficient_weights,
                    mst_data=mst_data,
                )
                results[start:stop] = cp.asnumpy(values)

        return results

    def _validate_packed(self, packed: object) -> CudaPackedPauliOperator:
        if not isinstance(packed, CudaPackedPauliOperator):
            raise TypeError("packed must be a CudaPackedPauliOperator.")
        if packed.device_id != self.device_id:
            raise ValueError(
                "packed operator device does not match CUDABackend.device_id."
            )
        return packed

    @staticmethod
    def _validate_metric(metric: object) -> None:
        if not isinstance(
            metric,
            (MeanPauliWeight, TotalPauliWeight, MaxPauliWeight, MSTCNOTCost),
        ):
            raise TypeError(f"Unsupported metric type: {type(metric)!r}.")

    @staticmethod
    def _validate_ansatz(
        packed: CudaPackedPauliOperator,
        ansatz: object,
    ) -> ParameterizedCNOTAnsatz:
        if not isinstance(ansatz, ParameterizedCNOTAnsatz):
            raise TypeError("ansatz must be a ParameterizedCNOTAnsatz.")
        if packed.n_qubits != ansatz.n_qubits:
            raise ValueError("packed.n_qubits must equal ansatz.n_qubits.")
        ansatz.validate()
        ansatz.validate_matching_layers()
        return ansatz

    @staticmethod
    def _validate_mask(
        mask: object | None,
        n_parameters: int,
    ) -> NDArray[np.uint8]:
        expected = (int(n_parameters),)
        if mask is None:
            return np.zeros(expected, dtype=np.uint8)
        raw = np.asarray(mask)
        if raw.shape != expected:
            raise ValueError(f"mask must have shape {expected}.")
        if not np.all((raw == 0) | (raw == 1)):
            raise ValueError("mask values must be binary.")
        return np.ascontiguousarray(raw, dtype=np.uint8)

    @staticmethod
    def _validate_masks(
        masks: object,
        n_parameters: int,
    ) -> NDArray[np.uint8]:
        raw = np.asarray(masks)
        if raw.ndim != 2 or raw.shape[1] != int(n_parameters):
            raise ValueError(
                f"masks must have shape (batch, {int(n_parameters)})."
            )
        if not np.all((raw == 0) | (raw == 1)):
            raise ValueError("mask values must be binary.")
        return np.ascontiguousarray(raw, dtype=np.uint8)

    @staticmethod
    def _validate_metric_context(
        packed: CudaPackedPauliOperator,
        metric: object,
        *,
        ansatz: ParameterizedCNOTAnsatz | None,
        placement: QubitPlacement | None,
    ) -> None:
        if not isinstance(metric, MSTCNOTCost):
            return
        if placement is None:
            raise ValueError("MSTCNOTCost requires an explicit placement.")
        validate_hardware_mapping(
            metric.topology,
            placement,
            operator_n_qubits=packed.n_qubits,
            ansatz_n_qubits=(
                packed.n_qubits if ansatz is None else ansatz.n_qubits
            ),
        )

    def _ansatz_on_device(
        self,
        ansatz: ParameterizedCNOTAnsatz,
    ) -> _CudaAnsatz:
        cached = self._cuda_ansatz
        if cached is not None and cached.source is ansatz:
            return cached
        cached = _CudaAnsatz(
            source=ansatz,
            controls=cp.asarray(ansatz.controls, dtype=cp.int32),
            targets=cp.asarray(ansatz.targets, dtype=cp.int32),
        )
        self._cuda_ansatz = cached
        return cached

    def _mst_data_for(
        self,
        metric: object,
        placement: QubitPlacement | None,
    ) -> _MSTData | None:
        if not isinstance(metric, MSTCNOTCost):
            return None
        if placement is None:  # Guarded by context validation.
            raise RuntimeError("validated MST metric is missing placement.")

        cached = self._mst_data
        if (
            cached is not None
            and cached.topology is metric.topology
            and cached.placement is placement
        ):
            return cached

        physical = placement.logical_to_physical
        logical_distances = np.ascontiguousarray(
            metric.topology.distances[np.ix_(physical, physical)],
            dtype=np.float64,
        )
        cached = _MSTData(
            topology=metric.topology,
            placement=placement,
            logical_distances=cp.asarray(logical_distances, dtype=cp.float64),
        )
        self._mst_data = cached
        return cached

    @staticmethod
    def _coefficient_weights(
        packed: CudaPackedPauliOperator,
        metric: object,
    ) -> cp.ndarray | None:
        if isinstance(metric, MaxPauliWeight):
            return None
        power = float(metric.coefficient_power)
        weights = (cp.ones(packed.n_terms, dtype=cp.float64) if power == 0.0 else
                   cp.asarray(cp.abs(packed.coefficients) ** power, dtype=cp.float64))
        if isinstance(metric, MSTCNOTCost) and metric.aggregation == 'mean':
            # Identity membership is invariant under every CNOT mask. Normalize
            # once per batch on-device, retaining the existing packed evaluator.
            support_words = _support_word_union(packed.x_words, packed.z_words, axis=0)
            terms = cp.arange(packed.n_terms, dtype=cp.uint64)
            nonidentity = ((support_words[terms // 64] >> (terms % 64)) & cp.uint64(1)).astype(cp.bool_)
            weights = cp.where(nonidentity, weights, 0.0)
            denominator = weights.sum(dtype=cp.float64)
            weights = weights / cp.where(denominator > 0, denominator, 1.0)
        return weights

    def _metric_values_on_device(
        self,
        *,
        packed: CudaPackedPauliOperator,
        metric: object,
        x_words: cp.ndarray,
        z_words: cp.ndarray,
        workspace: _BatchWorkspace,
        coefficient_weights: cp.ndarray | None,
        mst_data: _MSTData | None,
    ) -> cp.ndarray:
        batch_size = int(x_words.shape[0])

        if isinstance(metric, MSTCNOTCost):
            if mst_data is None or coefficient_weights is None:
                raise RuntimeError("MST device data was not prepared.")
            if packed.n_qubits > max_mst_qubits_for_device():
                raise NotImplementedError(
                    "CUDA MST evaluation exceeds this device's per-block "
                    "shared-memory limit."
                )
            if workspace.mst_term_costs is None:
                raise RuntimeError("MST workspace was not allocated.")
            costs = mst_cnot_costs_batch(
                x_batch=x_words,
                z_batch=z_words,
                logical_distances=mst_data.logical_distances,
                coefficient_weights=coefficient_weights,
                output=workspace.mst_term_costs,
                n_terms=packed.n_terms,
            )
            return costs.sum(axis=1, dtype=cp.float64)

        term_weights = support_term_weights_batch(
            x_batch=x_words,
            z_batch=z_words,
            output=workspace.term_weights,
            n_terms=packed.n_terms,
        )

        if isinstance(metric, MeanPauliWeight):
            mode = 0
            include_identity = metric.include_identity
        elif isinstance(metric, TotalPauliWeight):
            mode = 1
            include_identity = False
        elif isinstance(metric, MaxPauliWeight):
            mode = 2
            include_identity = False
        else:
            raise TypeError(f"Unsupported metric type: {type(metric)!r}.")

        reduction_weights = (
            workspace.metric_values
            if coefficient_weights is None
            else coefficient_weights
        )
        return reduce_pauli_metric_batch(
            term_weights=term_weights,
            coefficient_weights=reduction_weights,
            output=workspace.metric_values,
            mode=mode,
            include_identity=include_identity,
        )

    def _chunk_size(
        self,
        *,
        batch_size: int,
        packed: CudaPackedPauliOperator,
        n_parameters: int,
        requires_mst: bool,
        extra_bytes_per_sample: int = 0,
    ) -> int:
        bytes_per_row = (
            2 * packed.n_qubits * packed.n_words * 8
            + packed.n_terms * 4
            + int(n_parameters)
            + 8
            + int(extra_bytes_per_sample)
        )
        if requires_mst:
            bytes_per_row += packed.n_terms * 8

        if self.max_workspace_bytes is None:
            free_bytes, _ = cp.cuda.runtime.memGetInfo()
            budget = int(free_bytes * 0.8)
        else:
            budget = self.max_workspace_bytes
        capacity = max(1, budget // max(1, bytes_per_row))
        return min(int(batch_size), int(capacity))

    def _get_workspace(
        self,
        *,
        capacity: int,
        packed: CudaPackedPauliOperator,
        requires_mst: bool,
    ) -> _BatchWorkspace:
        capacity = int(capacity)
        workspace = self._workspace
        incompatible = (
            workspace is None
            or workspace.capacity < capacity
            or workspace.n_qubits != packed.n_qubits
            or workspace.n_words != packed.n_words
            or workspace.n_terms != packed.n_terms
        )
        if incompatible:
            workspace = _BatchWorkspace(
                capacity=capacity,
                n_qubits=packed.n_qubits,
                n_words=packed.n_words,
                n_terms=packed.n_terms,
                x_words=cp.empty(
                    (capacity, packed.n_qubits, packed.n_words),
                    dtype=cp.uint64,
                ),
                z_words=cp.empty(
                    (capacity, packed.n_qubits, packed.n_words),
                    dtype=cp.uint64,
                ),
                term_weights=cp.empty(
                    (capacity, packed.n_terms),
                    dtype=cp.int32,
                ),
                metric_values=cp.empty(capacity, dtype=cp.float64),
            )
            self._workspace = workspace

        if requires_mst and workspace.mst_term_costs is None:
            workspace.mst_term_costs = cp.empty(
                (workspace.capacity, packed.n_terms),
                dtype=cp.float64,
            )
        return workspace


__all__ = ["CUDABackend"]

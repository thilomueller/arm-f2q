from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from f2q_mapper.ansatzes import ParameterizedCNOTAnsatz
from f2q_mapper.backends import Backend
from f2q_mapper.hardware import QubitPlacement
from f2q_mapper.hardware.permutation import PermutationNetwork
from f2q_mapper.metrics import Metric, MSTCNOTCost


def _validated_mask(mask: object, n_parameters: int) -> NDArray[np.uint8]:
    """Validate one mask without coercing away invalid binary values."""

    raw = np.asarray(mask)
    expected = (int(n_parameters),)
    if raw.shape != expected:
        raise ValueError(f"mask has shape {raw.shape}; expected {expected}.")
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError("mask values must be binary.")
    return np.ascontiguousarray(raw, dtype=np.uint8)


def _validated_masks(masks: object, n_parameters: int) -> NDArray[np.uint8]:
    """Validate batched masks without coercing away invalid binary values."""

    raw = np.asarray(masks)
    expected_parameters = int(n_parameters)
    if raw.ndim != 2 or raw.shape[1] != expected_parameters:
        raise ValueError(
            f"masks must have shape (batch, {expected_parameters})."
        )
    # np.isin's table algorithm allocates an intp index per mask element.
    # Binary comparisons keep validation in bytes before CUDA batch chunking.
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError("mask values must be binary.")
    return np.ascontiguousarray(raw, dtype=np.uint8)


def _validated_scalar_loss(value: object) -> float:
    """Normalize and validate a scalar backend objective result."""

    result = np.asarray(value, dtype=np.float64)
    if result.shape != ():
        raise ValueError(
            "backend evaluate_metric result must be a scalar; "
            f"received shape {result.shape}."
        )
    loss = float(result)
    if not np.isfinite(loss):
        raise ValueError("backend evaluate_metric result must be finite.")
    return loss


def _validated_batch_losses(
    values: object,
    batch_size: int,
) -> NDArray[np.float64]:
    """Normalize and validate a batched backend objective result."""

    results = np.asarray(values, dtype=np.float64)
    expected = (int(batch_size),)
    if results.shape != expected:
        raise ValueError(
            "backend evaluate_metric_batch result must have shape "
            f"{expected}; received {results.shape}."
        )
    if not np.all(np.isfinite(results)):
        raise ValueError(
            "backend evaluate_metric_batch result must contain only finite values."
        )
    return np.ascontiguousarray(results)


@dataclass(frozen=True, slots=True, eq=False)
class CircuitMetricObjective:
    """Bind a packed operator and circuit search space to a backend metric.

    The objective owns no backend storage and performs no backend selection or
    scalar fallback. The caller is responsible for supplying storage packed for
    the selected backend.
    """

    packed_operator: object
    ansatz: ParameterizedCNOTAnsatz
    metric: Metric
    backend: Backend
    placement: QubitPlacement | None = None
    permutation_network: PermutationNetwork | None = None
    placement_only: bool = False
    encoding_reference_mask: object | None = None

    def __post_init__(self):
        if self.permutation_network is not None:
            if not isinstance(self.permutation_network, PermutationNetwork):
                raise TypeError("permutation_network must be a PermutationNetwork")
            if self.permutation_network.n_qubits != self.ansatz.n_qubits:
                raise ValueError("permutation network width must match ansatz")
            if not isinstance(self.metric, MSTCNOTCost) or self.placement is None:
                raise ValueError("placement optimization requires MST and a fixed active placement")
        elif self.placement_only or self.encoding_reference_mask is not None:
            raise ValueError("placement options require a permutation_network")
        if self.encoding_reference_mask is not None:
            bits = _validated_mask(self.encoding_reference_mask, self.n_encoding_parameters).copy()
            bits.setflags(write=False)
            object.__setattr__(self, "encoding_reference_mask", bits)

    @property
    def n_encoding_parameters(self) -> int:
        return 0 if self.placement_only else int(self.ansatz.n_parameters)

    @property
    def n_parameters(self) -> int:
        """Return encoding activations followed by optional placement bits."""

        return self.n_encoding_parameters + (0 if self.permutation_network is None else self.permutation_network.n_switches)

    def evaluate_mask(self, mask: object) -> float:
        """Evaluate one binary mask through the backend's scalar API."""

        validated_mask = _validated_mask(mask, self.n_parameters)
        if self.permutation_network is not None:
            return float(self.evaluate_masks(validated_mask[None, :])[0])
        value = self.backend.evaluate_metric(
            self.packed_operator,
            self.metric,
            ansatz=self.ansatz,
            mask=validated_mask,
            placement=self.placement,
        )
        return _validated_scalar_loss(value)

    def evaluate_masks(self, masks: object) -> NDArray[np.float64]:
        """Evaluate a mask batch through exactly one backend batch call."""

        validated_masks = _validated_masks(masks, self.n_parameters)
        kwargs = {}
        if self.permutation_network is not None:
            split = self.n_encoding_parameters
            kwargs = dict(permutation_network=self.permutation_network,
                          placement_masks=validated_masks[:, split:])
            validated_masks = validated_masks[:, :split]
            if self.encoding_reference_mask is not None:
                validated_masks = validated_masks ^ self.encoding_reference_mask
        values = self.backend.evaluate_metric_batch(
            self.packed_operator,
            self.metric,
            ansatz=None if self.placement_only else self.ansatz,
            masks=validated_masks,
            placement=self.placement,
            **kwargs,
        )
        return _validated_batch_losses(values, validated_masks.shape[0])

    def evaluate_probability_threshold(
        self,
        logits: object,
        threshold: float = 0.0,
    ) -> tuple[NDArray[np.uint8], float]:
        """Evaluate the deterministic mask ``logits >= threshold``."""

        raw_logits = np.asarray(logits, dtype=np.float64)
        expected = (self.n_parameters,)
        if raw_logits.shape != expected:
            raise ValueError(
                f"logits has shape {raw_logits.shape}; expected {expected}."
            )
        if not np.all(np.isfinite(raw_logits)):
            raise ValueError("logits must contain only finite values.")
        threshold_value = float(threshold)
        if not np.isfinite(threshold_value):
            raise ValueError("threshold must be finite.")
        mask = np.ascontiguousarray(
            raw_logits >= threshold_value,
            dtype=np.uint8,
        )
        return mask, self.evaluate_mask(mask)

    def reference_loss(self) -> float:
        """Evaluate the all-zero reference circuit mask."""

        return self.evaluate_mask(
            np.zeros(self.n_parameters, dtype=np.uint8)
        )


__all__ = ["CircuitMetricObjective"]


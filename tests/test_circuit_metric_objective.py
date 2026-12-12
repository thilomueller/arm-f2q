from __future__ import annotations

import numpy as np
import pytest

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.hardware import identity_placement, line_topology, topology_from_edges
from f2q_mapper.metrics import MSTCNOTCost, MeanPauliWeight
from f2q_mapper.objectives import BinaryMaskObjective, CircuitMetricObjective


def _mean_weight_objective() -> CircuitMetricObjective:
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_pauli_strings([("XI", 1.0)])
    )
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )
    return CircuitMetricObjective(
        packed_operator=packed,
        ansatz=ansatz,
        metric=MeanPauliWeight(),
        backend=CPUBackend(),
    )


def test_public_objective_api_and_cpu_scalar_batch_parity():
    objective: BinaryMaskObjective = _mean_weight_objective()
    masks = np.asarray([[0], [1]], dtype=np.uint8)

    scalar_values = np.asarray(
        [objective.evaluate_mask(row) for row in masks],
        dtype=np.float64,
    )
    batch_values = objective.evaluate_masks(masks)

    assert objective.n_parameters == 1
    assert type(objective.evaluate_mask(masks[0])) is float
    assert batch_values.dtype == np.float64
    assert np.array_equal(batch_values, scalar_values)
    assert np.array_equal(batch_values, np.asarray([1.0, 2.0]))


def test_reference_and_probability_threshold_helpers():
    objective = _mean_weight_objective()

    mask, loss = objective.evaluate_probability_threshold(
        np.asarray([-0.25]),
    )
    enabled_mask, enabled_loss = objective.evaluate_probability_threshold(
        np.asarray([0.25]),
    )

    assert objective.reference_loss() == 1.0
    assert np.array_equal(mask, np.asarray([0], dtype=np.uint8))
    assert loss == 1.0
    assert np.array_equal(enabled_mask, np.asarray([1], dtype=np.uint8))
    assert enabled_loss == 2.0


def test_mst_objective_forwards_fixed_placement_to_scalar_and_batch_calls():
    backend = CPUBackend()
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_pauli_strings([("XIX", 1.0)])
    )
    ansatz = LineBrickwallCNOTAnsatz.build(
        3,
        rounds=1,
        include_reverse=False,
    )
    metric = MSTCNOTCost(line_topology(3))
    placement = identity_placement(3)
    objective = CircuitMetricObjective(
        packed_operator=packed,
        ansatz=ansatz,
        metric=metric,
        backend=backend,
        placement=placement,
    )
    masks = np.zeros((2, ansatz.n_parameters), dtype=np.uint8)

    expected_scalar = backend.evaluate_metric(
        packed,
        metric,
        ansatz=ansatz,
        mask=masks[0],
        placement=placement,
    )
    expected_batch = backend.evaluate_metric_batch(
        packed,
        metric,
        ansatz=ansatz,
        masks=masks,
        placement=placement,
    )

    assert objective.evaluate_mask(masks[0]) == expected_scalar == 6.0
    assert np.array_equal(objective.evaluate_masks(masks), expected_batch)


def test_objective_rejects_invalid_mask_shapes_and_values_before_evaluation():
    objective = _mean_weight_objective()

    with pytest.raises(ValueError, match="mask has shape"):
        objective.evaluate_mask([0, 1])
    with pytest.raises(ValueError, match="masks must have shape"):
        objective.evaluate_masks([0, 1])
    with pytest.raises(ValueError, match="binary"):
        objective.evaluate_mask([0.5])
    with pytest.raises(ValueError, match="binary"):
        objective.evaluate_masks([[2]])
    with pytest.raises(ValueError, match="logits has shape"):
        objective.evaluate_probability_threshold([0.0, 1.0])


def test_objective_does_not_hide_wrong_backend_storage():
    valid = _mean_weight_objective()
    objective = CircuitMetricObjective(
        packed_operator=object(),
        ansatz=valid.ansatz,
        metric=valid.metric,
        backend=CPUBackend(),
    )

    with pytest.raises(TypeError, match="CpuPackedPauliOperator"):
        objective.evaluate_mask([0])


class _ResultBackend:
    name = "result-test"

    def __init__(self, *, scalar_result: object, batch_result: object) -> None:
        self.scalar_result = scalar_result
        self.batch_result = batch_result
        self.scalar_calls = 0
        self.batch_calls = 0

    def evaluate_metric(self, *args: object, **kwargs: object) -> object:
        self.scalar_calls += 1
        return self.scalar_result

    def evaluate_metric_batch(self, *args: object, **kwargs: object) -> object:
        self.batch_calls += 1
        return self.batch_result


def _with_backend(backend: object) -> CircuitMetricObjective:
    reference = _mean_weight_objective()
    return CircuitMetricObjective(
        packed_operator=reference.packed_operator,
        ansatz=reference.ansatz,
        metric=reference.metric,
        backend=backend,
    )


def test_objective_rejects_wrong_backend_result_shapes():
    backend = _ResultBackend(
        scalar_result=np.asarray([1.0]),
        batch_result=np.ones((2, 1)),
    )
    objective = _with_backend(backend)

    with pytest.raises(ValueError, match="must be a scalar"):
        objective.evaluate_mask([0])
    with pytest.raises(ValueError, match="must have shape.*received"):
        objective.evaluate_masks([[0], [1]])


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_objective_rejects_nonfinite_scalar_and_batch_results(nonfinite: float):
    backend = _ResultBackend(
        scalar_result=nonfinite,
        batch_result=np.asarray([0.0, nonfinite]),
    )
    objective = _with_backend(backend)

    with pytest.raises(ValueError, match="must be finite"):
        objective.evaluate_mask([0])
    with pytest.raises(ValueError, match="only finite"):
        objective.evaluate_masks([[0], [1]])


def test_disconnected_hardware_infinity_is_rejected_by_objective():
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_pauli_strings([("XIX", 1.0)])
    )
    ansatz = LineBrickwallCNOTAnsatz.build(3, rounds=1)
    objective = CircuitMetricObjective(
        packed_operator=packed,
        ansatz=ansatz,
        metric=MSTCNOTCost(
            topology_from_edges(3, [(0, 1)], kind="generic")
        ),
        backend=CPUBackend(),
        placement=identity_placement(3),
    )

    with pytest.raises(ValueError, match="must be finite"):
        objective.reference_loss()


def test_batch_evaluation_never_falls_back_to_scalar_calls():
    backend = _ResultBackend(
        scalar_result=AssertionError("scalar path must not be used"),
        batch_result=np.asarray([3.0, 4.0]),
    )
    objective = _with_backend(backend)

    values = objective.evaluate_masks([[0], [1]])

    assert np.array_equal(values, np.asarray([3.0, 4.0]))
    assert backend.batch_calls == 1
    assert backend.scalar_calls == 0


class _MaskCaptureBackend:
    name = "mask-capture"

    def __init__(self) -> None:
        self.scalar_mask: np.ndarray | None = None
        self.batch_masks: np.ndarray | None = None

    def evaluate_metric(self, *args: object, **kwargs: object) -> float:
        self.scalar_mask = kwargs["mask"]
        return 1.0

    def evaluate_metric_batch(
        self,
        *args: object,
        **kwargs: object,
    ) -> np.ndarray:
        self.batch_masks = kwargs["masks"]
        return np.zeros(self.batch_masks.shape[0], dtype=np.float64)


def test_objective_normalizes_valid_masks_to_contiguous_uint8():
    backend = _MaskCaptureBackend()
    objective = _with_backend(backend)
    noncontiguous_masks = np.asarray(
        [[0, 8], [1, 9]],
        dtype=np.int64,
    )[:, :1]
    assert not noncontiguous_masks.flags.c_contiguous

    objective.evaluate_mask(np.asarray([True]))
    objective.evaluate_masks(noncontiguous_masks)

    assert backend.scalar_mask is not None
    assert backend.scalar_mask.dtype == np.uint8
    assert backend.scalar_mask.flags.c_contiguous
    assert backend.batch_masks is not None
    assert backend.batch_masks.dtype == np.uint8
    assert backend.batch_masks.flags.c_contiguous
    assert np.array_equal(
        backend.batch_masks,
        np.asarray([[0], [1]], dtype=np.uint8),
    )


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_probability_threshold_rejects_nonfinite_logits(nonfinite: float):
    objective = _mean_weight_objective()

    with pytest.raises(ValueError, match="logits.*finite"):
        objective.evaluate_probability_threshold([nonfinite])


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_probability_threshold_rejects_nonfinite_threshold(nonfinite: float):
    objective = _mean_weight_objective()

    with pytest.raises(ValueError, match="threshold.*finite"):
        objective.evaluate_probability_threshold([0.0], threshold=nonfinite)


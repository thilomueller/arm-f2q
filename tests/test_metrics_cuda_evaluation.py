from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.backends.cuda import CUDABackend, upload_pauli_operator
from f2q_mapper.hardware import (
    grid_topology,
    identity_placement,
    placement_from_sequence,
    topology_from_edges,
)
from f2q_mapper.metrics import (
    MaxPauliWeight,
    MeanPauliWeight,
    MSTCNOTCost,
    TotalPauliWeight,
)
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


def _cuda_backend_or_skip(*, max_workspace_bytes=None):
    try:
        cp.cuda.runtime.getDeviceCount()
        cp.zeros(1, dtype=cp.uint8)
        return CUDABackend(max_workspace_bytes=max_workspace_bytes)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA runtime is unavailable: {exc}")


def _problem():
    operator = SymplecticPauliOperator.from_pauli_strings(
        [
            ("III", 100.0),
            ("XII", 1.0),
            ("YZI", -2.0j),
            ("IXX", 3.0),
            ("ZZZ", -0.5),
        ]
    )
    packed = pack_pauli_operator(operator)
    ansatz = LineBrickwallCNOTAnsatz.build(
        3,
        rounds=2,
        include_reverse=True,
    )
    masks = np.zeros((4, ansatz.n_parameters), dtype=np.uint8)
    masks[1, ::2] = 1
    masks[2, 1::2] = 1
    masks[3, :] = 1
    return packed, ansatz, masks


@pytest.mark.parametrize('power', [0.0, 1.0])
@pytest.mark.parametrize('aggregation', ['mean', 'total'])
def test_mst_aggregation_and_weighting_match_cpu_with_identity(power, aggregation):
    backend = _cuda_backend_or_skip()
    packed, ansatz, masks = _problem()
    placement = identity_placement(3)
    topology = topology_from_edges(3, [(0,1),(1,2)])
    metric = MSTCNOTCost(topology, coefficient_power=power, aggregation=aggregation)
    device = upload_pauli_operator(packed)
    expected = CPUBackend().evaluate_metric_batch(packed, metric, ansatz=ansatz, masks=masks, placement=placement)
    actual = backend.evaluate_metric_batch(device, metric, ansatz=ansatz, masks=masks, placement=placement)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_cuda_namespace_exposes_only_backend_evaluation_api():
    import f2q_mapper.backends.cuda as cuda

    assert cuda.CUDABackend is CUDABackend
    assert "CUDABackend" in cuda.__all__
    assert "evaluate_metric" not in cuda.__dict__
    assert "evaluate_metric_batch" not in cuda.__dict__


@pytest.mark.parametrize(
    "metric",
    [
        MeanPauliWeight(),
        MeanPauliWeight(coefficient_power=1.0),
        MeanPauliWeight(coefficient_power=2.0, include_identity=True),
        TotalPauliWeight(),
        TotalPauliWeight(coefficient_power=1.0),
        MaxPauliWeight(),
    ],
)
def test_cuda_pauli_metrics_match_cpu_for_scalar_and_batch(metric):
    cuda_backend = _cuda_backend_or_skip()
    cpu_backend = CPUBackend()
    cpu_packed, ansatz, masks = _problem()
    cuda_packed = upload_pauli_operator(cpu_packed, device=cuda_backend.device_id)

    expected_batch = cpu_backend.evaluate_metric_batch(
        cpu_packed,
        metric,
        ansatz=ansatz,
        masks=masks,
    )
    actual_batch = cuda_backend.evaluate_metric_batch(
        cuda_packed,
        metric,
        ansatz=ansatz,
        masks=masks,
    )
    expected_scalar = cpu_backend.evaluate_metric(cpu_packed, metric)
    actual_scalar = cuda_backend.evaluate_metric(cuda_packed, metric)

    assert actual_batch.dtype == np.float64
    assert np.allclose(actual_batch, expected_batch)
    assert actual_scalar == pytest.approx(expected_scalar)


@pytest.mark.parametrize("n_terms", [63, 64, 65])
def test_cuda_metric_parity_across_packed_word_boundaries(n_terms):
    cuda_backend = _cuda_backend_or_skip()
    cpu_backend = CPUBackend()
    rng = np.random.default_rng(91 + n_terms)
    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=rng.integers(0, 2, size=(n_terms, 2), dtype=np.uint8),
        z_bits=rng.integers(0, 2, size=(n_terms, 2), dtype=np.uint8),
        coefficients=np.linspace(0.25, 2.0, n_terms),
    )
    cpu_packed = pack_pauli_operator(operator)
    cuda_packed = upload_pauli_operator(cpu_packed, device=cuda_backend.device_id)
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )
    masks = np.asarray([[0], [1]], dtype=np.uint8)

    for metric in (
        TotalPauliWeight(coefficient_power=1.0),
        MaxPauliWeight(),
    ):
        expected = cpu_backend.evaluate_metric_batch(
            cpu_packed,
            metric,
            ansatz=ansatz,
            masks=masks,
        )
        actual = cuda_backend.evaluate_metric_batch(
            cuda_packed,
            metric,
            ansatz=ansatz,
            masks=masks,
        )
        assert np.allclose(actual, expected)


def test_cuda_mst_matches_cpu_with_larger_topology_and_placement():
    cuda_backend = _cuda_backend_or_skip()
    cpu_backend = CPUBackend()
    cpu_packed, ansatz, masks = _problem()
    cuda_packed = upload_pauli_operator(cpu_packed, device=cuda_backend.device_id)
    metric = MSTCNOTCost(grid_topology(2, 2), coefficient_power=1.0)
    placement = placement_from_sequence(
        [1, 3, 2],
        n_physical_qubits=4,
    )

    expected = cpu_backend.evaluate_metric_batch(
        cpu_packed,
        metric,
        ansatz=ansatz,
        masks=masks,
        placement=placement,
    )
    actual = cuda_backend.evaluate_metric_batch(
        cuda_packed,
        metric,
        ansatz=ansatz,
        masks=masks,
        placement=placement,
    )

    assert np.allclose(actual, expected)


def test_cuda_mst_preserves_disconnected_zero_weight_semantics():
    cuda_backend = _cuda_backend_or_skip()
    cpu_backend = CPUBackend()
    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=[[1, 1]],
        z_bits=[[0, 0]],
        coefficients=[0.0],
    )
    cpu_packed = pack_pauli_operator(operator)
    cuda_packed = upload_pauli_operator(cpu_packed, device=cuda_backend.device_id)
    topology = topology_from_edges(2, [], kind="generic")
    placement = identity_placement(2)

    weighted = MSTCNOTCost(topology, coefficient_power=1.0)
    unweighted = MSTCNOTCost(topology, coefficient_power=0.0)

    assert cpu_backend.evaluate_metric(
        cpu_packed,
        weighted,
        placement=placement,
    ) == 0.0
    assert cuda_backend.evaluate_metric(
        cuda_packed,
        weighted,
        placement=placement,
    ) == 0.0
    assert np.isinf(
        cuda_backend.evaluate_metric(
            cuda_packed,
            unweighted,
            placement=placement,
        )
    )


def test_cuda_chunking_and_workspace_reuse_do_not_retain_mask_state():
    chunked = _cuda_backend_or_skip(max_workspace_bytes=1)
    unchunked = _cuda_backend_or_skip()
    cpu_packed, ansatz, masks = _problem()
    cuda_packed = upload_pauli_operator(cpu_packed, device=chunked.device_id)
    metric = TotalPauliWeight(coefficient_power=1.0)
    x_before = cuda_packed.x_words.copy()
    z_before = cuda_packed.z_words.copy()

    expected = unchunked.evaluate_metric_batch(
        cuda_packed,
        metric,
        ansatz=ansatz,
        masks=masks,
    )
    actual = chunked.evaluate_metric_batch(
        cuda_packed,
        metric,
        ansatz=ansatz,
        masks=masks,
    )
    workspace_id = id(chunked._workspace.x_words)

    repeated = np.concatenate([masks[3:4], masks[0:1], masks[3:4]], axis=0)
    repeated_values = chunked.evaluate_metric_batch(
        cuda_packed,
        metric,
        ansatz=ansatz,
        masks=repeated,
    )

    assert np.allclose(actual, expected)
    assert repeated_values[0] == pytest.approx(repeated_values[2])
    assert id(chunked._workspace.x_words) == workspace_id
    assert bool(cp.array_equal(cuda_packed.x_words, x_before))
    assert bool(cp.array_equal(cuda_packed.z_words, z_before))


def test_cuda_batch_does_not_call_scalar_evaluation(monkeypatch):
    backend = _cuda_backend_or_skip()
    cpu_packed, ansatz, masks = _problem()
    cuda_packed = upload_pauli_operator(cpu_packed, device=backend.device_id)

    def fail_scalar(*args, **kwargs):
        raise AssertionError("batch evaluation used the scalar API")

    monkeypatch.setattr(backend, "evaluate_metric", fail_scalar)
    values = backend.evaluate_metric_batch(
        cuda_packed,
        MaxPauliWeight(),
        ansatz=ansatz,
        masks=masks,
    )

    assert values.shape == (masks.shape[0],)


def test_cuda_backend_validates_storage_masks_and_placement():
    backend = _cuda_backend_or_skip()
    cpu_packed, ansatz, _ = _problem()
    cuda_packed = upload_pauli_operator(cpu_packed, device=backend.device_id)

    with pytest.raises(TypeError, match="CudaPackedPauliOperator"):
        backend.evaluate_metric(cpu_packed, MeanPauliWeight())
    with pytest.raises(ValueError, match="binary"):
        backend.evaluate_metric_batch(
            cuda_packed,
            MeanPauliWeight(),
            ansatz=ansatz,
            masks=np.full((1, ansatz.n_parameters), 2),
        )
    with pytest.raises(ValueError, match="placement"):
        backend.evaluate_metric_batch(
            cuda_packed,
            MSTCNOTCost(grid_topology(2, 2)),
            ansatz=ansatz,
            masks=np.empty((0, ansatz.n_parameters), dtype=np.uint8),
        )


def test_cuda_objective_and_arm_match_cpu_end_to_end():
    cuda_backend = _cuda_backend_or_skip()
    cpu_backend = CPUBackend()
    cpu_packed, ansatz, masks = _problem()
    cuda_packed = upload_pauli_operator(
        cpu_packed,
        device=cuda_backend.device_id,
    )
    metric = MeanPauliWeight()
    cpu_objective = CircuitMetricObjective(
        packed_operator=cpu_packed,
        ansatz=ansatz,
        metric=metric,
        backend=cpu_backend,
    )
    cuda_objective = CircuitMetricObjective(
        packed_operator=cuda_packed,
        ansatz=ansatz,
        metric=metric,
        backend=cuda_backend,
    )

    cpu_losses = cpu_objective.evaluate_masks(masks)
    cuda_losses = cuda_objective.evaluate_masks(masks)
    config = ARMOptimizationConfig(
        steps=4,
        samples_per_step=5,
        learning_rate=0.03,
        seed=17,
        init_logit_value=0.2,
    )
    cpu_result = ARMOptimizer(cpu_objective, config).optimize()
    cuda_result = ARMOptimizer(cuda_objective, config).optimize()

    assert np.allclose(cuda_losses, cpu_losses)
    assert cuda_result.reference_loss == pytest.approx(cpu_result.reference_loss)
    assert cuda_result.best_loss == pytest.approx(cpu_result.best_loss)
    assert cuda_result.final_deterministic_loss == pytest.approx(
        cpu_result.final_deterministic_loss
    )
    assert np.array_equal(cuda_result.best_mask, cpu_result.best_mask)
    assert np.array_equal(cuda_result.final_mask, cpu_result.final_mask)
    assert np.allclose(cuda_result.final_logits, cpu_result.final_logits)
    assert np.allclose(
        cuda_result.final_probabilities,
        cpu_result.final_probabilities,
    )
    if cpu_result.best_logits is None:
        assert cuda_result.best_logits is None
    else:
        assert cuda_result.best_logits is not None
        assert np.allclose(cuda_result.best_logits, cpu_result.best_logits)


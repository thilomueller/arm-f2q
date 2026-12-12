import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.backends.cuda import CUDABackend, upload_pauli_operator
from f2q_mapper.backends.cuda.permutation import CudaPermutationNetwork
from f2q_mapper.hardware import QubitPlacement, topology_from_edges
from f2q_mapper.hardware.permutation import PermutationNetwork
from f2q_mapper.metrics import MSTCNOTCost
from f2q_mapper.objectives import CircuitMetricObjective


@pytest.fixture
def cuda():
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable: {exc}")
    return CUDABackend(max_workspace_bytes=1)  # force the existing chunk loop


@pytest.mark.parametrize("n", [1, 2, 3, 7, 16, 50, 1250])
def test_cpu_gpu_decoder_agreement(cuda, n):
    network = PermutationNetwork.build(n)
    bits = np.random.default_rng(n).integers(0, 2, (9, network.n_switches), dtype=np.uint8)
    bits[0] = 0
    actual = CudaPermutationNetwork(network).decode(cp.asarray(bits))
    np.testing.assert_array_equal(cp.asnumpy(actual), network.decode(bits))


@pytest.mark.parametrize("placement_only", [True, False])
def test_placed_objective_matches_cpu_and_identity(cuda, placement_only):
    n = 5
    rng = np.random.default_rng(7)
    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=rng.integers(0, 2, (67, n)).astype(bool),
        z_bits=rng.integers(0, 2, (67, n)).astype(bool), coefficients=rng.normal(size=67))
    packed = pack_pauli_operator(operator)
    device = upload_pauli_operator(packed)
    network = PermutationNetwork.build(n)
    ansatz = LineBrickwallCNOTAnsatz.build(n, rounds=2)
    placement = QubitPlacement(np.array([6, 2, 4, 1, 5]), 7)
    metric = MSTCNOTCost(topology_from_edges(7, [(q, q + 1) for q in range(6)]), coefficient_power=0, aggregation="total")
    kwargs = dict(ansatz=ansatz, metric=metric, placement=placement,
                  permutation_network=network, placement_only=placement_only)
    cpu = CircuitMetricObjective(packed, backend=CPUBackend(), **kwargs)
    gpu = CircuitMetricObjective(device, backend=cuda, **kwargs)
    masks = rng.integers(0, 2, (5, gpu.n_parameters), dtype=np.uint8)
    masks[0] = 0
    np.testing.assert_array_equal(gpu.evaluate_masks(masks), cpu.evaluate_masks(masks))
    fixed = CircuitMetricObjective(device, ansatz, metric, cuda, placement)
    assert gpu.evaluate_mask(masks[0]) == fixed.reference_loss()
    assert cuda._workspace.capacity == 1
    np.testing.assert_array_equal(device.to_cpu().x_words, packed.x_words)



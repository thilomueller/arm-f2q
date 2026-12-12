"""Optimize a fermion-to-qubit mapping for restricted hardware connectivity.

Compare Jordan-Wigner, Bravyi-Kitaev, and Parity with an ARM-optimized
encoding and qubit placement on a heavy-hex patch. ARM minimizes the mean
MST-based CNOT cost, and the resulting mappings are compared using both
operator metrics and compiled Hamiltonian evolution circuits.

All encodings use the same ordered product formula. Qubit placement is
part of the initial hardware layout, not an additional quantum circuit.
"""

import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Operator
from qiskit.synthesis import LieTrotter
from qiskit.transpiler import CouplingMap
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.hamiltonians.lattices import BoundaryCondition, SquareLattice
from qiskit_nature.second_q.mappers import (
    BravyiKitaevMapper,
    JordanWignerMapper,
    ParityMapper,
)

from f2q_mapper.ansatzes import EdgeColoredCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.hardware import QubitPlacement, identity_placement
from f2q_mapper.hardware.permutation import PermutationNetwork
from f2q_mapper.interop.qiskit import (
    from_sparse_pauli_op,
    to_sparse_pauli_op,
    topology_from_coupling_map,
)
from f2q_mapper.mappings import LinearEncoding
from f2q_mapper.mappings.placement import reconstruct_placement_mapping
from f2q_mapper.metrics import MeanPauliWeight, MSTCNOTCost
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


# Define the Fermi-Hubbard Hamiltonian
# ---------------------------------------------------------------------

rows, cols = 2, 2
hopping = 1.0
onsite_interaction = 4.0
evolution_time = 1.0
trotter_steps = 1

lattice = SquareLattice(
    rows=rows,
    cols=cols,
    edge_parameter=-hopping,
    onsite_parameter=0.0,
    boundary_condition=BoundaryCondition.OPEN,
)
fermionic_hamiltonian = FermiHubbardModel(
    lattice, onsite_interaction=onsite_interaction,
).second_q_op()

reference = from_sparse_pauli_op(
    JordanWignerMapper().map(fermionic_hamiltonian), atol=1e-10,
)
n = reference.n_qubits


# Define the hardware topology and optimization objective
# ---------------------------------------------------------------------

# Select a connected n-qubit patch of a 19-qubit heavy-hex graph.
heavy_hex = CouplingMap.from_heavy_hex(distance=3)
active_qubits = [
    max(range(heavy_hex.size()), key=lambda q: len(heavy_hex.neighbors(q)))
]
while len(active_qubits) < n:
    neighbors = {
        int(neighbor)
        for qubit in active_qubits
        for neighbor in heavy_hex.neighbors(qubit)
    }
    active_qubits.append(min(neighbors - set(active_qubits)))

coupling_map = heavy_hex.reduce(active_qubits)
topology = topology_from_coupling_map(coupling_map)
initial = identity_placement(n, n_physical_qubits=topology.n_qubits)

ansatz = EdgeColoredCNOTAnsatz.build(
    n_qubits=n,
    edges=topology.undirected_edges,
    rounds=2,
    include_reverse=True,
)
network = PermutationNetwork.build(n)
base = np.zeros(ansatz.n_parameters, dtype=np.uint8)

backend = CPUBackend()
pw_metric = MeanPauliWeight()
mst_metric = MSTCNOTCost(topology, coefficient_power=0, aggregation="mean")

# Optimize the encoding CNOTs and placement switches simultaneously.
objective = CircuitMetricObjective(
    pack_pauli_operator(reference), ansatz, mst_metric, backend,
    initial, network, False, base,
)
config = ARMOptimizationConfig(
    steps=100,
    samples_per_step=128,
    learning_rate=0.15,
    init_logit_value=-1.0,
    seed=42,
    log_to_terminal=True,
    print_every=10,
)

print("\nHardware-aware mapping optimization")
print("-" * 70)
print(f"Fermi-Hubbard lattice:   {rows} x {cols}")
print(f"Hopping (t):             {hopping}")
print(f"Interaction (U):         {onsite_interaction}")
print(f"Number of qubits:        {n}")
print("Hardware topology:       Heavy-hex patch")
print(f"Selected physical sites: {active_qubits}")
print(f"Hardware edges:          {len(topology.undirected_edges)}")
print("Optimization objective:  Mean MST CNOT cost")
print(f"Encoding variables:      {ansatz.n_parameters}")
print(f"Placement variables:     {network.n_switches}")
print(f"Total variables:         {objective.n_parameters}")


# Optimize the mapping with ARM
# ---------------------------------------------------------------------

print("\nOptimizing ARM")
print("-" * 70)
result = ARMOptimizer(objective, config).optimize()

mapping, permutation, _ = reconstruct_placement_mapping(
    ansatz,
    result.best_mask,
    network=network,
    mode="joint",
    base_encoding_mask=base,
)
arm_placement = QubitPlacement(initial.logical_to_physical[permutation], n)
arm_operator = mapping.transform(reference)

# Verify the reconstructed solution against the optimization objective.
np.testing.assert_allclose(
    backend.evaluate_metric(
        pack_pauli_operator(arm_operator), mst_metric, placement=arm_placement,
    ),
    result.best_loss,
)


# Define the mappings to compare
# ---------------------------------------------------------------------

# Express all mappings relative to JW to preserve Pauli term order.
encoding_gates = {
    "JW": [],
    "BK": [(q, q | (q + 1)) for q in range(n) if (q | (q + 1)) < n],
    "Parity": [(q, q + 1) for q in range(n - 1)],
}
operators = {
    name: LinearEncoding.from_cnot_gates(n, gates).transform(reference)
    for name, gates in encoding_gates.items()
}
placements = {name: initial for name in operators}

# Independently verify the standard encodings against Qiskit Nature.
for name, mapper in {"BK": BravyiKitaevMapper(), "Parity": ParityMapper()}.items():
    assert to_sparse_pauli_op(operators[name], simplify=False).equiv(
        mapper.map(fermionic_hamiltonian), atol=1e-8,
    )

encoding_gates["ARM"] = list(mapping.enabled_cnot_pairs)
operators["ARM"] = arm_operator
placements["ARM"] = arm_placement


# Compare operator metrics
# ---------------------------------------------------------------------

print("\nOperator metrics")
print("-" * 70)
print(f"{'Mapping':<12}{'Mean PW':>12}{'Mean MST cost':>18}"
      f"{'PW red.':>13}{'MST red.':>15}")
print("-" * 70)

mean_weights = {}
mst_costs = {}
for name, operator in operators.items():
    packed = pack_pauli_operator(operator)
    mean_weights[name] = backend.evaluate_metric(packed, pw_metric)
    mst_costs[name] = backend.evaluate_metric(
        packed, mst_metric, placement=placements[name],
    )
    pw_reduction = 100 * (1 - mean_weights[name] / mean_weights["JW"])
    mst_reduction = 100 * (1 - mst_costs[name] / mst_costs["JW"])
    print(f"{name:<12}{mean_weights[name]:12.4f}{mst_costs[name]:18.4f}"
          f"{pw_reduction:12.2f}%{mst_reduction:14.2f}%")
print("-" * 70)


# Synthesize and compile Hamiltonian evolution circuits
# ---------------------------------------------------------------------

synthesis = LieTrotter(reps=trotter_steps, preserve_order=True)
basis_gates = ["rz", "sx", "x", "cz"]
optimization_level = 3
transpiler_seed = 42

print("\nHamiltonian evolution and compilation")
print("-" * 70)
print(f"Evolution time:          {evolution_time}")
print("Synthesis:               Lie-Trotter")
print(f"Product formula reps:    {trotter_steps}")
print(f"Native gates:            {', '.join(basis_gates)}")
print(f"Optimization level:      {optimization_level}")
print("Routing method:          SABRE")
print(f"Transpiler seed:         {transpiler_seed}")

print("\nCompiled circuit resources")
print("-" * 70)
print(f"{'Mapping':<12}{'CZ gates':>10}{'Total gates':>13}"
      f"{'2Q depth':>10}{'Depth':>10}{'CZ red.':>15}")
print("-" * 70)

circuits = {}
compiled_circuits = {}
cz_counts = {}
for name, operator in operators.items():
    evolution = PauliEvolutionGate(
        to_sparse_pauli_op(operator, simplify=False),
        time=evolution_time,
        synthesis=synthesis,
    )
    circuit = synthesis.synthesize(evolution)
    circuits[name] = circuit
    compiled = transpile(
        circuit,
        coupling_map=coupling_map,
        basis_gates=basis_gates,
        initial_layout=placements[name].logical_to_physical.tolist(),
        routing_method="sabre",
        optimization_level=optimization_level,
        seed_transpiler=transpiler_seed,
        qubits_initially_zero=False,
    )
    compiled_circuits[name] = compiled
    cz_counts[name] = compiled.count_ops().get("cz", 0)
    depth_2q = compiled.depth(
        filter_function=lambda instruction: instruction.operation.num_qubits == 2,
    )
    reduction = 100 * (1 - cz_counts[name] / cz_counts["JW"])
    print(f"{name:<12}{cz_counts[name]:10d}{compiled.size():13d}"
          f"{depth_2q:10d}{compiled.depth():10d}{reduction:14.2f}%")
print("-" * 70)


# Verify equivalent logical evolution circuits
# ---------------------------------------------------------------------

# U_mapping = V U_JW V^dagger for the same ordered product formula.
# Limit the dense matrix check to small systems.
if n <= 8:
    u_jw = Operator(circuits["JW"]).data
    for name, circuit in circuits.items():
        encoding_circuit = QuantumCircuit(n)
        for control, target in encoding_gates[name]:
            encoding_circuit.cx(control, target)
        v = Operator(encoding_circuit).data
        np.testing.assert_allclose(
            Operator(circuit).data, v @ u_jw @ v.conj().T,
            atol=1e-9, rtol=0,
        )
    covariance_status = "PASSED"
else:
    covariance_status = "SKIPPED (more than 8 qubits)"


# Report the learned encoding and optimization statistics
# ---------------------------------------------------------------------

print("\nARM solution")
print("-" * 70)
print(f"Encoding CNOTs:          {len(encoding_gates['ARM'])}")
print(f"Objective evaluations:   {result.completed_objective_evaluations}")
print(f"Runtime (s):             {result.total_wall_time_sec:.3f}")
print("Encoding matrix:")
print(LinearEncoding.from_cnot_mapping(mapping).matrix)

print("\nQubit placements (logical -> physical indices in reduced graph)")
print("-" * 70)
for name, compiled in compiled_circuits.items():
    print(f"{name:<12} Initial: {placements[name].logical_to_physical.tolist()}")
    print(f"{'':12} Final:   {compiled.layout.final_index_layout()}")

print("\nVerification")
print("-" * 70)
print("Standard encodings against Qiskit Nature:  PASSED")
print("Optimization objective consistency:        PASSED")
print(f"Logical product-formula covariance:        {covariance_status}")

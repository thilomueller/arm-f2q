"""Optimize fermion-to-qubit mappings for QDrift Hamiltonian simulation.

QDrift samples Pauli terms with probabilities proportional to the
absolute values of their coefficients. Minimizing the coefficient-
weighted Pauli weight therefore reduces the expected number of
entangling gates required to implement the sampled Pauli rotations.

This example compares conventional mappings with ARM mappings optimized
for both unweighted and coefficient-weighted mean Pauli weight.
"""

import numpy as np

from qiskit import transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import QDrift

from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.hamiltonians.lattices import (
    BoundaryCondition,
    SquareLattice,
)
from qiskit_nature.second_q.mappers import (
    JordanWignerMapper,
    BravyiKitaevMapper,
    ParityMapper,
)

from f2q_mapper.ansatzes import GridCheckerboardCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.interop.qiskit import (
    from_sparse_pauli_op,
    to_sparse_pauli_op,
)
from f2q_mapper.mappings import CNOTMapping
from f2q_mapper.metrics import MeanPauliWeight
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


# Fermi-Hubbard Hamiltonian

rows = 4
cols = 4

hopping = 1.0
interaction = 12.0

lattice = SquareLattice(
    rows=rows,
    cols=cols,
    boundary_condition=BoundaryCondition.OPEN,
)

model = FermiHubbardModel(
    lattice=lattice.uniform_parameters(
        uniform_interaction=-hopping,
        uniform_onsite_potential=0.0,
    ),
    onsite_interaction=interaction,
)

fermionic_hamiltonian = model.second_q_op()


# Conventional fermion-to-qubit mappings

mappers = {
    "Jordan-Wigner": JordanWignerMapper(),
    "Bravyi-Kitaev": BravyiKitaevMapper(),
    "Parity": ParityMapper(),
}

hamiltonians = {}

for name, mapper in mappers.items():
    hamiltonian = mapper.map(fermionic_hamiltonian).simplify()

    # Remove the identity contribution, which only generates
    # a global phase and does not require quantum gates.
    nonidentity = np.any(
        hamiltonian.paulis.x | hamiltonian.paulis.z,
        axis=1,
    )

    hamiltonians[name] = hamiltonian[nonidentity]

reference = hamiltonians["Jordan-Wigner"]
operator = from_sparse_pauli_op(reference)

n_qubits = reference.num_qubits
coefficient_norm = np.sum(np.abs(reference.coeffs))


# Mapping ansatz and optimization settings

ansatz = GridCheckerboardCNOTAnsatz.build(
    rows=rows,
    cols=2 * cols,
    rounds=3,
)

backend = CPUBackend()
packed_operator = pack_pauli_operator(operator)

# Alternatively, use the CUDA backend:
#
# from f2q_mapper.backends.cuda import (
#     CUDABackend,
#     upload_pauli_operator,
# )
#
# backend = CUDABackend()
# packed_operator = upload_pauli_operator(pack_pauli_operator(operator))

config = ARMOptimizationConfig(
    steps=150,
    samples_per_step=128,
    learning_rate=0.15,
    init_logit_value=-1.0,
    seed=42,
    log_to_terminal=True,
    print_every=10,
)


# QDrift settings

evolution_time = 0.1
reps = 4
n_trials = 150

n_samples = int(
    np.ceil(2 * coefficient_norm**2 * evolution_time**2 * reps)
)


# Problem summary

print("\nQDrift mapping optimization")
print("-" * 70)
print(f"Fermi-Hubbard lattice:   {rows} x {cols}")
print(f"Hopping (t):             {hopping}")
print(f"Interaction (U):         {interaction}")
print(f"Number of qubits:        {n_qubits}")
print(f"Pauli terms:             {len(reference)}")
print(f"Coefficient 1-norm:      {coefficient_norm:.4f}")
print(f"Evolution time:          {evolution_time}")
print(f"QDrift repetitions:      {reps}")
print(f"QDrift samples:          {n_samples}")
print(f"Circuit realizations:    {n_trials}")
print("Hardware connectivity:   All-to-all")


# Optimize unweighted and coefficient-weighted Pauli weight

metrics = {
    "ARM (PW)": MeanPauliWeight(coefficient_power=0),
    "ARM (CPW)": MeanPauliWeight(coefficient_power=1),
}

for name, metric in metrics.items():
    print(f"\nOptimizing {name}")
    print("-" * 70)

    objective = CircuitMetricObjective(
        packed_operator,
        ansatz,
        metric,
        backend,
    )

    result = ARMOptimizer(objective, config).optimize()

    mapping = CNOTMapping(ansatz, result.best_mask)
    mapped_operator = mapping.transform(operator)

    hamiltonians[name] = to_sparse_pauli_op(
        mapped_operator,
        simplify=False,
    )

    # CNOT conjugation preserves the multiset of coefficient
    # magnitudes, but may change the ordering of Pauli terms.
    np.testing.assert_allclose(
        np.sort(np.abs(hamiltonians[name].coeffs)),
        np.sort(np.abs(reference.coeffs)),
    )


# Compare structural Hamiltonian properties

print("\nHamiltonian properties")
print("-" * 70)

print(
    f"{'Mapping':<20}"
    f"{'Mean PW':>12}"
    f"{'Weighted PW':>14}"
    f"{'Expected CX':>16}"
)

print("-" * 70)

for name, hamiltonian in hamiltonians.items():
    weights = np.count_nonzero(
        hamiltonian.paulis.x | hamiltonian.paulis.z,
        axis=1,
    )

    coefficients = np.abs(hamiltonian.coeffs)

    mean_pw = np.mean(weights)
    weighted_pw = np.average(weights, weights=coefficients)

    expected_cx = 2 * n_samples * (weighted_pw - 1)

    print(
        f"{name:<20}"
        f"{mean_pw:>12.4f}"
        f"{weighted_pw:>14.4f}"
        f"{expected_cx:>16.2f}"
    )


# Synthesize and compile QDrift circuits

basis_gates = ["rz", "sx", "x", "cx"]

print("\nCompiled QDrift circuits")
print("-" * 94)

print(
    f"{'Mapping':<20}"
    f"{'Raw CX':>12}"
    f"{'Compiled CX':>14}"
    f"{'Total gates':>14}"
    f"{'2Q depth':>12}"
    f"{'Depth':>12}"
)

print("-" * 94)

for name, hamiltonian in hamiltonians.items():
    circuit_metrics = []

    for seed in range(n_trials):
        synthesis = QDrift(
            reps=reps,
            seed=seed,
            cx_structure="chain",
            preserve_order=True,
        )

        evolution = PauliEvolutionGate(
            hamiltonian,
            time=evolution_time,
            synthesis=synthesis,
        )

        circuit = evolution.definition

        # Translate into the target gate set without optimization.
        raw = transpile(
            circuit,
            basis_gates=basis_gates,
            optimization_level=0,
            seed_transpiler=42,
        )

        # Apply Qiskit's circuit optimizations.
        compiled = transpile(
            circuit,
            basis_gates=basis_gates,
            optimization_level=3,
            seed_transpiler=42,
        )

        circuit_metrics.append([
            raw.count_ops().get("cx", 0),
            compiled.count_ops().get("cx", 0),
            compiled.size(),
            compiled.depth(
                filter_function=lambda inst: len(inst.qubits) == 2
            ),
            compiled.depth(),
        ])

    averages = np.mean(circuit_metrics, axis=0)

    raw_cx, compiled_cx, total_gates, depth_2q, depth = averages

    print(
        f"{name:<20}"
        f"{raw_cx:>12.1f}"
        f"{compiled_cx:>14.1f}"
        f"{total_gates:>14.1f}"
        f"{depth_2q:>12.1f}"
        f"{depth:>12.1f}"
    )

print("-" * 94)
print(f"All circuit metrics are averaged over {n_trials} realizations.")

"""Optimize the mean Pauli weight of an eight-qubit Hamiltonian.

Starting from a Hamiltonian of single-qubit Z operators, we construct
a scrambled representation using CNOT gates. ARM is then used to find
a mapping that reduces its mean Pauli weight.

The global optimum is known in this example: a mean Pauli weight of 1.
"""

import numpy as np

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.mappings import CNOTMapping, LinearEncoding
from f2q_mapper.metrics import MeanPauliWeight
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


# Construct the Hamiltonian
# ---------------------------------------------------------------------

n_qubits = 8

# H = Z_0 + Z_1 + ... + Z_7
reference_operator = SymplecticPauliOperator.from_pauli_strings([
    ("I" * i + "Z" + "I" * (n_qubits - i - 1), 1.0)
    for i in range(n_qubits)
])

# Scramble the Hamiltonian using two layers of nearest-neighbor CNOTs.
# Reversing this transformation restores the original mean weight of 1.
scrambling_gates = [
    (0, 1), (2, 3), (4, 5), (6, 7),
    (1, 2), (3, 4), (5, 6),
]

scrambler = LinearEncoding.from_cnot_gates(
    n_qubits,
    reversed(scrambling_gates),
)

operator = scrambler.transform(reference_operator)


# Define the optimization problem
# ---------------------------------------------------------------------

ansatz = LineBrickwallCNOTAnsatz.build(
    n_qubits,
    rounds=2,
    include_reverse=False,
)

backend = CPUBackend()
metric = MeanPauliWeight()

objective = CircuitMetricObjective(
    pack_pauli_operator(operator),
    ansatz,
    metric,
    backend,
)


# Verify that the ansatz contains a globally optimal mapping.
# This mask is only used for verification, not for optimization.
known_optimum = 1.0

witness_mask = np.zeros(ansatz.n_parameters, dtype=np.uint8)
witness_mask[:len(scrambling_gates)] = 1

np.testing.assert_allclose(
    objective.evaluate_mask(witness_mask),
    known_optimum,
)


# Optimize the mapping
# ---------------------------------------------------------------------

config = ARMOptimizationConfig(
    steps=100,
    samples_per_step=64,
    learning_rate=0.15,
    seed=7,
    log_to_terminal=True,
    print_every=10,
)

print(
    f"\nKnown-optimum problem: {n_qubits} qubits, "
    f"{ansatz.n_parameters} candidate CNOTs"
)

optimizer = ARMOptimizer(objective, config)
result = optimizer.optimize()


# Construct and apply the optimized mapping
# ---------------------------------------------------------------------

mapping = CNOTMapping(ansatz, result.best_mask)
encoding = LinearEncoding.from_cnot_mapping(mapping)

mapped_operator = mapping.transform(operator)


# Verify the optimized representation
# ---------------------------------------------------------------------

# The CNOT circuit and the binary encoding matrix represent
# the same transformation.
assert encoding.transform(operator).structurally_equal(mapped_operator)

# Independently evaluate the objective on the transformed Hamiltonian.
mapped_weight = backend.evaluate_metric(
    pack_pauli_operator(mapped_operator),
    metric,
)

np.testing.assert_allclose(mapped_weight, result.best_loss)


# Report the results
# ---------------------------------------------------------------------

optimality_gap = result.best_loss - known_optimum
reduction = 100 * (1 - result.best_loss / result.reference_loss)
selected_cnots = int(result.best_mask.sum())

print("\nOptimization summary")
print("-" * 45)
print(f"Reference mean weight: {result.reference_loss:10.4f}")
print(f"Best mean weight:      {result.best_loss:10.4f}")
print(f"Known optimum:         {known_optimum:10.4f}")
print(f"Optimality gap:        {optimality_gap:10.4f}")
print(f"Reduction:             {reduction:9.2f}%")
print(f"Selected CNOTs:        {selected_cnots:10d}")
print(f"Runtime (s):           {result.total_wall_time_sec:10.3f}")

print("\nRelative encoding matrix:")
print(encoding.matrix)

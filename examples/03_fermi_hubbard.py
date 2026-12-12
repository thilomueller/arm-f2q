
"""Learn a low-weight mapping for a spinful 4 x 3 Fermi-Hubbard lattice.

This example constructs an open-boundary Fermi-Hubbard Hamiltonian with
Qiskit Nature and compares three standard fermion-to-qubit mappings with
an ARM-optimized mapping.

Starting from the Jordan-Wigner representation, ARM optimizes a
parameterized CNOT circuit to minimize the mean Pauli weight.

The resulting mappings are compared in terms of their mean Pauli weight,
maximum Pauli weight, and full Pauli-weight distribution.
"""

import numpy as np

from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.hamiltonians.lattices import (
    BoundaryCondition,
    SquareLattice,
)
from qiskit_nature.second_q.mappers import (
    BravyiKitaevMapper,
    JordanWignerMapper,
    ParityMapper,
)

from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.interop.qiskit import from_sparse_pauli_op
from f2q_mapper.mappings import CNOTMapping
from f2q_mapper.metrics import MeanPauliWeight
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


# Define the Fermi-Hubbard model
# ---------------------------------------------------------------------

rows, cols = 4, 3
hopping = 1.0
onsite_interaction = 4.0

lattice = SquareLattice(
    rows=rows,
    cols=cols,
    edge_parameter=-hopping,
    onsite_parameter=0.0,
    boundary_condition=BoundaryCondition.OPEN,
)

fermionic_hamiltonian = FermiHubbardModel(
    lattice,
    onsite_interaction=onsite_interaction,
).second_q_op()


# Apply standard fermion-to-qubit mappings
# ---------------------------------------------------------------------

mappers = {
    "JW": JordanWignerMapper(),
    "BK": BravyiKitaevMapper(),
    "Parity": ParityMapper(),
}

operators = {
    name: from_sparse_pauli_op(
        mapper.map(fermionic_hamiltonian),
        atol=1e-8,
    )
    for name, mapper in mappers.items()
}

# Use the Jordan-Wigner representation as the starting point for ARM.
reference_operator = operators["JW"]
n_qubits = reference_operator.n_qubits


# Define the optimization problem
# ---------------------------------------------------------------------

ansatz = LineBrickwallCNOTAnsatz.build(
    n_qubits,
    rounds=4,
)

metric = MeanPauliWeight()

backend = CPUBackend()
packed_operator = pack_pauli_operator(reference_operator)

# For CUDA, replace the previous two lines with:
#
# from f2q_mapper.backends.cuda import CUDABackend, upload_pauli_operator
#
# backend = CUDABackend()
# packed_operator = upload_pauli_operator(
#     pack_pauli_operator(reference_operator)
# )

objective = CircuitMetricObjective(
    packed_operator,
    ansatz,
    metric,
    backend,
)


# Optimize the mapping
# ---------------------------------------------------------------------

config = ARMOptimizationConfig(
    steps=100,
    samples_per_step=64,
    learning_rate=0.15,
    init_logit_value=-1.0,
    seed=42,
    log_to_terminal=True,
    print_every=10,
)

print("\nFermi-Hubbard mapping optimization")
print("-" * 45)
print(f"Lattice:             {rows} x {cols}")
print(f"Hopping (t):         {hopping}")
print(f"Interaction (U):     {onsite_interaction}")
print(f"Number of qubits:    {n_qubits}")
print(f"Candidate CNOTs:     {ansatz.n_parameters}")
print()

optimizer = ARMOptimizer(objective, config)
result = optimizer.optimize()


# Construct and apply the optimized mapping
# ---------------------------------------------------------------------

mapping = CNOTMapping(ansatz, result.best_mask)
mapped_operator = mapping.transform(reference_operator)

operators["ARM"] = mapped_operator


# Evaluate the mappings
# ---------------------------------------------------------------------

# The weight of a Pauli string is the number of qubits on which
# it acts nontrivially, i.e., with an X, Y, or Z operator.
weights = {
    name: np.count_nonzero(operator.x_bits | operator.z_bits, axis=1)
    for name, operator in operators.items()
}

# Exclude identity terms from the Pauli-weight statistics.
weights = {
    name: weight_array[weight_array > 0]
    for name, weight_array in weights.items()
}

mean_weights = {
    name: weight_array.mean()
    for name, weight_array in weights.items()
}

# Verify that the transformed operator attains the reported objective.
np.testing.assert_allclose(mean_weights["ARM"], result.best_loss)


# Compare the mappings
# ---------------------------------------------------------------------

mapping_names = {
    "JW": "Jordan-Wigner",
    "BK": "Bravyi-Kitaev",
    "Parity": "Parity",
    "ARM": "ARM",
}

reference_weight = mean_weights["JW"]

print("\nMapping comparison")
print("-" * 64)
print(
    f"{'Mapping':<16}"
    f"{'Mean weight':>14}"
    f"{'Max weight':>14}"
    f"{'Reduction vs JW':>20}"
)
print("-" * 64)

for name, weight_array in weights.items():
    mean_weight = mean_weights[name]
    max_weight = weight_array.max()
    reduction = 100 * (1 - mean_weight / reference_weight)

    print(
        f"{mapping_names[name]:<16}"
        f"{mean_weight:14.3f}"
        f"{max_weight:14d}"
        f"{reduction:19.2f}%"
    )

print("-" * 64)


# Report the Pauli-weight distributions
# ---------------------------------------------------------------------

n_terms = len(weights["JW"])
max_weight = max(weight_array.max() for weight_array in weights.values())

print(f"\nPauli-weight distribution ({n_terms} nonidentity Pauli terms)")
print("-" * 60)
print(
    f"{'Pauli weight':>12}"
    + "".join(f"{name:>12}" for name in weights)
)
print("-" * 60)

for weight in range(1, max_weight + 1):
    counts = [
        np.count_nonzero(weight_array == weight)
        for weight_array in weights.values()
    ]

    print(
        f"{weight:12d}"
        + "".join(f"{count if count else '-':>12}" for count in counts)
    )

print("-" * 60)
print(
    f"{'Total terms':>12}"
    + "".join(f"{len(weight_array):12d}" for weight_array in weights.values())
)


# Report the optimization statistics
# ---------------------------------------------------------------------

print("\nOptimization statistics")
print("-" * 45)
print(f"Candidate CNOTs:     {ansatz.n_parameters:10d}")
print(f"Selected CNOTs:      {int(result.best_mask.sum()):10d}")
print(f"Runtime (s):         {result.total_wall_time_sec:10.3f}")

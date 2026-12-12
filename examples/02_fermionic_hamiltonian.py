
"""Optimize the fermion-to-qubit mapping of a molecular Hamiltonian.

This example constructs the electronic Hamiltonian of lithium hydride
(LiH) in the STO-3G basis using PySCF and Qiskit Nature.

Starting from the Jordan-Wigner representation, ARM optimizes a
parameterized CNOT circuit to minimize the mean Pauli weight.

The learned mapping is compared with Jordan-Wigner, Bravyi-Kitaev,
and Parity using several Pauli-weight metrics. The example also
demonstrates how to extract and apply the binary encoding matrix.
"""

import gc

import numpy as np

from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import (
    BravyiKitaevMapper,
    JordanWignerMapper,
    ParityMapper,
)
from qiskit_nature.units import DistanceUnit

from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.interop.qiskit import (
    canonical_sparse_pauli_op,
    from_sparse_pauli_op,
)
from f2q_mapper.mappings import CNOTMapping, LinearEncoding
from f2q_mapper.metrics import MeanPauliWeight, MaxPauliWeight
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


# Define the molecular Hamiltonian
# ---------------------------------------------------------------------

molecule = "LiH"
bond_length = 1.6
basis = "sto-3g"

geometry = f"Li 0 0 0; H 0 0 {bond_length}"

driver = PySCFDriver(
    atom=geometry,
    basis=basis,
    unit=DistanceUnit.ANGSTROM,
)

problem = driver.run()

# Release PySCF resources before interpreter shutdown.
del driver
gc.collect()

# Retain the full orbital space without freezing core orbitals
# or applying an active-space reduction.
fermionic_hamiltonian = problem.hamiltonian.second_q_op()


# Apply standard fermion-to-qubit mappings
# ---------------------------------------------------------------------

mappers = {
    "JW": JordanWignerMapper(),
    "BK": BravyiKitaevMapper(),
    "Parity": ParityMapper(),
}

operators = {}

for name, mapper in mappers.items():
    qubit_operator = mapper.map(fermionic_hamiltonian)

    # Combine identical Pauli strings and remove negligible coefficients
    # before evaluating mapping-dependent metrics.
    qubit_operator = canonical_sparse_pauli_op(
        qubit_operator,
        cutoff=1e-8,
    )

    operators[name] = from_sparse_pauli_op(
        qubit_operator,
        simplify=False,
    )

# Use the Jordan-Wigner representation as the starting point for ARM.
reference_operator = operators["JW"]

n_qubits = reference_operator.n_qubits
n_electrons = sum(problem.num_particles)
n_orbitals = problem.num_spatial_orbitals

n_terms = np.count_nonzero(
    np.any(reference_operator.x_bits | reference_operator.z_bits, axis=1)
)


# Define the optimization problem
# ---------------------------------------------------------------------

ansatz = LineBrickwallCNOTAnsatz.build(
    n_qubits,
    rounds=3,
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
    samples_per_step=128,
    learning_rate=0.15,
    init_logit_value=-1.0,
    seed=42,
    log_to_terminal=True,
    print_every=10,
)

print("\nMolecular mapping optimization")
print("-" * 50)
print(f"Molecule:                {molecule}")
print(f"Basis:                   {basis.upper()}")
print(f"Bond length:             {bond_length:.3f} Angstrom")
print(f"Number of electrons:     {n_electrons}")
print(f"Spatial orbitals:        {n_orbitals}")
print(f"Number of qubits:        {n_qubits}")
print(f"Nonidentity Pauli terms: {n_terms}")
print(f"Candidate CNOTs:         {ansatz.n_parameters}")
print("Objective:               Mean Pauli weight")
print()

optimizer = ARMOptimizer(objective, config)
result = optimizer.optimize()


# Construct and apply the optimized mapping
# ---------------------------------------------------------------------

mapping = CNOTMapping(ansatz, result.best_mask)

# Represent the CNOT transformation as a binary encoding matrix.
encoding = LinearEncoding.from_cnot_mapping(mapping)

mapped_operator = encoding.transform(reference_operator)

operators["ARM"] = mapped_operator


# Evaluate the mappings
# ---------------------------------------------------------------------

# ARM optimizes the unweighted mean Pauli weight. Additional metrics
# characterize the learned mapping beyond the optimization objective.
mean_metric = MeanPauliWeight()
weighted_metric = MeanPauliWeight(coefficient_power=1)
max_metric = MaxPauliWeight()

# Evaluate the final operators on the CPU, independently of the
# backend used during optimization.
evaluation_backend = CPUBackend()

mean_weights = {}
weighted_means = {}
max_weights = {}

for name, operator in operators.items():
    packed = pack_pauli_operator(operator)

    mean_weights[name] = evaluation_backend.evaluate_metric(
        packed, mean_metric
    )

    weighted_means[name] = evaluation_backend.evaluate_metric(
        packed, weighted_metric
    )

    max_weights[name] = evaluation_backend.evaluate_metric(
        packed, max_metric
    )


# Verify the optimized representation
# ---------------------------------------------------------------------

# The CNOT circuit and the binary encoding matrix must induce
# the same transformation of the reference Hamiltonian.
assert mapping.transform(reference_operator).structurally_equal(
    mapped_operator
)

# The independently evaluated metrics must agree with the optimizer.
np.testing.assert_allclose(mean_weights["JW"], result.reference_loss)
np.testing.assert_allclose(mean_weights["ARM"], result.best_loss)

# An invertible encoding transformation preserves the number of
# distinct nonidentity Pauli terms in a canonical Hamiltonian.
for operator in operators.values():
    operator_terms = np.count_nonzero(
        np.any(operator.x_bits | operator.z_bits, axis=1)
    )

    assert operator_terms == n_terms


# Compare the mappings
# ---------------------------------------------------------------------

mapping_names = {
    "JW": "Jordan-Wigner",
    "BK": "Bravyi-Kitaev",
    "Parity": "Parity",
    "ARM": "ARM",
}

reference_weight = mean_weights["JW"]

print("\nMapping comparison (lower is better, identity excluded)")
print("-" * 76)
print(
    f"{'Mapping':<16}"
    f"{'Mean weight':>13}"
    f"{'Weighted mean':>15}"
    f"{'Max weight':>12}"
    f"{'Reduction vs JW':>20}"
)
print("-" * 76)

for name in operators:
    reduction = 100 * (1 - mean_weights[name] / reference_weight)

    print(
        f"{mapping_names[name]:<16}"
        f"{mean_weights[name]:13.4f}"
        f"{weighted_means[name]:15.4f}"
        f"{max_weights[name]:12.0f}"
        f"{reduction:19.2f}%"
    )

print("-" * 76)


# Report the optimization results
# ---------------------------------------------------------------------

mean_reduction = 100 * (
    1 - mean_weights["ARM"] / mean_weights["JW"]
)

max_reduction = 100 * (
    1 - max_weights["ARM"] / max_weights["JW"]
)

selected_cnots = int(result.best_mask.sum())

print("\nOptimization summary")
print("-" * 50)

print(
    f"Mean weight:           "
    f"{mean_weights['JW']:.4f} -> {mean_weights['ARM']:.4f}"
    f"  ({-mean_reduction:+.2f}%)"
)

print(
    f"Maximum weight:        "
    f"{max_weights['JW']:.0f} -> {max_weights['ARM']:.0f}"
    f"  ({-max_reduction:+.2f}%)"
)

print(
    f"Selected CNOTs:        "
    f"{selected_cnots} / {ansatz.n_parameters}"
)

print(f"Runtime:               {result.total_wall_time_sec:.3f} s")


# Report the verification results
# ---------------------------------------------------------------------

print("\nVerification")
print("-" * 50)
print("CNOT / encoding matrix equivalence:    PASSED")
print("Objective consistency:                 PASSED")
print("Pauli term count preservation:         PASSED")


# Display the learned encoding
# ---------------------------------------------------------------------

print("\nBinary encoding matrix (relative to Jordan-Wigner):")
print(encoding.matrix)

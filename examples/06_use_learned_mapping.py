"""Load and use a published ARM fermion-to-qubit mapping."""

from pathlib import Path

import numpy as np
from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.mappers import JordanWignerMapper

from f2q_mapper.interop.qiskit import from_sparse_pauli_op, to_sparse_pauli_op
from f2q_mapper.mappings import LinearEncoding


# Load a published ARM mapping for H2.
path = (
    Path(__file__).resolve().parents[1]
    / "data/mappings/molecular/sto3g/h2"
    / "mst_cnot_cost/grid/line_brickwall/seed_0"
)

# This bundle uses canonical (identity) mode enumeration.
# The relative and absolute encoding matrices therefore coincide.
encoding = LinearEncoding.from_mapping_bundle(path)


# Define an illustrative fermionic Hamiltonian on four modes.
hamiltonian = FermionicOp({
    "+_0 -_0": -0.5,
    "+_2 -_2": -0.5,
    "+_0 -_1": -1.0,
    "+_1 -_0": -1.0,
    "+_2 -_3": -1.0,
    "+_3 -_2": -1.0,
    "+_0 -_0 +_2 -_2": 2.0,
}, num_spin_orbitals=4)


# Map the fermionic Hamiltonian to qubits.
hamiltonian_jw = JordanWignerMapper().map(hamiltonian)

hamiltonian_arm = to_sparse_pauli_op(
    encoding.transform(from_sparse_pauli_op(hamiltonian_jw))
)


# Encode and decode a fermionic occupation vector.
occupations = np.array([1, 0, 1, 0], dtype=np.uint8)

encoded = encoding.encode(occupations)
decoded = encoding.decode(encoded)


# Display the results.
print("Published ARM mapping")
print("-" * 70)

print("\nEncoding matrix:")
print(encoding.matrix)

print("\nFermionic Hamiltonian:")
print(hamiltonian)

print("\nJordan-Wigner Hamiltonian:")
print(hamiltonian_jw)

print("\nARM Hamiltonian:")
print(hamiltonian_arm)

print("\nOccupation encoding and decoding")
print("-" * 70)
print("Fermionic occupations:  ", occupations)
print("Encoded qubit bits:     ", encoded)
print("Decoded occupations:    ", decoded)

np.testing.assert_array_equal(decoded, occupations)
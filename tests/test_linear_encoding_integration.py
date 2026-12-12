"""Check the new matrix API against existing signed CNOT replay and JW algebra."""
from itertools import product
import numpy as np
from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.mappings import CNOTMapping, LinearEncoding
from f2q_mapper.interop.qiskit import to_sparse_pauli_op


def test_signed_transform_matches_original_core():
    rng = np.random.default_rng(31)
    n = 4
    ansatz = LineBrickwallCNOTAnsatz.build(n, rounds=3)
    labels = [''.join(p) for p in product('IXYZ', repeat=n)]
    op = SymplecticPauliOperator.from_pauli_strings(list(zip(labels, rng.normal(size=len(labels)))))
    for _ in range(10):
        mapping = CNOTMapping(ansatz, rng.integers(0, 2, ansatz.n_parameters))
        encoding = LinearEncoding.from_cnot_mapping(mapping)
        assert encoding.transform(op).structurally_equal(mapping.transform(op))


def test_majorana_anticommutators():
    n = 4
    enc = LinearEncoding.from_cnot_gates(n, [(0, 1), (2, 0), (3, 1), (1, 2)])
    labels = ['Z' * j + a + 'I' * (n-j-1) for j in range(n) for a in ('X', 'Y')]
    matrices = [to_sparse_pauli_op(enc.transform(SymplecticPauliOperator.from_pauli_strings([(label, 1.)]))).to_matrix()
                for label in labels]
    eye = np.eye(2**n)
    for i, a in enumerate(matrices):
        for j, b in enumerate(matrices):
            np.testing.assert_allclose(a @ b + b @ a, 2 * eye if i == j else 0, atol=1e-12)

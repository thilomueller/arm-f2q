from __future__ import annotations

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.hamiltonians import FermiHubbardModel
from qiskit_nature.second_q.hamiltonians.lattices import (
    BoundaryCondition,
    LineLattice,
)
from qiskit_nature.second_q.mappers import JordanWignerMapper

from f2q_mapper.ansatzes import GridCheckerboardCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.hardware import grid_topology, identity_placement
from f2q_mapper.interop.qiskit import (
    from_sparse_pauli_op,
    to_sparse_pauli_op,
)
from f2q_mapper.mappings import LearnedCNOTMappingResult
from f2q_mapper.metrics import MSTCNOTCost
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


def test_qiskit_nature_to_exact_learned_hamiltonian_pipeline():
    lattice = LineLattice(
        num_nodes=2,
        edge_parameter=-1.0,
        onsite_parameter=0.0,
        boundary_condition=BoundaryCondition.OPEN,
    )
    fermionic_hamiltonian = FermiHubbardModel(
        lattice=lattice,
        onsite_interaction=4.0,
    ).second_q_op()
    reference_qiskit = JordanWignerMapper().map(fermionic_hamiltonian)
    reference_operator = from_sparse_pauli_op(reference_qiskit)

    topology = grid_topology(2, 2)
    placement = identity_placement(
        reference_operator.n_qubits,
        n_physical_qubits=topology.n_qubits,
    )
    ansatz = GridCheckerboardCNOTAnsatz.build(
        2,
        2,
        rounds=1,
        include_reverse=True,
    )
    metric = MSTCNOTCost(topology)
    backend = CPUBackend()
    objective = CircuitMetricObjective(
        packed_operator=pack_pauli_operator(reference_operator),
        ansatz=ansatz,
        metric=metric,
        backend=backend,
        placement=placement,
    )
    optimization_result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=3,
            samples_per_step=2,
            seed=4,
            print_every=0,
        ),
    ).optimize()

    learned = LearnedCNOTMappingResult.from_optimization(
        reference_operator,
        ansatz,
        optimization_result,
        placement=placement,
    )
    learned_qiskit = to_sparse_pauli_op(learned.operator, simplify=False)
    direct_loss = backend.evaluate_metric(
        pack_pauli_operator(learned.operator),
        metric,
        placement=placement,
    )

    assert isinstance(learned_qiskit, SparsePauliOp)
    assert learned.operator.n_terms == reference_operator.n_terms
    assert np.isclose(
        objective.evaluate_mask(optimization_result.best_mask),
        optimization_result.best_loss,
    )
    assert np.isclose(direct_loss, optimization_result.best_loss)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(learned_qiskit.to_matrix()),
        np.linalg.eigvalsh(reference_qiskit.to_matrix()),
        atol=1e-10,
    )

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit.transpiler import CouplingMap

from f2q_mapper.interop.qiskit.topology import (
    topology_from_coupling_map,
    topology_from_qiskit_hardware,
)


def _edge_set(edges) -> set[tuple[int, int]]:
    return {(int(left), int(right)) for left, right in np.asarray(edges)}


def _grid_edges(rows: int, cols: int) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for row in range(rows):
        for col in range(cols):
            qubit = row * cols + col
            if col + 1 < cols:
                edges.append((qubit, qubit + 1))
            if row + 1 < rows:
                edges.append((qubit, qubit + cols))
    return edges


def test_coupling_map_line_grid_complete_and_generic_conversion():
    line = topology_from_coupling_map(CouplingMap.from_line(4))
    grid = topology_from_coupling_map(CouplingMap(_grid_edges(2, 3)), shape=(2, 3))
    complete = topology_from_coupling_map(CouplingMap.from_full(4))
    generic = topology_from_coupling_map(CouplingMap([(0, 1), (0, 2), (0, 3)]))

    assert line.kind == "line"
    assert line.distances[0, 3] == 3
    assert grid.kind == "grid"
    assert grid.shape == (2, 3)
    assert complete.kind == "complete"
    assert complete.undirected_edges.shape == (6, 2)
    assert generic.kind == "generic"


def test_coupling_map_preserves_directed_edges_and_isolated_qubits():
    coupling_map = CouplingMap([(0, 1), (1, 2)])
    coupling_map.add_physical_qubit(3)

    topology = topology_from_coupling_map(coupling_map)

    assert topology.n_qubits == 4
    assert _edge_set(topology.directed_edges) == {(0, 1), (1, 2)}
    assert _edge_set(topology.undirected_edges) == {(0, 1), (1, 2)}
    assert topology.distances[2, 0] == 2
    assert np.isinf(topology.distances[0, 3])


def test_backend_like_hardware_preserves_reported_qubit_count():
    class BackendLike:
        coupling_map = [(0, 1), (1, 2)]
        num_qubits = 4

    topology = topology_from_qiskit_hardware(BackendLike())

    assert topology.n_qubits == 4
    assert np.isinf(topology.distances[0, 3])


def test_qiskit_topology_rejects_invalid_inputs():
    with pytest.raises(TypeError, match="CouplingMap"):
        topology_from_coupling_map(object())

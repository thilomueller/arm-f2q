from __future__ import annotations

import numpy as np
import pytest

from f2q_mapper.hardware import (
    QubitPlacement,
    complete_topology,
    grid_topology,
    identity_placement,
    line_topology,
    placement_from_sequence,
    topology_from_edges,
    validate_hardware_mapping,
)


def _edge_set(edges) -> set[tuple[int, int]]:
    return {(int(left), int(right)) for left, right in np.asarray(edges)}


def test_topology_normalizes_edges_and_keeps_directed_information():
    topology = topology_from_edges(
        4,
        [(1, 0), (0, 1), (1, 0), (2, 3)],
    )

    assert topology.kind == "generic"
    assert _edge_set(topology.directed_edges) == {(0, 1), (1, 0), (2, 3)}
    assert _edge_set(topology.undirected_edges) == {(0, 1), (2, 3)}
    assert np.isinf(topology.distances[0, 2])
    assert not topology.directed_edges.flags.writeable
    assert not topology.distances.flags.writeable


def test_line_grid_and_complete_topologies_use_expected_distances():
    line = line_topology(5)
    grid = grid_topology(2, 3)
    complete = complete_topology(4)

    expected_line = np.abs(
        np.arange(5, dtype=np.int64)[:, None]
        - np.arange(5, dtype=np.int64)[None, :]
    )
    assert line.kind == "line"
    assert np.array_equal(line.distances, expected_line)

    assert grid.kind == "grid"
    assert grid.shape == (2, 3)
    assert grid.distances[0, 5] == 3
    assert grid.distances[1, 4] == 1

    assert complete.kind == "complete"
    assert np.array_equal(np.diag(complete.distances), np.zeros(4))
    assert np.all(complete.distances[np.triu_indices(4, 1)] == 1)


def test_topology_rejects_invalid_shapes_kinds_and_edges():
    with pytest.raises(ValueError, match="multiply"):
        topology_from_edges(4, [(0, 1)], shape=(2, 3))
    with pytest.raises(ValueError, match="kind='complete'"):
        topology_from_edges(4, [(0, 1)], kind="complete")
    with pytest.raises(ValueError, match="kind must be one of"):
        topology_from_edges(4, [(0, 1)], kind="heavy_hex")
    with pytest.raises(ValueError, match="self edges"):
        topology_from_edges(2, [(0, 0)])


def test_placement_validates_injective_logical_to_physical_mapping():
    placement = placement_from_sequence([2, 0, 4], n_physical_qubits=5)

    assert placement.n_logical == 3
    assert placement.n_physical == 5
    assert placement.active_physical_qubits.tolist() == [2, 0, 4]
    assert placement.physical_to_logical.tolist() == [1, -1, 0, -1, 2]
    assert not placement.logical_to_physical.flags.writeable

    identity = identity_placement(3)
    assert isinstance(identity, QubitPlacement)
    assert identity.logical_to_physical.tolist() == [0, 1, 2]

    with pytest.raises(ValueError, match="injective"):
        placement_from_sequence([0, 0])
    with pytest.raises(ValueError, match="out-of-range"):
        placement_from_sequence([0, 3], n_physical_qubits=3)


def test_topology_accepts_valid_explicit_kinds():
    line = topology_from_edges(3, [(0, 1), (1, 2)], kind="line")
    grid = topology_from_edges(
        4,
        [(0, 1), (0, 2), (1, 3), (2, 3)],
        kind="GRID",
        shape=(2, 2),
    )
    complete = topology_from_edges(
        3,
        [(0, 1), (0, 2), (1, 2)],
        kind="complete",
    )
    generic = topology_from_edges(4, [(0, 1), (2, 3)], kind="generic")

    assert line.kind == "line"
    assert grid.kind == "grid"
    assert complete.kind == "complete"
    assert generic.kind == "generic"


def test_validate_hardware_mapping_accepts_active_subset_on_larger_hardware():
    topology = grid_topology(2, 3)
    placement = placement_from_sequence([1, 3, 5], n_physical_qubits=6)

    validate_hardware_mapping(
        topology,
        placement,
        operator_n_qubits=3,
        ansatz_n_qubits=3,
    )


def test_validate_hardware_mapping_rejects_out_of_range_physical_qubit():
    topology = grid_topology(2, 3)
    placement = placement_from_sequence([0, 6])

    with pytest.raises(ValueError, match="outside the topology"):
        validate_hardware_mapping(
            topology,
            placement,
            operator_n_qubits=2,
            ansatz_n_qubits=2,
        )


def test_validate_hardware_mapping_allows_ansatz_smaller_than_hardware():
    topology = complete_topology(5)
    placement = placement_from_sequence([2, 4], n_physical_qubits=5)

    validate_hardware_mapping(
        topology,
        placement,
        operator_n_qubits=2,
        ansatz_n_qubits=2,
    )


def test_validate_hardware_mapping_rejects_logical_size_mismatch():
    topology = line_topology(4)
    placement = placement_from_sequence([0, 1], n_physical_qubits=4)

    with pytest.raises(ValueError, match="ansatz_n_qubits"):
        validate_hardware_mapping(
            topology,
            placement,
            operator_n_qubits=2,
            ansatz_n_qubits=3,
        )



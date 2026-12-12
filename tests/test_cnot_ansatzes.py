from __future__ import annotations

import numpy as np
import pytest

import f2q_mapper.ansatzes as ansatzes_module
from f2q_mapper.ansatzes import (
    CompleteGraphCNOTAnsatz,
    EdgeColoredCNOTAnsatz,
    GridCheckerboardCNOTAnsatz,
    LineBrickwallCNOTAnsatz,
    ParameterizedCNOTAnsatz,
)


def _all_pairs(ansatz: ParameterizedCNOTAnsatz) -> list[tuple[int, int]]:
    return [
        (int(control), int(target))
        for control, target in zip(ansatz.controls, ansatz.targets)
    ]


def test_minimal_api_uses_explicit_ansatz_builders():
    constructed = [
        LineBrickwallCNOTAnsatz.build(4, rounds=1),
        GridCheckerboardCNOTAnsatz.build(2, 2, rounds=1),
        CompleteGraphCNOTAnsatz.build(4, rounds=1),
        EdgeColoredCNOTAnsatz.build(
            n_qubits=4,
            edges=[(0, 1), (1, 2)],
            rounds=1,
        ),
    ]

    assert all(isinstance(ansatz, ParameterizedCNOTAnsatz) for ansatz in constructed)
    assert not hasattr(ansatzes_module, "build_cnot_ansatz")


def test_line_brickwall_uses_separate_reverse_micro_layers():
    ansatz = LineBrickwallCNOTAnsatz.build(5, rounds=1, include_reverse=True)

    assert ansatz.n_layers == 4
    assert ansatz.n_parameters == 8
    assert ansatz.layer_pairs(0) == [(0, 1), (2, 3)]
    assert ansatz.layer_pairs(1) == [(1, 0), (3, 2)]
    assert ansatz.layer_pairs(2) == [(1, 2), (3, 4)]
    assert ansatz.layer_pairs(3) == [(2, 1), (4, 3)]


def test_grid_checkerboard_round_has_eight_directed_micro_layers():
    ansatz = GridCheckerboardCNOTAnsatz.build(
        2,
        3,
        rounds=1,
        include_reverse=True,
    )

    assert ansatz.n_layers == 8
    assert ansatz.n_parameters == 14
    assert ansatz.layer_pairs(0) == [(0, 1), (3, 4)]
    assert ansatz.layer_pairs(1) == [(1, 0), (4, 3)]
    assert ansatz.layer_pairs(2) == [(1, 2), (4, 5)]
    assert ansatz.layer_pairs(3) == [(2, 1), (5, 4)]
    assert ansatz.layer_pairs(4) == [(0, 3), (1, 4), (2, 5)]
    assert ansatz.layer_pairs(5) == [(3, 0), (4, 1), (5, 2)]
    assert ansatz.layer_pairs(6) == []
    assert ansatz.layer_pairs(7) == []


def test_edge_colored_ansatz_greedy_layers_are_matchings():
    ansatz = EdgeColoredCNOTAnsatz.build(
        n_qubits=4,
        edges=[(2, 3), (0, 1), (1, 2)],
        rounds=1,
        include_reverse=False,
    )

    assert ansatz.n_layers == 2
    assert ansatz.layer_pairs(0) == [(0, 1), (2, 3)]
    assert ansatz.layer_pairs(1) == [(1, 2)]
    ansatz.validate_matching_layers()


def test_complete_graph_ansatz_covers_all_directed_edges_once_per_round():
    ansatz = CompleteGraphCNOTAnsatz.build(4, rounds=1, include_reverse=True)

    assert ansatz.n_layers == 6
    assert ansatz.n_parameters == 12
    assert set(_all_pairs(ansatz)) == {
        (left, right)
        for left in range(4)
        for right in range(4)
        if left != right
    }
    ansatz.validate_matching_layers()


def test_ansatz_validation_rejects_layer_collisions():
    with pytest.raises(ValueError, match="not a matching"):
        ParameterizedCNOTAnsatz(
            n_qubits=3,
            layer_offsets=np.asarray([0, 2], dtype=np.int32),
            controls=np.asarray([0, 1], dtype=np.int32),
            targets=np.asarray([1, 2], dtype=np.int32),
        )

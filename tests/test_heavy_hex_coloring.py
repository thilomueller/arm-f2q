"""Check core edge coloring on heavy-hex graphs without experiment helpers."""
import numpy as np
import pytest
from qiskit.transpiler import CouplingMap
from f2q_mapper.ansatzes import deterministic_three_edge_color


@pytest.mark.parametrize('distance', [3, 5, 7])
def test_full_heavy_hex_partition(distance):
    edges = [tuple(sorted(map(int, e))) for e in CouplingMap.from_heavy_hex(distance).get_edges()]
    canonical = set(edges)
    layers = deterministic_three_edge_color(edges)
    assert len(layers) == 3
    assert set(e for layer in layers for e in layer) == canonical
    assert sum(map(len, layers)) == len(canonical)
    for layer in layers:
        vertices = [v for e in layer for v in e]
        assert len(vertices) == len(set(vertices))
    shuffled = list(edges)
    np.random.default_rng(42).shuffle(shuffled)
    assert deterministic_three_edge_color(shuffled) == layers

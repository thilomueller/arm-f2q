
import pytest

from f2q_mapper.ansatzes import deterministic_three_edge_color


def assert_partition(edges, layers):
    canonical = {tuple(sorted(edge)) for edge in edges}
    assert len(layers) == 3
    assert {edge for layer in layers for edge in layer} == canonical
    assert sum(map(len, layers)) == len(canonical)
    for layer in layers:
        vertices = [vertex for edge in layer for vertex in edge]
        assert len(vertices) == len(set(vertices))


def test_all_three_by_three_bipartite_subgraphs():
    # Exhaustive small graphs include disconnected graphs, paths and K3,3.
    possible = [(a, b) for a in range(3) for b in range(3, 6)]
    for mask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
        layers = deterministic_three_edge_color(edges)
        assert_partition(edges, layers)
        assert deterministic_three_edge_color([(b, a) for a, b in reversed(edges)] + edges) == layers




@pytest.mark.parametrize('edges,message', [
    ([(0, 0)], 'distinct'),
    ([(-1, 0)], 'nonnegative'),
    ([(0, i) for i in range(1, 5)], 'degree'),
    ([(0, 1), (1, 2), (2, 0)], 'bipartite'),
])
def test_invalid_graphs_fail_without_search(edges, message):
    with pytest.raises(ValueError, match=message):
        deterministic_three_edge_color(edges)

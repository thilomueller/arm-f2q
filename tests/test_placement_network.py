from itertools import permutations

import numpy as np
import pytest

from f2q_mapper.hardware.permutation import PermutationNetwork


@pytest.mark.parametrize("n", range(1, 8))
def test_routes_every_small_permutation(n):
    network = PermutationNetwork.build(n)
    for p in permutations(range(n)):
        np.testing.assert_array_equal(network.decode(network.route(p)), p)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 17, 50, 1250])
def test_identity_disjoint_stages_and_random_decoding(n):
    network = PermutationNetwork.build(n)
    np.testing.assert_array_equal(network.decode(np.zeros(network.n_switches)), np.arange(n))
    for start, stop in zip(network.stage_offsets[:-1], network.stage_offsets[1:]):
        wires = np.concatenate((network.left[start:stop], network.right[start:stop]))
        assert len(np.unique(wires)) == len(wires)
    rng = np.random.default_rng(n)
    bits = rng.integers(0, 2, (12, network.n_switches), dtype=np.uint8)
    decoded = network.decode(bits)
    np.testing.assert_array_equal(np.sort(decoded, axis=1), np.tile(np.arange(n), (12, 1)))
    for _ in range(6):
        p = rng.permutation(n)
        np.testing.assert_array_equal(network.decode(network.route(p)), p)
    assert network.n_switches <= n * max(1, (n - 1).bit_length())
    assert network.stable_hash == PermutationNetwork.build(n).stable_hash


def test_invalid_bits_and_permutations():
    network = PermutationNetwork.build(3)
    for value in ([1, 1, 0], [0, 1, 3], [0., 1., 2.]):
        with pytest.raises(ValueError, match="permutation"):
            network.route(value)
    with pytest.raises(ValueError, match="binary"):
        network.decode([0, 2, 0])
    with pytest.raises(ValueError, match="shape"):
        network.decode([0])

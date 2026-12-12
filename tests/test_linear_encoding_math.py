"""Independent checks of the encoding algebra, including every small Pauli."""
from itertools import product
import numpy as np
import pytest
from f2q_mapper.mappings import LinearEncoding


def all_bits(n):
    return np.array([[(k >> j) & 1 for j in range(n)] for k in range(2**n)], dtype=np.uint8)


def dense_pauli(x, z):
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.diag([1, -1]).astype(complex)
    table = {(0, 0): I, (1, 0): X, (1, 1): Y, (0, 1): Z}
    result = np.ones((1, 1), dtype=complex)
    for a, b in reversed(list(zip(x, z))):
        result = np.kron(result, table[int(a), int(b)])
    return result


def independent_cnot_unitary(n, gates):
    U = np.zeros((2**n, 2**n))
    for f in range(2**n):
        q = f
        for c, t in gates:
            if (q >> c) & 1:
                q ^= 1 << t
        U[q, f] = 1
    return U


@pytest.mark.parametrize("n,gates", [(1, []), (2, [(0, 1)]), (3, [(0, 1), (1, 2), (2, 0)]),
    (4, [(3, 0), (0, 1), (1, 3), (2, 0), (0, 2)])])
def test_every_pauli_against_dense_conjugation(n, gates):
    enc = LinearEncoding.from_cnot_gates(n, gates)
    U = independent_cnot_unitary(n, gates)
    bits = all_bits(n)
    np.testing.assert_array_equal(enc.decode(enc.encode(bits)), bits)
    indices = enc.encode(bits) @ (2 ** np.arange(n))
    np.testing.assert_array_equal(indices, U.argmax(axis=0))
    for x, z in product(bits, repeat=2):
        xp, zp, sign = enc.transform_symplectic(x, z)
        np.testing.assert_array_equal(sign * dense_pauli(xp, zp), U @ dense_pauli(x, z) @ U.T)


@pytest.mark.parametrize("n", [1, 2, 63, 64, 65, 257])
def test_round_trip_word_boundaries(n):
    rng = np.random.default_rng(77)
    gates = [tuple(rng.choice(n, 2, replace=False)) for _ in range(3*n)] if n > 1 else []
    enc = LinearEncoding.from_cnot_gates(n, gates)
    eye = np.eye(n, dtype=np.uint8)
    np.testing.assert_array_equal((enc.matrix @ enc.inverse_matrix) & 1, eye)
    np.testing.assert_array_equal((enc.inverse_matrix @ enc.matrix) & 1, eye)
    f = rng.integers(0, 2, (2, 3, n), dtype=np.uint8)
    np.testing.assert_array_equal(enc.decode(enc.encode(f)), f)
    x, z = rng.integers(0, 2, (2, 7, n), dtype=np.uint8)
    xp, zp, sign = enc.transform_symplectic(x, z)
    xi, zi, sign_inv = LinearEncoding(enc.inverse_matrix).transform_symplectic(xp, zp)
    np.testing.assert_array_equal(xi, x)
    np.testing.assert_array_equal(zi, z)
    np.testing.assert_array_equal(sign * sign_inv, np.ones(7, dtype=int))


def test_reference_and_composition():
    ref = LinearEncoding.from_cnot_gates(3, [(2, 0), (0, 1)])
    rel = LinearEncoding.from_cnot_gates(3, [(1, 2), (2, 0)])
    absolute = LinearEncoding.from_cnot_gates(3, [(1, 2), (2, 0)], reference=ref)
    np.testing.assert_array_equal(absolute.matrix, rel.compose(ref).matrix)
    np.testing.assert_array_equal(absolute.encode(all_bits(3)), rel.encode(ref.encode(all_bits(3))))


def test_serialization_and_immutability(tmp_path):
    raw = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    enc = LinearEncoding(raw)
    raw[:] = 0
    for name in ("a.npy", "a.json"):
        enc.save(tmp_path / name)
        np.testing.assert_array_equal(LinearEncoding.load(tmp_path / name).matrix, [[1, 0], [1, 1]])
    with pytest.raises(ValueError):
        enc.matrix.setflags(write=True)
    with pytest.raises(ValueError):
        enc.inverse_matrix.setflags(write=True)
    with pytest.raises(ValueError):
        LinearEncoding.from_dict({"schema_version": 2})


@pytest.mark.parametrize("bad", [[], [[0]], [[1, 1], [1, 1]], [[2]], [[-1]], [[1.0]], [[1, 0]]])
def test_invalid_matrix(bad):
    with pytest.raises(ValueError):
        LinearEncoding(bad)


@pytest.mark.parametrize("gate", [(0, 0), (-1, 0), (0, 2), (True, 1), (0.0, 1)])
def test_invalid_gate(gate):
    with pytest.raises(ValueError):
        LinearEncoding.from_cnot_gates(2, [gate])


def test_invalid_input():
    enc = LinearEncoding.identity(2)
    for bad in ([1], [1, 2], [1.0, 0.0], 1):
        with pytest.raises(ValueError):
            enc.encode(bad)
    with pytest.raises(ValueError):
        enc.transform_symplectic([[1, 0]], [1, 0])

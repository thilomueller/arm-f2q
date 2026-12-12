"""Independent small dense-matrix checks of the Pauli phase convention."""

import numpy as np
from validation._reference import (
    matrices,
    generators,
    pauli,
    expand,
    hubbard,
    metrics,
    signed_update,
)

IDENTITY = np.eye(2)

X = np.array([[0, 1], [1, 0]])

Y = np.array([[0, -1j], [1j, 0]])

Z = np.diag([1, -1])

P = dict(I=IDENTITY, X=X, Y=Y, Z=Z)


def dense(g, n):
    x, z, p = g
    d = np.array([[1.0]])
    for c in pauli(x, z, n):
        d = np.kron(d, P[c])
    return 1j ** ((p - (x & z).bit_count()) % 4) * d


def test_two_mode_cnot_with_enumeration():
    A, Ai = matrices(2, np.array([1]), np.array([0]), np.array([1]))
    gen = generators(A, Ai, [1, 0])
    ref = generators(np.eye(2, dtype=np.uint8), np.eye(2, dtype=np.uint8), [1, 0])
    U = np.zeros((4, 4))
    for i in range(4):
        U[i ^ (i & 1) << 1, i] = 1
    for g, h in zip(gen, ref):
        for a, b in zip(g, h):
            assert np.allclose(dense(a, 2), U @ dense(b, 2) @ U.T)
    terms = [
        ["+_0 -_1", -1.0, 0.0],
        ["+_1 -_0", -1.0, 0.0],
        ["+_0 -_0 +_1 -_1", 4.0, 0.0],
    ]
    mapped = expand(terms, gen, 1e-10)
    aa = [(dense(g[0], 2) + 1j * dense(g[1], 2)) / 2 for g in gen]
    expected = (
        -aa[0].conj().T @ aa[1]
        - aa[1].conj().T @ aa[0]
        + 4 * aa[0].conj().T @ aa[0] @ aa[1].conj().T @ aa[1]
    )
    actual = sum(
        (c * dense((x, z, (x & z).bit_count() % 4), 2) for (x, z), c in mapped.items())
    )
    assert np.allclose(actual, expected)


def test_hubbard_term_count():
    L = 2
    md, terms, edges = hubbard(L)
    n = md["n_modes"]
    a = np.eye(n, dtype=np.uint8)
    h = expand(terms, generators(a, a, list(range(n))), 1e-08)
    assert len(edges) == 4
    assert metrics(h)["n_nonidentity_terms"] == 11 * L * L - 8 * L


def test_signed_cnot_update_all_two_qubit_paulis():
    U = np.zeros((4, 4))
    for i in range(4):
        U[i ^ (i & 1) << 1, i] = 1
    for x0 in range(4):
        for z0 in range(4):
            x = np.array([[x0 >> i & 1 for i in range(2)]], bool)
            z = np.array([[z0 >> i & 1 for i in range(2)]], bool)
            xx, zz, cc = signed_update(x, z, np.array([1 + 0j]), [1], [0], [1])
            a = sum((int(v) << i for i, v in enumerate(xx[0])))
            b = sum((int(v) << i for i, v in enumerate(zz[0])))
            before = dense((x0, z0, (x0 & z0).bit_count() % 4), 2)
            after = cc[0] * dense((a, b, (a & b).bit_count() % 4), 2)
            assert np.allclose(U @ before @ U.T, after)

"""Independent Pauli algebra and objective evaluation.

Paulis are represented by Python bitsets and an explicit phase in i^p X^x Z^z.
This module is independent of the optimizer and the publication encoding API.
"""

import collections
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

KEYS = [
    "mean_pauli_weight",
    "coefficient_weighted_mean_pauli_weight",
    "max_pauli_weight",
]


def canonical(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def bits(v):
    return int.from_bytes(np.packbits(v, bitorder="little").tobytes(), "little")


def packed_rows(a):
    return [
        int.from_bytes(b.tobytes(), "little")
        for b in np.packbits(a, axis=1, bitorder="little")
    ]


def mul(a, b):
    x, z, p = a
    u, v, q = b
    return (x ^ u, z ^ v, (p + q + 2 * ((z & u).bit_count() % 2)) % 4)


def pauli(x, z, n):
    return "".join(
        ("IXZY"[(z >> i & 1) * 2 + (x >> i & 1)] for i in reversed(range(n)))
    )


def unpauli(s):
    x = z = 0
    for i, c in enumerate(reversed(s)):
        if c in "XY":
            x |= 1 << i
        if c in "ZY":
            z |= 1 << i
    return (x, z)


def generators(A, Ai, enum):
    cols = packed_rows(A.T)
    rows = packed_rows(Ai)
    prefix = [0]
    for r in rows:
        prefix.append(prefix[-1] ^ r)
    return [[(cols[m], prefix[m], 0), (cols[m], prefix[m + 1], 1)] for m in enum]


def expand(terms, gen, cutoff):
    acc = collections.defaultdict(complex)
    for label, re, im in terms:
        d = {(0, 0, 0): complex(re, im)}
        for op in label.split():
            tag, m = op.split("_")
            g0, g1 = gen[int(m)]
            nxt = collections.defaultdict(complex)
            if tag not in ("+", "-"):
                raise ValueError(tag)
            for k, c in d.items():
                nxt[mul(k, g0)] += 0.5 * c
                nxt[mul(k, g1)] += (0.5j if tag == "-" else -0.5j) * c
            d = nxt
        for (x, z, p), c in d.items():
            acc[x, z] += c * 1j ** ((p - (x & z).bit_count()) % 4)
    return {k: v for k, v in acc.items() if abs(v) >= cutoff}


def matrices(n, mask, controls, targets):
    assert len(mask) == len(controls) == len(targets) and np.isin(mask, [0, 1]).all()
    assert (
        np.all(controls >= 0)
        and np.all(targets >= 0)
        and np.all(controls < n)
        and np.all(targets < n)
        and np.all(controls != targets)
    )
    A = np.eye(n, dtype=np.uint8)
    Ai = A.copy()
    for m, c, t in zip(mask, controls, targets):
        if m:
            A[t] ^= A[c]
    for m, c, t in zip(mask[::-1], controls[::-1], targets[::-1]):
        if m:
            Ai[t] ^= Ai[c]
    assert np.array_equal(A @ Ai % 2, np.eye(n, dtype=np.uint8))
    return (A, Ai)


def verify_car(gen):
    flat = list(itertools.chain.from_iterable(gen))
    for i, g in enumerate(flat):
        assert mul(g, g) == (0, 0, 0)
        for h in flat[:i]:
            assert ((g[0] & h[1]).bit_count() + (g[1] & h[0]).bit_count()) % 2 == 1


def distances(hw):
    n = hw["parameters"]["n_physical_qubits"]
    adj = [[] for _ in range(n)]
    for a, b in hw["edges"]:
        assert 0 <= a < n and 0 <= b < n and (a != b)
        adj[a].append(b)
        adj[b].append(a)
    D = np.full((n, n), np.inf)
    for i in range(n):
        D[i, i] = 0
        q = collections.deque([i])
        while q:
            a = q.popleft()
            for b in adj[a]:
                if not np.isfinite(D[i, b]):
                    D[i, b] = D[i, a] + 1
                    q.append(b)
    assert np.isfinite(D).all()
    return D.astype(int)


def mst_cost(s, dist, placement):
    nodes = []
    while s:
        low_bit = s & -s
        nodes.append(placement[low_bit.bit_length() - 1])
        s ^= low_bit
    if len(nodes) <= 1:
        return 0
    D = dist[np.ix_(nodes, nodes)]
    best = D[0].copy()
    used = np.zeros(len(nodes), bool)
    used[0] = True
    total = 0
    for _ in range(len(nodes) - 1):
        j = int(np.argmin(np.where(used, np.inf, best)))
        total += int(best[j])
        used[j] = True
        best = np.minimum(best, D[j])
    return 2 * (2 * total - len(nodes) + 1)


def metrics(h, D=None, placement=None):
    non = {k: v for k, v in h.items() if k != (0, 0)}
    weights = np.array([(x | z).bit_count() for x, z in non])
    coeff = np.abs(list(non.values()))
    return dict(
        n_nonidentity_terms=len(non),
        mean_pauli_weight=float(weights.mean()),
        coefficient_weighted_mean_pauli_weight=float(
            np.average(weights, weights=coeff)
        ),
        max_pauli_weight=int(weights.max()),
        **{"exact_mst": sum((mst_cost(x | z, D, placement) for x, z in non))}
        if D is not None
        else {},
    )


def compare(a, b):
    return {
        "missing_terms": len(set(a) - set(b)),
        "extra_terms": len(set(b) - set(a)),
        "max_abs_coefficient_error": max(
            (abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)), default=0.0
        ),
    }


def hubbard(L):
    meta = {
        "problem_family": "fermi_hubbard_2d",
        "rows": L,
        "cols": L,
        "n_sites": L * L,
        "n_modes": 2 * L * L,
        "hopping": 1.0,
        "interaction": 4.0,
        "chemical_potential": 0.0,
        "boundary_condition": "open",
        "canonical_site_index_formula": "site = x + rows * y",
        "mode_index_formula": "2 * site + spin",
        "mode_ordering": "qiskit_site_major_spin_interleaved",
    }
    terms = []
    edges = []
    for y in range(L):
        for x in range(L):
            a = x + L * y
            for b in ([a + 1] if x + 1 < L else []) + ([a + L] if y + 1 < L else []):
                edges.append([a, b])
                for s in (0, 1):
                    p, q = (2 * a + s, 2 * b + s)
                    terms.extend(
                        [[f"+_{p} -_{q}", -1.0, 0.0], [f"+_{q} -_{p}", -1.0, 0.0]]
                    )
            terms.append([f"+_{2 * a} -_{2 * a} +_{2 * a + 1} -_{2 * a + 1}", 4.0, 0.0])
    return (meta, terms, edges)


def signed_update(x, z, co, mask, ctrl, tgt):
    x = np.array(x, bool, copy=True)
    z = np.array(z, bool, copy=True)
    co = np.array(co, complex, copy=True)
    for enabled, c, t in zip(mask, ctrl, tgt):
        if enabled:
            sign = x[:, c] & z[:, t] & ~(x[:, t] ^ z[:, c])
            co[sign] *= -1
            x[:, t] ^= x[:, c]
            z[:, c] ^= z[:, t]
    return (x, z, co)


def operator_dict(x, z, co):
    result = collections.defaultdict(complex)
    for a, b, v in zip(x, z, co):
        result[bits(a), bits(b)] += complex(v)
    return dict(result)


def operator_hash(x, z, co, h2_zero_convention=False):
    coeff = [[float(v.real), float(v.imag)] for v in co]
    if h2_zero_convention:
        assert len(coeff) == 14 and all((v[1] == 0 for v in coeff))
        for i, v in enumerate(coeff):
            v[1] = -0.0 if i == 9 else 0.0
    return sha(
        canonical(
            {
                "x": np.asarray(x, int).tolist(),
                "z": np.asarray(z, int).tolist(),
                "coefficients": coeff,
            }
        )
    )


def without_identity(h):
    return {k: v for k, v in h.items() if k != (0, 0)}


def eq(a, b):
    c = compare(a, b)
    assert (
        c["missing_terms"] == c["extra_terms"] == 0
        and c["max_abs_coefficient_error"] < 1e-08
    ), c
    return c


def metric_eq(m, r):
    return all(
        (math.isclose(float(m[k]), float(r[k]), rel_tol=0, abs_tol=1e-10) for k in KEYS)
    )

"""Identity-relative, arbitrary-size Beneš placement networks.

Recursively split even and odd wires between two layers of pair switches.
An odd final wire bypasses both outer layers into the larger subnetwork.
No padding wires, holes, or assignment/permutation matrices are needed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from numbers import Integral

import numpy as np


def _merge_layers(upper, lower):
    return [(upper[i] if i < len(upper) else []) +
            (lower[i] if i < len(lower) else [])
            for i in range(max(len(upper), len(lower)))]


def _layers(wires):
    if len(wires) < 2:
        return []
    pairs = list(zip(wires[::2], wires[1::2]))
    if len(wires) == 2:
        return [pairs]
    return [pairs, *_merge_layers(_layers(wires[::2]), _layers(wires[1::2])), pairs]


def _route_layers(p):
    n = len(p)
    if n < 2:
        return []
    if n == 2:
        return [[int(p[0])]]
    inverse = np.argsort(p)
    colors = np.full(n, -1, dtype=np.int8)
    # Each input pair and each output pair must use opposite subnetworks.
    # Their union is alternating even cycles and (for odd n) one even path.
    # Start that path at a bypass so both bypasses enter the even subnetwork.
    roots = ([n - 1, int(inverse[-1])] if n % 2 else []) + list(range(n))
    for root in roots:
        if colors[root] >= 0:
            continue
        colors[root] = 0
        stack = [root]
        while stack:
            q = stack.pop()
            neighbors = []
            if (q ^ 1) < n:
                neighbors.append(q ^ 1)
            if (int(p[q]) ^ 1) < n:
                neighbors.append(int(inverse[int(p[q]) ^ 1]))
            for other in neighbors:
                if colors[other] < 0:
                    colors[other] = 1 - colors[q]
                    stack.append(other)
                elif colors[other] == colors[q]:
                    raise RuntimeError("inconsistent Beneš routing constraints")
    sub = []
    for color, size in ((0, (n + 1) // 2), (1, n // 2)):
        child = np.empty(size, dtype=np.int32)
        for q in np.flatnonzero(colors == color):
            child[q // 2] = p[q] // 2
        sub.append(_route_layers(child))
    first = colors[:n - n % 2:2].tolist()
    last = colors[inverse[:n - n % 2:2]].tolist()
    return [first, *_merge_layers(*sub), last]


@dataclass(frozen=True, slots=True, eq=False)
class PermutationNetwork:
    """Static disjoint switch stages; decoded vectors map logical -> slot."""

    n_qubits: int
    stage_offsets: np.ndarray
    left: np.ndarray
    right: np.ndarray
    identity_route: np.ndarray
    name: str = "benes"

    @classmethod
    def build(cls, n_qubits: int) -> PermutationNetwork:
        if isinstance(n_qubits, (bool, np.bool_)) or not isinstance(n_qubits, Integral):
            raise TypeError("n_qubits must be an integer")
        if n_qubits < 1:
            raise ValueError("n_qubits must be positive")
        layers = _layers(list(range(n_qubits)))
        offsets = np.asarray([0, *np.cumsum([len(stage) for stage in layers])], dtype=np.int32)
        pairs = [pair for stage in layers for pair in stage]
        left = np.asarray([a for a, _ in pairs], dtype=np.int32)
        right = np.asarray([b for _, b in pairs], dtype=np.int32)
        identity = np.asarray([bit for stage in _route_layers(np.arange(n_qubits)) for bit in stage], dtype=np.uint8)
        for array in (offsets, left, right, identity):
            array.setflags(write=False)
        return cls(int(n_qubits), offsets, left, right, identity)

    @property
    def n_switches(self) -> int:
        return int(self.left.size)

    @property
    def stable_hash(self) -> str:
        payload = ["f2q-benes-v1", self.n_qubits, self.stage_offsets.tolist(), self.left.tolist(), self.right.tolist()]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()

    @property
    def identity_route_hash(self) -> str:
        return hashlib.sha256(self.identity_route.tobytes()).hexdigest()

    def decode(self, deviations: object) -> np.ndarray:
        """Decode one vector or a batch of identity-relative binary decisions."""
        raw = np.asarray(deviations)
        if raw.ndim not in (1, 2) or raw.shape[-1] != self.n_switches:
            raise ValueError(f"switch bits must have shape ({self.n_switches},) or (batch, {self.n_switches})")
        if not np.all(np.isin(raw, (0, 1))):
            raise ValueError("switch bits must be binary")
        bits = np.atleast_2d(raw).astype(np.uint8) ^ self.identity_route
        tokens = np.tile(np.arange(self.n_qubits, dtype=np.int32), (len(bits), 1))
        for start, stop in zip(self.stage_offsets[:-1], self.stage_offsets[1:]):
            a, b = self.left[start:stop], self.right[start:stop]
            before_a, before_b = tokens[:, a].copy(), tokens[:, b].copy()
            swap = bits[:, start:stop].astype(bool)
            tokens[:, a] = np.where(swap, before_b, before_a)
            tokens[:, b] = np.where(swap, before_a, before_b)
        logical_to_slot = np.empty_like(tokens)
        logical_to_slot[np.arange(len(bits))[:, None], tokens] = np.arange(self.n_qubits)
        return logical_to_slot[0] if raw.ndim == 1 else logical_to_slot

    def route(self, logical_to_slot: object) -> np.ndarray:
        """Deterministically route any permutation, returning relative bits."""
        p = np.asarray(logical_to_slot)
        if p.shape != (self.n_qubits,) or not np.issubdtype(p.dtype, np.integer) or not np.array_equal(np.sort(p), np.arange(self.n_qubits)):
            raise ValueError("logical_to_slot must be a permutation of the network wires")
        route = np.asarray([bit for stage in _route_layers(p) for bit in stage], dtype=np.uint8)
        return route ^ self.identity_route

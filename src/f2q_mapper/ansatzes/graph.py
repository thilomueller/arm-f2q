from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .base import ParameterizedCNOTAnsatz, _build_layered_arrays


def canonicalize_edges(edges: object, *, n_qubits: int) -> list[tuple[int, int]]:
    array = np.asarray(edges, dtype=np.int64)
    if array.size == 0:
        return []
    if array.shape == (2,):
        array = array.reshape(1, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("edges must have shape (n_edges, 2).")
    if np.any(array[:, 0] == array[:, 1]):
        raise ValueError("self-CNOT edges are not allowed.")
    if np.any(array < 0) or np.any(array >= int(n_qubits)):
        raise ValueError("edges contain invalid qubit indices.")
    ordered = np.sort(array, axis=1)
    unique = np.unique(ordered.astype(np.int32, copy=False), axis=0)
    return [(int(left), int(right)) for left, right in unique]


def greedy_matching_layers(
    edges: list[tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    layers: list[list[tuple[int, int]]] = []
    touched_by_layer: list[set[int]] = []
    for left, right in edges:
        for layer, touched in zip(layers, touched_by_layer):
            if left not in touched and right not in touched:
                layer.append((left, right))
                touched.update((left, right))
                break
        else:
            layers.append([(left, right)])
            touched_by_layer.append({left, right})
    return layers


@dataclass(frozen=True, slots=True, eq=False)
class EdgeColoredCNOTAnsatz(ParameterizedCNOTAnsatz):
    """Greedy edge-colored CNOT search space for an arbitrary graph."""

    rounds: int = 0
    include_reverse: bool = True
    edge_coloring: str = "greedy"

    @classmethod
    def build(
        cls,
        *,
        n_qubits: int,
        edges: object,
        rounds: int = 1,
        include_reverse: bool = True,
        edge_coloring: str = "greedy",
    ) -> "EdgeColoredCNOTAnsatz":
        n_qubits = int(n_qubits)
        rounds = int(rounds)
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive.")
        if rounds < 0:
            raise ValueError("rounds must be nonnegative.")
        if edge_coloring != "greedy":
            raise ValueError("edge_coloring must be 'greedy'.")

        canonical_edges = canonicalize_edges(edges, n_qubits=n_qubits)
        base_layers = greedy_matching_layers(canonical_edges)
        layers: list[list[tuple[int, int]]] = []
        layer_specs: list[dict[str, object]] = []
        for round_index in range(rounds):
            for matching_index, matching in enumerate(base_layers):
                layers.append(list(matching))
                layer_specs.append(
                    {
                        "round": round_index,
                        "matching_index": matching_index,
                        "direction": "forward",
                        "edges": tuple(matching),
                    }
                )
                if include_reverse:
                    layers.append([(target, control) for control, target in matching])
                    layer_specs.append(
                        {
                            "round": round_index,
                            "matching_index": matching_index,
                            "direction": "reverse",
                            "edges": tuple(matching),
                        }
                    )

        layer_offsets, controls, targets = _build_layered_arrays(layers)
        return cls(
            n_qubits=n_qubits,
            layer_offsets=layer_offsets,
            controls=controls,
            targets=targets,
            metadata={
                "family": "edge_colored",
                "rounds": rounds,
                "include_reverse": bool(include_reverse),
                "edge_coloring": edge_coloring,
                "edges": tuple(canonical_edges),
                "layer_specs": layer_specs,
            },
            rounds=rounds,
            include_reverse=bool(include_reverse),
            edge_coloring=edge_coloring,
        )


__all__ = [
    "EdgeColoredCNOTAnsatz",
    "canonicalize_edges",
    "greedy_matching_layers",
]


def deterministic_three_edge_color(edges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Deterministic three-edge coloring of a bipartite max-degree-three graph.

    Insert canonical edges in sorted order. When their endpoints have no free
    color in common, interchange two colors along an alternating path. The
    opposite endpoint cannot lie on that path: it would close an odd cycle.
    Each insertion takes at most O(V) work; no recursive search is involved.
    Heavy-hex graphs and all their active induced subgraphs meet these bounds.
    """
    ordered = sorted({tuple(sorted((int(a), int(b)))) for a, b in edges})
    adjacency: dict[int, list[int]] = {}
    for left, right in ordered:
        if left < 0 or left == right:
            raise ValueError("edges must join distinct nonnegative vertices.")
        adjacency.setdefault(left, []).append(right)
        adjacency.setdefault(right, []).append(left)
    if any(len(neighbors) > 3 for neighbors in adjacency.values()):
        raise ValueError("three-edge coloring requires maximum degree at most three.")
    sides: dict[int, int] = {}
    for root in sorted(adjacency):
        if root in sides:
            continue
        sides[root] = 0
        queue = deque([root])
        while queue:
            vertex = queue.popleft()
            for neighbor in adjacency[vertex]:
                if neighbor not in sides:
                    sides[neighbor] = 1 - sides[vertex]
                    queue.append(neighbor)
                elif sides[neighbor] == sides[vertex]:
                    raise ValueError("three-edge coloring requires a bipartite graph.")

    incident = {vertex: [-1, -1, -1] for vertex in adjacency}
    colors = [-1] * len(ordered)
    for index, (left, right) in enumerate(ordered):
        free_left = [c for c in range(3) if incident[left][c] == -1]
        free_right = [c for c in range(3) if incident[right][c] == -1]
        common = sorted(set(free_left) & set(free_right))
        if common:
            color = common[0]
        else:
            first, second = free_left[0], free_right[0]
            vertex, next_color = left, second
            path = []
            while (edge_index := incident[vertex][next_color]) != -1:
                path.append(edge_index)
                a, b = ordered[edge_index]
                vertex = b if vertex == a else a
                next_color = first if next_color == second else second
            # Remove the old incidences before installing the swapped path.
            for edge_index in path:
                a, b = ordered[edge_index]
                incident[a][colors[edge_index]] = incident[b][colors[edge_index]] = -1
            for edge_index in path:
                a, b = ordered[edge_index]
                swapped = first if colors[edge_index] == second else second
                colors[edge_index] = swapped
                incident[a][swapped] = incident[b][swapped] = edge_index
            color = second
        colors[index] = color
        incident[left][color] = incident[right][color] = index
    return [[edge for edge, assigned in zip(ordered, colors) if assigned == color] for color in range(3)]


@dataclass(frozen=True, slots=True, eq=False)
class HardwareInducedCNOTAnsatz(ParameterizedCNOTAnsatz):
    """A persisted physical-edge schedule pulled back through pi inverse."""
    rounds: int = 0

    @classmethod
    def build(cls, *, n_qubits: int, physical_matchings: list[list[tuple[int, int]]], physical_to_logical: object, rounds: int = 1) -> "HardwareInducedCNOTAnsatz":
        inverse = tuple(int(v) for v in physical_to_logical)
        layers: list[list[tuple[int, int]]] = []; specs: list[dict[str, object]] = []
        for round_index in range(int(rounds)):
            for matching_index, matching in enumerate(physical_matchings):
                for direction in ("forward", "reverse"):
                    physical = tuple((a, b) if direction == "forward" else (b, a) for a, b in matching)
                    logical = [(inverse[a], inverse[b]) for a, b in physical]
                    layers.append(logical)
                    specs.append({"round": round_index, "matching_index": matching_index, "direction": direction, "physical_edges": physical, "logical_edges": tuple(logical)})
        payload = {"format": "f2q-hardware-ansatz-schedule-v1", "rounds": int(rounds), "micro_layers": specs}
        schedule_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        offsets, controls, targets = _build_layered_arrays(layers)
        return cls(n_qubits=n_qubits, layer_offsets=offsets, controls=controls, targets=targets, metadata={"family": "hardware_induced", "rounds": int(rounds), "micro_layers": specs, "schedule_hash": schedule_hash, "n_variables": len(controls), "n_active_gates": len(controls)}, rounds=int(rounds))


__all__.extend(["HardwareInducedCNOTAnsatz", "deterministic_three_edge_color"])


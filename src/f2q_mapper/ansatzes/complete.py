from __future__ import annotations

from dataclasses import dataclass

from .base import ParameterizedCNOTAnsatz, _build_layered_arrays


def complete_graph_min_depth(n_qubits: int) -> int:
    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")
    if n_qubits == 1:
        return 0
    return n_qubits - 1 if n_qubits % 2 == 0 else n_qubits


def round_robin_complete_graph_matchings(
    n_qubits: int,
) -> list[list[tuple[int, int]]]:
    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")
    if n_qubits == 1:
        return []

    dummy = -1
    vertices = list(range(n_qubits))
    if n_qubits % 2:
        vertices.append(dummy)

    matchings: list[list[tuple[int, int]]] = []
    for _ in range(len(vertices) - 1):
        matching = []
        for index in range(len(vertices) // 2):
            left = vertices[index]
            right = vertices[-1 - index]
            if dummy not in (left, right):
                matching.append(tuple(sorted((left, right))))
        matchings.append(sorted(matching))
        vertices = [vertices[0], vertices[-1], *vertices[1:-1]]
    return matchings


@dataclass(frozen=True, slots=True, eq=False)
class CompleteGraphCNOTAnsatz(ParameterizedCNOTAnsatz):
    """Round-robin CNOT search space over a complete graph."""

    rounds: int = 0
    include_reverse: bool = True

    @classmethod
    def build(
        cls,
        n_qubits: int,
        rounds: int = 1,
        *,
        include_reverse: bool = True,
    ) -> "CompleteGraphCNOTAnsatz":
        n_qubits = int(n_qubits)
        rounds = int(rounds)
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive.")
        if rounds < 0:
            raise ValueError("rounds must be nonnegative.")

        base_layers = round_robin_complete_graph_matchings(n_qubits)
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
                "family": "complete_graph",
                "rounds": rounds,
                "include_reverse": bool(include_reverse),
                "minimum_depth_per_round": complete_graph_min_depth(n_qubits),
                "layer_specs": layer_specs,
            },
            rounds=rounds,
            include_reverse=bool(include_reverse),
        )


__all__ = [
    "CompleteGraphCNOTAnsatz",
    "complete_graph_min_depth",
    "round_robin_complete_graph_matchings",
]


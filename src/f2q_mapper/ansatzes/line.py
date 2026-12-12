from __future__ import annotations

from dataclasses import dataclass

from .base import ParameterizedCNOTAnsatz, _build_layered_arrays


@dataclass(frozen=True, slots=True, eq=False)
class LineBrickwallCNOTAnsatz(ParameterizedCNOTAnsatz):
    """Alternating nearest-neighbor CNOT search space on a line."""

    rounds: int = 0
    include_reverse: bool = True

    @classmethod
    def build(
        cls,
        n_qubits: int,
        rounds: int = 1,
        *,
        include_reverse: bool = True,
    ) -> "LineBrickwallCNOTAnsatz":
        n_qubits = int(n_qubits)
        rounds = int(rounds)
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive.")
        if rounds < 0:
            raise ValueError("rounds must be nonnegative.")

        layers: list[list[tuple[int, int]]] = []
        layer_specs: list[dict[str, object]] = []
        for round_index in range(rounds):
            for parity in (0, 1):
                forward = [
                    (control, control + 1)
                    for control in range(parity, n_qubits - 1, 2)
                ]
                layers.append(forward)
                layer_specs.append(
                    {
                        "round": round_index,
                        "parity": parity,
                        "direction": "forward",
                    }
                )
                if include_reverse:
                    layers.append([(target, control) for control, target in forward])
                    layer_specs.append(
                        {
                            "round": round_index,
                            "parity": parity,
                            "direction": "reverse",
                        }
                    )

        layer_offsets, controls, targets = _build_layered_arrays(layers)
        return cls(
            n_qubits=n_qubits,
            layer_offsets=layer_offsets,
            controls=controls,
            targets=targets,
            metadata={
                "family": "line_brickwall",
                "rounds": rounds,
                "include_reverse": bool(include_reverse),
                "layer_specs": layer_specs,
            },
            rounds=rounds,
            include_reverse=bool(include_reverse),
        )


__all__ = ["LineBrickwallCNOTAnsatz"]


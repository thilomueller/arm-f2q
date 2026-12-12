from __future__ import annotations

from dataclasses import dataclass

from .base import ParameterizedCNOTAnsatz, _build_layered_arrays


@dataclass(frozen=True, slots=True, eq=False)
class GridCheckerboardCNOTAnsatz(ParameterizedCNOTAnsatz):
    """Checkerboard CNOT search space for a row-major rectangular grid."""

    rows: int = 0
    cols: int = 0
    rounds: int = 0
    include_reverse: bool = True

    @classmethod
    def build(
        cls,
        rows: int,
        cols: int,
        rounds: int = 1,
        *,
        include_reverse: bool = True,
    ) -> "GridCheckerboardCNOTAnsatz":
        rows = int(rows)
        cols = int(cols)
        rounds = int(rounds)
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be positive.")
        if rounds < 0:
            raise ValueError("rounds must be nonnegative.")

        layers: list[list[tuple[int, int]]] = []
        layer_specs: list[dict[str, object]] = []
        matching_specs = (
            ("horizontal", 0),
            ("horizontal", 1),
            ("vertical", 0),
            ("vertical", 1),
        )
        for round_index in range(rounds):
            for orientation, parity in matching_specs:
                forward = _grid_matching(rows, cols, orientation, parity)
                layers.append(forward)
                layer_specs.append(
                    {
                        "round": round_index,
                        "orientation": orientation,
                        "parity": parity,
                        "direction": "forward",
                    }
                )
                if include_reverse:
                    layers.append([(target, control) for control, target in forward])
                    layer_specs.append(
                        {
                            "round": round_index,
                            "orientation": orientation,
                            "parity": parity,
                            "direction": "reverse",
                        }
                    )

        layer_offsets, controls, targets = _build_layered_arrays(layers)
        return cls(
            n_qubits=rows * cols,
            layer_offsets=layer_offsets,
            controls=controls,
            targets=targets,
            metadata={
                "family": "grid_checkerboard",
                "rows": rows,
                "cols": cols,
                "rounds": rounds,
                "include_reverse": bool(include_reverse),
                "layer_specs": layer_specs,
            },
            rows=rows,
            cols=cols,
            rounds=rounds,
            include_reverse=bool(include_reverse),
        )


def _grid_matching(
    rows: int,
    cols: int,
    orientation: str,
    parity: int,
) -> list[tuple[int, int]]:
    if orientation == "horizontal":
        return [
            (row * cols + col, row * cols + col + 1)
            for row in range(rows)
            for col in range(parity, cols - 1, 2)
        ]
    if orientation == "vertical":
        return [
            (row * cols + col, (row + 1) * cols + col)
            for row in range(parity, rows - 1, 2)
            for col in range(cols)
        ]
    raise ValueError("orientation must be 'horizontal' or 'vertical'.")


__all__ = ["GridCheckerboardCNOTAnsatz"]


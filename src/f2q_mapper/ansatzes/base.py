from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, eq=False)
class ParameterizedCNOTAnsatz:
    """Parameterized CNOT search space with one binary toggle per directed CNOT."""

    n_qubits: int
    layer_offsets: NDArray[np.int32]
    controls: NDArray[np.int32]
    targets: NDArray[np.int32]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n_qubits = int(self.n_qubits)
        layer_offsets = np.ascontiguousarray(self.layer_offsets, dtype=np.int32)
        controls = np.ascontiguousarray(self.controls, dtype=np.int32)
        targets = np.ascontiguousarray(self.targets, dtype=np.int32)

        object.__setattr__(self, "n_qubits", n_qubits)
        object.__setattr__(self, "layer_offsets", layer_offsets)
        object.__setattr__(self, "controls", controls)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )

        self.validate()
        self.validate_matching_layers()

        layer_offsets.setflags(write=False)
        controls.setflags(write=False)
        targets.setflags(write=False)

    @property
    def n_layers(self) -> int:
        return int(self.layer_offsets.size - 1)

    @property
    def n_parameters(self) -> int:
        return int(self.controls.size)

    def layer_slice(self, layer: int) -> slice:
        layer = int(layer)
        if layer < 0 or layer >= self.n_layers:
            raise IndexError("layer index out of range.")
        return slice(
            int(self.layer_offsets[layer]),
            int(self.layer_offsets[layer + 1]),
        )

    def layer_pairs(self, layer: int) -> list[tuple[int, int]]:
        layer_range = self.layer_slice(layer)
        return [
            (int(control), int(target))
            for control, target in zip(
                self.controls[layer_range],
                self.targets[layer_range],
            )
        ]

    def validate(self) -> None:
        if self.n_qubits <= 0:
            raise ValueError("n_qubits must be positive.")
        if self.layer_offsets.ndim != 1 or self.layer_offsets.size == 0:
            raise ValueError("layer_offsets must be a nonempty vector.")
        if int(self.layer_offsets[0]) != 0:
            raise ValueError("layer_offsets[0] must be 0.")
        if np.any(self.layer_offsets[:-1] > self.layer_offsets[1:]):
            raise ValueError("layer_offsets must be nondecreasing.")
        if self.controls.ndim != 1 or self.targets.ndim != 1:
            raise ValueError("controls and targets must be one-dimensional.")
        if self.controls.shape != self.targets.shape:
            raise ValueError("controls and targets must have identical shapes.")
        if int(self.layer_offsets[-1]) != self.n_parameters:
            raise ValueError("layer_offsets[-1] must equal n_parameters.")
        if np.any(self.controls < 0) or np.any(self.controls >= self.n_qubits):
            raise ValueError("controls contain invalid qubit indices.")
        if np.any(self.targets < 0) or np.any(self.targets >= self.n_qubits):
            raise ValueError("targets contain invalid qubit indices.")
        if np.any(self.controls == self.targets):
            raise ValueError("self-CNOTs are not allowed.")

    def validate_matching_layers(self) -> None:
        for layer in range(self.n_layers):
            touched: set[int] = set()
            for control, target in self.layer_pairs(layer):
                if control in touched or target in touched:
                    raise ValueError(
                        f"layer {layer} is not a matching; "
                        f"qubit collision at {control}->{target}."
                    )
                touched.add(control)
                touched.add(target)


def _empty_int_vector() -> NDArray[np.int32]:
    return np.empty(0, dtype=np.int32)


def _build_layered_arrays(
    layers: list[list[tuple[int, int]]],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    offsets = [0]
    controls: list[int] = []
    targets: list[int] = []
    for layer in layers:
        for control, target in layer:
            controls.append(int(control))
            targets.append(int(target))
        offsets.append(len(controls))
    return (
        np.asarray(offsets, dtype=np.int32),
        np.asarray(controls, dtype=np.int32) if controls else _empty_int_vector(),
        np.asarray(targets, dtype=np.int32) if targets else _empty_int_vector(),
    )


__all__ = [
    "ParameterizedCNOTAnsatz",
]


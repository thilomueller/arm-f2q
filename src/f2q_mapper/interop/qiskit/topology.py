from __future__ import annotations

import numpy as np

from f2q_mapper.hardware import HardwareTopology, topology_from_edges

try:
    from qiskit.transpiler import CouplingMap
except ImportError as exc:  # pragma: no cover - dependency/environment specific
    raise ImportError(
        "f2q_mapper.interop.qiskit requires Qiskit. Install the package "
        "with its project dependencies."
    ) from exc


def topology_from_coupling_map(
    coupling_map: CouplingMap,
    *,
    shape: tuple[int, int] | None = None,
    kind: str | None = None,
) -> HardwareTopology:
    """Convert a Qiskit CouplingMap into internal hardware topology."""

    if not isinstance(coupling_map, CouplingMap):
        raise TypeError("coupling_map must be a qiskit.transpiler.CouplingMap.")

    directed_edges = np.asarray(coupling_map.get_edges(), dtype=np.int32)
    return topology_from_edges(
        n_qubits=int(coupling_map.size()),
        edges=directed_edges,
        shape=shape,
        kind=kind,
        metadata={
            "source": "qiskit",
            "source_type": "CouplingMap",
            "original_directed_edge_count": int(directed_edges.shape[0]),
        },
    )


def topology_from_qiskit_hardware(
    hardware: object,
    *,
    shape: tuple[int, int] | None = None,
    kind: str | None = None,
) -> HardwareTopology:
    """Normalize a Qiskit CouplingMap, backend-like object, or Target."""

    if isinstance(hardware, CouplingMap):
        return topology_from_coupling_map(hardware, shape=shape, kind=kind)

    coupling_map = _extract_coupling_map(hardware)
    if coupling_map is None:
        raise TypeError(
            "hardware must expose a Qiskit CouplingMap or usable connectivity."
        )

    coupling_map = _preserve_physical_qubit_count(
        coupling_map,
        _hardware_qubit_count(hardware),
    )
    return topology_from_coupling_map(coupling_map, shape=shape, kind=kind)


def _extract_coupling_map(hardware: object) -> CouplingMap | None:
    coupling_map = getattr(hardware, "coupling_map", None)
    if callable(coupling_map):
        coupling_map = coupling_map()
    if coupling_map is not None:
        return (
            coupling_map
            if isinstance(coupling_map, CouplingMap)
            else CouplingMap(coupling_map)
        )

    target = hardware if hasattr(hardware, "build_coupling_map") else None
    if target is None:
        target = getattr(hardware, "target", None)
    if target is not None and hasattr(target, "build_coupling_map"):
        target_map = target.build_coupling_map()
        if target_map is not None:
            return target_map
        n_qubits = getattr(target, "num_qubits", None)
        if n_qubits is not None and int(n_qubits) > 0:
            return CouplingMap.from_full(int(n_qubits))

    configuration = getattr(hardware, "configuration", None)
    config = configuration() if callable(configuration) else None
    config_edges = getattr(config, "coupling_map", None)
    if config_edges is not None:
        return CouplingMap(config_edges)

    return None


def _hardware_qubit_count(hardware: object) -> int | None:
    for source in (hardware, getattr(hardware, "target", None)):
        if source is None:
            continue
        value = getattr(source, "num_qubits", None)
        if callable(value):
            value = value()
        if value is not None:
            return int(value)

    configuration = getattr(hardware, "configuration", None)
    config = configuration() if callable(configuration) else None
    for attribute in ("n_qubits", "num_qubits"):
        value = getattr(config, attribute, None)
        if value is not None:
            return int(value)
    return None


def _preserve_physical_qubit_count(
    coupling_map: CouplingMap,
    n_qubits: int | None,
) -> CouplingMap:
    if n_qubits is None or int(coupling_map.size()) >= int(n_qubits):
        return coupling_map

    expanded = CouplingMap(list(coupling_map.get_edges()))
    for qubit in range(int(expanded.size()), int(n_qubits)):
        expanded.add_physical_qubit(qubit)
    return expanded


__all__ = [
    "topology_from_coupling_map",
    "topology_from_qiskit_hardware",
]

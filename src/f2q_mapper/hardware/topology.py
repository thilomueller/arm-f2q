from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, cast

import numpy as np
from numpy.typing import NDArray


TopologyKind = Literal["line", "grid", "complete", "generic"]
_TOPOLOGY_KIND_VALUES: tuple[TopologyKind, ...] = (
    "line",
    "grid",
    "complete",
    "generic",
)
_TOPOLOGY_KINDS = frozenset(_TOPOLOGY_KIND_VALUES)
_TOPOLOGY_KIND_MESSAGE = (
    "kind must be one of "
    + ", ".join(repr(kind) for kind in _TOPOLOGY_KIND_VALUES)
    + "."
)


def _normalize_topology_kind(kind: str) -> TopologyKind:
    """Normalize and validate a topology kind string.

    Args:
        kind: Candidate topology kind. Matching is case-insensitive.

    Returns:
        A normalized `TopologyKind` literal.

    Raises:
        ValueError: If `kind` is not one of the supported topology kinds.
    """

    normalized = str(kind).lower()
    if normalized not in _TOPOLOGY_KINDS:
        raise ValueError(_TOPOLOGY_KIND_MESSAGE)
    return cast(TopologyKind, normalized)


def _edge_array(edges: object) -> NDArray[np.int32]:
    """Convert edge-like input to a validated two-column integer array.

    Args:
        edges: Edge data with shape `(n_edges, 2)` or a single edge of shape
            `(2,)`.

    Returns:
        A contiguous `int32` edge array.

    Raises:
        ValueError: If the input is not two-column edge data or contains
            self-edges.
    """

    array = np.asarray(edges, dtype=np.int64)
    if array.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    if array.shape == (2,):
        array = array.reshape(1, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("edges must have shape (n_edges, 2).")
    if np.any(array[:, 0] == array[:, 1]):
        raise ValueError("self edges are not valid hardware interactions.")
    return np.ascontiguousarray(array, dtype=np.int32)


def normalize_directed_edges(
    edges: object,
    *,
    n_qubits: int | None = None,
) -> NDArray[np.int32]:
    """Normalize directed hardware edges while preserving direction.

    Args:
        edges: Directed edge data with shape `(n_edges, 2)`.
        n_qubits: Optional physical qubit count used for bounds checks.

    Returns:
        A unique, contiguous `int32` array of directed edges.

    Raises:
        ValueError: If edges have invalid shape, contain self-edges, or are
            outside `[0, n_qubits)` when `n_qubits` is provided.
    """

    array = _edge_array(edges)
    if n_qubits is not None and (
        np.any(array < 0) or np.any(array >= int(n_qubits))
    ):
        raise ValueError("edges contain invalid qubit indices.")
    return np.ascontiguousarray(np.unique(array, axis=0), dtype=np.int32)


def normalize_undirected_edges(
    edges: object,
    *,
    n_qubits: int | None = None,
) -> NDArray[np.int32]:
    """Normalize hardware edges as undirected physical connectivity.

    Args:
        edges: Edge data with shape `(n_edges, 2)`.
        n_qubits: Optional physical qubit count used for bounds checks.

    Returns:
        A unique, contiguous `int32` array with each edge sorted as
        `(min_qubit, max_qubit)`.

    Raises:
        ValueError: If edges have invalid shape, contain self-edges, or are
            outside `[0, n_qubits)` when `n_qubits` is provided.
    """

    directed = normalize_directed_edges(edges, n_qubits=n_qubits)
    if directed.size == 0:
        return directed
    ordered = np.sort(directed, axis=1)
    return np.ascontiguousarray(np.unique(ordered, axis=0), dtype=np.int32)


def undirected_edges_from_directed(
    directed_edges: object,
    *,
    n_qubits: int | None = None,
) -> NDArray[np.int32]:
    """Collapse directed coupling data into undirected connectivity.

    Args:
        directed_edges: Directed edge data with shape `(n_edges, 2)`.
        n_qubits: Optional physical qubit count used for bounds checks.

    Returns:
        A normalized undirected edge array suitable for distance computation.

    Raises:
        ValueError: If the directed edge data is malformed or out of bounds.
    """

    return normalize_undirected_edges(directed_edges, n_qubits=n_qubits)


def _edge_set(edges: NDArray[np.integer]) -> set[tuple[int, int]]:
    """Convert an edge array into a Python set of integer edge tuples.

    Args:
        edges: Two-column edge array.

    Returns:
        Set of `(left, right)` edge tuples.
    """

    return {(int(left), int(right)) for left, right in np.asarray(edges)}


def grid_edge_set(rows: int, cols: int) -> set[tuple[int, int]]:
    """Build the undirected edge set for a row-major rectangular grid.

    Args:
        rows: Number of grid rows.
        cols: Number of grid columns.

    Returns:
        Set of nearest-neighbor grid edges in row-major qubit indexing.

    Raises:
        ValueError: If `rows` or `cols` is not positive.
    """

    rows = int(rows)
    cols = int(cols)
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive.")

    edges: set[tuple[int, int]] = set()
    for row in range(rows):
        for col in range(cols):
            qubit = row * cols + col
            if col + 1 < cols:
                edges.add((qubit, qubit + 1))
            if row + 1 < rows:
                edges.add((qubit, qubit + cols))
    return edges


def _line_edge_set(n_qubits: int) -> set[tuple[int, int]]:
    """Build the undirected path-graph edge set for a line.

    Args:
        n_qubits: Number of physical qubits in the line.

    Returns:
        Set of nearest-neighbor line edges.
    """

    return {(qubit, qubit + 1) for qubit in range(max(0, n_qubits - 1))}


def _complete_edge_set(n_qubits: int) -> set[tuple[int, int]]:
    """Build the undirected edge set for a complete graph.

    Args:
        n_qubits: Number of physical qubits.

    Returns:
        Set containing every unordered qubit pair.
    """

    return {
        (left, right)
        for left in range(n_qubits)
        for right in range(left + 1, n_qubits)
    }


def _degrees(n_qubits: int, undirected_edges: NDArray[np.int32]) -> NDArray[np.int32]:
    """Compute vertex degrees for an undirected hardware graph.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Normalized undirected edge array.

    Returns:
        `int32` degree vector of length `n_qubits`.
    """

    degrees = np.zeros(n_qubits, dtype=np.int32)
    for left, right in undirected_edges:
        degrees[int(left)] += 1
        degrees[int(right)] += 1
    return degrees


def _is_connected(n_qubits: int, undirected_edges: NDArray[np.int32]) -> bool:
    """Check whether an undirected hardware graph is connected.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Normalized undirected edge array.

    Returns:
        `True` if every physical qubit is reachable from qubit `0`.
    """

    if n_qubits == 1:
        return True
    if undirected_edges.shape[0] < n_qubits - 1:
        return False

    adjacency = [[] for _ in range(n_qubits)]
    for left, right in undirected_edges:
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))

    seen = {0}
    queue: deque[int] = deque([0])
    while queue:
        qubit = queue.popleft()
        for neighbor in adjacency[qubit]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return len(seen) == n_qubits


def _is_line(n_qubits: int, undirected_edges: NDArray[np.int32]) -> bool:
    """Check whether an undirected graph is a connected path graph.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Normalized undirected edge array.

    Returns:
        `True` when the graph is a line topology.
    """

    return (
        undirected_edges.shape[0] == max(0, n_qubits - 1)
        and _is_connected(n_qubits, undirected_edges)
        and bool(np.all(_degrees(n_qubits, undirected_edges) <= 2))
    )


def _is_complete(n_qubits: int, undirected_edges: NDArray[np.int32]) -> bool:
    """Check whether an undirected graph has complete-graph edge count.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Normalized undirected edge array.

    Returns:
        `True` when the graph has exactly one edge for every unordered qubit
        pair.
    """

    return undirected_edges.shape[0] == n_qubits * (n_qubits - 1) // 2


def _validate_shape(
    n_qubits: int,
    shape: tuple[int, int] | None,
) -> tuple[int, int] | None:
    """Validate an optional rectangular grid shape.

    Args:
        n_qubits: Number of physical qubits.
        shape: Optional `(rows, cols)` grid shape.

    Returns:
        Normalized `(rows, cols)` tuple, or `None` if no shape was supplied.

    Raises:
        ValueError: If the shape is malformed, non-positive, or inconsistent
            with `n_qubits`.
    """

    if shape is None:
        return None
    if len(shape) != 2:
        raise ValueError("shape must be a (rows, cols) pair.")
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError("shape dimensions must be positive.")
    if rows * cols != n_qubits:
        raise ValueError("shape dimensions must multiply to n_qubits.")
    return rows, cols


def _infer_grid_shape(
    n_qubits: int,
    undirected_edges: NDArray[np.int32],
) -> tuple[int, int] | None:
    """Infer an exact row-major grid shape from undirected edges.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Normalized undirected edge array.

    Returns:
        `(rows, cols)` if the graph exactly matches a row-major grid,
        otherwise `None`.
    """

    actual = _edge_set(undirected_edges)
    tried: set[tuple[int, int]] = set()
    for rows in range(1, int(np.sqrt(n_qubits)) + 1):
        if n_qubits % rows:
            continue
        cols = n_qubits // rows
        for candidate in ((rows, cols), (cols, rows)):
            if candidate in tried:
                continue
            tried.add(candidate)
            if actual == grid_edge_set(*candidate):
                return candidate
    return None


def detect_topology_kind(
    n_qubits: int,
    undirected_edges: object,
    *,
    shape: tuple[int, int] | None = None,
    kind: str | None = None,
) -> tuple[TopologyKind, tuple[int, int] | None]:
    """Classify normalized physical connectivity by topology family.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Edge data interpreted as undirected connectivity.
        shape: Optional grid shape used to validate or classify grid topology.
        kind: Optional explicit topology kind to validate against the edges.

    Returns:
        Pair of `(kind, shape)`, where `shape` is populated for grids and
        otherwise `None` unless explicitly supplied for a line.

    Raises:
        ValueError: If counts, shapes, kinds, or explicit kind assertions are
            invalid.
    """

    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")

    undirected = normalize_undirected_edges(undirected_edges, n_qubits=n_qubits)
    normalized_shape = _validate_shape(n_qubits, shape)
    actual_edges = _edge_set(undirected)

    if kind is not None:
        normalized_kind = _normalize_topology_kind(kind)
        if normalized_kind == "line" and not _is_line(n_qubits, undirected):
            raise ValueError("kind='line' requires a connected path graph.")
        if normalized_kind == "grid":
            if normalized_shape is None:
                normalized_shape = _infer_grid_shape(n_qubits, undirected)
            if (
                normalized_shape is None
                or actual_edges != grid_edge_set(*normalized_shape)
            ):
                raise ValueError(
                    "kind='grid' requires an exact row-major grid topology."
                )
        if normalized_kind == "complete" and not _is_complete(
            n_qubits,
            undirected,
        ):
            raise ValueError("kind='complete' requires a complete graph.")
        return normalized_kind, normalized_shape  # type: ignore[return-value]

    if _is_line(n_qubits, undirected):
        return "line", normalized_shape

    if normalized_shape is not None:
        if actual_edges != grid_edge_set(*normalized_shape):
            raise ValueError("shape does not match row-major grid edges.")
        return "grid", normalized_shape

    if _is_complete(n_qubits, undirected):
        return "complete", None

    inferred_shape = _infer_grid_shape(n_qubits, undirected)
    if inferred_shape is not None:
        return "grid", inferred_shape

    return "generic", None


def _line_distances(n_qubits: int) -> NDArray[np.float64]:
    """Compute exact shortest-path distances for a line topology.

    Args:
        n_qubits: Number of physical qubits in the line.

    Returns:
        Dense `float64` distance matrix.
    """

    indices = np.arange(n_qubits, dtype=np.int64)
    return np.abs(indices[:, None] - indices[None, :]).astype(np.float64)


def _grid_distances(rows: int, cols: int) -> NDArray[np.float64]:
    """Compute Manhattan shortest-path distances for a rectangular grid.

    Args:
        rows: Number of grid rows.
        cols: Number of grid columns.

    Returns:
        Dense `float64` distance matrix in row-major qubit indexing.
    """

    n_qubits = rows * cols
    indices = np.arange(n_qubits, dtype=np.int64)
    row = indices // cols
    col = indices % cols
    return (
        np.abs(row[:, None] - row[None, :])
        + np.abs(col[:, None] - col[None, :])
    ).astype(np.float64)


def _complete_distances(n_qubits: int) -> NDArray[np.float64]:
    """Compute shortest-path distances for a complete graph.

    Args:
        n_qubits: Number of physical qubits.

    Returns:
        Dense `float64` distance matrix with zero diagonal and unit off-diagonal
        entries.
    """

    distances = np.ones((n_qubits, n_qubits), dtype=np.float64)
    np.fill_diagonal(distances, 0.0)
    return distances


def all_pairs_shortest_paths(
    n_qubits: int,
    undirected_edges: object,
) -> NDArray[np.float64]:
    """Compute all-pairs shortest paths for an arbitrary sparse topology.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Edge data interpreted as undirected connectivity.

    Returns:
        Dense `float64` distance matrix. Disconnected pairs are `np.inf`.

    Raises:
        ValueError: If `n_qubits` or the edge data is invalid.
    """

    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")

    undirected = normalize_undirected_edges(undirected_edges, n_qubits=n_qubits)
    adjacency = [[] for _ in range(n_qubits)]
    for left, right in undirected:
        adjacency[int(left)].append(int(right))
        adjacency[int(right)].append(int(left))

    distances = np.full((n_qubits, n_qubits), np.inf, dtype=np.float64)
    for source in range(n_qubits):
        distances[source, source] = 0.0
        queue: deque[int] = deque([source])
        while queue:
            qubit = queue.popleft()
            for neighbor in adjacency[qubit]:
                if np.isinf(distances[source, neighbor]):
                    distances[source, neighbor] = distances[source, qubit] + 1.0
                    queue.append(neighbor)
    return distances


def _distance_matrix(
    *,
    n_qubits: int,
    undirected_edges: NDArray[np.int32],
    kind: TopologyKind,
    shape: tuple[int, int] | None,
) -> NDArray[np.float64]:
    """Choose the fastest available distance computation for a topology.

    Args:
        n_qubits: Number of physical qubits.
        undirected_edges: Normalized undirected edge array.
        kind: Detected or explicit topology kind.
        shape: Optional rectangular grid shape.

    Returns:
        Dense `float64` all-pairs distance matrix.
    """

    edge_set = _edge_set(undirected_edges)
    if kind == "complete" and edge_set == _complete_edge_set(n_qubits):
        return _complete_distances(n_qubits)
    if kind == "line" and edge_set == _line_edge_set(n_qubits):
        return _line_distances(n_qubits)
    if kind == "grid" and shape is not None and edge_set == grid_edge_set(*shape):
        return _grid_distances(*shape)
    return all_pairs_shortest_paths(n_qubits, undirected_edges)


@dataclass(frozen=True, slots=True, eq=False)
class HardwareTopology:
    """Immutable physical hardware connectivity and distance data.

    Attributes:
        n_qubits: Number of physical qubits.
        directed_edges: Normalized directed hardware couplings.
        undirected_edges: Normalized undirected connectivity used for distances.
        distances: Symmetric all-pairs physical shortest-path matrix.
        kind: Descriptive topology family.
        shape: Optional `(rows, cols)` for rectangular grids.
        metadata: Optional provenance data from builders or interop adapters.
    """

    n_qubits: int
    directed_edges: NDArray[np.int32]
    undirected_edges: NDArray[np.int32]
    distances: NDArray[np.float64]
    kind: TopologyKind = "generic"
    shape: tuple[int, int] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize inputs, validate invariants, and freeze arrays.

        Raises:
            ValueError: If qubit counts, edges, shape, kind, or distance matrix
                invariants are invalid.
        """

        n_qubits = int(self.n_qubits)
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive.")
        kind = _normalize_topology_kind(self.kind)

        shape = _validate_shape(n_qubits, self.shape)
        directed = normalize_directed_edges(self.directed_edges, n_qubits=n_qubits)
        undirected = normalize_undirected_edges(
            self.undirected_edges,
            n_qubits=n_qubits,
        )
        distances = np.ascontiguousarray(self.distances, dtype=np.float64)

        if distances.shape != (n_qubits, n_qubits):
            raise ValueError("distances must have shape (n_qubits, n_qubits).")
        if not np.all(np.diag(distances) == 0.0):
            raise ValueError("distance matrix diagonal must be zero.")
        if np.any(distances < 0):
            raise ValueError("distances must be non-negative.")
        if not np.array_equal(distances, distances.T):
            raise ValueError("distance matrix must be symmetric.")

        directed.setflags(write=False)
        undirected.setflags(write=False)
        distances.setflags(write=False)

        object.__setattr__(self, "n_qubits", n_qubits)
        object.__setattr__(self, "directed_edges", directed)
        object.__setattr__(self, "undirected_edges", undirected)
        object.__setattr__(self, "distances", distances)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )


def topology_from_edges(
    n_qubits: int,
    edges: object,
    *,
    kind: str | None = None,
    shape: tuple[int, int] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> HardwareTopology:
    """Build a hardware topology from physical edge data.

    Args:
        n_qubits: Number of physical qubits.
        edges: Directed or undirected edge data with shape `(n_edges, 2)`.
        kind: Optional explicit topology kind to validate against the edges.
        shape: Optional grid shape used for grid validation or classification.
        metadata: Optional provenance data stored on the topology.

    Returns:
        A normalized immutable `HardwareTopology` with precomputed distances.

    Raises:
        ValueError: If inputs are invalid or explicit `kind`/`shape` assertions
            do not match the edge data.
    """

    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")

    directed = normalize_directed_edges(edges, n_qubits=n_qubits)
    undirected = undirected_edges_from_directed(directed, n_qubits=n_qubits)
    detected_kind, detected_shape = detect_topology_kind(
        n_qubits,
        undirected,
        kind=kind,
        shape=shape,
    )
    distances = _distance_matrix(
        n_qubits=n_qubits,
        undirected_edges=undirected,
        kind=detected_kind,
        shape=detected_shape,
    )
    return HardwareTopology(
        n_qubits=n_qubits,
        directed_edges=directed,
        undirected_edges=undirected,
        distances=distances,
        kind=detected_kind,
        shape=detected_shape,
        metadata={} if metadata is None else metadata,
    )


def line_topology(n_qubits: int) -> HardwareTopology:
    """Build a physical line topology.

    Args:
        n_qubits: Number of physical qubits in the line.

    Returns:
        `HardwareTopology` with path-graph connectivity and exact line
        distances.

    Raises:
        ValueError: If `n_qubits` is not positive.
    """

    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")
    return topology_from_edges(
        n_qubits,
        sorted(_line_edge_set(n_qubits)),
        kind="line",
        metadata={"family": "line"},
    )


def grid_topology(rows: int, cols: int) -> HardwareTopology:
    """Build a physical row-major rectangular grid topology.

    Args:
        rows: Number of grid rows.
        cols: Number of grid columns.

    Returns:
        `HardwareTopology` with nearest-neighbor grid connectivity and
        Manhattan distances.

    Raises:
        ValueError: If `rows` or `cols` is not positive.
    """

    rows = int(rows)
    cols = int(cols)
    return topology_from_edges(
        rows * cols,
        sorted(grid_edge_set(rows, cols)),
        kind="grid",
        shape=(rows, cols),
        metadata={"family": "grid", "rows": rows, "cols": cols},
    )


def complete_topology(n_qubits: int) -> HardwareTopology:
    """Build a physical complete-graph topology.

    Args:
        n_qubits: Number of physical qubits.

    Returns:
        `HardwareTopology` with all-to-all connectivity and unit off-diagonal
        distances.

    Raises:
        ValueError: If `n_qubits` is not positive.
    """

    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")
    return topology_from_edges(
        n_qubits,
        sorted(_complete_edge_set(n_qubits)),
        kind="complete",
        metadata={"family": "complete"},
    )


__all__ = [
    "HardwareTopology",
    "TopologyKind",
    "all_pairs_shortest_paths",
    "complete_topology",
    "detect_topology_kind",
    "grid_edge_set",
    "grid_topology",
    "line_topology",
    "normalize_directed_edges",
    "normalize_undirected_edges",
    "topology_from_edges",
    "undirected_edges_from_directed",
]

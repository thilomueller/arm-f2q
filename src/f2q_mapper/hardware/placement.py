from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, slots=True, eq=False)
class QubitPlacement:
    """Injective map from logical qubits to physical hardware qubits.

    Attributes:
        logical_to_physical: One-dimensional array where entry `i` is the
            physical qubit used by logical qubit `i`.
        n_physical_qubits: Optional total number of physical qubits in the
            containing hardware object. When omitted, it is inferred from the
            largest active physical index.
    """

    logical_to_physical: NDArray[np.int64]
    n_physical_qubits: int | None = None

    def __post_init__(self) -> None:
        """Normalize placement arrays, validate invariants, and freeze storage.

        Raises:
            ValueError: If the placement is empty, non-injective, negative, or
                inconsistent with `n_physical_qubits`.
        """

        logical_to_physical = np.ascontiguousarray(
            np.asarray(self.logical_to_physical, dtype=np.int64)
        )
        n_physical_qubits = (
            None
            if self.n_physical_qubits is None
            else int(self.n_physical_qubits)
        )

        object.__setattr__(self, "logical_to_physical", logical_to_physical)
        object.__setattr__(self, "n_physical_qubits", n_physical_qubits)
        self._validate()
        logical_to_physical.setflags(write=False)

    @property
    def n_logical(self) -> int:
        """Return the number of logical qubits described by the placement.

        Returns:
            Length of `logical_to_physical`.
        """

        return int(self.logical_to_physical.size)

    @property
    def n_physical(self) -> int:
        """Return the declared or inferred physical qubit capacity.

        Returns:
            `n_physical_qubits` when supplied, otherwise one plus the largest
            active physical qubit index.
        """

        if self.n_physical_qubits is not None:
            return int(self.n_physical_qubits)
        return int(np.max(self.logical_to_physical)) + 1

    @property
    def active_physical_qubits(self) -> NDArray[np.int64]:
        """Return the physical qubits occupied by logical qubits.

        Returns:
            Writable copy of `logical_to_physical`.
        """

        return self.logical_to_physical.copy()

    @property
    def physical_to_logical(self) -> NDArray[np.int64]:
        """Build the inverse physical-to-logical placement array.

        Returns:
            Array of length `n_physical`; inactive physical qubits contain `-1`,
            and active physical qubits contain their logical index.
        """

        inverse = np.full(self.n_physical, -1, dtype=np.int64)
        inverse[self.logical_to_physical] = np.arange(
            self.n_logical,
            dtype=np.int64,
        )
        return inverse

    @property
    def stable_hash(self) -> str:
        payload = {"format": "f2q-qubit-placement-v1", "logical_to_physical": [int(v) for v in self.logical_to_physical], "n_physical_qubits": self.n_physical}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _validate(self) -> None:
        if self.logical_to_physical.ndim != 1:
            raise ValueError("logical_to_physical must be one-dimensional.")
        if self.logical_to_physical.size == 0:
            raise ValueError("logical_to_physical must contain at least one entry.")
        if np.any(self.logical_to_physical < 0):
            raise ValueError("logical_to_physical must contain non-negative values.")
        if np.unique(self.logical_to_physical).size != self.logical_to_physical.size:
            raise ValueError("logical_to_physical must be injective.")
        if self.n_physical_qubits is not None and self.n_physical_qubits <= 0:
            raise ValueError("n_physical_qubits must be positive.")
        if self.n_physical < self.n_logical:
            raise ValueError("n_physical must be at least n_logical.")
        if int(np.max(self.logical_to_physical)) >= self.n_physical:
            raise ValueError("logical_to_physical contains an out-of-range qubit.")


@dataclass(frozen=True, slots=True, eq=False)
class PlacementArtifact:
    """Immutable fermionic placement ``pi_eta = rho o eta^{-1}``."""

    physical_mode_embedding: tuple[int, ...]
    fermionic_order: tuple[int, ...]
    n_physical_qubits: int

    def __post_init__(self) -> None:
        rho = tuple(int(v) for v in self.physical_mode_embedding)
        eta = tuple(int(v) for v in self.fermionic_order)
        n_physical = int(self.n_physical_qubits)
        if not rho or len(rho) != len(eta):
            raise ValueError("rho and eta must have the same nonzero length.")
        if sorted(eta) != list(range(len(eta))):
            raise ValueError("fermionic_order must be a permutation.")
        if n_physical <= 0 or len(set(rho)) != len(rho) or min(rho) < 0 or max(rho) >= n_physical:
            raise ValueError("physical_mode_embedding must be injective and in range.")
        object.__setattr__(self, "physical_mode_embedding", rho)
        object.__setattr__(self, "fermionic_order", eta)
        object.__setattr__(self, "n_physical_qubits", n_physical)

    @property
    def logical_to_physical(self) -> tuple[int, ...]:
        result = [0] * len(self.fermionic_order)
        for old_mode, logical in enumerate(self.fermionic_order):
            result[logical] = self.physical_mode_embedding[old_mode]
        return tuple(result)

    @property
    def active_physical_register(self) -> tuple[int, ...]:
        return tuple(sorted(self.physical_mode_embedding))

    @property
    def physical_to_logical(self) -> tuple[int, ...]:
        inverse = [-1] * self.n_physical_qubits
        for logical, physical in enumerate(self.logical_to_physical):
            inverse[physical] = logical
        return tuple(inverse)

    @property
    def qubit_placement(self) -> QubitPlacement:
        return QubitPlacement(np.asarray(self.logical_to_physical, dtype=np.int64), self.n_physical_qubits)

    @property
    def stable_hash(self) -> str:
        payload = {"format": "f2q-placement-artifact-v1", "physical_mode_embedding": self.physical_mode_embedding, "fermionic_order": self.fermionic_order, "logical_to_physical": self.logical_to_physical, "active_physical_register": self.active_physical_register, "physical_to_logical": self.physical_to_logical, "n_physical_qubits": self.n_physical_qubits}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

def identity_placement(
    n_qubits: int,
    *,
    n_physical_qubits: int | None = None,
) -> QubitPlacement:
    """Build an identity logical-to-physical placement.

    Args:
        n_qubits: Number of active logical qubits.
        n_physical_qubits: Optional total physical qubit capacity. This may be
            larger than `n_qubits` to represent an active subset of hardware.

    Returns:
        `QubitPlacement` with logical qubit `i` mapped to physical qubit `i`.

    Raises:
        ValueError: If `n_qubits` or `n_physical_qubits` is invalid.
    """

    n_qubits = int(n_qubits)
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")
    return QubitPlacement(
        logical_to_physical=np.arange(n_qubits, dtype=np.int64),
        n_physical_qubits=n_physical_qubits,
    )


def placement_from_sequence(
    logical_to_physical: ArrayLike,
    *,
    n_physical_qubits: int | None = None,
) -> QubitPlacement:
    """Build a placement from explicit logical-to-physical indices.

    Args:
        logical_to_physical: Sequence where entry `i` is the physical qubit for
            logical qubit `i`.
        n_physical_qubits: Optional total physical qubit capacity.

    Returns:
        Validated immutable `QubitPlacement`.

    Raises:
        ValueError: If the sequence is not a valid injective placement.
    """

    return QubitPlacement(
        logical_to_physical=np.asarray(logical_to_physical, dtype=np.int64),
        n_physical_qubits=n_physical_qubits,
    )


__all__ = [
    "PlacementArtifact",
    "QubitPlacement",
    "identity_placement",
    "placement_from_sequence",
]

"""Exact, ansatz-independent linear occupation encodings over GF(2).

Vectors are q0/mode0 first, with logical column convention q = A f.
Physical placement and mode labels are independent metadata. No affine offset.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    from f2q_mapper.mappings.cnot import CNOTMapping
    from f2q_mapper.operator_representation import SymplecticPauliOperator


_JSON_CONVENTION = "q=A f mod 2; mode0-first; logical"
_BUNDLE_CONVENTION = (
    "column vectors; A acts after enumeration, B on canonical occupations"
)


def _binary(value: object, *, name: str) -> np.ndarray:
    a = np.asarray(value)
    if a.dtype.kind not in "biu" or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must contain binary integers or booleans")
    return np.array(a, dtype=np.uint8, copy=True)


def _positive_width(n: int) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n_modes must be a positive integer")
    return int(n)


def _inverse(a: np.ndarray) -> np.ndarray:
    n = a.shape[0]
    aug = np.concatenate((a.copy(), np.eye(n, dtype=np.uint8)), axis=1)
    for i in range(n):
        pivots = np.flatnonzero(aug[i:, i])
        if not len(pivots):
            raise ValueError("encoding matrix is singular over GF(2)")
        p = i + int(pivots[0])
        aug[[i, p]] = aug[[p, i]]
        rows = np.flatnonzero(aug[:, i])
        rows = rows[rows != i]
        aug[rows] ^= aug[i]
    return aug[:, n:]


def _frozen(a: np.ndarray) -> np.ndarray:
    # Immutable bytes backing: even setflags(write=True) cannot mutate it.
    return np.frombuffer(a.tobytes(), dtype=np.uint8).reshape(a.shape)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class LinearEncoding:
    """Invertible n x n binary matrix; q = A f (mod 2).

    This is also the unitary U_A|f> = |A f>. When constructed from gates,
    the matrix represents their action on the input bits, in execution order.
    To represent the full fermionic encoding, compose with the reference
    encoding and supply occupation vectors in the documented mode order.
    """

    _matrix: np.ndarray
    _inverse_matrix: np.ndarray

    def __init__(self, matrix: object):
        a = _binary(matrix, name="matrix")
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
            raise ValueError("encoding matrix must be nonempty and square")
        object.__setattr__(self, "_matrix", _frozen(a))
        object.__setattr__(self, "_inverse_matrix", _frozen(_inverse(a)))

    @property
    def n_modes(self) -> int:
        return self._matrix.shape[0]

    @property
    def matrix(self) -> np.ndarray:
        return self._matrix

    @property
    def inverse_matrix(self) -> np.ndarray:
        return self._inverse_matrix

    @classmethod
    def identity(cls, n_modes: int) -> LinearEncoding:
        return cls(np.eye(_positive_width(n_modes), dtype=np.uint8))

    @classmethod
    def from_cnot_gates(
        cls,
        n_modes: int,
        gates: Iterable[tuple[int, int]],
        *,
        reference: LinearEncoding | None = None,
    ) -> LinearEncoding:
        """Replay (control, target) gates in chronological execution order."""
        n = _positive_width(n_modes)
        if reference is not None and (
            not isinstance(reference, cls) or reference.n_modes != n
        ):
            raise ValueError("reference must be a LinearEncoding of the same width")
        a = np.eye(n, dtype=np.uint8) if reference is None else reference.matrix.copy()
        for gate in gates:
            c, t = gate
            if (
                any(
                    isinstance(i, (bool, np.bool_))
                    or not isinstance(i, Integral)
                    or not 0 <= i < n
                    for i in (c, t)
                )
                or c == t
            ):
                raise ValueError(f"invalid CNOT pair: {gate!r}")
            a[t] ^= a[c]
        return cls(a)

    @classmethod
    def from_cnot_mapping(
        cls, mapping: CNOTMapping, *, reference: LinearEncoding | None = None
    ) -> LinearEncoding:
        """Use the ordered enabled gate list of a concrete CNOT mapping."""
        return cls.from_cnot_gates(
            mapping.ansatz.n_qubits, mapping.enabled_cnot_pairs, reference=reference
        )

    @classmethod
    def from_mapping_bundle(
        cls, directory: str | Path, *, relative: bool = False
    ) -> LinearEncoding:
        """Read an archived schema 1.0 bundle without changing its files.

        B maps canonical occupation bits to logical qubits. With relative=True,
        return A, which acts on enumerated bits and conjugates the enumerated
        Jordan–Wigner operator. Both matrices exclude physical placement.
        """
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("schema_version") != "1.0"
            or metadata.get("matrix_convention") != _BUNDLE_CONVENTION
            or metadata.get("reference_encoding") != "jordan_wigner"
        ):
            raise ValueError("unsupported mapping bundle schema or convention")
        n = _positive_width(metadata.get("n_modes"))
        if metadata.get("n_qubits") != n:
            raise ValueError(
                "mapping bundle must have equal mode and logical qubit counts"
            )

        key = "A" if relative else "B"
        with np.load(directory / "transformation.npz", allow_pickle=False) as arrays:
            offset = _binary(arrays["offset"], name="offset")
            if offset.shape != (n,) or np.any(offset):
                raise ValueError("linear mapping bundle must have a zero offset")
            encoding = cls(arrays[key])
            inverse = _binary(arrays[f"{key}_inverse"], name=f"{key}_inverse")
        if encoding.n_modes != n or not np.array_equal(
            encoding.inverse_matrix, inverse
        ):
            raise ValueError(f"{key} matrix or inverse disagrees with the bundle")
        return encoding

    def compose(self, right: LinearEncoding) -> LinearEncoding:
        """Return self after right: A_self A_right."""
        if not isinstance(right, LinearEncoding) or right.n_modes != self.n_modes:
            raise ValueError("encodings must have equal width")
        return LinearEncoding((self.matrix @ right.matrix) & 1)

    def _bits(self, value: object, name: str) -> np.ndarray:
        a = _binary(value, name=name)
        if a.ndim < 1 or a.shape[-1] != self.n_modes:
            raise ValueError(f"{name} must have final dimension {self.n_modes}")
        return a

    def encode(self, occupation_bits: object) -> np.ndarray:
        """Encode a single vector or a batch, with modes on the last axis."""
        return (self._bits(occupation_bits, "occupation_bits") @ self.matrix.T) & 1

    def decode(self, qubit_bits: object) -> np.ndarray:
        return (self._bits(qubit_bits, "qubit_bits") @ self.inverse_matrix.T) & 1

    def transform_symplectic(
        self, x_bits: object, z_bits: object
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return x', z', and signs for U_A P(x,z) U_A^dagger.

        Canonical Paulis are i**sum(x*z) X**x Z**z. The sign is essential
        when Y factors are present. Pauli vectors occupy the final axis.
        """
        x = self._bits(x_bits, "x_bits")
        z = self._bits(z_bits, "z_bits")
        if x.shape != z.shape:
            raise ValueError("x_bits and z_bits must have identical shapes")
        xp = (x @ self.matrix.T) & 1
        zp = (z @ self.inverse_matrix) & 1
        old_y = np.sum(x & z, axis=-1, dtype=np.int64)
        new_y = np.sum(xp & zp, axis=-1, dtype=np.int64)
        delta = (old_y - new_y) % 4
        if np.any(delta % 2):
            raise ArithmeticError("symplectic parity was not preserved")
        signs = np.where(delta == 0, 1, -1).astype(np.int8)
        return xp, zp, signs

    def transform(self, operator: SymplecticPauliOperator) -> SymplecticPauliOperator:
        """Conjugate a logical Pauli operator by U_A, preserving term order."""
        from f2q_mapper.operator_representation import SymplecticPauliOperator

        if not isinstance(operator, SymplecticPauliOperator):
            raise TypeError("operator must be a SymplecticPauliOperator")
        x, z, s = self.transform_symplectic(operator.x_bits, operator.z_bits)
        return SymplecticPauliOperator.from_binary_symplectic(
            x_bits=x.astype(bool),
            z_bits=z.astype(bool),
            coefficients=operator.coefficients * s,
            copy=True,
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "convention": _JSON_CONVENTION,
            "encoding_matrix": self.matrix.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> LinearEncoding:
        if (
            not isinstance(data, dict)
            or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1
            or data.get("convention") != _JSON_CONVENTION
            or "encoding_matrix" not in data
        ):
            raise ValueError("unsupported linear-encoding schema or convention")
        return cls(data["encoding_matrix"])

    def save(self, path: str | Path) -> None:
        """Save versioned JSON or a raw .npy matrix (no placement metadata)."""
        path = Path(path)
        if path.suffix == ".npy":
            np.save(path, self.matrix, allow_pickle=False)
        elif path.suffix == ".json":
            path.write_text(
                json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
        else:
            raise ValueError("expected a .json or .npy path")

    @classmethod
    def load(cls, path: str | Path) -> LinearEncoding:
        path = Path(path)
        if path.suffix == ".npy":
            return cls(np.load(path, allow_pickle=False))
        if path.suffix == ".json":
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        raise ValueError("expected a .json or .npy path")


__all__ = ["LinearEncoding"]

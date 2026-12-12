from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f2q_mapper.backends.cpu import CpuPackedPauliOperator, WORD_BITS

from ._cupy import cp


FULL_WORD_MASK = (1 << WORD_BITS) - 1


@dataclass(frozen=True, slots=True, eq=False)
class CudaPackedPauliOperator:
    """Read-only packed Pauli operator stored on one CUDA device."""

    x_words: cp.ndarray
    z_words: cp.ndarray
    coefficients: cp.ndarray

    def __post_init__(self) -> None:
        self._validate_structure()

    @property
    def n_qubits(self) -> int:
        return int(self.x_words.shape[0])

    @property
    def n_terms(self) -> int:
        return int(self.coefficients.shape[0])

    @property
    def n_words(self) -> int:
        return int(self.x_words.shape[1])

    @property
    def device_id(self) -> int:
        return int(self.x_words.device.id)

    @property
    def final_word_mask(self) -> int:
        if self.n_words == 0:
            return 0

        valid_bits = self.n_terms % WORD_BITS
        if valid_bits == 0:
            return FULL_WORD_MASK

        return (1 << valid_bits) - 1

    @property
    def nbytes(self) -> int:
        return int(
            self.x_words.nbytes
            + self.z_words.nbytes
            + self.coefficients.nbytes
        )

    def to_cpu(self) -> CpuPackedPauliOperator:
        """Copy device storage back to validated CPU packed storage."""

        return CpuPackedPauliOperator(
            x_words=np.ascontiguousarray(
                cp.asnumpy(self.x_words),
                dtype=np.uint64,
            ),
            z_words=np.ascontiguousarray(
                cp.asnumpy(self.z_words),
                dtype=np.uint64,
            ),
            coefficients=np.ascontiguousarray(
                cp.asnumpy(self.coefficients),
                dtype=np.complex128,
            ),
        )

    def validate_padding_bits(self) -> None:
        """Synchronizing debug check for zero padding bits in the final word."""

        if self.n_words == 0:
            return

        invalid_mask = cp.uint64(FULL_WORD_MASK ^ self.final_word_mask)
        if int(invalid_mask) == 0:
            return

        invalid_x = cp.any(cp.bitwise_and(self.x_words[:, -1], invalid_mask))
        invalid_z = cp.any(cp.bitwise_and(self.z_words[:, -1], invalid_mask))

        if bool(invalid_x.item()):
            raise ValueError("x_words contains nonzero padding bits.")

        if bool(invalid_z.item()):
            raise ValueError("z_words contains nonzero padding bits.")

    def _validate_structure(self) -> None:
        self._validate_array_types()
        self._validate_devices()
        self._validate_dtypes()
        self._validate_shapes()
        self._validate_contiguity()

    def _validate_array_types(self) -> None:
        arrays = {
            "x_words": self.x_words,
            "z_words": self.z_words,
            "coefficients": self.coefficients,
        }

        for name, array in arrays.items():
            if not isinstance(array, cp.ndarray):
                raise TypeError(
                    f"{name} must be a cupy.ndarray; got {type(array).__name__}."
                )

    def _validate_devices(self) -> None:
        x_device = int(self.x_words.device.id)
        z_device = int(self.z_words.device.id)
        coefficient_device = int(self.coefficients.device.id)

        if z_device != x_device:
            raise ValueError("x_words and z_words must reside on the same device.")

        if coefficient_device != x_device:
            raise ValueError(
                "coefficients must reside on the same CUDA device as x_words."
            )

    def _validate_dtypes(self) -> None:
        if self.x_words.dtype != cp.uint64:
            raise TypeError(
                f"x_words must have dtype uint64; got {self.x_words.dtype}."
            )

        if self.z_words.dtype != cp.uint64:
            raise TypeError(
                f"z_words must have dtype uint64; got {self.z_words.dtype}."
            )

        if self.coefficients.dtype != cp.complex128:
            raise TypeError(
                "coefficients must have dtype complex128; "
                f"got {self.coefficients.dtype}."
            )

    def _validate_shapes(self) -> None:
        if self.x_words.ndim != 2:
            raise ValueError(
                f"x_words must be two-dimensional; got ndim={self.x_words.ndim}."
            )

        if self.z_words.ndim != 2:
            raise ValueError(
                f"z_words must be two-dimensional; got ndim={self.z_words.ndim}."
            )

        if self.coefficients.ndim != 1:
            raise ValueError(
                "coefficients must be one-dimensional; "
                f"got ndim={self.coefficients.ndim}."
            )

        if self.x_words.shape != self.z_words.shape:
            raise ValueError(
                "x_words and z_words must have identical shapes; "
                f"received {self.x_words.shape} and {self.z_words.shape}."
            )

        if self.n_qubits <= 0:
            raise ValueError("packed operators must contain at least one qubit.")

        expected_words = (self.n_terms + WORD_BITS - 1) // WORD_BITS
        expected_shape = (self.n_qubits, expected_words)

        if self.x_words.shape != expected_shape:
            raise ValueError(
                f"x_words and z_words must have shape {expected_shape}; "
                f"got {self.x_words.shape}."
            )

    def _validate_contiguity(self) -> None:
        if not self.x_words.flags.c_contiguous:
            raise ValueError("x_words must be C-contiguous.")

        if not self.z_words.flags.c_contiguous:
            raise ValueError("z_words must be C-contiguous.")

        if not self.coefficients.flags.c_contiguous:
            raise ValueError("coefficients must be C-contiguous.")


def upload_pauli_operator(
    packed: CpuPackedPauliOperator,
    *,
    device: int | None = None,
) -> CudaPackedPauliOperator:
    """Upload CPU packed storage to a CUDA device."""

    if not isinstance(packed, CpuPackedPauliOperator):
        raise TypeError("packed must be a CpuPackedPauliOperator.")

    if device is None:
        return _upload_on_current_device(packed)

    with cp.cuda.Device(int(device)):
        return _upload_on_current_device(packed)


def _upload_on_current_device(
    packed: CpuPackedPauliOperator,
) -> CudaPackedPauliOperator:
    return CudaPackedPauliOperator(
        x_words=cp.ascontiguousarray(cp.asarray(packed.x_words, dtype=cp.uint64)),
        z_words=cp.ascontiguousarray(cp.asarray(packed.z_words, dtype=cp.uint64)),
        coefficients=cp.ascontiguousarray(
            cp.asarray(packed.coefficients, dtype=cp.complex128)
        ),
    )
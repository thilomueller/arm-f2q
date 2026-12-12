from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.backends.cpu import pack_pauli_operator
from f2q_mapper.backends.cuda import CudaPackedPauliOperator, upload_pauli_operator


def _upload_or_skip(packed):
    try:
        return upload_pauli_operator(packed)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA runtime is unavailable: {exc}")


def test_upload_keeps_strict_device_storage_and_roundtrips_to_cpu():
    operator = SymplecticPauliOperator.from_binary_symplectic(
        x_bits=[
            [1, 0],
            [1, 1],
            [0, 0],
            [0, 1],
            [1, 1],
        ],
        z_bits=[
            [0, 1],
            [1, 1],
            [0, 0],
            [1, 0],
            [1, 0],
        ],
        coefficients=[1.0, -2.0j, 0.0, 3.5, -1.25],
    )
    cpu_packed = pack_pauli_operator(operator)

    cuda_packed = _upload_or_skip(cpu_packed)

    assert isinstance(cuda_packed, CudaPackedPauliOperator)
    assert isinstance(cuda_packed.x_words, cp.ndarray)
    assert isinstance(cuda_packed.z_words, cp.ndarray)
    assert isinstance(cuda_packed.coefficients, cp.ndarray)
    assert cuda_packed.x_words.dtype == cp.uint64
    assert cuda_packed.z_words.dtype == cp.uint64
    assert cuda_packed.coefficients.dtype == cp.complex128
    assert cuda_packed.x_words.shape == cpu_packed.x_words.shape
    assert cuda_packed.n_qubits == cpu_packed.n_qubits
    assert cuda_packed.n_terms == cpu_packed.n_terms
    assert cuda_packed.n_words == cpu_packed.n_words

    roundtrip = cuda_packed.to_cpu()
    assert np.array_equal(roundtrip.x_words, cpu_packed.x_words)
    assert np.array_equal(roundtrip.z_words, cpu_packed.z_words)
    assert np.array_equal(roundtrip.coefficients, cpu_packed.coefficients)


def test_upload_rejects_wrong_type():
    with pytest.raises(TypeError):
        upload_pauli_operator(object())


def test_cuda_padding_validation_rejects_nonzero_tail_bits():
    try:
        x_words = cp.zeros((1, 1), dtype=cp.uint64)
        z_words = cp.zeros((1, 1), dtype=cp.uint64)
        coefficients = cp.ones(1, dtype=cp.complex128)
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA runtime is unavailable: {exc}")

    x_words[0, 0] = cp.uint64(1 << 63)
    candidate = CudaPackedPauliOperator(
        x_words=x_words,
        z_words=z_words,
        coefficients=coefficients,
    )

    with pytest.raises(ValueError, match="padding"):
        candidate.validate_padding_bits()
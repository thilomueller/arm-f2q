from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends import Backend
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.hardware import line_topology
from f2q_mapper.metrics import MeanPauliWeight, MSTCNOTCost


def test_cpu_namespace_exposes_only_backend_evaluation_api():
    import f2q_mapper.backends.cpu as cpu

    assert cpu.CPUBackend is CPUBackend
    assert "CPUBackend" in cpu.__all__
    assert "evaluate_metric" not in cpu.__dict__
    assert "evaluate_metric_batch" not in cpu.__dict__
    assert "evaluate_metric" not in cpu.__all__
    assert "evaluate_metric_batch" not in cpu.__all__


def test_backend_protocol_describes_the_concrete_method_surface():
    assert Backend.__name__ == "Backend"
    assert callable(CPUBackend().evaluate_metric)
    assert callable(CPUBackend().evaluate_metric_batch)


def test_cpu_backend_result_types_and_empty_batch():
    backend = CPUBackend()
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_pauli_strings([("XI", 1.0)])
    )
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )

    scalar = backend.evaluate_metric(packed, MeanPauliWeight())
    batch = backend.evaluate_metric_batch(
        packed,
        MeanPauliWeight(),
        ansatz=ansatz,
        masks=np.asarray([[0], [1]], dtype=np.uint8),
    )
    empty = backend.evaluate_metric_batch(
        packed,
        MeanPauliWeight(),
        ansatz=ansatz,
        masks=np.empty((0, ansatz.n_parameters), dtype=np.uint8),
    )

    assert type(scalar) is float
    assert isinstance(batch, np.ndarray)
    assert batch.dtype == np.float64
    assert batch.shape == (2,)
    assert empty.dtype == np.float64
    assert empty.shape == (0,)


def test_cpu_backend_rejects_wrong_storage_and_unknown_metrics():
    backend = CPUBackend()
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_pauli_strings([("X", 1.0)])
    )

    with pytest.raises(TypeError, match="CpuPackedPauliOperator"):
        backend.evaluate_metric(object(), MeanPauliWeight())
    with pytest.raises(TypeError, match="Unsupported metric"):
        backend.evaluate_metric(packed, object())


def test_cpu_empty_batch_still_validates_metric_context():
    backend = CPUBackend()
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_pauli_strings([("XI", 1.0)])
    )
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )
    masks = np.empty((0, ansatz.n_parameters), dtype=np.uint8)

    with pytest.raises(ValueError, match="placement"):
        backend.evaluate_metric_batch(
            packed,
            MSTCNOTCost(line_topology(2)),
            ansatz=ansatz,
            masks=masks,
        )


def test_cpu_evaluation_does_not_mutate_packed_storage():
    backend = CPUBackend()
    packed = pack_pauli_operator(
        SymplecticPauliOperator.from_pauli_strings(
            [("XI", 1.0), ("ZX", -2.0)]
        )
    )
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )
    x_before = packed.x_words.copy()
    z_before = packed.z_words.copy()
    coefficients_before = packed.coefficients.copy()

    backend.evaluate_metric_batch(
        packed,
        MeanPauliWeight(),
        ansatz=ansatz,
        masks=np.asarray([[1], [0], [1]], dtype=np.uint8),
    )

    assert np.array_equal(packed.x_words, x_before)
    assert np.array_equal(packed.z_words, z_before)
    assert np.array_equal(packed.coefficients, coefficients_before)


def test_cpu_api_does_not_attempt_to_import_cupy():
    source_root = Path(__file__).parents[1] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(source_root), environment.get("PYTHONPATH")])
    )
    code = r"""
import importlib.abc
import sys

class BlockCupy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cupy" or fullname.startswith("cupy."):
            raise AssertionError(f"unexpected CuPy import: {fullname}")
        return None

sys.meta_path.insert(0, BlockCupy())

import f2q_mapper
from f2q_mapper.backends import Backend
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator

assert "cupy" not in sys.modules
assert not any(name.startswith("cupy.") for name in sys.modules)
"""

    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )

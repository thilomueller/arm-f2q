from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.metrics import MeanPauliWeight
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer


def test_cpu_arm_integration_finds_an_improving_cnot_mask() -> None:
    operator = SymplecticPauliOperator.from_pauli_strings([("XX", 1.0)])
    packed = pack_pauli_operator(operator)
    ansatz = LineBrickwallCNOTAnsatz.build(
        n_qubits=2,
        rounds=1,
        include_reverse=False,
    )
    objective = CircuitMetricObjective(
        packed_operator=packed,
        ansatz=ansatz,
        metric=MeanPauliWeight(),
        backend=CPUBackend(),
    )

    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=1,
            samples_per_step=1,
            evaluate_deterministic_every=0,
            seed=0,
        ),
    ).optimize()

    assert result.reference_loss == 2.0
    assert result.best_loss == 1.0
    assert np.array_equal(result.best_mask, np.asarray([1], dtype=np.uint8))
    assert objective.evaluate_mask(result.best_mask) == result.best_loss


def test_cpu_optimization_import_does_not_import_cupy() -> None:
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

from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.objectives import BinaryMaskObjective, CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer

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

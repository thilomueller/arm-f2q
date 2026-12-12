from __future__ import annotations

import importlib

import pytest


EXPECTED_CORE_API = [
    "ARMOptimizationConfig",
    "LearningRateSchedulerConfig",
    "CircuitMetricObjective",
    "ARMOptimizer",
    "ARMOptimizationResult",
]


def test_optimization_namespaces_export_only_core_primitives() -> None:
    import f2q_mapper.optimization as optimization
    import f2q_mapper.optimization.arm as arm

    assert optimization.__all__ == EXPECTED_CORE_API
    assert arm.__all__ == EXPECTED_CORE_API
    for name in EXPECTED_CORE_API:
        assert getattr(optimization, name) is getattr(arm, name)


def test_circuit_objective_reexport_is_the_objectives_type() -> None:
    from f2q_mapper.objectives import CircuitMetricObjective
    from f2q_mapper.optimization import CircuitMetricObjective as Reexported

    assert Reexported is CircuitMetricObjective


@pytest.mark.parametrize(
    "module_name",
    [
        "f2q_mapper.optimization.arm.objective",
        "f2q_mapper.optimization.arm.scheduler",
        "f2q_mapper.optimization.arm.io",
    ],
)
def test_removed_legacy_optimizer_modules_stay_removed(module_name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


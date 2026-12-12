from __future__ import annotations

import numpy as np
import pytest

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import (
    CPUBackend,
    pack_pauli_operator,
)
from f2q_mapper.hardware import (
    grid_topology,
    identity_placement,
    line_topology,
    placement_from_sequence,
    topology_from_edges,
)
from f2q_mapper.metrics import (
    MaxPauliWeight,
    MeanPauliWeight,
    MSTCNOTCost,
    Metric,
    TotalPauliWeight,
)


_BACKEND = CPUBackend()


def _packed_from_terms(terms):
    operator = SymplecticPauliOperator.from_pauli_strings(terms)
    return pack_pauli_operator(operator)


def test_metric_imports_names_and_coefficient_validation():
    metrics: list[Metric] = [
        MeanPauliWeight(),
        TotalPauliWeight(),
        MaxPauliWeight(),
        MSTCNOTCost(line_topology(2)),
    ]

    assert [metric.name for metric in metrics] == [
        "mean_pauli_weight",
        "total_pauli_weight",
        "max_pauli_weight",
        "mst_cnot_cost",
    ]

    with pytest.raises(ValueError, match="coefficient_power"):
        MeanPauliWeight(coefficient_power=-1.0)
    with pytest.raises(ValueError, match="coefficient_power"):
        TotalPauliWeight(coefficient_power=-1.0)
    with pytest.raises(ValueError, match="coefficient_power"):
        MSTCNOTCost(line_topology(2), coefficient_power=-1.0)


def test_pauli_metrics_match_weighted_contract_values():
    packed = _packed_from_terms(
        [
            ("II", 100.0),
            ("XI", 1.0),
            ("XX", 3.0),
        ]
    )

    assert _BACKEND.evaluate_metric(packed, MeanPauliWeight()) == pytest.approx(1.5)
    assert _BACKEND.evaluate_metric(
        packed,
        MeanPauliWeight(include_identity=True),
    ) == pytest.approx(1.0)
    assert _BACKEND.evaluate_metric(
        packed,
        MeanPauliWeight(coefficient_power=1.0),
    ) == pytest.approx(1.75)
    assert _BACKEND.evaluate_metric(
        packed,
        TotalPauliWeight(coefficient_power=1.0),
    ) == pytest.approx(7.0)
    assert _BACKEND.evaluate_metric(packed, MaxPauliWeight()) == pytest.approx(2.0)


def test_zero_operator_metrics_return_zero():
    packed = pack_pauli_operator(SymplecticPauliOperator.zero(3))

    assert _BACKEND.evaluate_metric(packed, MeanPauliWeight()) == 0.0
    assert _BACKEND.evaluate_metric(packed, MeanPauliWeight(include_identity=True)) == 0.0
    assert _BACKEND.evaluate_metric(packed, TotalPauliWeight()) == 0.0
    assert _BACKEND.evaluate_metric(packed, MaxPauliWeight()) == 0.0
    assert _BACKEND.evaluate_metric(
        packed,
        MSTCNOTCost(line_topology(3)),
        placement=identity_placement(3),
    ) == 0.0


def test_omitted_ansatz_equals_direct_evaluation_and_zero_mask():
    packed = _packed_from_terms([("XI", 1.0), ("XX", 3.0)])
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )

    direct = _BACKEND.evaluate_metric(packed, MeanPauliWeight())
    with_ansatz_zero_mask = _BACKEND.evaluate_metric(
        packed,
        MeanPauliWeight(),
        ansatz=ansatz,
    )

    assert with_ansatz_zero_mask == direct


def test_enabled_cnot_changes_support_as_expected():
    packed = _packed_from_terms([("XI", 1.0)])
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )

    assert ansatz.n_parameters == 1
    assert _BACKEND.evaluate_metric(packed, MeanPauliWeight(), ansatz=ansatz) == 1.0
    assert _BACKEND.evaluate_metric(
        packed,
        MeanPauliWeight(),
        ansatz=ansatz,
        mask=[1],
    ) == 2.0


def test_invalid_masks_and_qubit_mismatches_raise():
    packed = _packed_from_terms([("XI", 1.0)])
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )

    with pytest.raises(ValueError, match="mask requires an ansatz"):
        _BACKEND.evaluate_metric(packed, MeanPauliWeight(), mask=[0])
    with pytest.raises(ValueError, match="mask must have shape"):
        _BACKEND.evaluate_metric(packed, MeanPauliWeight(), ansatz=ansatz, mask=[0, 1])
    with pytest.raises(ValueError, match="binary"):
        _BACKEND.evaluate_metric(packed, MeanPauliWeight(), ansatz=ansatz, mask=[0.5])
    with pytest.raises(ValueError, match="binary"):
        _BACKEND.evaluate_metric_batch(
            packed,
            MeanPauliWeight(),
            ansatz=ansatz,
            masks=np.asarray([[0], [2]]),
        )

    mismatched_ansatz = LineBrickwallCNOTAnsatz.build(3, rounds=1)
    with pytest.raises(ValueError, match="packed.n_qubits"):
        _BACKEND.evaluate_metric(packed, MeanPauliWeight(), ansatz=mismatched_ansatz)


def test_batch_evaluation_matches_scalar_loop():
    packed = _packed_from_terms([("XI", 1.0)])
    ansatz = LineBrickwallCNOTAnsatz.build(
        2,
        rounds=1,
        include_reverse=False,
    )
    masks = np.asarray([[0], [1]], dtype=np.uint8)

    batch = _BACKEND.evaluate_metric_batch(
        packed,
        MeanPauliWeight(),
        ansatz=ansatz,
        masks=masks,
    )
    scalar = np.asarray(
        [
            _BACKEND.evaluate_metric(
                packed,
                MeanPauliWeight(),
                ansatz=ansatz,
                mask=mask,
            )
            for mask in masks
        ],
        dtype=np.float64,
    )

    assert np.array_equal(batch, scalar)


def test_mst_requires_placement_and_uses_identity_line_distances():
    packed = _packed_from_terms([("XIX", 1.0)])
    metric = MSTCNOTCost(line_topology(3))

    with pytest.raises(ValueError, match="placement"):
        _BACKEND.evaluate_metric(packed, metric)

    assert _BACKEND.evaluate_metric(
        packed,
        metric,
        placement=identity_placement(3),
    ) == pytest.approx(6.0)


def test_mst_active_subset_on_larger_topology_uses_placement():
    packed = _packed_from_terms([("XX", 1.0)])
    topology = grid_topology(2, 3)
    placement = placement_from_sequence([1, 4], n_physical_qubits=6)

    assert _BACKEND.evaluate_metric(
        packed,
        MSTCNOTCost(topology),
        placement=placement,
    ) == pytest.approx(2.0)


def test_mst_disconnected_topology_returns_infinity():
    packed = _packed_from_terms([("XIX", 1.0)])
    topology = topology_from_edges(3, [(0, 1)], kind="generic")

    assert np.isinf(
        _BACKEND.evaluate_metric(
            packed,
            MSTCNOTCost(topology),
            placement=identity_placement(3),
        )
    )


def test_mst_invalid_placement_and_logical_size_combinations_raise():
    packed = _packed_from_terms([("XX", 1.0)])
    metric = MSTCNOTCost(line_topology(2))

    with pytest.raises(ValueError, match="outside the topology"):
        _BACKEND.evaluate_metric(
            packed,
            metric,
            placement=placement_from_sequence([0, 2]),
        )

    with pytest.raises(ValueError, match="operator_n_qubits"):
        _BACKEND.evaluate_metric(
            packed,
            MSTCNOTCost(line_topology(3)),
            placement=identity_placement(3),
        )

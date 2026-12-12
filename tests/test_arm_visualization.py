from __future__ import annotations

from copy import deepcopy

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pytest

from f2q_mapper.metrics import MeanPauliWeight
from f2q_mapper.optimization import ARMOptimizationResult
from f2q_mapper.visualization import (
    plot_arm_diagnostics,
    plot_arm_gradient_history,
    plot_arm_history_metrics,
    plot_arm_loss_history,
    plot_arm_probability_history,
)


def _result_with_history() -> ARMOptimizationResult:
    return ARMOptimizationResult(
        best_mask=np.asarray([1], dtype=np.uint8),
        best_loss=3.4,
        final_logits=np.asarray([1.0]),
        final_probabilities=np.asarray([0.75]),
        final_deterministic_loss=3.5,
        best_step=3,
        reference_loss=5.0,
        history=[
            {
                "step": 1,
                "stochastic_objective": 4.8,
                "deterministic_loss": 4.6,
                "best_deterministic_loss": 4.5,
            },
            {
                "step": 2,
                "stochastic_objective": 4.3,
                "deterministic_loss": None,
                "best_deterministic_loss": 4.2,
            },
            {
                "step": 3,
                "stochastic_objective": 3.9,
                "deterministic_loss": 3.7,
                "best_deterministic_loss": 3.6,
            },
        ],
    )


def test_plot_arm_loss_history_uses_all_series_and_final_values() -> None:
    result = _result_with_history()
    history_before = deepcopy(result.history)

    figure, axis = plot_arm_loss_history(result, metric="mst_cnot_cost")
    lines = {line.get_label(): line for line in axis.lines}

    np.testing.assert_array_equal(lines["Stochastic"].get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(
        lines["Stochastic"].get_ydata(),
        [4.8, 4.3, 3.9],
    )
    np.testing.assert_array_equal(lines["Deterministic"].get_xdata(), [1, 3])
    np.testing.assert_allclose(
        lines["Deterministic"].get_ydata(),
        [4.6, 3.5],
    )
    np.testing.assert_array_equal(
        lines["Best loss"].get_xdata(),
        [0, 1, 2, 3],
    )
    np.testing.assert_allclose(
        lines["Best loss"].get_ydata(),
        [5.0, 4.5, 4.2, 3.4],
    )
    assert axis.get_xlabel() == "Optimization step"
    assert axis.get_ylabel() == "MST CNOT cost"
    assert result.history == history_before
    plt.close(figure)


def test_plot_arm_loss_history_reuses_axis_and_supports_zero_steps() -> None:
    result = ARMOptimizationResult(
        best_mask=np.asarray([], dtype=np.uint8),
        best_loss=2.0,
        final_logits=np.asarray([], dtype=np.float64),
        final_probabilities=np.asarray([], dtype=np.float64),
        final_deterministic_loss=2.0,
        history=[],
    )
    figure, supplied_axis = plt.subplots()

    returned_figure, returned_axis = plot_arm_loss_history(
        result,
        metric="Energy (Ha)",
        ax=supplied_axis,
    )

    assert returned_figure is figure
    assert returned_axis is supplied_axis
    assert supplied_axis.get_ylabel() == "Energy (Ha)"
    labels = {line.get_label() for line in supplied_axis.lines}
    assert labels == {"Deterministic", "Best loss"}
    plt.close(figure)


def test_plot_arm_loss_history_appends_missing_final_deterministic_loss() -> None:
    result = _result_with_history()
    result.history[-1]["deterministic_loss"] = None

    figure, axis = plot_arm_loss_history(result, metric=MeanPauliWeight())
    lines = {line.get_label(): line for line in axis.lines}

    np.testing.assert_array_equal(
        lines["Deterministic"].get_xdata(),
        [1, 3],
    )
    np.testing.assert_allclose(
        lines["Deterministic"].get_ydata(),
        [4.6, 3.5],
    )
    assert axis.get_ylabel() == "Mean Pauli weight"
    plt.close(figure)


def test_plot_arm_loss_history_omits_unknown_reference_step() -> None:
    result = _result_with_history()
    result.reference_loss = None

    figure, axis = plot_arm_loss_history(result)
    lines = {line.get_label(): line for line in axis.lines}

    np.testing.assert_array_equal(lines["Best loss"].get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(
        lines["Best loss"].get_ydata(),
        [4.5, 4.2, 3.4],
    )
    plt.close(figure)


@pytest.mark.parametrize(
    ("result", "metric", "message"),
    [
        (object(), None, "result"),
        (_result_with_history(), object(), "metric"),
    ],
)
def test_plot_arm_loss_history_validates_public_arguments(
    result: object,
    metric: object,
    message: str,
) -> None:
    with pytest.raises(TypeError, match=message):
        plot_arm_loss_history(result, metric=metric)


def test_new_history_prefers_best_loss_and_draws_baselines() -> None:
    result = _result_with_history()
    result.history[0]["best_loss"] = 4.4
    result.history[1]["best_loss"] = 4.1
    result.history[2]["best_loss"] = 3.5
    figure, axis = plot_arm_loss_history(
        result,
        baselines={"jordan_wigner": 5.0, "bravyi_kitaev": 4.75},
    )
    lines = {line.get_label(): line for line in axis.lines}
    np.testing.assert_allclose(lines["Best loss"].get_ydata(), [5.0, 4.4, 4.1, 3.4])
    assert "Jordan-Wigner: 5.000" in lines
    assert "Bravyi-Kitaev: 4.750" in lines
    assert (
        lines["Jordan-Wigner: 5.000"].get_linestyle()
        != lines["Bravyi-Kitaev: 4.750"].get_linestyle()
    )
    assert any("Best: 3.400 at step 3" in text.get_text() for text in axis.texts)
    plt.close(figure)


def test_probability_gradient_and_composite_helpers_omit_missing_optional() -> None:
    result = _result_with_history()
    for index, record in enumerate(result.history):
        record.update(
            {
                "probability_mean": 0.5 - 0.1 * index,
                "fraction_probs_near_extremes": 0.1 * index,
                "probability_entropy_mean": 0.9 - 0.2 * index,
                "threshold_mask_density": 0.5,
                "gradient_norm": 1.0 / (index + 1),
            }
        )
    figure, axis = plt.subplots()
    returned, probability_axis = plot_arm_probability_history(
        result,
        ax=axis,
        include_entropy=True,
    )
    assert returned is figure
    assert probability_axis is axis
    assert {line.get_label() for line in axis.lines} == {
        "Mean probability",
        "Normalized entropy",
        "Threshold density",
    }
    plt.close(figure)

    gradient_figure, gradient_axis = plot_arm_gradient_history(result)
    assert {line.get_label() for line in gradient_axis.lines} == {"Gradient norm"}
    plt.close(gradient_figure)

    composite, axes = plot_arm_diagnostics(result, baselines={"Reference": 5.0})
    assert axes.shape == (3,)
    plt.close(composite)


def test_composite_stacks_optional_panels_and_uses_formula_labels() -> None:
    result = _result_with_history()
    for index, record in enumerate(result.history):
        record.update(
            {
                "probability_mean": 0.4 + 0.05 * index,
                "probability_entropy_mean": 0.8 - 0.1 * index,
                "threshold_mask_density": 0.25 + 0.25 * index,
                "fraction_probs_near_zero": 0.3 - 0.05 * index,
                "fraction_probs_near_one": 0.1 + 0.05 * index,
                "gradient_norm_before_clip": 1.0 / (index + 1),
                "gradient_estimator_se_norm": 0.2 / (index + 1),
            }
        )

    clean_title = (
        "ARM optimization from a Jordan-Wigner reference — "
        "5 $\\times$ 5 Fermi-Hubbard lattice\n"
        "Line brick-wall ansatz; 2 rounds, seed 7, "
        "$\\eta=0.3$, $S=128$, 500 steps"
    )
    figure, axes = plot_arm_diagnostics(result, title=clean_title)

    assert axes.shape == (3,)
    assert axes[0].get_position().y0 > axes[1].get_position().y0
    assert axes[1].get_position().y0 > axes[2].get_position().y0
    assert axes[0].get_xlabel() == ""
    assert axes[1].get_xlabel() == ""
    assert axes[2].get_xlabel() == "Optimization step"
    assert figure._suptitle is not None
    assert figure._suptitle.get_text() == clean_title
    assert "_" not in figure._suptitle.get_text()
    assert axes[0].get_title(loc="center") == "(a)  Objective history"
    assert axes[1].get_title(loc="center") == (
        "(b)  Gate-distribution diagnostics"
    )
    assert axes[2].get_title(loc="center") == (
        "(c)  Gradient-estimator diagnostics"
    )
    assert all(axis.get_title(loc="left") == "" for axis in axes)
    assert any(
        r"\widehat{\mathcal{J}}" in line.get_label()
        for line in axes[0].lines
    )
    assert any(
        "Deterministic loss" in line.get_label() for line in axes[0].lines
    )
    objective_lines = [
        line for line in axes[0].lines if not line.get_label().startswith("_")
    ]
    assert len({line.get_linestyle() for line in objective_lines}) == 3
    assert {line.get_label() for line in axes[1].lines} == {
        r"Expected gate density  $\bar{p}_t=\frac{1}{M}\sum_j p_{t,j}$",
        r"Normalized entropy  $\bar{h}_t=\frac{1}{M}\sum_j h(p_{t,j})$",
        r"Threshold density  $\rho_t=\frac{1}{M}\sum_j \mathbf{1}[p_{t,j}\geq 1/2]$",
        r"Near zero  $f_{0,t}=\frac{1}{M}\sum_j \mathbf{1}[p_{t,j}\leq\epsilon]$",
        r"Near one  $f_{1,t}=\frac{1}{M}\sum_j \mathbf{1}[p_{t,j}\geq 1-\epsilon]$",
    }
    assert any(
        r"\mathrm{SE}" in line.get_label() for line in axes[2].lines
    )
    figure.canvas.draw()
    plt.close(figure)

    probability_only, probability_axes = plot_arm_diagnostics(
        result,
        include_gradient_diagnostics=False,
    )
    assert probability_axes.shape == (2,)
    plt.close(probability_only)

    loss_only, loss_axes = plot_arm_diagnostics(
        result,
        include_probability_diagnostics=False,
        include_gradient_diagnostics=False,
    )
    assert loss_axes.shape == (1,)
    plt.close(loss_only)


def test_generic_history_plot_validates_keys_and_values() -> None:
    result = _result_with_history()
    result.history[0]["custom"] = 1.0
    result.history[1]["custom"] = None
    result.history[2]["custom"] = 2.0
    figure, axis = plot_arm_history_metrics(result, "custom")
    np.testing.assert_array_equal(axis.lines[0].get_xdata(), [1, 3])
    plt.close(figure)
    with pytest.raises(ValueError, match="no scalar values"):
        plot_arm_history_metrics(result, "missing")
    result.history[2]["custom"] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        plot_arm_history_metrics(result, "custom")

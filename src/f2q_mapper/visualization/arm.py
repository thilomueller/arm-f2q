from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from f2q_mapper.optimization import ARMOptimizationResult

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from f2q_mapper.metrics import Metric


_METRIC_LABELS = {
    "max_pauli_weight": "Maximum Pauli weight",
    "mean_pauli_weight": "Mean Pauli weight",
    "mst_cnot_cost": "MST CNOT cost",
    "total_pauli_weight": "Total Pauli weight",
}

_DISPLAY_NAMES = {
    "bravyi_kitaev": "Bravyi-Kitaev",
    "hatt": "HATT",
    "jordan_wigner": "Jordan-Wigner",
    "parity": "Parity",
    "ternary_tree": "Ternary Tree",
}

_HISTORY_LABELS = {
    "probability_mean": "Mean probability",
    "fraction_probs_near_extremes": "Near extremes",
    "fraction_probs_near_zero": "Near zero",
    "fraction_probs_near_one": "Near one",
    "threshold_mask_density": "Threshold density",
    "threshold_mask_sparsity": "Threshold sparsity",
    "probability_entropy_mean": "Normalized entropy",
    "expected_enabled_cnot_count": "Expected enabled CNOTs",
    "threshold_enabled_cnot_count": "Threshold enabled CNOTs",
    "gradient_norm": "Gradient norm",
    "gradient_norm_before_clip": "Gradient norm before clipping",
    "gradient_estimator_se_norm": "Estimator SE norm",
    "gradient_signal_to_noise_ratio": "Signal-to-noise ratio",
    "gradient_relative_standard_error": "Relative standard error",
    "gradient_rms": "Gradient RMS",
    "parameter_update_norm": "Parameter update norm",
    "parameter_update_rms": "Parameter update RMS",
    "gradient_cosine_similarity_previous": "Gradient cosine similarity",
}

_FORMULA_LABELS = {
    "probability_mean": (
        r"Expected gate density  $\bar{p}_t=\frac{1}{M}\sum_j p_{t,j}$"
    ),
    "probability_entropy_mean": (
        r"Normalized entropy  $\bar{h}_t=\frac{1}{M}\sum_j h(p_{t,j})$"
    ),
    "threshold_mask_density": (
        r"Threshold density  $\rho_t=\frac{1}{M}\sum_j "
        r"\mathbf{1}[p_{t,j}\geq 1/2]$"
    ),
    "fraction_probs_near_extremes": (
        r"Saturated gates  $\frac{1}{M}\sum_j "
        r"\mathbf{1}[p_{t,j}\notin(\epsilon,1-\epsilon)]$"
    ),
    "fraction_probs_near_zero": (
        r"Near zero  $f_{0,t}=\frac{1}{M}\sum_j "
        r"\mathbf{1}[p_{t,j}\leq\epsilon]$"
    ),
    "fraction_probs_near_one": (
        r"Near one  $f_{1,t}=\frac{1}{M}\sum_j "
        r"\mathbf{1}[p_{t,j}\geq 1-\epsilon]$"
    ),
    "threshold_mask_sparsity": (
        r"Threshold sparsity  $1-\rho_t$"
    ),
    "gradient_norm": r"Gradient magnitude  $\|\widehat{g}_t\|_2$",
    "gradient_norm_before_clip": (
        r"Gradient signal  $\|\widehat{g}_t\|_2$"
    ),
    "gradient_estimator_se_norm": (
        r"Estimator uncertainty  $\|\mathrm{SE}(\widehat{g}_t)\|_2$"
    ),
    "gradient_signal_to_noise_ratio": (
        r"Signal-to-noise ratio  $\|\widehat{g}_t\|_2/"
        r"\|\mathrm{SE}(\widehat{g}_t)\|_2$"
    ),
    "gradient_relative_standard_error": (
        r"Relative standard error  $\|\mathrm{SE}(\widehat{g}_t)\|_2/"
        r"\|\widehat{g}_t\|_2$"
    ),
    "gradient_rms": r"Gradient RMS  $\|\widehat{g}_t\|_2/\sqrt{M}$",
    "parameter_update_norm": r"Update magnitude  $\|\Delta\theta_t\|_2$",
    "parameter_update_rms": r"Update RMS  $\|\Delta\theta_t\|_2/\sqrt{M}$",
    "gradient_cosine_similarity_previous": (
        r"Gradient alignment  $\widehat{g}_t^\top\widehat{g}_{t-1}/"
        r"(\|\widehat{g}_t\|_2\|\widehat{g}_{t-1}\|_2)$"
    ),
}

_SERIES_COLORS = (
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
)

_SERIES_LINESTYLES = (
    "-",
    "--",
    "-.",
    ":",
    (0, (5, 1, 1, 1)),
    (0, (3, 1, 1, 1, 1, 1)),
)

_BASELINE_COLORS = ("#9467BD", "#8C564B", "#17BECF", "#BCBD22")
_BASELINE_LINESTYLES = (
    "--",
    ":",
    "-.",
    (0, (3, 1, 1, 1, 1, 1)),
)


def _load_matplotlib():
    try:
        from matplotlib import pyplot as plt
        from matplotlib.axes import Axes
    except ImportError as error:
        raise ImportError(
            "ARM history visualization requires Matplotlib. Install the "
            "'visualization' extra."
        ) from error
    return plt, Axes


def _metric_label(metric: object | str | None) -> str:
    if metric is None:
        return "Objective value"
    if isinstance(metric, str):
        name = metric
    else:
        name = getattr(metric, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise TypeError("metric must be a nonempty string or define name.")

    normalized = name.strip()
    if normalized in _METRIC_LABELS:
        return _METRIC_LABELS[normalized]
    if "_" in normalized:
        return normalized.replace("_", " ").capitalize()
    return normalized


def _display_name(label: str) -> str:
    normalized = "_".join(
        label.strip().lower().replace("-", " ").split()
    )
    return _DISPLAY_NAMES.get(
        normalized,
        label.strip().replace("_", " ").title(),
    )


def _validate_result(result: object) -> ARMOptimizationResult:
    if not isinstance(result, ARMOptimizationResult):
        raise TypeError("result must be an ARMOptimizationResult.")
    return result


def _history_records(
    result: ARMOptimizationResult,
) -> tuple[np.ndarray, tuple[dict[str, object], ...]]:
    steps: list[int] = []
    records: list[dict[str, object]] = []
    previous_step = 0
    for index, record in enumerate(result.history):
        if not isinstance(record, dict):
            raise ValueError(f"history entry {index} must be a dictionary.")
        if "step" not in record:
            raise ValueError(f"history entry {index} is missing 'step'.")
        step = record["step"]
        if isinstance(step, (bool, np.bool_)) or not isinstance(
            step,
            (int, np.integer),
        ):
            raise ValueError(f"history entry {index} has a noninteger step.")
        normalized_step = int(step)
        if normalized_step <= previous_step:
            raise ValueError("history steps must be strictly increasing.")
        previous_step = normalized_step
        steps.append(normalized_step)
        records.append(record)
    return np.asarray(steps, dtype=np.int64), tuple(records)


def _finite_value(value: object, *, key: str, index: int) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"history entry {index} has a nonnumeric {key!r}."
        ) from error
    if not np.isfinite(normalized):
        raise ValueError(f"history entry {index} has a nonfinite {key!r}.")
    return normalized


def _optional_series(
    result: ARMOptimizationResult,
    key: str,
    *,
    fallback_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    steps, records = _history_records(result)
    selected_steps: list[int] = []
    values: list[float] = []
    for index, (step, record) in enumerate(zip(steps, records, strict=True)):
        selected_key = key if key in record else fallback_key
        if selected_key is None or selected_key not in record:
            continue
        raw_value = record[selected_key]
        if raw_value is None:
            continue
        selected_steps.append(int(step))
        values.append(_finite_value(raw_value, key=selected_key, index=index))
    return (
        np.asarray(selected_steps, dtype=np.int64),
        np.asarray(values, dtype=np.float64),
    )


def _axes(ax: Axes | None, *, figsize: tuple[float, float]):
    plt, axes_type = _load_matplotlib()
    if ax is None:
        return plt.subplots(figsize=figsize)
    if not isinstance(ax, axes_type):
        raise TypeError("ax must be a Matplotlib Axes or None.")
    return ax.figure, ax


def _loss_series(
    result: ARMOptimizationResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steps, stochastic = _optional_series(result, "stochastic_objective")
    all_steps, records = _history_records(result)
    if records and steps.size != all_steps.size:
        raise ValueError("every history entry must contain stochastic_objective.")
    deterministic_steps, deterministic = _optional_series(
        result,
        "deterministic_loss",
    )
    best_steps, best = _optional_series(
        result,
        "best_loss",
        fallback_key="best_deterministic_loss",
    )
    if records and best_steps.size != all_steps.size:
        raise ValueError(
            "every history entry must contain best_loss or "
            "best_deterministic_loss."
        )

    final_step = int(all_steps[-1]) if all_steps.size else 0
    final_deterministic = float(result.final_deterministic_loss)
    if deterministic_steps.size and deterministic_steps[-1] == final_step:
        deterministic[-1] = final_deterministic
    else:
        deterministic_steps = np.append(deterministic_steps, final_step)
        deterministic = np.append(deterministic, final_deterministic)

    if all_steps.size and result.reference_loss is not None:
        best_steps = np.insert(best_steps, 0, 0)
        best = np.insert(best, 0, float(result.reference_loss))
        best[-1] = float(result.best_loss)
    elif all_steps.size:
        best[-1] = float(result.best_loss)
    else:
        best_steps = np.asarray([0], dtype=np.int64)
        best = np.asarray([float(result.best_loss)], dtype=np.float64)
    return (
        steps,
        stochastic,
        deterministic_steps,
        deterministic,
        best_steps,
        best,
    )


def _draw_baselines(axis: Axes, baselines: Mapping[str, object] | None) -> None:
    if baselines is None:
        return
    if not isinstance(baselines, Mapping):
        raise TypeError("baselines must be a mapping when provided.")
    for index, (label, raw_value) in enumerate(baselines.items()):
        if not isinstance(label, str) or not label.strip():
            raise ValueError("baseline labels must be nonempty strings.")
        value = _finite_value(raw_value, key=label, index=-1)
        axis.axhline(
            value,
            color=_BASELINE_COLORS[index % len(_BASELINE_COLORS)],
            linestyle=_BASELINE_LINESTYLES[
                index % len(_BASELINE_LINESTYLES)
            ],
            linewidth=1.25,
            alpha=0.9,
            label=f"{_display_name(label)}: {value:.3f}",
        )


def _annotate_best(axis: Axes, result: ARMOptimizationResult) -> None:
    if result.best_step is None:
        return
    best_step = int(result.best_step)
    best_loss = float(result.best_loss)
    x_limits = axis.get_xlim()
    midpoint = 0.5 * (x_limits[0] + x_limits[1])
    right_aligned = best_step > midpoint
    axis.scatter(
        [best_step],
        [best_loss],
        color="#2F2F2F",
        edgecolor="white",
        linewidth=0.7,
        s=32.0,
        zorder=5,
    )
    axis.annotate(
        f"Best: {best_loss:.3f} at step {best_step}",
        xy=(best_step, best_loss),
        xytext=(-10 if right_aligned else 10, 12),
        textcoords="offset points",
        ha="right" if right_aligned else "left",
        va="bottom",
        fontsize=8.5,
        arrowprops={"arrowstyle": "-", "color": "0.35", "linewidth": 0.8},
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "0.85",
            "alpha": 0.9,
        },
    )


def plot_arm_loss_history(
    result: ARMOptimizationResult,
    *,
    metric: Metric | str | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    baselines: Mapping[str, object] | None = None,
    formula_labels: bool = False,
) -> tuple[Figure, Axes]:
    """Plot stochastic, threshold-deterministic, and best-observed losses."""

    result = _validate_result(result)
    if not isinstance(formula_labels, bool):
        raise TypeError("formula_labels must be a boolean.")
    ylabel = _metric_label(metric)
    series = _loss_series(result)
    figure, axis = _axes(ax, figsize=(8.0, 4.5))
    (
        steps,
        stochastic,
        deterministic_steps,
        deterministic,
        best_steps,
        best,
    ) = series

    labels = (
        {
            "stochastic": (
                r"Stochastic objective  $\widehat{\mathcal{J}}_S(\theta_t)$"
            ),
            "deterministic": (
                r"Deterministic loss  $\mathcal{L}(b_t^{\mathrm{det}})$"
            ),
            "best": r"Best observed  $\mathcal{L}^\star(t)$",
        }
        if formula_labels
        else {
            "stochastic": "Stochastic",
            "deterministic": "Deterministic",
            "best": "Best loss",
        }
    )

    if steps.size:
        axis.plot(
            steps,
            stochastic,
            color="#4C78A8",
            linestyle="-",
            alpha=0.75,
            linewidth=1.35,
            label=labels["stochastic"],
        )
    axis.plot(
        deterministic_steps,
        deterministic,
        color="#F58518",
        linestyle="--",
        linewidth=1.6,
        marker="o",
        markersize=3.0,
        label=labels["deterministic"],
    )
    axis.step(
        best_steps,
        best,
        where="post",
        color="#2F2F2F",
        linestyle="-.",
        linewidth=2.0,
        label=labels["best"],
    )
    _draw_baselines(axis, baselines)
    _annotate_best(axis, result)
    axis.set_xlabel("Optimization step")
    axis.set_ylabel(ylabel)
    axis.set_title("ARM optimization loss" if title is None else title)
    axis.grid(True, which="major", axis="both", alpha=0.25)
    axis.margins(x=0.01)
    axis.legend(frameon=False)
    return figure, axis


def plot_arm_history_metrics(
    result: ARMOptimizationResult,
    metrics: str | Sequence[str],
    *,
    ax: Axes | None = None,
    labels: Mapping[str, str] | None = None,
    ylabel: str = "Diagnostic value",
    title: str | None = None,
    log_scale: bool = False,
) -> tuple[Figure, Axes]:
    """Plot arbitrary scalar history fields, omitting only ``None`` samples."""

    result = _validate_result(result)
    if isinstance(metrics, str):
        metric_names = (metrics,)
    else:
        metric_names = tuple(metrics)
    if not metric_names or any(
        not isinstance(name, str) or not name for name in metric_names
    ):
        raise ValueError("metrics must contain one or more nonempty strings.")
    if len(set(metric_names)) != len(metric_names):
        raise ValueError("metrics must not contain duplicate keys.")
    if labels is not None and not isinstance(labels, Mapping):
        raise TypeError("labels must be a mapping when provided.")
    if not isinstance(log_scale, bool):
        raise TypeError("log_scale must be a boolean.")

    figure, axis = _axes(ax, figsize=(7.0, 4.0))
    plotted = 0
    for index, key in enumerate(metric_names):
        steps, values = _optional_series(result, key)
        if not steps.size:
            raise ValueError(f"history contains no scalar values for {key!r}.")
        if log_scale:
            positive = values > 0.0
            steps = steps[positive]
            values = values[positive]
            if not steps.size:
                continue
        label = (
            labels[key]
            if labels is not None and key in labels
            else _HISTORY_LABELS.get(key, key.replace("_", " ").capitalize())
        )
        axis.plot(
            steps,
            values,
            color=_SERIES_COLORS[index % len(_SERIES_COLORS)],
            linestyle=_SERIES_LINESTYLES[
                index % len(_SERIES_LINESTYLES)
            ],
            linewidth=1.6,
            label=label,
        )
        plotted += 1
    if log_scale:
        axis.set_yscale("log")
    axis.set_xlabel("Optimization step")
    axis.set_ylabel(ylabel)
    if title is not None:
        axis.set_title(title)
    axis.grid(True, which="both", alpha=0.25)
    if plotted:
        axis.legend(frameon=False)
    return figure, axis


def plot_arm_probability_history(
    result: ARMOptimizationResult,
    *,
    ax: Axes | None = None,
    include_near_zero: bool = False,
    include_near_one: bool = False,
    include_sparsity: bool = False,
    include_entropy: bool = True,
    include_saturation: bool = False,
    formula_labels: bool = False,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a nonredundant summary of the ARM gate distribution.

    The default series distinguish expected gate usage, distributional
    uncertainty, and the density of the actual threshold circuit.  Saturation
    and complementary fractions remain opt-in for exploratory analysis.
    """

    result = _validate_result(result)
    options = {
        "include_near_zero": include_near_zero,
        "include_near_one": include_near_one,
        "include_sparsity": include_sparsity,
        "include_entropy": include_entropy,
        "include_saturation": include_saturation,
        "formula_labels": formula_labels,
    }
    if any(not isinstance(value, bool) for value in options.values()):
        raise TypeError("probability-series inclusion options must be booleans.")
    keys = ["probability_mean"]
    if include_entropy:
        keys.append("probability_entropy_mean")
    keys.append("threshold_mask_density")
    if include_saturation:
        keys.append("fraction_probs_near_extremes")
    if include_near_zero:
        keys.append("fraction_probs_near_zero")
    if include_near_one:
        keys.append("fraction_probs_near_one")
    if include_sparsity:
        keys.append("threshold_mask_sparsity")
    available = [key for key in keys if _optional_series(result, key)[0].size]
    if not available:
        figure, axis = _axes(ax, figsize=(7.0, 4.0))
        axis.set_xlabel("Optimization step")
        axis.set_ylabel("Fraction / probability")
        axis.set_title("Gate probabilities" if title is None else title)
        return figure, axis
    return plot_arm_history_metrics(
        result,
        available,
        ax=ax,
        labels=_FORMULA_LABELS if formula_labels else None,
        ylabel="Fraction / probability",
        title="Gate probabilities" if title is None else title,
    )


def plot_arm_gradient_history(
    result: ARMOptimizationResult,
    *,
    ax: Axes | None = None,
    series: Sequence[str] | None = None,
    log_scale: bool = False,
    formula_labels: bool = False,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot gradient signal and estimator uncertainty in matching units."""

    result = _validate_result(result)
    if not isinstance(formula_labels, bool):
        raise TypeError("formula_labels must be a boolean.")
    if series is None:
        signal_key = (
            "gradient_norm_before_clip"
            if _optional_series(result, "gradient_norm_before_clip")[0].size
            else "gradient_norm"
        )
        requested = (
            signal_key,
            "gradient_estimator_se_norm",
        )
    elif isinstance(series, str):
        requested = (series,)
    else:
        requested = tuple(series)
    if not requested or any(
        not isinstance(key, str) or not key for key in requested
    ):
        raise ValueError("series must contain one or more nonempty strings.")
    available = [
        key for key in requested if _optional_series(result, key)[0].size
    ]
    if not available:
        figure, axis = _axes(ax, figsize=(7.0, 4.0))
        axis.set_xlabel("Optimization step")
        axis.set_ylabel("Gradient diagnostic")
        axis.set_title("Gradient diagnostics" if title is None else title)
        return figure, axis
    return plot_arm_history_metrics(
        result,
        available,
        ax=ax,
        labels=_FORMULA_LABELS if formula_labels else None,
        ylabel="Gradient diagnostic",
        title="Gradient diagnostics" if title is None else title,
        log_scale=log_scale,
    )


def plot_arm_diagnostics(
    result: ARMOptimizationResult,
    *,
    metric: Metric | str | None = None,
    title: str | None = None,
    baselines: Mapping[str, object] | None = None,
    include_probability_diagnostics: bool = True,
    include_gradient_diagnostics: bool = True,
    include_probability_details: bool = False,
    gradient_series: Sequence[str] | None = None,
    gradient_log_scale: bool = True,
) -> tuple[Figure, np.ndarray]:
    """Create a vertically aligned, publication-style ARM diagnostic figure.

    The loss is always shown in the main panel.  Probability and gradient
    diagnostics are independently optional and, when enabled, are placed below
    it on the same optimization-step axis.
    """

    result = _validate_result(result)
    options = {
        "include_probability_diagnostics": include_probability_diagnostics,
        "include_gradient_diagnostics": include_gradient_diagnostics,
        "include_probability_details": include_probability_details,
        "gradient_log_scale": gradient_log_scale,
    }
    if any(not isinstance(value, bool) for value in options.values()):
        raise TypeError("diagnostic inclusion and scale options must be booleans.")

    diagnostic_count = int(include_probability_diagnostics) + int(
        include_gradient_diagnostics
    )
    plt, _ = _load_matplotlib()
    figure, raw_axes = plt.subplots(
        1 + diagnostic_count,
        1,
        figsize=(11.5, 4.8 + 1.9 * diagnostic_count),
        sharex=True,
        layout="constrained",
        gridspec_kw={
            "height_ratios": [3.0] + [1.15] * diagnostic_count,
            "hspace": 0.16,
        },
    )
    axes = np.atleast_1d(raw_axes)
    plot_arm_loss_history(
        result,
        metric=metric,
        ax=axes[0],
        title="Objective history",
        baselines=baselines,
        formula_labels=True,
    )
    panel_titles = ["Objective history"]
    next_axis = 1
    if include_probability_diagnostics:
        plot_arm_probability_history(
            result,
            ax=axes[next_axis],
            include_near_zero=True,
            include_near_one=True,
            include_entropy=True,
            include_saturation=include_probability_details,
            formula_labels=True,
            title="Gate-distribution diagnostics",
        )
        panel_titles.append("Gate-distribution diagnostics")
        next_axis += 1
    if include_gradient_diagnostics:
        plot_arm_gradient_history(
            result,
            ax=axes[next_axis],
            series=gradient_series,
            log_scale=gradient_log_scale,
            formula_labels=True,
            title="Gradient-estimator diagnostics",
        )
        panel_titles.append("Gradient-estimator diagnostics")

    for index, (axis, panel_title) in enumerate(zip(axes, panel_titles)):
        axis.set_title("")
        axis.set_title(
            f"({chr(ord('a') + index)})  {panel_title}",
            loc="center",
            fontsize=10.5,
            fontweight="bold",
            pad=6.0,
        )
        axis.set_xlabel("")
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()
            axis.legend(
                loc="best",
                frameon=True,
                framealpha=0.92,
                edgecolor="0.85",
                fontsize=8.5,
                handlelength=2.6,
                ncols=2 if index < 2 else 1,
            )
    for axis in axes[:-1]:
        axis.tick_params(axis="x", labelbottom=False)
    axes[-1].set_xlabel("Optimization step")
    figure.align_ylabels(axes)
    if title is not None:
        figure.suptitle(title, fontsize=13.0)
    return figure, axes


__all__ = [
    "plot_arm_diagnostics",
    "plot_arm_gradient_history",
    "plot_arm_history_metrics",
    "plot_arm_loss_history",
    "plot_arm_probability_history",
]

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from f2q_mapper.optimization import (
    ARMOptimizationConfig,
    ARMOptimizationResult,
    ARMOptimizer,
    LearningRateSchedulerConfig,
)


class _LookupObjective:
    def __init__(
        self,
        n_parameters: int,
        *,
        scalar_loss=None,
        batch_loss=None,
    ) -> None:
        self.n_parameters = n_parameters
        self.scalar_loss = scalar_loss or (
            lambda mask: float(np.sum(np.asarray(mask)))
        )
        self.batch_loss = batch_loss or (
            lambda masks: np.sum(np.asarray(masks), axis=1, dtype=np.float64)
        )
        self.scalar_calls: list[np.ndarray] = []
        self.batch_calls: list[np.ndarray] = []

    def evaluate_mask(self, mask: object) -> float:
        copied = np.asarray(mask, dtype=np.uint8).copy()
        self.scalar_calls.append(copied)
        return self.scalar_loss(copied)

    def evaluate_masks(self, masks: object) -> np.ndarray:
        copied = np.asarray(masks, dtype=np.uint8).copy()
        self.batch_calls.append(copied)
        return np.asarray(self.batch_loss(copied), dtype=np.float64)


def _history_without_timing(history: list[dict[str, object]]) -> list[dict]:
    result = deepcopy(history)
    for record in result:
        record.pop("step_wall_time_sec")
        record.pop("elapsed_wall_time_sec")
        record.pop("best_time_sec")
    return result


def test_each_step_uses_one_batch_call_for_all_antithetic_masks() -> None:
    objective = _LookupObjective(3)
    ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=2,
            samples_per_step=4,
            evaluate_deterministic_every=0,
        ),
    ).optimize()
    assert len(objective.batch_calls) == 2
    assert all(batch.shape == (8, 3) for batch in objective.batch_calls)


def test_repeated_optimize_calls_are_seed_reproducible() -> None:
    objective = _LookupObjective(4)
    optimizer = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=4,
            samples_per_step=3,
            seed=77,
            init_logit_noise_std=0.1,
        ),
    )
    first = optimizer.optimize()
    first_batches = [batch.copy() for batch in objective.batch_calls]
    objective.batch_calls.clear()
    second = optimizer.optimize()

    assert np.array_equal(first.best_mask, second.best_mask)
    assert np.array_equal(first.final_logits, second.final_logits)
    assert np.array_equal(first.final_probabilities, second.final_probabilities)
    assert all(
        np.array_equal(left, right)
        for left, right in zip(first_batches, objective.batch_calls)
    )
    assert _history_without_timing(first.history) == _history_without_timing(
        second.history
    )


def test_best_mask_can_be_an_observed_sample_not_the_final_mask() -> None:
    scripted_losses = np.asarray([5.0, -4.0, 6.0, 7.0])
    objective = _LookupObjective(
        2,
        scalar_loss=lambda _mask: 10.0,
        batch_loss=lambda _masks: scripted_losses,
    )
    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=1,
            samples_per_step=2,
            evaluate_deterministic_every=0,
            seed=2,
        ),
    ).optimize()

    assert result.best_loss == -4.0
    assert np.array_equal(result.best_mask, objective.batch_calls[0][1])
    assert result.best_logits is not None
    assert np.array_equal(result.best_logits, np.zeros(2))
    assert result.final_deterministic_loss == 10.0
    assert result.history[0]["best_loss"] == -4.0
    assert result.history[0]["best_deterministic_loss"] == -4.0


def test_history_gate_update_and_previous_gradient_diagnostics() -> None:
    result = ARMOptimizer(
        _LookupObjective(3),
        ARMOptimizationConfig(
            steps=2,
            samples_per_step=4,
            seed=4,
            evaluate_deterministic_every=0,
        ),
    ).optimize()
    first, second = result.history
    assert first["threshold_mask_sparsity"] == pytest.approx(
        1.0 - first["threshold_mask_density"]
    )
    assert 0.0 <= first["expected_enabled_cnot_count"] <= 3.0
    assert first["threshold_enabled_cnot_count"] in {0, 1, 2, 3}
    assert 0.0 <= first["probability_entropy_mean"] <= 1.0
    assert first["parameter_update_norm"] >= 0.0
    assert first["parameter_update_rms"] >= 0.0
    assert first["gradient_cosine_similarity_previous"] is None
    cosine = second["gradient_cosine_similarity_previous"]
    assert cosine is None or -1.0 <= cosine <= 1.0
    assert first["gradient_estimator_se_norm"] is not None


def test_one_step_update_norm_is_actual_final_logit_delta() -> None:
    result = ARMOptimizer(
        _LookupObjective(2),
        ARMOptimizationConfig(
            steps=1,
            samples_per_step=3,
            seed=8,
            evaluate_deterministic_every=0,
            logit_clip=0.01,
        ),
    ).optimize()
    record = result.history[0]
    assert record["parameter_update_norm"] == pytest.approx(
        np.linalg.norm(result.final_logits)
    )
    assert record["parameter_update_rms"] == pytest.approx(
        np.sqrt(np.mean(np.square(result.final_logits)))
    )
    for value in record.values():
        if isinstance(value, float):
            assert np.isfinite(value)


def test_reference_wins_ties_and_keeps_best_logits_none() -> None:
    objective = _LookupObjective(
        2,
        scalar_loss=lambda _mask: 0.0,
        batch_loss=lambda masks: np.zeros(masks.shape[0]),
    )
    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(steps=2, samples_per_step=2),
    ).optimize()
    assert np.array_equal(result.best_mask, np.zeros(2, dtype=np.uint8))
    assert result.best_loss == 0.0
    assert result.best_logits is None
    assert result.best_step == 0


def test_min_delta_controls_patience_but_not_strict_global_best() -> None:
    scalar_call_count = 0

    def scalar_loss(_mask: np.ndarray) -> float:
        nonlocal scalar_call_count
        scalar_call_count += 1
        return 10.0 if scalar_call_count == 1 else 9.5

    objective = _LookupObjective(
        1,
        scalar_loss=scalar_loss,
        batch_loss=lambda masks: np.full(masks.shape[0], 20.0),
    )
    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=5,
            samples_per_step=1,
            deterministic_min_delta=1.0,
            early_stopping_patience=1,
        ),
    ).optimize()
    assert result.stopped_early
    assert len(result.history) == 1
    assert result.best_loss == 9.5
    assert result.best_logits is not None
    assert result.history[0]["num_eval_without_improvement"] == 1


def test_callbacks_receive_copies_and_checkpoints_follow_interval() -> None:
    callback_records: list[dict[str, object]] = []
    checkpoints: list[tuple[int, np.ndarray, np.ndarray]] = []

    def history_callback(record: dict[str, object]) -> None:
        callback_records.append(record)
        record["step"] = -100

    def checkpoint_callback(
        step: int,
        logits: np.ndarray,
        probabilities: np.ndarray,
    ) -> None:
        checkpoints.append((step, logits.copy(), probabilities.copy()))
        logits[:] = 999.0
        probabilities[:] = -1.0

    objective = _LookupObjective(2)
    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=3,
            samples_per_step=2,
            history_callback=history_callback,
            checkpoint_logits_every=2,
            checkpoint_callback=checkpoint_callback,
        ),
    ).optimize()

    assert [record["step"] for record in result.history] == [1, 2, 3]
    assert [record["step"] for record in callback_records] == [-100] * 3
    assert [checkpoint[0] for checkpoint in checkpoints] == [2]
    assert np.all(np.abs(result.final_logits) < 999.0)
    assert np.all(result.final_probabilities >= 0.0)


def test_schedule_starts_at_initial_rate_and_clips_gradient_and_logits() -> None:
    objective = _LookupObjective(2)
    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=3,
            samples_per_step=3,
            learning_rate=0.2,
            lr_scheduler=LearningRateSchedulerConfig(
                enabled=True,
                decay_rate=0.5,
                decay_steps=1,
            ),
            gradient_clip_norm=1e-4,
            logit_clip=1e-3,
            evaluate_deterministic_every=0,
        ),
    ).optimize()
    assert [record["learning_rate"] for record in result.history] == [
        0.2,
        0.1,
        0.05,
    ]
    assert any(record["gradient_clipped"] for record in result.history)
    assert np.max(np.abs(result.final_logits)) <= 1e-3


def test_terminal_logging_respects_positive_interval(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ARMOptimizer(
        _LookupObjective(2),
        ARMOptimizationConfig(
            steps=3,
            samples_per_step=1,
            print_every=2,
            log_to_terminal=True,
        ),
    ).optimize()

    output = capsys.readouterr().out
    steps = [line.split()[0] for line in output.splitlines()
             if line.split() and line.split()[0] in {"1/3", "2/3", "3/3"}]
    assert steps == ["1/3", "2/3"]
    assert all(label in output for label in ("Stochastic", "Deterministic", "Best"))


def test_zero_parameter_objective_is_evaluated_once() -> None:
    objective = _LookupObjective(0, scalar_loss=lambda _mask: 3.0)
    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(steps=10),
    ).optimize()
    assert len(objective.scalar_calls) == 1
    assert objective.batch_calls == []
    assert result.best_mask.shape == (0,)
    assert result.best_logits is None
    assert result.stopping_reason == "no trainable CNOT parameters"


def test_cancellation_before_first_step_returns_reference_result() -> None:
    objective = _LookupObjective(3)
    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(steps=10, samples_per_step=2),
    ).optimize(stop_requested=lambda: True)

    assert result.stopped_early is True
    assert result.stopping_reason == "cancelled_by_user"
    assert result.history == []
    assert objective.batch_calls == []
    assert len(objective.scalar_calls) == 1
    assert np.array_equal(result.best_mask, np.zeros(3, dtype=np.uint8))
    assert result.best_loss == result.reference_loss


def test_cancellation_after_callback_preserves_completed_step_history() -> None:
    objective = _LookupObjective(3)
    callback_records: list[dict[str, object]] = []

    def history_callback(record: dict[str, object]) -> None:
        callback_records.append(record)

    result = ARMOptimizer(
        objective,
        ARMOptimizationConfig(
            steps=10,
            samples_per_step=2,
            history_callback=history_callback,
        ),
    ).optimize(stop_requested=lambda: bool(callback_records))

    assert result.stopped_early is True
    assert result.stopping_reason == "cancelled_by_user"
    assert [record["step"] for record in result.history] == [1]
    assert [record["step"] for record in callback_records] == [1]
    assert len(objective.batch_calls) == 1


@pytest.mark.parametrize(
    "batch_loss",
    [
        lambda masks: np.zeros((masks.shape[0], 1)),
        lambda masks: np.full(masks.shape[0], np.nan),
    ],
)
def test_invalid_batched_objective_results_are_rejected(batch_loss) -> None:
    objective = _LookupObjective(2, batch_loss=batch_loss)
    with pytest.raises(ValueError):
        ARMOptimizer(
            objective,
            ARMOptimizationConfig(steps=1, samples_per_step=2),
        ).optimize()


def test_result_defensively_copies_inputs_and_preserves_reference_marker() -> None:
    mask = np.asarray([0, 1], dtype=np.uint8)
    logits = np.asarray([-1.0, 1.0])
    probabilities = np.asarray([0.25, 0.75])
    history = [{"step": 1, "nested": [1]}]
    result = ARMOptimizationResult(
        best_mask=mask,
        best_loss=2.0,
        final_logits=logits,
        final_probabilities=probabilities,
        best_logits=None,
        history=history,
    )
    mask[:] = 1
    logits[:] = 100.0
    probabilities[:] = 0.0
    history[0]["nested"].append(2)
    assert np.array_equal(result.best_mask, np.asarray([0, 1]))
    assert np.array_equal(result.final_logits, np.asarray([-1.0, 1.0]))
    assert np.array_equal(result.final_probabilities, np.asarray([0.25, 0.75]))
    assert result.history[0]["nested"] == [1]
    assert result.best_logits is None


def test_result_rejects_inconsistent_or_nonfinite_arrays() -> None:
    with pytest.raises(ValueError, match="binary"):
        ARMOptimizationResult(
            best_mask=np.asarray([2]),
            best_loss=0.0,
            final_logits=np.asarray([0.0]),
            final_probabilities=np.asarray([0.5]),
        )
    with pytest.raises(ValueError, match="finite"):
        ARMOptimizationResult(
            best_mask=np.asarray([0]),
            best_loss=np.nan,
            final_logits=np.asarray([0.0]),
            final_probabilities=np.asarray([0.5]),
        )

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from numbers import Integral
import time

import numpy as np
from numpy.typing import NDArray

from f2q_mapper.objectives import BinaryMaskObjective

from .adam import adam_update_, make_adam_state
from .config import ARMOptimizationConfig
from .estimators import (
    arm_step_estimate,
    normalized_bernoulli_entropy,
    sigmoid,
)
from .result import ARMOptimizationResult


FloatArray = NDArray[np.float64]
MaskArray = NDArray[np.uint8]


class ARMOptimizer:
    """Optimize a binary-mask objective with the antithetic ARM estimator."""

    def __init__(
        self,
        objective: BinaryMaskObjective,
        config: ARMOptimizationConfig | None = None,
    ) -> None:
        self.objective = objective
        self.config = ARMOptimizationConfig() if config is None else config
        if not isinstance(self.config, ARMOptimizationConfig):
            raise TypeError("config must be an ARMOptimizationConfig.")

        try:
            n_parameters = objective.n_parameters
        except AttributeError as error:
            raise TypeError("objective must define n_parameters.") from error
        if (
            isinstance(n_parameters, (bool, np.bool_))
            or not isinstance(n_parameters, Integral)
        ):
            raise TypeError("objective.n_parameters must be an integer.")
        if int(n_parameters) < 0:
            raise ValueError("objective.n_parameters must be nonnegative.")
        if not callable(getattr(objective, "evaluate_mask", None)):
            raise TypeError("objective must define evaluate_mask(mask).")
        if not callable(getattr(objective, "evaluate_masks", None)):
            raise TypeError("objective must define evaluate_masks(masks).")
        self._n_parameters = int(n_parameters)
        self._parameter_blocks = []
        offset = 0
        for block in self.config.parameter_blocks:
            stop = offset + int(block["size"])
            self._parameter_blocks.append((block, slice(offset, stop)))
            offset = stop
        if self._parameter_blocks and offset != self._n_parameters:
            raise ValueError("parameter block sizes must sum to objective.n_parameters")
        self._learning_rate_scales = np.ones(self._n_parameters, dtype=np.float64)
        for block, section in self._parameter_blocks:
            self._learning_rate_scales[section] = float(block.get("learning_rate", self.config.learning_rate)) / self.config.learning_rate

    def _initialize_logits(self, rng: np.random.Generator) -> FloatArray:
        config = self.config
        logits = np.full(
            self._n_parameters,
            config.init_logit_value,
            dtype=np.float64,
        )
        for block, section in self._parameter_blocks:
            logits[section] = float(block.get("initial_logit", config.init_logit_value))
        if config.init_logit_noise_std > 0.0:
            logits += rng.normal(
                loc=0.0,
                scale=config.init_logit_noise_std,
                size=logits.shape,
            )
        if not np.all(np.isfinite(logits)):
            raise ValueError("initial logit generation produced non-finite values.")
        return logits

    def _learning_rate_at_step(self, step: int) -> float:
        """Return the rate for a one-indexed Adam update."""

        if isinstance(step, (bool, np.bool_)) or not isinstance(
            step,
            Integral,
        ):
            raise TypeError("step must be an integer.")
        if int(step) < 1:
            raise ValueError("step must be positive.")

        config = self.config
        scheduler = config.lr_scheduler
        if not scheduler.enabled:
            return float(config.learning_rate)

        exponent = (int(step) - 1) / float(scheduler.decay_steps)
        with np.errstate(over="ignore", invalid="ignore"):
            decayed = float(config.learning_rate) * float(
                scheduler.decay_rate**exponent
            )
        if scheduler.min_learning_rate is not None:
            decayed = max(decayed, float(scheduler.min_learning_rate))
        if not np.isfinite(decayed) or decayed <= 0.0:
            raise ValueError(
                "learning-rate schedule produced a non-finite or "
                "nonpositive value."
            )
        return float(decayed)

    @staticmethod
    def _probability_diagnostics(
        probabilities: FloatArray,
        *,
        low: float,
        high: float,
    ) -> dict[str, float | int]:
        near_zero = float(np.mean(probabilities < low))
        near_one = float(np.mean(probabilities > high))
        threshold_mask = probabilities >= 0.5
        threshold_density = float(np.mean(threshold_mask))
        return {
            "probability_mean": float(np.mean(probabilities)),
            "probability_std": float(np.std(probabilities)),
            "fraction_probs_near_zero": near_zero,
            "fraction_probs_near_one": near_one,
            "fraction_probs_near_extremes": near_zero + near_one,
            "threshold_mask_density": threshold_density,
            "threshold_mask_sparsity": 1.0 - threshold_density,
            "expected_enabled_cnot_count": float(np.sum(probabilities)),
            "threshold_enabled_cnot_count": int(
                np.count_nonzero(threshold_mask)
            ),
            "probability_entropy_mean": float(
                np.mean(normalized_bernoulli_entropy(probabilities))
            ),
        }

    def _evaluate_mask(self, mask: MaskArray) -> float:
        self._objective_evaluation_count += 1
        self._evaluated_masks.add(np.asarray(mask, dtype=np.uint8).tobytes())
        raw_loss = self.objective.evaluate_mask(mask)
        try:
            loss_array = np.asarray(raw_loss, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "objective.evaluate_mask must return a real scalar loss."
            ) from error
        if loss_array.shape != ():
            raise ValueError(
                "objective.evaluate_mask must return a scalar loss; got "
                f"shape {loss_array.shape}."
            )
        loss = float(loss_array)
        if not np.isfinite(loss):
            raise ValueError(
                "objective.evaluate_mask returned a non-finite loss value."
            )
        return loss

    def _evaluate_threshold(self, logits: FloatArray) -> tuple[MaskArray, float]:
        mask = (logits >= 0.0).astype(np.uint8)
        return mask, self._evaluate_mask(mask)

    def optimize(
        self,
        *,
        stop_requested: Callable[[], bool] | None = None,
    ) -> ARMOptimizationResult:
        """Run ARM and return the strict best mask observed during the run.

        ``stop_requested`` is polled only at safe boundaries between complete
        optimization steps. Cancellation therefore retains every completed
        history record and returns the best valid partial result.
        """

        config = self.config
        if stop_requested is not None and not callable(stop_requested):
            raise TypeError("stop_requested must be callable or None.")
        self._objective_evaluation_count = 0
        self._evaluated_masks: set[bytes] = set()
        thresholded_candidates: list[dict[str, object]] = []
        # A fresh generator makes repeated runs on one optimizer reproducible.
        rng = np.random.default_rng(config.seed)
        logits = self._initialize_logits(rng)
        adam_state = make_adam_state(logits.shape)

        start_time = time.perf_counter()
        zero_mask = np.zeros(self._n_parameters, dtype=np.uint8)
        reference_loss = self._evaluate_mask(zero_mask)
        best_mask = zero_mask.copy()
        best_loss = float(reference_loss)
        best_logits: FloatArray | None = None
        best_step = 0
        best_time_sec = time.perf_counter() - start_time
        history: list[dict[str, object]] = []
        stopped_early = False
        stopping_reason = "completed"
        completed_steps = 0

        if stop_requested is not None and bool(stop_requested()):
            total_wall_time_sec = time.perf_counter() - start_time
            return ARMOptimizationResult(
                best_mask=best_mask,
                best_loss=best_loss,
                final_logits=logits,
                final_probabilities=sigmoid(logits),
                best_logits=None,
                final_mask=zero_mask,
                final_deterministic_loss=reference_loss,
                best_step=0,
                best_time_sec=best_time_sec,
                total_wall_time_sec=total_wall_time_sec,
                stopped_early=True,
                stopping_reason="cancelled_by_user",
                reference_loss=reference_loss,
                history=history,
                completed_objective_evaluations=self._objective_evaluation_count,
                distinct_evaluated_masks=len(self._evaluated_masks),
                deadline_seconds=config.deadline_seconds,
                deadline_semantics=config.deadline_semantics,
            )

        if self._n_parameters == 0:
            total_wall_time_sec = time.perf_counter() - start_time
            return ARMOptimizationResult(
                best_mask=best_mask,
                best_loss=best_loss,
                final_logits=logits,
                final_probabilities=sigmoid(logits),
                best_logits=None,
                final_mask=zero_mask,
                final_deterministic_loss=best_loss,
                best_step=0,
                best_time_sec=best_time_sec,
                total_wall_time_sec=total_wall_time_sec,
                stopped_early=False,
                stopping_reason="no trainable CNOT parameters",
                reference_loss=reference_loss,
                history=[],
                completed_objective_evaluations=self._objective_evaluation_count,
                distinct_evaluated_masks=len(self._evaluated_masks),
                deadline_seconds=config.deadline_seconds,
                deadline_semantics=config.deadline_semantics,
            )

        patience_best_loss = float(reference_loss)
        evaluations_without_improvement = 0
        previous_unclipped_gradient: FloatArray | None = None

        for step in range(1, config.steps + 1):
            if config.deadline_seconds is not None and time.perf_counter() - start_time >= config.deadline_seconds:
                stopped_early = True
                stopping_reason = "deadline_exceeded"
                break
            if (
                step > 1
                and stop_requested is not None
                and bool(stop_requested())
            ):
                stopped_early = True
                stopping_reason = "cancelled_by_user"
                break
            completed_steps = step
            step_start = time.perf_counter()
            sampled_at_logits = logits.copy()
            step_info = arm_step_estimate(
                logits=logits,
                objective=self.objective,
                rng=rng,
                samples_per_step=config.samples_per_step,
            )

            paired_losses = step_info["paired_losses"]
            paired_masks = step_info["paired_masks"]
            self._objective_evaluation_count += int(len(paired_masks))
            self._evaluated_masks.update(np.asarray(mask, dtype=np.uint8).tobytes() for mask in paired_masks)
            sampled_best_index = int(np.argmin(paired_losses))
            sampled_best_loss = float(paired_losses[sampled_best_index])
            sampled_best_updated = sampled_best_loss < best_loss
            if sampled_best_updated:
                best_loss = sampled_best_loss
                best_mask = paired_masks[sampled_best_index].copy()
                best_logits = sampled_at_logits
                best_step = step
                best_time_sec = time.perf_counter() - start_time

            unclipped_gradient = np.asarray(
                step_info["grad"],
                dtype=np.float64,
            ).copy()
            gradient = unclipped_gradient.copy()
            with np.errstate(over="ignore", invalid="ignore"):
                gradient_norm_before_clip = float(
                    np.linalg.norm(unclipped_gradient)
                )
            if not np.isfinite(gradient_norm_before_clip):
                raise ValueError("ARM gradient norm is non-finite.")
            gradient_cosine_similarity_previous: float | None = None
            if previous_unclipped_gradient is not None:
                previous_norm = float(
                    np.linalg.norm(previous_unclipped_gradient)
                )
                if gradient_norm_before_clip > 0.0 and previous_norm > 0.0:
                    cosine = float(
                        np.dot(
                            unclipped_gradient,
                            previous_unclipped_gradient,
                        )
                        / (gradient_norm_before_clip * previous_norm)
                    )
                    gradient_cosine_similarity_previous = float(
                        np.clip(cosine, -1.0, 1.0)
                    )
            gradient_clipped = False
            if (
                config.gradient_clip_norm is not None
                and gradient_norm_before_clip > config.gradient_clip_norm
            ):
                gradient *= float(config.gradient_clip_norm) / (
                    gradient_norm_before_clip + 1e-12
                )
                gradient_clipped = True
            gradient_norm = float(np.linalg.norm(gradient))
            gradient_rms = float(np.sqrt(np.mean(np.square(gradient))))

            current_learning_rate = self._learning_rate_at_step(step)
            logits_before_update = logits.copy()
            adam_update_(
                logits,
                gradient,
                adam_state,
                learning_rate=(current_learning_rate * self._learning_rate_scales
                               if self._parameter_blocks else current_learning_rate),
                beta1=float(config.adam_beta1),
                beta2=float(config.adam_beta2),
                eps=float(config.adam_eps),
            )
            logits_before_clip = logits.copy()
            logit_clip_activated = False
            logit_clip_boundary_count = 0
            if config.logit_clip is not None:
                clip_lower, clip_upper = ((-float(config.logit_clip), float(config.logit_clip))
                    if not isinstance(config.logit_clip, tuple) else config.logit_clip)
                logit_clip_activated = bool(np.any(logits_before_clip < clip_lower) or np.any(logits_before_clip > clip_upper))
                np.clip(
                    logits,
                    float(clip_lower),
                    float(clip_upper),
                    out=logits,
                )
                logit_clip_boundary_count = int(np.count_nonzero((logits == clip_lower) | (logits == clip_upper)))
            parameter_update = logits - logits_before_update
            parameter_update_norm = float(np.linalg.norm(parameter_update))
            parameter_update_rms = float(
                np.sqrt(np.mean(np.square(parameter_update)))
            )

            current_probabilities = sigmoid(logits)
            deterministic_loss: float | None = None
            significant_deterministic_improvement = False
            threshold_best_updated = False
            if (
                config.evaluate_deterministic_every > 0
                and step % config.evaluate_deterministic_every == 0
            ):
                candidate_mask, candidate_loss = self._evaluate_threshold(logits)
                deterministic_loss = candidate_loss
                thresholded_candidates.append({"step": step, "mask": candidate_mask.tolist(), "exact_objective_value": candidate_loss})

                if candidate_loss < best_loss:
                    best_loss = candidate_loss
                    best_mask = candidate_mask.copy()
                    best_logits = logits.copy()
                    best_step = step
                    best_time_sec = time.perf_counter() - start_time
                    threshold_best_updated = True

                if (
                    candidate_loss
                    < patience_best_loss - config.deterministic_min_delta
                ):
                    patience_best_loss = candidate_loss
                    evaluations_without_improvement = 0
                    significant_deterministic_improvement = True
                else:
                    evaluations_without_improvement += 1

            step_wall_time_sec = time.perf_counter() - step_start
            elapsed_wall_time_sec = time.perf_counter() - start_time
            plus_losses = step_info["plus_loss_batch"]
            minus_losses = step_info["minus_loss_batch"]
            differences = step_info["diff_batch"]
            probability_diagnostics = self._probability_diagnostics(
                current_probabilities,
                low=float(config.saturation_threshold_low),
                high=float(config.saturation_threshold_high),
            )

            record: dict[str, object] = {
                "step": step,
                "learning_rate": current_learning_rate,
                "stochastic_objective": float(
                    step_info["stochastic_objective"]
                ),
                "pair_diff_mean": float(step_info["pair_diff_mean"]),
                "pair_diff_std": float(np.std(differences)),
                "pair_diff_abs_mean": float(
                    step_info["pair_diff_abs_mean"]
                ),
                "fraction_zero_pair_differences": float(
                    step_info["fraction_zero_pair_differences"]
                ),
                "deterministic_loss": deterministic_loss,
                "best_loss": best_loss,
                "best_deterministic_loss": best_loss,
                "best_step": best_step,
                "best_mask_packed_hex": np.packbits(best_mask, bitorder="little").tobytes().hex(),
                "improved_best_deterministic_loss": (
                    significant_deterministic_improvement
                ),
                "sampled_best_updated": sampled_best_updated,
                "threshold_best_updated": threshold_best_updated,
                "num_eval_without_improvement": (
                    evaluations_without_improvement
                ),
                "gradient_norm": gradient_norm,
                "gradient_norm_before_clip": gradient_norm_before_clip,
                "gradient_rms": gradient_rms,
                "gradient_clipped": gradient_clipped,
                "logit_clip_activated": logit_clip_activated,
                "logit_clip_boundary_count": logit_clip_boundary_count,
                "objective_evaluation_count": self._objective_evaluation_count,
                "gradient_abs_mean": float(np.mean(np.abs(gradient))),
                "gradient_estimator_se_norm": step_info[
                    "gradient_estimator_se_norm"
                ],
                "gradient_relative_standard_error": step_info[
                    "gradient_relative_standard_error"
                ],
                "gradient_signal_to_noise_ratio": step_info[
                    "gradient_signal_to_noise_ratio"
                ],
                "gradient_cosine_similarity_previous": (
                    gradient_cosine_similarity_previous
                ),
                "parameter_update_norm": parameter_update_norm,
                "parameter_update_rms": parameter_update_rms,
                "logit_mean": float(np.mean(logits)),
                "logit_std": float(np.std(logits)),
                "sampled_loss_plus_mean": float(np.mean(plus_losses)),
                "sampled_loss_minus_mean": float(np.mean(minus_losses)),
                "sampled_loss_plus_std": float(np.std(plus_losses)),
                "sampled_loss_minus_std": float(np.std(minus_losses)),
                "step_wall_time_sec": step_wall_time_sec,
                "elapsed_wall_time_sec": elapsed_wall_time_sec,
                "best_time_sec": best_time_sec,
                **probability_diagnostics,
            }
            for block, section in self._parameter_blocks:
                name = block["name"]
                probabilities = current_probabilities[section]
                record[f"{name}_gradient_norm"] = float(np.linalg.norm(unclipped_gradient[section]))
                record[f"{name}_probability_mean"] = float(np.mean(probabilities)) if probabilities.size else 0.0
                record[f"{name}_expected_activations"] = float(np.sum(probabilities))
                record[f"{name}_best_activations"] = int(np.count_nonzero(best_mask[section]))
                if name == "encoding":
                    reference_mask = getattr(self.objective, "encoding_reference_mask", None)
                    enabled_probabilities = (probabilities if reference_mask is None else
                                             np.where(reference_mask, 1.0 - probabilities, probabilities))
                    record["expected_enabled_cnot_count"] = float(np.sum(enabled_probabilities))
                    threshold = probabilities >= .5
                    if reference_mask is not None:
                        threshold = threshold ^ reference_mask.astype(bool)
                    record["threshold_enabled_cnot_count"] = int(np.count_nonzero(threshold))
                elif name == "placement":
                    record["placement_expected_deviations"] = float(np.sum(probabilities))
                    record["placement_best_deviations"] = int(np.count_nonzero(best_mask[section]))
            history.append(deepcopy(record))
            previous_unclipped_gradient = unclipped_gradient.copy()
            if config.history_callback is not None:
                config.history_callback(deepcopy(record))

            if stop_requested is not None and bool(stop_requested()):
                stopped_early = True
                stopping_reason = "cancelled_by_user"
                break
            if config.deadline_seconds is not None and elapsed_wall_time_sec >= config.deadline_seconds:
                stopped_early = True
                stopping_reason = "deadline_exceeded"
                break

            if (
                config.checkpoint_callback is not None
                and config.checkpoint_logits_every > 0
                and step % config.checkpoint_logits_every == 0
            ):
                config.checkpoint_callback(
                    step,
                    logits.copy(),
                    current_probabilities.copy(),
                )

            if (
                config.log_to_terminal
                and config.print_every > 0
                and (step == 1 or step % config.print_every == 0)
            ):
                if step == 1:
                    header = (
                        f"{'Step':>8}  "
                        f"{'Stochastic':>12}  "
                        f"{'Deterministic':>14}  "
                        f"{'Best':>10}  "
                        f"{'Grad norm':>11}  "
                        f"{'Mean p':>8}"
                    )

                    print("\nARM Optimization")
                    print("-" * len(header))
                    print(header)
                    print("-" * len(header))

                deterministic_message = (
                    "—"
                    if deterministic_loss is None
                    else f"{deterministic_loss:.6f}"
                )

                step_message = f"{step}/{config.steps}"

                print(
                    f"{step_message:>8}  "
                    f"{record['stochastic_objective']:>12.6f}  "
                    f"{deterministic_message:>14}  "
                    f"{best_loss:>10.6f}  "
                    f"{gradient_norm:>11.6f}  "
                    f"{record['probability_mean']:>8.4f}",
                    flush=True,
                )

            if (
                config.early_stopping_patience is not None
                and evaluations_without_improvement
                >= config.early_stopping_patience
            ):
                stopped_early = True
                stopping_reason = (
                    "no deterministic improvement for "
                    f"{evaluations_without_improvement} evaluations"
                )
                if config.log_to_terminal:
                    print(
                        f"[ARM] early stopping: {stopping_reason}.",
                        flush=True,
                    )
                break

        final_probabilities = sigmoid(logits)
        final_mask, final_deterministic_loss = self._evaluate_threshold(logits)
        total_wall_time_sec = time.perf_counter() - start_time
        if final_deterministic_loss < best_loss:
            best_loss = final_deterministic_loss
            best_mask = final_mask.copy()
            best_logits = logits.copy()
            best_step = completed_steps
            best_time_sec = total_wall_time_sec

        return ARMOptimizationResult(
            best_mask=best_mask,
            best_loss=best_loss,
            final_logits=logits,
            final_probabilities=final_probabilities,
            best_logits=best_logits,
            final_mask=final_mask,
            final_deterministic_loss=final_deterministic_loss,
            best_step=best_step,
            best_time_sec=best_time_sec,
            total_wall_time_sec=total_wall_time_sec,
            stopped_early=stopped_early,
            stopping_reason=stopping_reason,
            reference_loss=reference_loss,
            history=history,
            completed_optimizer_steps=completed_steps,
            completed_objective_evaluations=self._objective_evaluation_count,
            distinct_evaluated_masks=len(self._evaluated_masks),
            deadline_seconds=config.deadline_seconds,
            deadline_semantics=config.deadline_semantics,
            thresholded_candidates=thresholded_candidates,
        )


__all__ = ["ARMOptimizer"]

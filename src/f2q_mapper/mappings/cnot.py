from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from f2q_mapper.ansatzes import ParameterizedCNOTAnsatz
from f2q_mapper.hardware import QubitPlacement
from f2q_mapper.operator_representation import SymplecticPauliOperator
from f2q_mapper.optimization import ARMOptimizationResult


MaskArray = NDArray[np.uint8]


def _validated_mask(
    mask: ArrayLike,
    *,
    n_parameters: int,
) -> MaskArray:
    raw = np.asarray(mask)
    expected_shape = (int(n_parameters),)
    if raw.shape != expected_shape:
        raise ValueError(
            f"mask has shape {raw.shape}; expected {expected_shape}."
        )
    if not np.all(np.isin(raw, (0, 1))):
        raise ValueError("mask values must be binary.")
    return np.array(raw, dtype=np.uint8, order="C", copy=True)


def _validate_operator_and_ansatz(
    operator: object,
    ansatz: object,
) -> tuple[SymplecticPauliOperator, ParameterizedCNOTAnsatz]:
    if not isinstance(operator, SymplecticPauliOperator):
        raise TypeError("operator must be a SymplecticPauliOperator.")
    if not isinstance(ansatz, ParameterizedCNOTAnsatz):
        raise TypeError("ansatz must be a ParameterizedCNOTAnsatz.")
    if operator.n_qubits != ansatz.n_qubits:
        raise ValueError("operator.n_qubits must equal ansatz.n_qubits.")
    return operator, ansatz


def apply_cnot_mask(
    operator: SymplecticPauliOperator,
    ansatz: ParameterizedCNOTAnsatz,
    mask: ArrayLike,
) -> SymplecticPauliOperator:
    """Return the exact logical operator obtained from a selected CNOT mask.

    Enabled CNOTs are replayed in ansatz order. The transformation tracks the
    coefficient signs required by canonical Pauli ``I/X/Y/Z`` phases, so the
    result represents ``C H C\N{DAGGER}``, not merely its transformed support.

    The input operator is never mutated. Term count and term order are
    preserved, and no simplification is performed.
    """

    validated_operator, validated_ansatz = _validate_operator_and_ansatz(
        operator,
        ansatz,
    )
    validated_mask = _validated_mask(
        mask,
        n_parameters=validated_ansatz.n_parameters,
    )

    x_bits = np.array(
        validated_operator.x_bits,
        dtype=np.bool_,
        order="C",
        copy=True,
    )
    z_bits = np.array(
        validated_operator.z_bits,
        dtype=np.bool_,
        order="C",
        copy=True,
    )
    coefficients = np.array(
        validated_operator.coefficients,
        dtype=np.complex128,
        order="C",
        copy=True,
    )

    for layer in range(validated_ansatz.n_layers):
        layer_range = validated_ansatz.layer_slice(layer)
        for parameter in range(layer_range.start, layer_range.stop):
            if int(validated_mask[parameter]) == 0:
                continue

            control = int(validated_ansatz.controls[parameter])
            target = int(validated_ansatz.targets[parameter])

            # The sign rule must use all four pre-update symplectic columns.
            x_control = x_bits[:, control].copy()
            x_target = x_bits[:, target].copy()
            z_control = z_bits[:, control].copy()
            z_target = z_bits[:, target].copy()
            sign_flip = np.logical_and(
                np.logical_and(x_control, z_target),
                np.logical_not(np.logical_xor(x_target, z_control)),
            )

            coefficients[sign_flip] *= -1.0
            x_bits[:, target] ^= x_control
            z_bits[:, control] ^= z_target

    return SymplecticPauliOperator.from_binary_symplectic(
        x_bits=x_bits,
        z_bits=z_bits,
        coefficients=coefficients,
        copy=False,
    )


@dataclass(frozen=True, slots=True, eq=False)
class CNOTMapping:
    """A concrete logical CNOT transformation selected from an ansatz."""

    ansatz: ParameterizedCNOTAnsatz
    mask: MaskArray

    def __post_init__(self) -> None:
        if not isinstance(self.ansatz, ParameterizedCNOTAnsatz):
            raise TypeError("ansatz must be a ParameterizedCNOTAnsatz.")
        mask = _validated_mask(
            self.mask,
            n_parameters=self.ansatz.n_parameters,
        )
        mask.setflags(write=False)
        object.__setattr__(self, "mask", mask)

    @property
    def enabled_cnot_pairs(self) -> tuple[tuple[int, int], ...]:
        """Return enabled ``(control, target)`` pairs in execution order."""

        return tuple(
            (
                int(self.ansatz.controls[parameter]),
                int(self.ansatz.targets[parameter]),
            )
            for parameter in np.flatnonzero(self.mask)
        )

    def transform(
        self,
        operator: SymplecticPauliOperator,
    ) -> SymplecticPauliOperator:
        """Apply this mapping to a compatible logical Pauli operator."""

        return apply_cnot_mask(operator, self.ansatz, self.mask)


@dataclass(frozen=True, slots=True, eq=False)
class LearnedCNOTMappingResult:
    """Exact logical operator and diagnostics for one learned CNOT mapping."""

    reference_operator: SymplecticPauliOperator
    operator: SymplecticPauliOperator
    mapping: CNOTMapping
    optimization_result: ARMOptimizationResult
    placement: QubitPlacement | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reference_operator, SymplecticPauliOperator):
            raise TypeError(
                "reference_operator must be a SymplecticPauliOperator."
            )
        if not isinstance(self.operator, SymplecticPauliOperator):
            raise TypeError("operator must be a SymplecticPauliOperator.")
        if not isinstance(self.mapping, CNOTMapping):
            raise TypeError("mapping must be a CNOTMapping.")
        if not isinstance(self.optimization_result, ARMOptimizationResult):
            raise TypeError(
                "optimization_result must be an ARMOptimizationResult."
            )

        expected_qubits = self.mapping.ansatz.n_qubits
        if self.reference_operator.n_qubits != expected_qubits:
            raise ValueError(
                "reference_operator.n_qubits must equal "
                "mapping.ansatz.n_qubits."
            )
        if self.operator.n_qubits != expected_qubits:
            raise ValueError(
                "operator.n_qubits must equal mapping.ansatz.n_qubits."
            )
        if self.placement is not None:
            if not isinstance(self.placement, QubitPlacement):
                raise TypeError("placement must be a QubitPlacement or None.")
            if self.placement.n_logical != expected_qubits:
                raise ValueError(
                    "placement.n_logical must equal mapping.ansatz.n_qubits."
                )

    @classmethod
    def from_optimization(
        cls,
        reference_operator: SymplecticPauliOperator,
        ansatz: ParameterizedCNOTAnsatz,
        optimization_result: ARMOptimizationResult,
        placement: QubitPlacement | None = None,
    ) -> LearnedCNOTMappingResult:
        """Materialize the strict best mask stored by an ARM optimization."""

        if not isinstance(optimization_result, ARMOptimizationResult):
            raise TypeError(
                "optimization_result must be an ARMOptimizationResult."
            )
        mapping = CNOTMapping(
            ansatz=ansatz,
            mask=optimization_result.best_mask,
        )
        operator = mapping.transform(reference_operator)
        return cls(
            reference_operator=reference_operator,
            operator=operator,
            mapping=mapping,
            optimization_result=optimization_result,
            placement=placement,
        )


__all__ = [
    "CNOTMapping",
    "LearnedCNOTMappingResult",
    "apply_cnot_mask",
]

from __future__ import annotations

from dataclasses import dataclass


def _validate_coefficient_power(value: float) -> float:
    """Normalize and validate a metric coefficient exponent.

    Args:
        value: Candidate exponent.

    Returns:
        Normalized float exponent.

    Raises:
        ValueError: If `value` is negative.
    """

    power = float(value)
    if power < 0.0:
        raise ValueError("coefficient_power must be nonnegative.")
    return power


@dataclass(frozen=True, slots=True)
class MeanPauliWeight:
    """Specification for coefficient-weighted mean Pauli support size.

    Args:
        coefficient_power: Exponent applied to absolute coefficient values.
            A value of zero makes the metric unweighted.
        include_identity: Whether identity terms are included in the mean
            denominator.
    """

    coefficient_power: float = 0.0
    include_identity: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "coefficient_power",
            _validate_coefficient_power(self.coefficient_power),
        )
        object.__setattr__(self, "include_identity", bool(self.include_identity))

    @property
    def name(self) -> str:
        """Return the stable metric identifier."""

        return "mean_pauli_weight"


@dataclass(frozen=True, slots=True)
class TotalPauliWeight:
    """Specification for coefficient-weighted total Pauli support size.

    Args:
        coefficient_power: Exponent applied to absolute coefficient values.
            A value of zero makes the metric unweighted.
    """

    coefficient_power: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "coefficient_power",
            _validate_coefficient_power(self.coefficient_power),
        )

    @property
    def name(self) -> str:
        """Return the stable metric identifier."""

        return "total_pauli_weight"


@dataclass(frozen=True, slots=True)
class MaxPauliWeight:
    """Specification for the largest Pauli support size over all terms."""

    @property
    def name(self) -> str:
        """Return the stable metric identifier."""

        return "max_pauli_weight"


__all__ = [
    "MaxPauliWeight",
    "MeanPauliWeight",
    "TotalPauliWeight",
]

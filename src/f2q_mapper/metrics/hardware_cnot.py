from __future__ import annotations

from dataclasses import dataclass

from f2q_mapper.hardware import HardwareTopology

from .pauli_weight import _validate_coefficient_power


@dataclass(frozen=True, slots=True)
class MSTCNOTCost:
    """Specification for a shortest-path-MST CNOT routing proxy.

    Args:
        topology: Physical hardware topology whose distance matrix is used by
            backend evaluators.
        coefficient_power: Exponent applied to absolute coefficient values.
            Use 0 for uniform weights and 1 for absolute coefficient weights.
        aggregation: ``total`` sums weighted costs (the legacy default).
            ``mean`` divides by the sum of nonidentity term weights. Single-site
            terms have zero cost but remain in this denominator.

    Notes:
        The metric stores the physical topology only. Evaluation still needs an
        explicit `QubitPlacement` so logical Pauli supports can be mapped to
        physical terminals.
    """

    topology: HardwareTopology
    coefficient_power: float = 1.0
    aggregation: str = "total"

    def __post_init__(self) -> None:
        if not isinstance(self.topology, HardwareTopology):
            raise TypeError("topology must be a HardwareTopology.")
        if self.aggregation not in {'mean', 'total'}:
            raise ValueError('aggregation must be mean or total')
        object.__setattr__(
            self,
            "coefficient_power",
            _validate_coefficient_power(self.coefficient_power),
        )

    @property
    def name(self) -> str:
        """Return the stable metric identifier."""

        return "mst_cnot_cost"


__all__ = ["MSTCNOTCost"]

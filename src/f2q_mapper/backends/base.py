from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from f2q_mapper.ansatzes import ParameterizedCNOTAnsatz
from f2q_mapper.hardware import QubitPlacement


class Backend(Protocol):
    """Common metric-evaluation interface implemented by concrete backends."""

    name: str

    def evaluate_metric(
        self,
        packed: object,
        metric: object,
        *,
        ansatz: ParameterizedCNOTAnsatz | None = None,
        mask: object | None = None,
        placement: QubitPlacement | None = None,
    ) -> float:
        """Evaluate one metric value on backend-specific packed storage."""

        ...

    def evaluate_metric_batch(
        self,
        packed: object,
        metric: object,
        *,
        ansatz: ParameterizedCNOTAnsatz | None,
        masks: object,
        placement: QubitPlacement | None = None,
        permutation_network: object | None = None,
        placement_masks: object | None = None,
    ) -> NDArray[np.float64]:
        """Evaluate one metric value for each row of binary masks."""

        ...


__all__ = ["Backend"]

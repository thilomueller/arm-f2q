from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class BinaryMaskObjective(Protocol):
    """Minimal objective contract for optimization over binary masks."""

    @property
    def n_parameters(self) -> int:
        """Return the number of binary decisions expected by the objective."""

        ...

    def evaluate_mask(self, mask: object) -> float:
        """Evaluate one binary mask."""

        ...

    def evaluate_masks(self, masks: object) -> NDArray[np.float64]:
        """Evaluate a batch with shape ``(batch, n_parameters)``."""

        ...


__all__ = ["BinaryMaskObjective"]

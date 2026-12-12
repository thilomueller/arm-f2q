from __future__ import annotations

from typing import Protocol


class Metric(Protocol):
    """Protocol for lightweight metric specification objects.

    Metric objects describe what should be measured. Backend evaluators own the
    actual computation on their storage layout.
    """

    @property
    def name(self) -> str:
        """Return a stable human-readable metric identifier."""

        ...


__all__ = ["Metric"]

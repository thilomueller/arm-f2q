"""Reusable logical CNOT mapping transformations."""

from .cnot import (
    CNOTMapping,
    LearnedCNOTMappingResult,
    apply_cnot_mask,
)

__all__ = [
    "CNOTMapping",
    "LearnedCNOTMappingResult",
    "apply_cnot_mask",
]

from .linear import LinearEncoding

__all__ += ["LinearEncoding"]

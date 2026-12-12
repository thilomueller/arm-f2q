"""Exact reconstruction of C_hw P as a logical CNOT mapping plus placement."""
from __future__ import annotations

import numpy as np

from f2q_mapper.ansatzes import ParameterizedCNOTAnsatz
from f2q_mapper.operator_representation import SymplecticPauliOperator
from .cnot import CNOTMapping, _validated_mask


def permute_operator(operator: SymplecticPauliOperator, logical_to_slot) -> SymplecticPauliOperator:
    p = np.asarray(logical_to_slot)
    if p.shape != (operator.n_qubits,) or not np.issubdtype(p.dtype, np.integer) or not np.array_equal(np.sort(p), np.arange(operator.n_qubits)):
        raise ValueError("logical_to_slot must be a permutation")
    inverse = np.argsort(p)
    return SymplecticPauliOperator.from_binary_symplectic(
        x_bits=operator.x_bits[:, inverse], z_bits=operator.z_bits[:, inverse],
        coefficients=operator.coefficients.copy(), copy=True)


def reconstruct_placement_mapping(ansatz, best_mask, *, network, mode, base_encoding_mask):
    """Return (logical CNOT mapping, logical_to_slot, absolute encoding bits).

    Joint encoding bits are deviations from a fixed initial C_hw mask. Relabel
    its gates by P^-1 to obtain P^-1 C_hw P. Placement-only keeps C_hw fixed
    in the original logical coordinates and applies P after that mapping.
    """
    if mode not in {"placement_only", "joint"}:
        raise ValueError("expected placement_only or joint mode")
    if network.n_qubits != ansatz.n_qubits:
        raise ValueError("network and ansatz widths differ")
    split = ansatz.n_parameters if mode == "joint" else 0
    mask = _validated_mask(best_mask, n_parameters=split + network.n_switches)
    base = _validated_mask(base_encoding_mask, n_parameters=ansatz.n_parameters)
    p = network.decode(mask[split:])
    encoding = mask[:split] ^ base if mode == "joint" else base
    if mode == "joint":
        inverse = np.argsort(p)
        ansatz = ParameterizedCNOTAnsatz(
            ansatz.n_qubits, ansatz.layer_offsets,
            inverse[ansatz.controls], inverse[ansatz.targets],
            {**ansatz.metadata, "coordinates": "logical_conjugated_by_placement"})
    return CNOTMapping(ansatz, encoding), p, encoding

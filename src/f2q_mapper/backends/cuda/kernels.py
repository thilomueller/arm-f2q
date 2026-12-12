from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._cupy import cp


_INITIALIZE_BATCH_SOURCE = r"""
extern "C" __global__
void initialize_pauli_batch_u64(
    const unsigned long long* x_source,
    const unsigned long long* z_source,
    unsigned long long* x_batch,
    unsigned long long* z_batch,
    const int batch_size,
    const int n_qubits,
    const int n_words
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int words_per_operator = n_qubits * n_words;
    int total = batch_size * words_per_operator;
    if (index >= total) {
        return;
    }

    int source_index = index % words_per_operator;
    x_batch[index] = x_source[source_index];
    z_batch[index] = z_source[source_index];
}
"""


_APPLY_CNOT_LAYER_SOURCE = r"""
extern "C" __global__
void apply_cnot_layer_batch_u64(
    unsigned long long* x_words,
    unsigned long long* z_words,
    const unsigned char* masks,
    const int* controls,
    const int* targets,
    const int start,
    const int n_gates,
    const int batch_size,
    const int n_qubits,
    const int n_words,
    const int n_parameters
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * n_gates * n_words;
    if (index >= total) {
        return;
    }

    int word = index % n_words;
    int gate_and_batch = index / n_words;
    int local_gate = gate_and_batch % n_gates;
    int batch = gate_and_batch / n_gates;
    int parameter = start + local_gate;

    if (masks[batch * n_parameters + parameter] == 0) {
        return;
    }

    int control = controls[parameter];
    int target = targets[parameter];
    int base = batch * n_qubits * n_words;

    x_words[base + target * n_words + word] ^=
        x_words[base + control * n_words + word];
    z_words[base + control * n_words + word] ^=
        z_words[base + target * n_words + word];
}
"""


_TERM_WEIGHTS_SOURCE = r"""
extern "C" __global__
void support_term_weights_batch_u64(
    const unsigned long long* x_words,
    const unsigned long long* z_words,
    int* weights,
    const int batch_size,
    const int n_qubits,
    const int n_words,
    const int n_terms
) {
    int item = blockIdx.x;
    int total = batch_size * n_terms;
    if (item >= total) {
        return;
    }

    int term = item % n_terms;
    int batch = item / n_terms;
    int word = term >> 6;
    int bit = term & 63;
    int base = batch * n_qubits * n_words;
    int local = 0;

    for (int qubit = threadIdx.x; qubit < n_qubits; qubit += blockDim.x) {
        unsigned long long support =
            x_words[base + qubit * n_words + word] |
            z_words[base + qubit * n_words + word];
        local += (support >> bit) & 1ULL;
    }

    extern __shared__ int shared[];
    shared[threadIdx.x] = local;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            shared[threadIdx.x] += shared[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        weights[item] = shared[0];
    }
}
"""


_REDUCE_PAULI_METRIC_SOURCE = r"""
extern "C" __global__
void reduce_pauli_metric_batch_f64(
    const int* term_weights,
    const double* coefficient_weights,
    double* values,
    const int batch_size,
    const int n_terms,
    const int mode,
    const int include_identity
) {
    int batch = blockIdx.x;
    if (batch >= batch_size) {
        return;
    }

    int thread = threadIdx.x;
    int base = batch * n_terms;
    double numerator = 0.0;
    double denominator = 0.0;

    for (int term = thread; term < n_terms; term += blockDim.x) {
        int support_size = term_weights[base + term];
        if (mode == 2) {
            if ((double)support_size > numerator) {
                numerator = (double)support_size;
            }
        } else if (mode == 1) {
            numerator += coefficient_weights[term] * (double)support_size;
        } else if (include_identity || support_size > 0) {
            double weight = coefficient_weights[term];
            numerator += weight * (double)support_size;
            denominator += weight;
        }
    }

    extern __shared__ double shared[];
    double* shared_numerator = shared;
    double* shared_denominator = &shared[blockDim.x];
    shared_numerator[thread] = numerator;
    shared_denominator[thread] = denominator;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (thread < offset) {
            if (mode == 2) {
                double other = shared_numerator[thread + offset];
                if (other > shared_numerator[thread]) {
                    shared_numerator[thread] = other;
                }
            } else {
                shared_numerator[thread] +=
                    shared_numerator[thread + offset];
                shared_denominator[thread] +=
                    shared_denominator[thread + offset];
            }
        }
        __syncthreads();
    }

    if (thread == 0) {
        values[batch] = mode == 0
            ? (shared_denominator[0] == 0.0
                ? 0.0
                : shared_numerator[0] / shared_denominator[0])
            : shared_numerator[0];
    }
}
"""


_MST_COST_SOURCE = r"""
extern "C" __global__
void mst_cnot_costs_batch_u64(
    const unsigned long long* x_words,
    const unsigned long long* z_words,
    const double* logical_distances,
    const double* coefficient_weights,
    double* term_costs,
    const int batch_size,
    const int n_qubits,
    const int n_words,
    const int n_terms
) {
    int item = blockIdx.x;
    int total = batch_size * n_terms;
    if (item >= total || threadIdx.x != 0) {
        return;
    }

    int term = item % n_terms;
    int batch = item / n_terms;
    int word = term >> 6;
    int bit = term & 63;
    unsigned long long bit_mask = 1ULL << bit;
    int base = batch * n_qubits * n_words;
    const double infinity =
        __longlong_as_double(0x7ff0000000000000ULL);

    extern __shared__ unsigned char shared[];
    double* minimum = (double*)shared;
    unsigned char* selected = (unsigned char*)&minimum[n_qubits];

    int support_size = 0;
    int first = -1;
    for (int qubit = 0; qubit < n_qubits; ++qubit) {
        unsigned long long support =
            x_words[base + qubit * n_words + word] |
            z_words[base + qubit * n_words + word];
        bool active = (support & bit_mask) != 0ULL;
        selected[qubit] = 0;
        minimum[qubit] = infinity;
        if (active) {
            if (first < 0) {
                first = qubit;
            }
            ++support_size;
        }
    }

    double base_cost = 0.0;
    if (support_size > 1) {
        selected[first] = 1;
        for (int qubit = 0; qubit < n_qubits; ++qubit) {
            unsigned long long support =
                x_words[base + qubit * n_words + word] |
                z_words[base + qubit * n_words + word];
            if (qubit != first && (support & bit_mask) != 0ULL) {
                minimum[qubit] =
                    logical_distances[first * n_qubits + qubit];
            }
        }

        double mst_weight = 0.0;
        bool disconnected = false;
        for (int edge = 0; edge < support_size - 1; ++edge) {
            int best = -1;
            double best_distance = infinity;
            for (int qubit = 0; qubit < n_qubits; ++qubit) {
                unsigned long long support =
                    x_words[base + qubit * n_words + word] |
                    z_words[base + qubit * n_words + word];
                if (
                    (support & bit_mask) != 0ULL &&
                    !selected[qubit] &&
                    minimum[qubit] < best_distance
                ) {
                    best = qubit;
                    best_distance = minimum[qubit];
                }
            }

            if (best < 0) {
                disconnected = true;
                break;
            }

            selected[best] = 1;
            mst_weight += best_distance;
            for (int qubit = 0; qubit < n_qubits; ++qubit) {
                unsigned long long support =
                    x_words[base + qubit * n_words + word] |
                    z_words[base + qubit * n_words + word];
                if ((support & bit_mask) != 0ULL && !selected[qubit]) {
                    double distance =
                        logical_distances[best * n_qubits + qubit];
                    if (distance < minimum[qubit]) {
                        minimum[qubit] = distance;
                    }
                }
            }
        }

        base_cost = disconnected
            ? infinity
            : 2.0 * (2.0 * mst_weight - (double)support_size + 1.0);
    }

    double coefficient_weight = coefficient_weights[term];
    term_costs[item] = coefficient_weight == 0.0
        ? 0.0
        : coefficient_weight * base_cost;
}
"""


_initialize_batch_kernel = cp.RawKernel(
    _INITIALIZE_BATCH_SOURCE,
    "initialize_pauli_batch_u64",
)
_apply_cnot_layer_kernel = cp.RawKernel(
    _APPLY_CNOT_LAYER_SOURCE,
    "apply_cnot_layer_batch_u64",
)
_term_weights_kernel = cp.RawKernel(
    _TERM_WEIGHTS_SOURCE,
    "support_term_weights_batch_u64",
)
_reduce_pauli_metric_kernel = cp.RawKernel(
    _REDUCE_PAULI_METRIC_SOURCE,
    "reduce_pauli_metric_batch_f64",
)
_mst_cost_kernel = cp.RawKernel(
    _MST_COST_SOURCE,
    "mst_cnot_costs_batch_u64",
)


def initialize_batch(
    *,
    x_source: cp.ndarray,
    z_source: cp.ndarray,
    x_batch: cp.ndarray,
    z_batch: cp.ndarray,
    threads: int = 256,
) -> None:
    """Fill a preallocated batch workspace from one packed operator."""

    batch_size, n_qubits, n_words = map(int, x_batch.shape)
    total = batch_size * n_qubits * n_words
    if total == 0:
        return
    blocks = (total + int(threads) - 1) // int(threads)
    _initialize_batch_kernel(
        (blocks,),
        (int(threads),),
        (
            x_source,
            z_source,
            x_batch,
            z_batch,
            batch_size,
            n_qubits,
            n_words,
        ),
    )


def apply_cnot_layers(
    *,
    x_batch: cp.ndarray,
    z_batch: cp.ndarray,
    masks: cp.ndarray,
    controls: cp.ndarray,
    targets: cp.ndarray,
    layer_offsets: NDArray[np.int32],
    threads: int = 256,
) -> None:
    """Apply matching CNOT layers to every mask in a device batch."""

    batch_size, n_qubits, n_words = map(int, x_batch.shape)
    n_parameters = int(controls.size)
    for layer in range(int(layer_offsets.size) - 1):
        start = int(layer_offsets[layer])
        stop = int(layer_offsets[layer + 1])
        n_gates = stop - start
        if n_gates == 0:
            continue
        total = batch_size * n_gates * n_words
        blocks = (total + int(threads) - 1) // int(threads)
        _apply_cnot_layer_kernel(
            (blocks,),
            (int(threads),),
            (
                x_batch,
                z_batch,
                masks,
                controls,
                targets,
                start,
                n_gates,
                batch_size,
                n_qubits,
                n_words,
                n_parameters,
            ),
        )


def support_term_weights_batch(
    *,
    x_batch: cp.ndarray,
    z_batch: cp.ndarray,
    output: cp.ndarray,
    n_terms: int,
    threads: int = 128,
) -> cp.ndarray:
    """Compute one Pauli support size per batch item and term."""

    batch_size, n_qubits, n_words = map(int, x_batch.shape)
    n_terms = int(n_terms)
    result = output[:batch_size, :n_terms]
    if batch_size == 0 or n_terms == 0:
        return result
    _term_weights_kernel(
        (batch_size * n_terms,),
        (int(threads),),
        (
            x_batch,
            z_batch,
            result,
            batch_size,
            n_qubits,
            n_words,
            n_terms,
        ),
        shared_mem=int(threads) * 4,
    )
    return result


def reduce_pauli_metric_batch(
    *,
    term_weights: cp.ndarray,
    coefficient_weights: cp.ndarray,
    output: cp.ndarray,
    mode: int,
    include_identity: bool = False,
    threads: int = 256,
) -> cp.ndarray:
    """Reduce per-term support sizes to one metric value per batch row.

    ``mode`` is zero for mean weight, one for total weight, and two for maximum
    weight. The coefficient array is ignored by maximum-weight reduction.
    """

    batch_size, n_terms = map(int, term_weights.shape)
    result = output[:batch_size]
    if batch_size == 0:
        return result
    _reduce_pauli_metric_kernel(
        (batch_size,),
        (int(threads),),
        (
            term_weights,
            coefficient_weights,
            result,
            batch_size,
            n_terms,
            int(mode),
            int(bool(include_identity)),
        ),
        shared_mem=int(threads) * 16,
    )
    return result


def mst_cnot_costs_batch(
    *,
    x_batch: cp.ndarray,
    z_batch: cp.ndarray,
    logical_distances: cp.ndarray,
    coefficient_weights: cp.ndarray,
    output: cp.ndarray,
    n_terms: int,
) -> cp.ndarray:
    """Compute weighted placement-aware MST costs for a transformed batch."""

    batch_size, n_qubits, n_words = map(int, x_batch.shape)
    n_terms = int(n_terms)
    result = output[:batch_size, :n_terms]
    if batch_size == 0 or n_terms == 0:
        return result
    _mst_cost_kernel(
        (batch_size * n_terms,),
        (1,),
        (
            x_batch,
            z_batch,
            logical_distances,
            coefficient_weights,
            result,
            batch_size,
            n_qubits,
            n_words,
            n_terms,
        ),
        shared_mem=n_qubits * 9,
    )
    return result


def max_mst_qubits_for_device() -> int:
    """Return the maximum logical size supported by the MST shared buffer."""

    maximum = cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlock", 48 * 1024)
    return max(0, int(maximum) // 9)


__all__ = [
    "apply_cnot_layers",
    "initialize_batch",
    "max_mst_qubits_for_device",
    "mst_cnot_costs_batch",
    "reduce_pauli_metric_batch",
    "support_term_weights_batch",
]

"""Small batched placement decoder for the existing CUDA workspace loop."""
from ._cupy import cp


_decode = cp.RawKernel(r'''
extern "C" __global__ void decode_placement(
    const unsigned char* bits, const unsigned char* identity,
    const int* offsets, const int* left, const int* right,
    int* logical_to_slot, const int n, const int switches, const int stages
) {
    extern __shared__ int tokens[];
    const int sample = blockIdx.x;
    for (int q = threadIdx.x; q < n; q += blockDim.x) tokens[q] = q;
    __syncthreads();
    for (int stage = 0; stage < stages; ++stage) {
        for (int j = offsets[stage] + threadIdx.x; j < offsets[stage + 1]; j += blockDim.x) {
            if (bits[(long long)sample * switches + j] ^ identity[j]) {
                int a = left[j], b = right[j], token = tokens[a];
                tokens[a] = tokens[b]; tokens[b] = token;
            }
        }
        __syncthreads();
    }
    for (int slot = threadIdx.x; slot < n; slot += blockDim.x)
        logical_to_slot[(long long)sample * n + tokens[slot]] = slot;
}
''', "decode_placement")


_place = cp.RawKernel(r'''
extern "C" __global__ void place_pauli_rows(
    const unsigned long long* x, const unsigned long long* z,
    const int* logical_to_slot, unsigned long long* out_x, unsigned long long* out_z,
    const long long total, const int n, const int words
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int word = i % words, q = (i / words) % n;
    long long sample = i / ((long long)n * words);
    long long target = (sample * n + logical_to_slot[sample * n + q]) * words + word;
    out_x[target] = x[(long long)q * words + word];
    out_z[target] = z[(long long)q * words + word];
}
''', "place_pauli_rows")


class CudaPermutationNetwork:
    """Upload a static network once; decode into a caller-owned chunk buffer."""

    def __init__(self, network):
        self.source = network
        self.offsets = cp.asarray(network.stage_offsets)
        self.left = cp.asarray(network.left)
        self.right = cp.asarray(network.right)
        self.identity = cp.asarray(network.identity_route)

    def decode(self, bits, output=None):
        n = self.source.n_qubits
        if bits.ndim != 2 or bits.shape[1] != self.source.n_switches or bits.dtype != cp.uint8 or not bits.flags.c_contiguous:
            raise ValueError("GPU switch bits must be a contiguous uint8 batch")
        if output is None:
            output = cp.empty((len(bits), n), dtype=cp.int32)
        if output.shape != (len(bits), n) or output.dtype != cp.int32 or not output.flags.c_contiguous:
            raise ValueError("GPU permutation output must be a contiguous int32 batch")
        if len(bits):
            _decode((len(bits),), (256,), (bits, self.identity, self.offsets, self.left, self.right,
                    output, n, self.source.n_switches, len(self.source.stage_offsets) - 1), shared_mem=n * 4)
        return output


def initialize_placed_batch(packed, logical_to_slot, x_batch, z_batch):
    total = int(x_batch.size)
    if total:
        _place(((total + 255) // 256,), (256,),
               (packed.x_words, packed.z_words, logical_to_slot, x_batch, z_batch,
                cp.int64(total), packed.n_qubits, packed.n_words))

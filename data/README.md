# Benchmark data and fermion-to-qubit mappings

This collection accompanies the structural and hardware-aware mapping benchmarks presented in the paper. It includes the fermionic Hamiltonians, learned encoding matrices, mapped Hamiltonians, and corresponding numerical results. The provided mappings can be used directly without rerunning the ARM optimization.

## Benchmark systems

The `benchmarks/` directory contains the following systems:

| System | Instances |
| --- | --- |
| Fermi–Hubbard | Open 5 × 5, 10 × 10, 15 × 15, 20 × 20 and 25 × 25 square lattices, with hopping $t=1$ and on-site interaction $U=4$ |
| Molecular | H₂, LiH, H₂O, CH₄, O₂, NaF and CO₂ in the STO-3G and 6-31G basis sets |

For the Fermi–Hubbard model, energies are expressed in units of the hopping parameter. Molecular energies and Hamiltonian coefficients are given in hartree. All molecular Hamiltonians are constructed in the full molecular-orbital space. The corresponding molecular geometries, particle numbers, orbital orderings and nuclear repulsion energies are specified in metadata.json. The electronic Hamiltonians exclude the nuclear repulsion contribution.

### Hamiltonian representation

Each benchmark system provides a fermionic_hamiltonian.json.gz file, in which the fermionic operator is stored under payload.fermionic_operator.terms as a list of triples [label, real, imag]. For example, the entry ["+_0 -_1", 0.5, 0.0] represents the term $0.5 a_0^\dagger a_1$, while an empty label represents the identity operator.

Fermionic mode indices are zero-based. The molecular Hamiltonians follow the Qiskit Nature convention, with all alpha-spin modes preceding the beta-spin modes. The Fermi–Hubbard Hamiltonians use a site-major ordering with interleaved spin modes.

### Benchmark variants

The main directory for each molecule and basis set contains the reference Hamiltonian. Where different numerical representations of the same physical system were used in the benchmarks, the corresponding Hamiltonians are provided in the variants/ subdirectory.

The structural_arm and structural_hatt variants correspond to the structural mapping benchmarks, while trotter and trotter_extended correspond to the hardware-aware benchmarks.

To ensure consistency between a mapping and its underlying fermionic Hamiltonian, each mapping specifies the associated benchmark through its benchmark_path field.

### Hardware and mode enumeration

The hardware-aware benchmarks use the 5 × 5 and 10 × 10 Hubbard lattices and the STO-3G Hamiltonians of H₂, LiH, H₂O and CH₄.

- [`hardware/`](benchmarks/hardware/) contains the complete hardware graphs, including inactive physical vertices. The graph IDs distinguish exact labeled graphs, including graphs with the same number of vertices.
- [`enumerations/`](benchmarks/enumerations/) contains the archived mode permutations grouped by register size. Each `old_to_new` array maps a canonical mode index to an enumerated index. Not all of these permutations have a corresponding supplied mapping.
- [`trotter_protocols/`](benchmarks/trotter_protocols/) contains optimization and compilation settings and the associated hardware and placement scenarios. These are configuration records, not standalone experiment scripts.

## Mappings

The [mapping index](mappings/index.csv) provides an overview of the available fermion-to-qubit mappings, including their objective values and directory locations. The mappings are organized by benchmark system, basis set (for molecules) and optimization objective, with additional distinctions depending on the type of benchmark.

The collection comprises two categories of mappings:

- **Hardware-aware mappings:** 46 original mappings from the Trotter benchmarks, organized by hardware connectivity, circuit ansatz and optimization seed.
- **Structural mappings:** 37 encodings, organized by optimization objective and fermionic mode enumeration. Of these, 32 reproduce the exact corresponding mapped Hamiltonian (`operator_equivalent`), while five reproduce the corresponding structural metric values (`metric_equivalent`).

Please note that this collection covers a subset of the structural benchmarks rather than the complete set of optimization runs.

The original mapping identifiers and content hashes are preserved in the respective mapping metadata, where available.

### File formats

| File | Contents |
| --- | --- |
| `transformation.npz` | Binary encoding matrices and inverses, candidate CNOT gates and activation mask |
| `majorana_mapping.csv` | Signed Pauli images of the Majorana operators |
| `qubit_hamiltonian.csv.gz` | Pauli expansion of the mapped Hamiltonian |
| `circuit.json` | CNOT circuit defining the relative encoding |
| `enumeration.csv` | Permutation from canonical to enumerated fermionic modes |
| `metadata.json` | Associated Hamiltonian, objective, provenance and encoding conventions |
| `metrics.json` | Objective values and structural properties of the encoding |
| `optimization.json` | Available optimization parameters |
| `placement.json` | Logical-to-physical qubit placement, where applicable |

Paths in the index and metadata are relative to the repository root.

### Encoding convention

Following the notation of the manuscript, let $G$ denote the invertible binary matrix associated with the learned CNOT circuit. The transformed mapping is $\phi_G=C_G\phi_{\mathrm{ref}}$, with

$$
C_G\lvert\mathbf{q}\rangle_{\mathrm{q}}=\lvert G \mathbf{q}\rangle_{\mathrm{q}}.
$$

The reference mapping in the supplied bundles is Jordan–Wigner in the chosen fermionic mode enumeration. Let $\mathbf{f}$ be the occupation vector in canonical mode order, and let $P$ denote the binary permutation matrix for the enumeration $e$, with $P_{e(m),m}=1$. The logical qubit occupation vector is then

$$
\mathbf{q} = GP \mathbf{f}
$$

with arithmetic over $\mathbb F_2$. The NPZ files use the following array names:

| Array | Meaning |
| --- | --- |
| `A` | $G$, the relative transformation of the enumerated Jordan–Wigner encoding |
| `B` | $GP$, the transformation of canonical occupation vectors |
| `A_inverse`, `B_inverse` | Inverses over $\mathbb F_2$ |
| `offset` | Affine offset (zero for every supplied encoding) |
| `controls`, `targets`, `mask` | Ordered candidate CNOT gates and binary activation mask |
| `layer_offsets` | Boundaries of the parallel candidate-gate layers |

A CNOT with control $c$ and target $t$ adds row $c$ to row $t$ of the current transformation matrix. The physical placement is separate from the logical encoding. The matrices do not include the logical-to-physical placement permutation.

### Operator transformation

The signed images of the Majorana operators

$$
\gamma_{2m}=a_m+a_m^\dagger,\qquad
\gamma_{2m+1}=i(a_m^\dagger-a_m)
$$

are provided in canonical mode order in `majorana_mapping.csv`. These images specify the fermionic operator mapping including signs. Equivalently, first relabel the fermionic ladder operators according to $e$, then apply Jordan–Wigner and conjugate the resulting qubit operator by $C_G$:

$$
H_G=C_G H_{\mathrm{ref}} C_G^\dagger.
$$

When the fermionic mode enumeration differs from the canonical ordering, a permutation of the qubits in the Jordan–Wigner representation does not generally reproduce the corresponding fermionic mode relabeling, as the latter introduces occupation-dependent signs. Consequently, conjugating the canonical Jordan–Wigner Hamiltonian using `B` alone is not sufficient to recover the archived mapped Hamiltonian.

The Pauli strings in the data follow the Qiskit convention, with qubit 0 on the right. Reverse these strings when passing them directly to `SymplecticPauliOperator.from_pauli_strings`, which uses increasing qubit index order.

### Using an encoding

For example, the following loads an original H₂ mapping:

```python
from pathlib import Path
from f2q_mapper.mappings import LinearEncoding

path = Path("data/mappings/molecular/sto3g/h2/mst_cnot_cost/grid/line_brickwall/seed_0")
encoding = LinearEncoding.from_mapping_bundle(path)
relative = LinearEncoding.from_mapping_bundle(path, relative=True)
```

The `encoding` transforms canonical fermionic occupation vectors according to `B`, while `relative` represents the transformation `A` acting on the Jordan–Wigner representation in the enumerated mode ordering. For this particular mapping, the two transformations coincide because the mode enumeration is the identity. See [the mapping example](../examples/06_use_learned_mapping.py) for a complete application to a fermionic Hamiltonian.

## Reported benchmark results

The [`results/manuscript/`](results/manuscript/) directory provides the numerical results of the mapping benchmarks presented in the paper, including all considered mode enumerations and hardware configurations.

| File | Contents |
| --- | --- |
| [`structural_hubbard.csv`](results/manuscript/structural_hubbard.csv) | Pauli-weight metrics for the five Hubbard lattices |
| [`structural_molecular.csv`](results/manuscript/structural_molecular.csv) | Pauli-weight metrics for the seven molecules in both basis sets |
| [`trotter_hubbard.csv`](results/manuscript/trotter_hubbard.csv) | Hardware-aware Trotter resource metrics for the two Hubbard lattices |
| [`trotter_molecular.csv`](results/manuscript/trotter_molecular.csv) | Hardware-aware Trotter resource metrics for the four STO-3G molecules |

The structural tables report the mean, coefficient-weighted mean and maximum Pauli weight for each mapping and mode enumeration. `n_modes` and `n_pauli_terms` denote the number of fermionic modes and retained distinct nonidentity Pauli terms, respectively. Random enumerations are summarized by their mean and sample standard deviation (`_sd` columns). For ARM, each metric is the best result over successful seeds optimized for that particular objective. The molecular `canonical` enumeration corresponds to the native mode ordering.

The Trotter tables report the unweighted total MST cost (`mst_cost`) and the raw and compiled CX counts and two-qubit depths. `Bonsai-hom` and `Bonsai-het` denote the homogeneous and heterogeneous Bonsai mappings. ARM entries use the aggregation procedure described in the paper and can include fractional circuit-resource values because they summarize multiple runs.

All values retain the precision reported in the manuscript. Empty cells indicate unavailable results or, for standard deviations, statistics that are not applicable.

## Numerical observations

The [`results/trotter/`](results/trotter/) directory contains two tables with one row per observation:

| File | Contents |
| --- | --- |
| `baseline_results.csv` | Resource metrics for the available deterministic baseline mappings, by system and hardware |
| `arm_seed_results.csv` | Resource metrics and optimization settings for the available individual ARM runs, linked to the supplied encodings |

`exact_mst` denotes the unweighted total MST-based cost $C_{\mathrm{MST}}$, not the compiled CX count. `mst_surrogate` records the optimization surrogate where available. Raw and compiled counts and two-qubit depths are given separately. In the ARM table, `rounds` and `samples_per_step` correspond to $D$ and $S$ in the paper. The `circuit_resource_link` field distinguishes measurements associated with the supplied mapping (`same_mapping`) from measurements for which that association is not established (`unconfirmed`).

The optional [`results/calibration/`](results/calibration/) data contain the rounded median improvements printed in the depth-calibration heatmaps. The [plotting script](../reproduction/) redraws the figures without repeating the underlying experiments.

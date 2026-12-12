# Learning Fermion-to-Qubit Mappings with Stochastic Invertible Circuits

[![Core tests](https://github.com/thilomueller/arm-f2q/actions/workflows/tests.yml/badge.svg)](https://github.com/thilomueller/arm-f2q/actions/workflows/tests.yml)

Implementation and numerical data accompanying the paper *Learning Fermion-to-Qubit Mappings with Stochastic Invertible Circuits*.

The implementation uses the augment–reinforce–merge (ARM) gradient estimator to optimize a distribution over CNOT circuits that transform a reference fermion-to-qubit mapping into a problem-adapted mapping. The resulting mappings encode fermionic occupation-number states through invertible binary linear transformations.

The package supports structural and hardware-aware optimization objectives, configurable CNOT circuit ansätze, qubit placement optimization, CPU and CUDA evaluation, and interoperability with Qiskit. The repository also provides the learned mappings and numerical data associated with the paper.

## Installation

Clone the repository and install the package from its root directory:

```sh
python -m pip install .
```

Optional dependencies are available for additional functionality:

| Extra | Functionality |
|---|---|
| `qiskit` | Qiskit interoperability and quantum circuit compilation |
| `fermion` | Construction and mapping of fermionic Hamiltonians with Qiskit Nature |
| `chemistry` | Electronic structure calculations and molecular Hamiltonians with PySCF |
| `visualization` | Visualization of mappings and optimization results |
| `cuda11`, `cuda12`, `cuda13` | GPU-accelerated objective evaluation with CuPy |

For example, to install the dependencies for the molecular examples:

```sh
python -m pip install ".[chemistry]"
```

For GPU evaluation, select the CUDA extra corresponding to your CUDA environment.

## Getting started

The following example learns a mapping for a small fermionic Hamiltonian by minimizing the mean Pauli weight. Starting from the Jordan–Wigner mapping, ARM optimizes a CNOT circuit whose action defines a new fermion-to-qubit encoding.

Install the `fermion` extra to run this example.

```python
from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.mappers import JordanWignerMapper

from f2q_mapper.interop.qiskit import from_sparse_pauli_op
from f2q_mapper.ansatzes import LineBrickwallCNOTAnsatz
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.metrics import MeanPauliWeight
from f2q_mapper.objectives import CircuitMetricObjective
from f2q_mapper.optimization import ARMOptimizationConfig, ARMOptimizer
from f2q_mapper.mappings import CNOTMapping, LinearEncoding

# A four-mode fermionic Hamiltonian with a hopping interaction.
H = FermionicOp({"+_0 -_3": -1.0, "+_3 -_0": -1.0}, num_spin_orbitals=4)
H_jw = from_sparse_pauli_op(JordanWignerMapper().map(H))

# Optimize a CNOT circuit acting on the reference mapping.
ansatz = LineBrickwallCNOTAnsatz.build(H_jw.n_qubits, rounds=2)
objective = CircuitMetricObjective(
    pack_pauli_operator(H_jw), ansatz, MeanPauliWeight(), CPUBackend()
)
config = ARMOptimizationConfig(steps=50, samples_per_step=8, seed=7, print_every=0)
result = ARMOptimizer(objective, config).optimize()

# Recover the learned encoding from the best evaluated circuit.
mapping = CNOTMapping(ansatz, result.best_mask)
encoding = LinearEncoding.from_cnot_mapping(mapping)
print("Reference:", objective.reference_loss())
print("Best evaluated:", result.best_loss)
print("Encoding matrix:\n", encoding.matrix)
```

## Examples

The following standalone examples illustrate different aspects of the implementation.

| Example | Description |
|---|---|
| [Basic optimization](examples/01_basic_optimization.py) | Optimize a stochastic CNOT circuit to reduce the mean Pauli weight of a qubit operator. |
| [Fermionic Hamiltonian](examples/02_fermionic_hamiltonian.py) | Learn a mapping for an electronic Hamiltonian and compare it with the Jordan–Wigner, Bravyi–Kitaev and parity mappings. |
| [Fermi–Hubbard model](examples/03_fermi_hubbard.py) | Learn a low-Pauli-weight mapping for a spinful Fermi–Hubbard Hamiltonian and compare the Pauli-weight distributions with those of established mappings. |
| [Hardware-aware mapping](examples/04_time_evolution.py) | Jointly optimize a mapping and qubit placement for a target hardware topology, and evaluate gate counts and circuit depths for Trotterized time evolution. |
| [QDrift](examples/05_qdrift.py) | Investigate the effect of learned mappings on the circuit resources of randomized Hamiltonian simulation with QDrift. |
| [Using a provided mapping](examples/06_use_learned_mapping.py) | Load a mapping provided with the publication and apply it to a fermionic Hamiltonian. |

All examples are intended to be run from the repository root. The problem instances, optimization parameters and hardware configurations are defined directly in the respective scripts. Install the `chemistry` extra for examples involving molecular Hamiltonians.

## Numerical data

The numerical data accompanying the paper are organized as follows:

| Directory | Contents |
|---|---|
| [data/benchmarks/](data/benchmarks/) | Fermionic Hamiltonians, mode enumerations and hardware connectivity graphs. |
| [data/mappings/](data/mappings/) | Original and representative encoding matrices, signed Majorana representations and mapped Hamiltonians. |
| [data/results/](data/results/) | Reported benchmark results, available Trotter observations and depth-calibration figure data. |

The [data documentation](data/README.md) describes the file formats, representation conventions and organization of the numerical data. The [mapping index](data/mappings/index.csv) provides an index of the available encodings.

## Reproduction and validation

The [reproduction script](reproduction/) redraws the circuit-depth calibration heatmaps from the reported median improvements. It does not rerun the underlying experiments.

The provided mappings and objective values can be independently validated by running:

```sh
python -m validation.verify_dataset
```

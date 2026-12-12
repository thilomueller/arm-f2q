"""Compare the publication API with archived maps and direct Fock-space action."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from f2q_mapper import SymplecticPauliOperator
from f2q_mapper.backends.cpu import CPUBackend, pack_pauli_operator
from f2q_mapper.hardware import placement_from_sequence, topology_from_edges
from f2q_mapper.mappings import LinearEncoding
from f2q_mapper.metrics import MaxPauliWeight, MeanPauliWeight, MSTCNOTCost

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


MAPPINGS = read_csv(ROOT / "data/mappings/index.csv")
H2_MAPPINGS = [row for row in MAPPINGS if row["benchmark_id"] == "h2_sto3g"]


def read_hamiltonian(directory):
    return SymplecticPauliOperator.from_pauli_strings(
        [
            (
                row["pauli_qNminus1_to_q0"][::-1],
                complex(float(row["coefficient_real"]), float(row["coefficient_imag"])),
            )
            for row in read_csv(directory / "qubit_hamiltonian.csv.gz")
        ],
        simplify=False,
    )


@pytest.mark.parametrize("row", MAPPINGS, ids=[row["mapping_id"] for row in MAPPINGS])
def test_archived_encoding_and_majoranas(row):
    directory = ROOT / row["path"]
    absolute = LinearEncoding.from_mapping_bundle(directory)
    relative = LinearEncoding.from_mapping_bundle(directory, relative=True)
    n = absolute.n_modes
    enum = np.array(
        [int(r["enumerated_mode"]) for r in read_csv(directory / "enumeration.csv")]
    )
    circuit = json.loads((directory / "circuit.json").read_text(encoding="utf-8"))
    gates = [(gate["control"], gate["target"]) for gate in circuit["active_gates"]]
    np.testing.assert_array_equal(
        relative.matrix, LinearEncoding.from_cnot_gates(n, gates).matrix
    )

    canonical = np.eye(n, dtype=np.uint8)
    enumerated = canonical[:, np.argsort(enum)]
    np.testing.assert_array_equal(
        absolute.encode(canonical), relative.encode(enumerated)
    )
    np.testing.assert_array_equal(
        absolute.decode(relative.encode(enumerated)), canonical
    )

    archived = read_csv(directory / "majorana_mapping.csv")
    jw_words = [
        ("Z" * mode + axis + "I" * (n - mode - 1), 1)
        for mode in enum
        for axis in ("X", "Y")
    ]
    generators = SymplecticPauliOperator.from_pauli_strings(jw_words, simplify=False)
    expected = SymplecticPauliOperator.from_pauli_strings(
        [(r["pauli_qNminus1_to_q0"][::-1], int(r["sign"])) for r in archived],
        simplify=False,
    )
    assert relative.transform(generators).structurally_equal(expected)


@pytest.mark.parametrize("row", MAPPINGS, ids=[row["mapping_id"] for row in MAPPINGS])
def test_cpu_metrics_match_archived_hamiltonian(row):
    directory = ROOT / row["path"]
    packed = pack_pauli_operator(read_hamiltonian(directory))
    backend = CPUBackend()
    for metric, column in (
        (MeanPauliWeight(), "mean_pauli_weight"),
        (
            MeanPauliWeight(coefficient_power=1),
            "coefficient_weighted_mean_pauli_weight",
        ),
        (MaxPauliWeight(), "max_pauli_weight"),
    ):
        assert backend.evaluate_metric(packed, metric) == pytest.approx(
            float(row[column]), rel=1e-12, abs=1e-9
        )
    if row["benchmark_kind"] == "trotter":
        path = next((ROOT / "data/benchmarks/hardware").glob(f"*/{row['hardware_id']}.json"))
        graph = json.loads(path.read_text(encoding="utf-8"))
        topology = topology_from_edges(
            graph["parameters"]["n_physical_qubits"], graph["edges"]
        )
        placement = json.loads(
            (directory / "placement.json").read_text(encoding="utf-8")
        )
        physical = placement_from_sequence(
            placement["logical_to_physical"], n_physical_qubits=topology.n_qubits
        )
        metric = MSTCNOTCost(topology, coefficient_power=0)
        assert backend.evaluate_metric(packed, metric, placement=physical) == float(
            row["exact_mst"]
        )


def fock_annihilator(n, mode):
    """Apply a ladder operator directly using the number of lower occupied modes."""
    matrix = np.zeros((1 << n, 1 << n))
    bit = 1 << mode
    for occupation in range(1 << n):
        if occupation & bit:
            matrix[occupation ^ bit, occupation] = (-1) ** (
                (occupation & (bit - 1)).bit_count()
            )
    return matrix


def dense_fermionic_operator(terms, enum):
    n = len(enum)
    annihilators = [fock_annihilator(n, mode) for mode in enum]
    identity = np.eye(1 << n)
    result = np.zeros_like(identity, dtype=complex)
    for label, real, imag in terms:
        product = identity
        for token in label.split():
            action, mode = token.split("_")
            annihilator = annihilators[int(mode)]
            product = product @ (annihilator.T if action == "+" else annihilator)
        result += complex(real, imag) * product
    return result


@pytest.mark.parametrize(
    "row", H2_MAPPINGS, ids=[row["mapping_id"] for row in H2_MAPPINGS]
)
def test_archived_h2_hamiltonian_against_dense_fock_operator(row):
    pytest.importorskip("qiskit")
    from f2q_mapper.interop.qiskit import to_sparse_pauli_op

    directory = ROOT / row["path"]
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    enum = metadata["enumeration"]["old_to_new"]
    with gzip.open(
        ROOT / metadata["benchmark_path"] / "fermionic_hamiltonian.json.gz",
        "rt",
        encoding="utf-8",
    ) as file:
        terms = json.load(file)["payload"]["fermionic_operator"]["terms"]
    reference = dense_fermionic_operator(terms, enum)
    size = reference.shape[0]
    circuit = json.loads((directory / "circuit.json").read_text(encoding="utf-8"))
    unitary = np.zeros((size, size))
    for f in range(size):
        q = f
        for gate in circuit["active_gates"]:
            q ^= ((q >> gate["control"]) & 1) << gate["target"]
        unitary[q, f] = 1

    actual = to_sparse_pauli_op(read_hamiltonian(directory), simplify=False).to_matrix()
    np.testing.assert_allclose(
        actual,
        unitary @ reference @ unitary.T,
        atol=metadata["coefficient_cutoff"],
        rtol=0,
    )


def test_fermionic_enumeration_has_an_occupation_dependent_sign():
    # Swapping two modes gives a minus sign on |11> for the reordered Fock basis.
    swap = LinearEncoding([[0, 1], [1, 0]])
    canonical = dense_fermionic_operator([["+_0", 1, 0]], [0, 1])
    enumerated = dense_fermionic_operator([["+_0", 1, 0]], [1, 0])
    permutation = np.eye(4)[:, [0, 2, 1, 3]]
    np.testing.assert_array_equal(swap.encode([1, 0]), [0, 1])
    assert not np.array_equal(enumerated, permutation @ canonical @ permutation.T)
    signed_permutation = permutation @ np.diag([1, 1, 1, -1])
    np.testing.assert_array_equal(
        enumerated, signed_permutation @ canonical @ signed_permutation.T
    )

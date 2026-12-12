"""Independently verify the exported mappings and their Hamiltonians and objectives."""
import argparse
import csv
import gzip
import itertools
import math
from pathlib import Path
import numpy as np
from ._reference import canonical, distances, eq, expand, generators, matrices, metrics, pauli, read, sha, unpauli, verify_car


def rows(p):
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_source(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        import json
        return json.load(f)


def verify_mapping(root, row, metadata, source):
    """Rebuild the GF(2) map, signed generators, and archived Hamiltonian."""
    directory = root / row["path"]
    n = metadata["n_modes"]
    assert n == metadata["n_qubits"] == int(row["n_modes"]) > 0
    assert (
        metadata["schema_version"] == "1.0"
        and metadata["reference_encoding"] == "jordan_wigner"
    )
    assert (
        metadata["matrix_convention"]
        == "column vectors; A acts after enumeration, B on canonical occupations"
    )
    assert metadata["pauli_order"] == "q[N-1]...q[0]"
    assert (
        metadata["majorana_convention"]
        == "gamma[2m]=a_m+a_m^dagger; gamma[2m+1]=i(a_m^dagger-a_m)"
    )

    circuit = read(directory / "circuit.json")
    assert circuit["gate_order"] == "chronological"
    mask, controls, targets, offsets = [
        np.asarray(circuit[key])
        for key in (
            "mask",
            "candidate_controls",
            "candidate_targets",
            "layer_offsets",
        )
    ]
    for values in (mask, controls, targets, offsets):
        assert values.ndim == 1 and values.dtype.kind in "biu"
    assert (
        offsets[0] == 0
        and offsets[-1] == len(mask)
        and (offsets[1:] >= offsets[:-1]).all()
    )
    for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
        wires = np.concatenate((controls[start:stop], targets[start:stop]))
        assert len(np.unique(wires)) == len(wires), (row["mapping_id"], start, stop)
    assert circuit["active_gates"] == [
        {"control": int(c), "target": int(t), "candidate_index": i}
        for i, (c, t, enabled) in enumerate(zip(controls, targets, mask, strict=True))
        if enabled
    ]

    enumeration = rows(directory / "enumeration.csv")
    assert [int(r["canonical_mode"]) for r in enumeration] == list(range(n))
    enum = [int(r["enumerated_mode"]) for r in enumeration]
    assert (
        sorted(enum) == list(range(n)) and enum == metadata["enumeration"]["old_to_new"]
    )
    A, A_inverse = matrices(n, mask, controls, targets)
    B, B_inverse = A[:, enum], A_inverse[enum, :]
    assert np.array_equal((B @ B_inverse) & 1, np.eye(n, dtype=np.uint8))
    expected = {
        "A": A,
        "A_inverse": A_inverse,
        "B": B,
        "B_inverse": B_inverse,
        "offset": np.zeros(n, dtype=np.uint8),
        "mode_old_to_new": enum,
        "mask": mask,
        "controls": controls,
        "targets": targets,
        "layer_offsets": offsets,
    }
    with np.load(directory / "transformation.npz", allow_pickle=False) as arrays:
        for key, values in expected.items():
            assert arrays[key].dtype.kind in "biu" and np.array_equal(
                arrays[key], values
            ), key

    gen = generators(A, A_inverse, enum)
    verify_car(gen)
    majoranas = rows(directory / "majorana_mapping.csv")
    assert len(majoranas) == 2 * n
    canonical_rows = []
    for i, ((x, z, phase), r) in enumerate(
        zip(itertools.chain.from_iterable(gen), majoranas, strict=True)
    ):
        sign = 1j ** ((phase - (x & z).bit_count()) % 4)
        assert sign in (1, -1) and int(r["sign"]) == sign.real
        assert (
            int(r["canonical_mode"]) == i // 2
            and int(r["enumerated_mode"]) == enum[i // 2]
        )
        label = r["pauli_qNminus1_to_q0"]
        assert int(r["majorana_index"]) == i and label == pauli(x, z, n)
        canonical_rows.append([i, int(sign.real), label])
    assert (
        sha(canonical(canonical_rows))
        == row["content_hash"]
        == metadata["content_hash"]
    )

    cutoff = metadata["coefficient_cutoff"]
    assert math.isfinite(cutoff) and cutoff > 0
    mapped = expand(source["fermionic_operator"]["terms"], gen, cutoff)
    assert all(math.isfinite(c.real) and abs(c.imag) < 1e-8 for c in mapped.values())
    archived = {}
    for r in rows(directory / "qubit_hamiltonian.csv.gz"):
        label = r["pauli_qNminus1_to_q0"]
        assert len(label) == n and set(label) <= set("IXYZ")
        key = unpauli(label)
        assert key not in archived
        coefficient = complex(
            float(r["coefficient_real"]), float(r["coefficient_imag"])
        )
        assert math.isfinite(coefficient.real) and abs(coefficient.imag) < 1e-8
        archived[key] = coefficient
    assert (0, 0) in archived
    error = eq(mapped, archived)["max_abs_coefficient_error"]
    return A, enum, mask, controls, targets, offsets, mapped, error


def verify(root, which=None):
    if not __debug__:
        raise RuntimeError("Run without Python -O")
    root = Path(root)
    sources = {}
    hardware = {}
    for path in (root / "data/benchmarks/hardware").glob("*/*.json"):
        graph = read(path)
        hardware[graph["hardware_id"]] = distances(graph)
    count = 0
    max_error = 0.0
    for path in sorted((root / "data/mappings").rglob("metadata.json")):
        m = read(path)
        if which and m["mapping_id"] != which:
            continue
        d = path.parent
        row = dict(m, path=str(d.relative_to(root)))
        source_path = root / m["benchmark_path"] / "fermionic_hamiltonian.json.gz"
        if source_path not in sources:
            source = load_source(source_path)["payload"]
            sources[source_path] = source
        source = sources[source_path]
        assert sha(canonical(source["fermionic_operator"])) == m["source_operator_sha256"]
        *_, mapped, error = verify_mapping(root, row, m, source)
        max_error = max(max_error, error)
        if m["hardware_id"]:
            pl = read(d / "placement.json")
            D = hardware[m["hardware_id"]]
            v = pl["logical_to_physical"]
            assert pl["hardware_id"] == m["hardware_id"]
            assert len(v) == m["n_modes"] and len(set(v)) == len(v)
            assert min(v) >= 0 and max(v) < len(D)
            actual = metrics(mapped, D, v)
        else:
            actual = metrics(mapped)
        expected = read(d / "metrics.json")["recomputed"]
        assert actual.keys() == expected.keys()
        for k, value in actual.items():
            assert math.isclose(value, expected[k], rel_tol=1e-12, abs_tol=1e-9), (m["mapping_id"], k)
        count += 1
        print(f"PASS {m['mapping_id']} ({m['benchmark_id']})", flush=True)
    if count == 0:
        raise ValueError("No matching mappings")
    print(f"Verified {count} mappings; largest coefficient error: {max_error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", help="Verify only this mapping ID")
    args = parser.parse_args()
    verify(Path(__file__).resolve().parents[1], args.mapping)


if __name__ == "__main__":
    main()

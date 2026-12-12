"""Check consistency of the supplied numerical data and benchmark settings."""
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_trotter_records():
    import json
    index = ROOT / "data/mappings/index.csv"
    with index.open(newline="", encoding="utf-8") as file:
        mappings = {row["mapping_id"]: row for row in csv.DictReader(file)}
    with (ROOT / "data/results/trotter/arm_seed_results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len({row["mapping_id"] for row in rows}) == len(rows)
    assert {row["mapping_id"] for row in rows} == {
        mid for mid, mapping in mappings.items() if mapping["benchmark_kind"] == "trotter"
    }
    for row in rows:
        mapping = mappings[row["mapping_id"]]
        assert row["mapping_path"] == mapping["path"]
        assert float(row["exact_mst"]) == float(mapping["exact_mst"])
        metadata = json.loads((ROOT / mapping["path"] / "metadata.json").read_text())
        assert row["circuit_resource_link"] == metadata["circuit_resource_link"]
        assert int(row["seed"]) == metadata["seed"]
        assert row["ansatz"] == metadata["ansatz_family"]
    with (ROOT / "data/results/trotter/baseline_results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len({(row["system"], row["hardware"], row["method"]) for row in rows}) == len(rows)
    for row in rows:
        assert all(float(row[key]) >= 0 for key in ("exact_mst", "raw_cx", "compiled_cx", "raw_two_qubit_depth", "compiled_two_qubit_depth"))


def test_depth_calibration_grid():
    for family in ('hubbard', 'molecular'):
        path = ROOT / f'data/results/calibration/{family}_depth.csv'
        with path.open(newline='', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 420
        problems = {row['problem'] for row in rows}
        assert len(problems) == 6
        for problem in problems:
            points = {(int(r['rounds']), int(r['samples_per_step'])) for r in rows
                      if r['problem'] == problem}
            assert points == {(d, s) for d in range(1, 11)
                              for s in (4, 16, 64, 256, 1024, 4096, 16384)}


def test_protocol_scenarios():
    import json
    for folder in (ROOT / 'data/benchmarks/trotter_protocols').iterdir():
        protocols = json.loads((folder / 'protocols.json').read_text())
        for protocol in protocols.values():
            for file, ids in protocol['scenarios'].items():
                scenarios = json.loads((folder / file).read_text())['scenarios']
                assert set(ids) <= {s['scenario_id'] for s in scenarios}

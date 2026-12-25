import json
from pathlib import Path

from pipelines.gate import CORPORA, MODES, P2_GENERATION, P2_RETRIEVAL, main


def _results(folder: Path, value: float) -> None:
    for corpus in CORPORA:
        for mode in MODES:
            path = folder / f"demo__{corpus}__{mode}.json"
            path.write_text(json.dumps({"metrics": {"ndcg@10": value}}), encoding="utf-8")


def test_gate_passes_within_margin_and_fails_beyond(tmp_path: Path) -> None:
    args = ["--baseline", str(tmp_path / "baseline.json"), "--results-dir", str(tmp_path)]
    assert main(args) == 0  # no baseline yet: skipped
    _results(tmp_path, 0.50)
    assert main([*args, "--write"]) == 0
    _results(tmp_path, 0.495)
    assert main(args) == 0
    _results(tmp_path, 0.48)
    assert main(args) == 1


def test_p2_thresholds_cover_the_existing_files_with_a_wider_generation_margin(
    tmp_path: Path,
) -> None:
    args = ["--baseline", str(tmp_path / "baseline.json"), "--results-dir", str(tmp_path)]
    _results(tmp_path, 0.50)
    served = tmp_path / f"{P2_RETRIEVAL[0]}.json"
    generation = tmp_path / f"{P2_GENERATION}.json"
    rates = {"correct_refusal_rate": 0.8, "grounded_rate": 0.9, "accuracy": 0.4}
    served.write_text(json.dumps({"metrics": {"page_hit@5": 0.36}}), encoding="utf-8")
    generation.write_text(json.dumps({"overall": rates}), encoding="utf-8")
    assert main([*args, "--write"]) == 0
    baseline = json.loads((tmp_path / "baseline.json").read_text(encoding="utf-8"))
    assert set(baseline["p2"]) == {P2_RETRIEVAL[0], P2_GENERATION}
    assert set(baseline["p2"][P2_GENERATION]) == {"correct_refusal_rate", "grounded_rate"}

    rates["grounded_rate"] = 0.85  # inside the 0.10 margin
    generation.write_text(json.dumps({"overall": rates}), encoding="utf-8")
    assert main(args) == 0
    served.write_text(json.dumps({"metrics": {"page_hit@5": 0.30}}), encoding="utf-8")
    assert main(args) == 1

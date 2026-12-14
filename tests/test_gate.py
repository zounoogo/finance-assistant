import json
from pathlib import Path

from pipelines.gate import CORPORA, MODES, main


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

"""A fake run must produce a JSON file and a README table row."""

import json
from pathlib import Path

import pytest

from fa.evaluation.report import END, NO_RESULTS, START, load_results, render_table, update_readme
from fa.evaluation.runner import (
    RunConfig,
    evaluate_retriever,
    load_split,
    log_to_mlflow,
    write_result,
)

QUERIES = {"q1": "alpha", "q2": "beta", "q3": "gamma"}
QRELS = {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d9": 1}}


class FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        self.calls.append(k)
        return [("d1", 2.0), ("d2", 1.0)]


def _config(**changes) -> RunConfig:
    base = {"run_name": "fake", "profile": "local", "corpus": "sujet", "mode": "fake"}
    return RunConfig(**{**base, **changes})


def test_fake_run_writes_json_and_table_row(tmp_path: Path) -> None:
    retriever = FakeRetriever()
    result = evaluate_retriever(retriever, _config(), QUERIES, QRELS)
    path = write_result(result, tmp_path)

    assert path.name == "local__sujet__fake.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["metrics"]["recall@10"] == pytest.approx(2 / 3)
    assert data["metrics"]["mrr@10"] == pytest.approx(0.5)  # (1 + 1/2 + 0) / 3
    assert data["latency"]["queries"] == 3 and data["latency"]["k"] == 10
    assert data["peak_rss_mib"] > 0 and data["n_queries"] == 3 and data["git_sha"]
    assert retriever.calls == [100] * 3 + [10] * 4  # metrics pass, warm-up, latency pass

    readme = f"# T\n{START}\n{NO_RESULTS}\n{END}\ntail\n"
    updated = update_readme(readme, render_table(load_results(tmp_path)))
    assert "| sujet | local | fake | fake | - |" in updated
    assert "0.6667" in updated and updated.endswith(f"{END}\ntail\n")
    assert update_readme(updated, render_table(load_results(tmp_path))) == updated


def test_report_skips_validation_samples_and_other_json(tmp_path: Path) -> None:
    for config, limit in ((_config(split="val"), None), (_config(), 2)):
        write_result(
            evaluate_retriever(FakeRetriever(), config, QUERIES, QRELS, limit=limit), tmp_path
        )
    (tmp_path / "docker_test.json").write_text('{"success": true}', encoding="utf-8")

    assert sorted(p.name for p in tmp_path.glob("local__*")) == [
        "local__sujet__fake__limit2.json",
        "local__sujet__fake__val.json",
    ]
    assert load_results(tmp_path) == []
    assert render_table([]) == NO_RESULTS


def test_update_readme_requires_markers() -> None:
    with pytest.raises(ValueError):
        update_readme("no markers", "table")


def test_load_split(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    folder = tmp_path / "processed" / "sujet"
    folder.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([{"qid": "q1", "text": "été"}]), folder / "queries_val.parquet"
    )
    rows = [{"qid": "q1", "doc_id": "d1", "score": 1}]
    pq.write_table(pa.Table.from_pylist(rows), folder / "qrels_val.parquet")

    assert load_split(tmp_path, "sujet", "val") == ({"q1": "été"}, {"q1": {"d1": 1}})


@pytest.mark.ml
def test_log_to_mlflow(tmp_path: Path) -> None:
    result = evaluate_retriever(FakeRetriever(), _config(), QUERIES, QRELS)
    run_id = log_to_mlflow(
        result,
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        artifact_root=tmp_path / "mlruns",
    )
    assert run_id

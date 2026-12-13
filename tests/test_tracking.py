import json
from pathlib import Path

import pytest

from fa.evaluation.tracking import flatten, mlflow_key, numeric_metrics, param_values


def test_flatten_nested_keys() -> None:
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_numeric_metrics_drop_non_numbers() -> None:
    metrics = {"ndcg@10": 0.5, "latency": {"p50_ms": 12}, "ok": True, "note": "x", "none": None}
    assert numeric_metrics(metrics) == {"ndcg_at_10": 0.5, "latency.p50_ms": 12.0}


def test_mlflow_key_replaces_invalid_chars() -> None:
    assert mlflow_key("ndcg@10") == "ndcg_at_10"
    assert mlflow_key("a:b|c (d)/e.f-g") == "a_b_c _d_/e.f-g"


def test_param_values_are_strings() -> None:
    params = {"model": "e5", "k": 60, "cfg": {"limit": None}, "langs": ["en", "fr"]}
    assert param_values(params) == {
        "model": "e5",
        "k": "60",
        "cfg.limit": "null",
        "langs": '["en", "fr"]',
    }


def test_param_values_are_truncated() -> None:
    assert len(param_values({"long": "x" * 10_000})["long"]) == 6000


@pytest.mark.ml
def test_log_results_file_writes_a_run(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    from mlflow import MlflowClient

    from fa.evaluation.tracking import log_results_file

    results = {
        "run_name": "fake",
        "profile": "local",
        "corpus": "fiqa",
        "metrics": {"ndcg@10": 0.25, "recall@100": 0.75},
    }
    path = tmp_path / "fake.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    tracked = log_results_file(
        path, tracking_uri=uri, experiment="test", artifact_root=tmp_path / "mlruns"
    )

    run = MlflowClient(tracking_uri=uri).get_run(tracked.run_id)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "fake"
    assert run.data.metrics == {"ndcg_at_10": 0.25, "recall_at_100": 0.75}
    assert run.data.params == {"profile": "local", "corpus": "fiqa"}
    artifact = tmp_path / "mlruns" / "test" / tracked.run_id / "artifacts" / "results.json"
    assert json.loads(artifact.read_text(encoding="utf-8")) == results

"""MLflow tracking helper: logs params, metrics and the results JSON of an evaluation run.

mlflow is imported lazily, so ``fa`` stays importable without the ``ml`` dependency group.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "p1-search"
DEFAULT_ARTIFACT_ROOT = Path("mlruns")
MAX_PARAM_LENGTH = 6000
_INVALID_KEY_CHARS = re.compile(r"[^A-Za-z0-9_\-. /]")


@dataclass(frozen=True)
class TrackedRun:
    run_id: str
    experiment_id: str


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings into dotted keys: {"a": {"b": 1}} -> {"a.b": 1}."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten(value, name))
        else:
            flat[name] = value
    return flat


def mlflow_key(key: str) -> str:
    """Make a key valid for MLflow: "ndcg@10" -> "ndcg_at_10", other invalid chars -> "_"."""
    return _INVALID_KEY_CHARS.sub("_", key.replace("@", "_at_"))


def numeric_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Keep only real numbers (bools and None are dropped), flattened."""
    return {
        mlflow_key(key): float(value)
        for key, value in flatten(metrics).items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }


def param_values(params: Mapping[str, Any]) -> dict[str, str]:
    """Flatten params and turn them into strings, as MLflow stores them."""
    out: dict[str, str] = {}
    for key, value in flatten(params).items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        out[mlflow_key(key)] = text[:MAX_PARAM_LENGTH]
    return out


def _client(tracking_uri: str) -> Any:
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=tracking_uri)


def ensure_experiment(client: Any, name: str, artifact_root: Path) -> str:
    """Return the experiment id, creating it with a local artifact location if needed."""
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    location = (artifact_root.resolve() / name).as_uri()
    return client.create_experiment(name, artifact_location=location)


def log_run(
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, Any],
    results: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment: str = DEFAULT_EXPERIMENT,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
) -> TrackedRun:
    """Log one finished run: params, numeric metrics and the results JSON as an artifact."""
    from mlflow.entities import Metric, Param, RunTag

    client = _client(tracking_uri)
    experiment_id = ensure_experiment(client, experiment, artifact_root)
    run = client.create_run(experiment_id, run_name=run_name, tags=dict(tags or {}))
    run_id = run.info.run_id
    try:
        now_ms = int(time.time() * 1000)
        client.log_batch(
            run_id,
            metrics=[Metric(k, v, now_ms, 0) for k, v in numeric_metrics(metrics).items()],
            params=[Param(k, v) for k, v in param_values(params).items()],
            tags=[RunTag(mlflow_key(k), v) for k, v in (tags or {}).items()],
        )
        if results is not None:
            client.log_dict(run_id, dict(results), "results.json")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return TrackedRun(run_id=run_id, experiment_id=experiment_id)


def log_results_file(path: Path, **kwargs: Any) -> TrackedRun:
    """Log an ``eval/results/*.json`` file: its ``metrics``, and the other fields as params."""
    results = json.loads(path.read_text(encoding="utf-8"))
    metrics = results.get("metrics", {})
    params = {k: v for k, v in results.items() if k not in {"metrics", "run_name"}}
    run_name = str(results.get("run_name", path.stem))
    return log_run(run_name, params=params, metrics=metrics, results=results, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Log an eval/results JSON file to MLflow.")
    parser.add_argument("results", type=Path)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    args = parser.parse_args(argv)
    tracked = log_results_file(
        args.results, tracking_uri=args.tracking_uri, experiment=args.experiment
    )
    print(f"logged run {tracked.run_id} in experiment {tracked.experiment_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

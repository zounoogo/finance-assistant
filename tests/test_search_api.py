from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fa.api.main import create_app, mask_query
from fa.retrieval.encoder_onnx import mean_pool
from fa.retrieval.service import Hit, SearchResult
from fa.settings import Settings


class FakeService:
    def search(self, q: str, corpus: str, mode: str, k: int) -> SearchResult:
        hits = [Hit(i, str(i), 1.0 / i, "x" * 900) for i in range(1, k + 1)]
        return SearchResult(hits, {"bm25": 1.0, "total": 1.0})


def _client(tmp_path: Path, service: Any, rate_limit: str = "1000/minute") -> TestClient:
    settings = Settings(
        profile="local",
        artifacts_dir=tmp_path,
        artifacts_lock=tmp_path / "lock.json",
        rate_limit=rate_limit,
    )
    app = create_app(settings, loader=lambda _: {"version": "t", "service": service})
    return TestClient(app)


def _wait_ready(client: TestClient) -> None:
    for _ in range(500):
        if client.get("/ready").status_code == 200:
            return
    raise AssertionError("never ready")


def test_response_shape_and_truncation(tmp_path: Path) -> None:
    with _client(tmp_path, FakeService()) as client:
        _wait_ready(client)
        body = client.get("/v1/search", params={"q": "rate", "corpus": "fiqa"}).json()
        assert set(body) == {"request_id", "corpus", "mode", "results", "latency_ms", "version"}
        assert body["mode"] == "hybrid" and len(body["results"]) == 5
        assert len(body["results"][0]["text"]) == 500
        assert client.get("/").status_code == 200


@pytest.mark.parametrize(
    "params",
    [
        {"corpus": "fiqa"},
        {"q": "", "corpus": "fiqa"},
        {"q": "a" * 513, "corpus": "fiqa"},
        {"q": "a", "corpus": "other"},
        {"q": "a", "corpus": "fiqa", "k": 0},
        {"q": "a", "corpus": "fiqa", "k": 21},
        {"q": "a", "corpus": "fiqa", "mode": "x"},
    ],
)
def test_invalid_parameters(tmp_path: Path, params: dict) -> None:
    with _client(tmp_path, FakeService()) as client:
        assert client.get("/v1/search", params=params).status_code == 422


def test_503_without_service(tmp_path: Path) -> None:
    with _client(tmp_path, None) as client:
        response = client.get("/v1/search", params={"q": "a", "corpus": "fiqa"})
        assert response.status_code == 503


def test_rate_limit(tmp_path: Path) -> None:
    with _client(tmp_path, FakeService(), rate_limit="2/minute") as client:
        codes = [client.get("/").status_code for _ in range(3)]
        assert codes == [200, 200, 429]


def test_query_is_masked_and_truncated() -> None:
    assert mask_query("card 1234567812345678 ok 1234567") == "card ******** ok 1234567"
    assert len(mask_query("a" * 300)) == 100


def test_mean_pool_ignores_padding_and_normalises() -> None:
    hidden = np.array([[[3.0, 4.0], [100.0, 100.0]]], dtype=np.float32)
    pooled = mean_pool(hidden, np.array([[1, 0]]))
    np.testing.assert_allclose(pooled, [[0.6, 0.8]], rtol=1e-6)

import pytest

from fa.settings import Settings
from pipelines.rag_local import load_reranker


def test_no_reranker_is_loaded_without_a_local_type() -> None:
    assert load_reranker(Settings(profile="local", reranker={"type": "none"})) is None


def test_a_reranker_without_a_pinned_revision_is_refused() -> None:
    settings = Settings(profile="local", reranker={"type": "st", "model": "someone/unlisted"})
    with pytest.raises(ValueError, match="no pinned revision"):
        load_reranker(settings)

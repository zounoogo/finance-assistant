from pathlib import Path

import pytest

from fa.cache import LLMCache, cache_key

BASE = {"backend": "ollama", "model": "m", "system": "sys", "prompt": "Bonjour, ça va ?"}


@pytest.fixture
def cache(tmp_path: Path) -> LLMCache:
    return LLMCache(tmp_path / "sub" / "llm.sqlite")


def test_miss_then_hit(cache: LLMCache) -> None:
    key = cache_key(**BASE, params={})
    assert cache.get(key) is None
    cache.set(key, "réponse")
    assert cache.get(key) == "réponse"
    assert (cache.stats.hits, cache.stats.misses) == (1, 1)
    assert cache.stats.hit_rate == 0.5
    assert len(cache) == 1


def test_overwrite_same_key(cache: LLMCache) -> None:
    key = cache_key(**BASE, params={})
    cache.set(key, "a")
    cache.set(key, "b")
    assert cache.get(key) == "b"
    assert len(cache) == 1


def test_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite"
    key = cache_key(**BASE, params={"temperature": 0})
    LLMCache(path).set(key, "kept")
    assert LLMCache(path).get(key) == "kept"


def test_file_is_released_after_use(tmp_path: Path) -> None:
    """On Windows an open connection would lock the file and make unlink fail."""
    path = tmp_path / "llm.sqlite"
    cache = LLMCache(path)
    cache.set("k", "v")
    cache.get("k")
    path.unlink()
    assert not path.exists()


def test_key_is_stable_and_ignores_param_order() -> None:
    a = cache_key(**BASE, params={"temperature": 0.0, "top_p": 0.9})
    b = cache_key(**BASE, params={"top_p": 0.9, "temperature": 0.0})
    assert a == b
    assert len(a) == 64
    # Pinned value: changing the key format silently invalidates every cached completion.
    assert cache_key("fake", "m", None, "p", {}) == (
        "1b15c09bf7dcf5279f87204b92b10a6a5c98a12e1f554f9cae6a74057fee71c2"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"backend": "gemini"},
        {"model": "m2"},
        {"system": None},
        {"system": "other"},
        {"prompt": "Bonjour, ça va ?!"},
    ],
)
def test_key_changes_with_each_component(change: dict) -> None:
    assert cache_key(**{**BASE, **change}, params={}) != cache_key(**BASE, params={})


def test_key_changes_with_params() -> None:
    assert cache_key(**BASE, params={"temperature": 0}) != cache_key(
        **BASE, params={"temperature": 1}
    )

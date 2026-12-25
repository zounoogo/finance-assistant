"""SQLite cache for LLM completions.

The key is the sha256 of (backend, model, system, prompt, params) serialised as canonical JSON
(sorted keys), so the same request always maps to the same key, whatever the order of params.
Each operation opens and closes its own connection: on Windows a connection left open keeps the
file locked and prevents it from being moved or deleted.
"""

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    created_at REAL NOT NULL,
    meta TEXT
)
"""


def cache_key(
    backend: str, model: str, system: str | None, prompt: str, params: Mapping[str, Any]
) -> str:
    payload = {
        "backend": backend,
        "model": model,
        "system": system,
        "prompt": prompt,
        "params": dict(params),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class LLMCache:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.stats = CacheStats()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(llm_cache)")}
            if "meta" not in columns:  # cache file written before usage was recorded
                conn.execute("ALTER TABLE llm_cache ADD COLUMN meta TEXT")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as conn, conn:  # inner `conn` commits
            yield conn

    def get(self, key: str) -> str | None:
        entry = self.get_entry(key)
        return None if entry is None else entry[0]

    def get_entry(self, key: str) -> tuple[str, dict[str, Any]] | None:
        """The cached text and what was recorded with it (tokens, latency, parse error)."""
        with self._connect() as conn:
            row = conn.execute("SELECT value, meta FROM llm_cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        return row[0], json.loads(row[1]) if row[1] else {}

    def set(self, key: str, value: str, meta: Mapping[str, Any] | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, value, created_at, meta) "
                "VALUES (?, ?, ?, ?)",
                (key, value, time.time(), None if meta is None else json.dumps(dict(meta))),
            )

    def __len__(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]

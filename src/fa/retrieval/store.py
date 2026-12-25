"""Passage texts in SQLite, opened read-only: the service only loads the texts of the top-k."""

import sqlite3
from pathlib import Path

METADATA_COLUMNS = ("doc_name", "page", "url")


def write_passages(
    path: Path,
    doc_ids: list[str],
    texts: list[str],
    metadata: dict[str, list] | None = None,
) -> None:
    """`row_id` is the position of the passage in the dense and BM25 indexes.

    `metadata` (P2 corpora) maps some of `METADATA_COLUMNS` (`doc_name`, `page`, `url`) to one
    value per passage. Without it the table is exactly the one of v0.1.
    """
    metadata = metadata or {}
    unknown = set(metadata) - set(METADATA_COLUMNS)
    if unknown:
        raise ValueError(f"unknown metadata columns: {sorted(unknown)}")
    columns = [c for c in METADATA_COLUMNS if c in metadata]
    for column in columns:
        if len(metadata[column]) != len(doc_ids):
            raise ValueError(f"metadata {column!r} has {len(metadata[column])} values")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    types = {"doc_name": "TEXT", "page": "INTEGER", "url": "TEXT"}
    extra_ddl = "".join(f", {c} {types[c]}" for c in columns)
    marks = ", ".join("?" * (3 + len(columns)))
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute(
                "CREATE TABLE passages "
                f"(doc_id TEXT PRIMARY KEY, row_id INTEGER UNIQUE, text TEXT{extra_ddl})"
            )
            connection.executemany(
                f"INSERT INTO passages VALUES ({marks})",
                (
                    (doc_id, row, text, *(metadata[c][row] for c in columns))
                    for row, (doc_id, text) in enumerate(zip(doc_ids, texts, strict=True))
                ),
            )
    finally:
        connection.close()


class PassageStore:
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)
        uri = f"{path.resolve().as_uri()}?mode=ro"
        self._connection = sqlite3.connect(uri, uri=True, check_same_thread=False)

    def columns(self) -> set[str]:
        return {row[1] for row in self._connection.execute("PRAGMA table_info(passages)")}

    def metadata(self, doc_ids: list[str]) -> dict[str, dict[str, object]]:
        """{doc_id: {doc_name, page, url}} for the metadata columns the store has (else empty)."""
        columns = [c for c in METADATA_COLUMNS if c in self.columns()]
        if not columns:
            return {}
        marks = ",".join("?" * len(doc_ids))
        query = f"SELECT doc_id, {', '.join(columns)} FROM passages WHERE doc_id IN ({marks})"
        return {
            row[0]: dict(zip(columns, row[1:], strict=True))
            for row in self._connection.execute(query, doc_ids)
        }

    def row_doc_names(self) -> list[str] | None:
        """The `doc_name` of every row, in row order, or None for a v0.1 store."""
        if "doc_name" not in self.columns():
            return None
        rows = self._connection.execute("SELECT doc_name FROM passages ORDER BY row_id")
        return [row[0] for row in rows]

    def doc_ids(self) -> list[str]:
        rows = self._connection.execute("SELECT doc_id FROM passages ORDER BY row_id")
        return [row[0] for row in rows]

    def texts(self, doc_ids: list[str]) -> dict[str, str]:
        marks = ",".join("?" * len(doc_ids))
        query = f"SELECT doc_id, text FROM passages WHERE doc_id IN ({marks})"
        return dict(self._connection.execute(query, doc_ids).fetchall())

    def close(self) -> None:
        self._connection.close()

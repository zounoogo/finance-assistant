"""Passage texts in SQLite, opened read-only: the service only loads the texts of the top-k."""

import sqlite3
from pathlib import Path


def write_passages(path: Path, doc_ids: list[str], texts: list[str]) -> None:
    """`row_id` is the position of the passage in the dense and BM25 indexes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    connection = sqlite3.connect(path)
    try:
        with connection:
            connection.execute(
                "CREATE TABLE passages (doc_id TEXT PRIMARY KEY, row_id INTEGER UNIQUE, text TEXT)"
            )
            connection.executemany(
                "INSERT INTO passages VALUES (?, ?, ?)",
                (
                    (doc_id, row, text)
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

    def doc_ids(self) -> list[str]:
        rows = self._connection.execute("SELECT doc_id FROM passages ORDER BY row_id")
        return [row[0] for row in rows]

    def texts(self, doc_ids: list[str]) -> dict[str, str]:
        marks = ",".join("?" * len(doc_ids))
        query = f"SELECT doc_id, text FROM passages WHERE doc_id IN ({marks})"
        return dict(self._connection.execute(query, doc_ids).fetchall())

    def close(self) -> None:
        self._connection.close()

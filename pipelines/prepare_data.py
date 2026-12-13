"""Download FiQA and Sujet-Financial-RAG-FR at pinned revisions, prepare and freeze them.

    uv run poe data

Raw files go to data/raw/ (not tracked), prepared Parquet files and manifest.json to data/processed/
(tracked by DVC). Expected sizes are asserted; real sizes and sanity checks go to the manifest.
"""

import argparse
import csv
import hashlib
import json
import logging
import platform
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import huggingface_hub
import pyarrow as pa
import pyarrow.parquet as pq

from fa.data.fiqa import build_fiqa
from fa.data.splits import VAL_PERCENT
from fa.data.sujet import build_sujet
from fa.data.text import DOC_ID_LENGTH

log = logging.getLogger("prepare_data")

# Pinned dataset revisions (Hub commit sha), checked on 2026-12-13.
SOURCES: dict[str, dict[str, Any]] = {
    "BeIR/fiqa": {
        "revision": "979c07a7cb5ccc6ca009792241fa1250b98055dd",
        "files": ["corpus/corpus-00000-of-00001.parquet", "queries/queries-00000-of-00001.parquet"],
    },
    "BeIR/fiqa-qrels": {
        "revision": "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
        "files": ["test.tsv", "dev.tsv"],
    },
    "sujet-ai/Sujet-Financial-RAG-FR-Dataset": {
        "revision": "f7989b95124956842c12d02a68f2b1fc804e5d58",
        "files": ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"],
    },
}

FIQA_CORPUS_SIZE = 57_638
FIQA_QUERIES_SIZE = 6_648
FIQA_TEST_QUERIES_RANGE = (500, 800)  # spec: "about 648"; the real number is logged
SUJET_TRAIN_SIZE = 28_880
SUJET_TEST_SIZE = 1_209

STRING = pa.string()
SCHEMAS = {
    "corpus": pa.schema([("doc_id", STRING), ("text", STRING)]),
    "queries_test": pa.schema([("qid", STRING), ("text", STRING)]),
    "queries_val": pa.schema([("qid", STRING), ("text", STRING)]),
    "qrels_test": pa.schema([("qid", STRING), ("doc_id", STRING), ("score", pa.int32())]),
    "qrels_val": pa.schema([("qid", STRING), ("doc_id", STRING), ("score", pa.int32())]),
    "train_pairs": pa.schema(
        [("qid", STRING), ("query", STRING), ("doc_id", STRING), ("passage", STRING)]
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(raw_dir: Path) -> dict[str, Path]:
    """Fetch every source file at its pinned revision; returns {"repo/file": local path}."""
    paths: dict[str, Path] = {}
    for repo_id, source in SOURCES.items():
        for filename in source["files"]:
            local = huggingface_hub.hf_hub_download(
                repo_id,
                filename,
                repo_type="dataset",
                revision=source["revision"],
                local_dir=raw_dir / repo_id.replace("/", "__"),
            )
            paths[f"{repo_id}/{filename}"] = Path(local)
            log.info("raw %s/%s -> %s", repo_id, filename, local)
    return paths


def read_parquet(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def check_size(name: str, actual: int, expected: int) -> None:
    log.info("%s: %d rows (expected %d)", name, actual, expected)
    assert actual == expected, f"{name}: expected {expected} rows, got {actual}"


def write_tables(tables: Mapping[str, list[dict[str, Any]]], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for name, rows in tables.items():
        path = out_dir / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMAS[name]), path)
        files[path.name] = {
            "rows": len(rows),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        log.info("wrote %s (%d rows)", path.as_posix(), len(rows))
    return files


def prepare_fiqa(raw: dict[str, Path], out_dir: Path) -> dict[str, Any]:
    corpus_rows = read_parquet(raw["BeIR/fiqa/corpus/corpus-00000-of-00001.parquet"])
    query_rows = read_parquet(raw["BeIR/fiqa/queries/queries-00000-of-00001.parquet"])
    check_size("fiqa corpus", len(corpus_rows), FIQA_CORPUS_SIZE)
    check_size("fiqa queries", len(query_rows), FIQA_QUERIES_SIZE)

    data = build_fiqa(
        corpus_rows,
        query_rows,
        read_tsv(raw["BeIR/fiqa-qrels/test.tsv"]),
        read_tsv(raw["BeIR/fiqa-qrels/dev.tsv"]),
    )
    low, high = FIQA_TEST_QUERIES_RANGE
    n_test = data.stats["test_queries"]
    log.info("fiqa test queries: %d (spec: about 648)", n_test)
    assert low <= n_test <= high, f"fiqa test queries: {n_test} outside [{low}, {high}]"
    assert data.stats["test_val_query_overlap"] == 0, "fiqa test and dev queries overlap"
    log.info("fiqa stats: %s", data.stats)
    return {"stats": data.stats, "files": write_tables(data.tables(), out_dir)}


def prepare_sujet(raw: dict[str, Path], out_dir: Path) -> dict[str, Any]:
    prefix = "sujet-ai/Sujet-Financial-RAG-FR-Dataset/data"
    train_rows = read_parquet(raw[f"{prefix}/train-00000-of-00001.parquet"])
    test_rows = read_parquet(raw[f"{prefix}/test-00000-of-00001.parquet"])
    check_size("sujet train", len(train_rows), SUJET_TRAIN_SIZE)
    check_size("sujet test", len(test_rows), SUJET_TEST_SIZE)

    data = build_sujet(train_rows, test_rows)
    assert data.stats["val_queries"] > 0, "sujet validation split is empty"
    log.info("sujet stats: %s", data.stats)
    return {"stats": data.stats, "files": write_tables(data.tables(), out_dir)}


def build_manifest(raw: dict[str, Path], datasets: dict[str, Any]) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": {
            repo_id: {
                "revision": source["revision"],
                "files": {f: sha256_file(raw[f"{repo_id}/{f}"]) for f in source["files"]},
            }
            for repo_id, source in SOURCES.items()
        },
        "params": {
            "sujet_val_percent": VAL_PERCENT,
            "doc_id": f"sha1(normalized text)[:{DOC_ID_LENGTH}]",
        },
        "versions": {
            "python": platform.python_version(),
            "pyarrow": pa.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
        "datasets": datasets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    raw = download(args.raw_dir)
    datasets = {
        "fiqa": prepare_fiqa(raw, args.out_dir / "fiqa"),
        "sujet": prepare_sujet(raw, args.out_dir / "sujet"),
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(build_manifest(raw, datasets), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("manifest written to %s", manifest_path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

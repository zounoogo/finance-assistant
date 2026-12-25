"""Prepare the P2 datasets: FinanceBench (questions + PDFs) and the French Qonto FAQ.

    uv run poe data-p2 [-- --skip-pdfs]

Raw Hub files go to data/raw/, prepared Parquet files to data/processed/{financebench,qonto}/
and the manifest to data/processed/manifest_p2.json (manifest.json belongs to P1, untouched).
PDFs go to data/raw/financebench_pdfs/. Expected sizes are asserted; real sizes are logged.
Nothing here is committed: data/ is ignored by Git and tracked by DVC (pointers only).
"""

import argparse
import hashlib
import json
import logging
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import huggingface_hub
import pyarrow as pa
import pyarrow.parquet as pq

from fa.data.financebench import build_documents, build_questions, parse_jsonl
from fa.data.pdfs import DownloadError, fetch_pdf, make_client
from fa.data.qonto import build_qonto, french_ratio
from fa.data.splits import FINANCEBENCH_DEV_SIZE
from fa.data.text import DOC_ID_LENGTH

log = logging.getLogger("prepare_p2_data")

# Pinned dataset revisions (Hub commit sha), checked on 2026-12-15.
SOURCES: dict[str, dict[str, Any]] = {
    "PatronusAI/financebench": {
        "revision": "e04404e3a97f69f79c14d42f24981a1c9c3bcd18",
        "files": ["financebench_merged.jsonl"],
    },
    "ThomasCdnns/qonto-open-qa": {
        "revision": "30d65c880d6c84906a8237ce095c4bc424019489",
        "files": ["qonto_faq_data_fr.csv"],
    },
}

FINANCEBENCH_QUESTIONS = 150
FINANCEBENCH_DOCUMENTS = 84
QONTO_ENTRIES = 310
QONTO_DEV = 93

STRING = pa.string()
QUESTION_SCHEMA = pa.schema(
    [
        ("financebench_id", STRING),
        ("company", STRING),
        ("doc_name", STRING),
        ("doc_link", STRING),
        ("doc_type", STRING),
        ("doc_period", pa.int32()),
        ("question", STRING),
        ("answer", STRING),
        ("justification", STRING),
        ("question_type", STRING),
        ("question_reasoning", STRING),
        ("split", STRING),
        ("evidence", STRING),
    ]
)
DOCUMENT_SCHEMA = pa.schema(
    [
        ("doc_name", STRING),
        ("company", STRING),
        ("doc_link", STRING),
        ("doc_type", STRING),
        ("doc_period", pa.int32()),
    ]
)
QONTO_SCHEMAS = {
    "corpus": pa.schema([("doc_id", STRING), ("text", STRING), ("url", STRING)]),
    "queries_dev": pa.schema([("qid", STRING), ("text", STRING)]),
    "queries_test": pa.schema([("qid", STRING), ("text", STRING)]),
    "qrels_dev": pa.schema([("qid", STRING), ("doc_id", STRING), ("score", pa.int32())]),
    "qrels_test": pa.schema([("qid", STRING), ("doc_id", STRING), ("score", pa.int32())]),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(raw_dir: Path) -> dict[str, Path]:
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


def check_size(name: str, actual: int, expected: int) -> None:
    log.info("%s: %d (expected %d)", name, actual, expected)
    assert actual == expected, f"{name}: expected {expected}, got {actual}"


def write_table(rows: list[dict[str, Any]], schema: pa.Schema, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    log.info("wrote %s (%d rows)", path.as_posix(), len(rows))
    return {"rows": len(rows), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def read_qonto_csv(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def prepare_financebench(raw: Path, out_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = parse_jsonl(raw.read_text(encoding="utf-8"))
    check_size("financebench questions", len(rows), FINANCEBENCH_QUESTIONS)
    questions = build_questions(rows)
    documents = build_documents(rows)
    check_size("financebench documents", len(documents), FINANCEBENCH_DOCUMENTS)
    dev = sum(q["split"] == "dev" for q in questions)
    check_size("financebench dev questions", dev, FINANCEBENCH_DEV_SIZE)
    check_size("financebench test questions", len(questions) - dev, 100)
    evidence = [e for q in questions for e in json.loads(q["evidence"])]
    stats = {
        "questions": len(questions),
        "documents": len(documents),
        "dev_questions": dev,
        "test_questions": len(questions) - dev,
        "evidence_items": len(evidence),
        "questions_with_2_or_3_evidence": sum(
            len(json.loads(q["evidence"])) > 1 for q in questions
        ),
        "questions_without_reasoning_label": sum(
            q["question_reasoning"] is None for q in questions
        ),
    }
    files = {
        "questions.parquet": write_table(questions, QUESTION_SCHEMA, out_dir / "questions.parquet"),
        "documents.parquet": write_table(documents, DOCUMENT_SCHEMA, out_dir / "documents.parquet"),
    }
    return {"stats": stats, "files": files}, documents


def prepare_qonto(raw: Path, out_dir: Path) -> dict[str, Any]:
    rows = read_qonto_csv(raw)
    check_size("qonto rows", len(rows), QONTO_ENTRIES)
    sample = [r["Answer"] for r in rows]
    french = sum(french_ratio(text) > 0 for text in sample)
    assert french == len(sample), f"qonto: only {french}/{len(sample)} answers read as French"
    data = build_qonto(rows)
    check_size("qonto entries", data.stats["entries"], QONTO_ENTRIES)
    check_size("qonto dev queries", data.stats["dev_queries"], QONTO_DEV)
    files = {
        f"{name}.parquet": write_table(table, QONTO_SCHEMAS[name], out_dir / f"{name}.parquet")
        for name, table in data.tables().items()
    }
    log.info("qonto stats: %s", data.stats)
    return {"stats": data.stats, "files": files}


def download_pdfs(documents: list[dict[str, Any]], folder: Path, limit: int | None) -> dict:
    records: dict[str, Any] = {}
    unavailable: dict[str, list[str]] = {}
    with make_client() as client:
        for doc in documents[:limit]:
            try:
                record, failures = fetch_pdf(client, doc["doc_name"], doc["doc_link"], folder)
            except DownloadError as exc:
                unavailable[doc["doc_name"]] = [str(exc)]
                continue
            records[doc["doc_name"]] = {
                "source": record.source,
                "url": record.url,
                "bytes": record.bytes,
                "sha256": record.sha256,
                "failures": failures,
            }
    from_github = sorted(n for n, r in records.items() if r["source"] == "github")
    log.info(
        "pdfs: %d downloaded or present (%d from the GitHub copy), %d unavailable, %.1f MiB",
        len(records),
        len(from_github),
        len(unavailable),
        sum(r["bytes"] for r in records.values()) / 2**20,
    )
    return {
        "documents_expected": len(documents),
        "documents_present": len(records),
        "total_bytes": sum(r["bytes"] for r in records.values()),
        "doc_link_failed_then_github": from_github,
        "unavailable": unavailable,
        "files": records,
    }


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
            "financebench_dev_size": FINANCEBENCH_DEV_SIZE,
            "financebench_split": "rank of sha1(financebench_id), smallest 50 are dev",
            "qonto_split": "rank of sha1(url), smallest 30% are dev",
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
    parser.add_argument("--skip-pdfs", action="store_true", help="do not download the PDFs")
    parser.add_argument(
        "--limit-pdfs", type=int, help="download only the first N PDFs (chain check)"
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    raw = download(args.raw_dir)
    fb_prefix, qonto_prefix = "PatronusAI/financebench", "ThomasCdnns/qonto-open-qa"
    financebench, documents = prepare_financebench(
        raw[f"{fb_prefix}/financebench_merged.jsonl"], args.out_dir / "financebench"
    )
    datasets: dict[str, Any] = {
        "financebench": financebench,
        "qonto": prepare_qonto(
            raw[f"{qonto_prefix}/qonto_faq_data_fr.csv"], args.out_dir / "qonto"
        ),
    }
    if not args.skip_pdfs:
        datasets["financebench"]["pdfs"] = download_pdfs(
            documents, args.raw_dir / "financebench_pdfs", args.limit_pdfs
        )
    manifest_path = args.out_dir / "manifest_p2.json"
    manifest_path.write_text(
        json.dumps(build_manifest(raw, datasets), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log.info("manifest written to %s", manifest_path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

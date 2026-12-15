"""Extract the text of the FinanceBench PDFs page by page, then build the chunks of both variants.

    uv run poe ingest-pdfs [-- --limit-docs N] [--skip-extract]

Offline only: PyMuPDF (AGPL) is in the `ml` group and never enters the Docker image. The PDFs
come from `uv run poe data-p2`. Outputs, in data/processed/financebench/:
    pages.parquet                one row per PDF page (plain text, row-wise body, tables)
    {plain,table}/corpus.parquet one row per chunk: doc_id, text, doc_name, page, company, url, ...

`page` is the 0-based PDF page index, the same convention as `evidence_page_num` (decision 0008).
Extraction runs in worker processes (Windows spawn: the entry point is guarded) and keeps one
shard per document in data/cache/pages/, so an interrupted run resumes.
"""

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from fa.data.text import doc_id as hash_id
from fa.data.text import normalize_text
from fa.rag.chunking import PageContent, chunk_page, header_for
from fa.rag.pages import detect_printed_page

log = logging.getLogger("ingest_pdfs")

SPM_MODEL = Path("artifacts/serve/encoder/sentencepiece.bpe.model")
VARIANTS = ("plain", "table")
STRING = pa.string()
PAGE_SCHEMA = pa.schema(
    [
        ("doc_name", STRING),
        ("page_index", pa.int32()),  # 0-based index of the page in the PDF
        ("printed_page", STRING),  # page number printed on the page, when detected
        ("text", STRING),  # plain text of the page
        ("body", STRING),  # text outside the tables, one visual row per line
        ("title", STRING),
        ("tables", STRING),  # JSON list of tables (list of rows of cells)
    ]
)
CORPUS_SCHEMA = pa.schema(
    [
        ("doc_id", STRING),
        ("text", STRING),
        ("doc_name", STRING),
        ("page", pa.int32()),
        ("company", STRING),
        ("url", STRING),
        ("kind", STRING),  # "text" or "table"
        ("n_tokens", pa.int32()),
        ("printed_page", STRING),
    ]
)


def extract_document(pdf: str) -> list[dict[str, Any]]:
    """One row per page of a PDF. Runs in a worker process."""
    import pymupdf

    from fa.rag.pdf_extract import extract_page

    path = Path(pdf)
    rows = []
    with pymupdf.open(path) as document:
        for index, page in enumerate(document):
            content = extract_page(page)
            rows.append(
                {
                    "doc_name": path.stem,
                    "page_index": index,
                    "printed_page": detect_printed_page(content.text),
                    "text": content.text,
                    "body": content.body,
                    "title": content.title,
                    "tables": json.dumps(content.tables, ensure_ascii=False),
                }
            )
    return rows


def _shard(cache_dir: Path, doc_name: str) -> Path:
    return cache_dir / f"{doc_name}.parquet"


def _extract_to_shard(args: tuple[str, str]) -> tuple[str, int]:
    pdf, shard = args
    rows = extract_document(pdf)
    part = Path(shard).with_suffix(".part")
    pq.write_table(pa.Table.from_pylist(rows, schema=PAGE_SCHEMA), part)
    part.replace(shard)
    return Path(pdf).stem, len(rows)


def extract_all(pdf_dir: Path, doc_names: list[str], cache_dir: Path, workers: int) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        (str(pdf_dir / f"{name}.pdf"), str(_shard(cache_dir, name)))
        for name in doc_names
        if not _shard(cache_dir, name).is_file()
    ]
    log.info("%d documents to extract, %d already cached", len(todo), len(doc_names) - len(todo))
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done, (name, pages) in enumerate(pool.map(_extract_to_shard, todo), start=1):
                log.info("[%d/%d] %s: %d pages", done, len(todo), name, pages)
    rows: list[dict] = []
    for name in doc_names:
        rows.extend(pq.read_table(_shard(cache_dir, name)).to_pylist())
    return rows


def make_counter(model_file: Path):
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(model_file))
    return lambda text: len(processor.encode(text))


def build_chunks(
    pages: list[dict], documents: dict[str, dict], variant: str, count
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in pages:
        doc = documents[page["doc_name"]]
        content = PageContent(
            text=page["text"],
            body=page["body"],
            tables=json.loads(page["tables"]),
            title=page["title"],
        )
        header = header_for(doc["company"], doc["doc_name"], page["page_index"])
        for kind, text in chunk_page(content, header, variant, count):
            text = normalize_text(text) if kind == "text" else text.strip()
            chunk_id = hash_id(text)
            if chunk_id in seen:  # same text twice (repeated legal page): keep the first
                continue
            seen.add(chunk_id)
            chunks.append(
                {
                    "doc_id": chunk_id,
                    "text": text,
                    "doc_name": doc["doc_name"],
                    "page": page["page_index"],
                    "company": doc["company"],
                    "url": doc["doc_link"],
                    "kind": kind,
                    "n_tokens": count(text),
                    "printed_page": page["printed_page"],
                }
            )
    return chunks


def log_stats(variant: str, chunks: list[dict]) -> dict[str, Any]:
    sizes = sorted(c["n_tokens"] for c in chunks)
    stats = {
        "chunks": len(chunks),
        "table_chunks": sum(c["kind"] == "table" for c in chunks),
        "tokens_median": sizes[len(sizes) // 2],
        "tokens_max": sizes[-1],
        "over_512_tokens": sum(n > 512 for n in sizes),
    }
    log.info("%s: %s", variant, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--limit-docs", type=int, help="process only the first N documents")
    parser.add_argument("--results-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--skip-extract", action="store_true", help="reuse pages.parquet")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--"]:  # poe forwards the separator
        argv = argv[1:]
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    folder = args.data_dir / "processed" / "financebench"
    docs = {d["doc_name"]: d for d in pq.read_table(folder / "documents.parquet").to_pylist()}
    names = sorted(docs)[: args.limit_docs]
    suffix = "" if args.limit_docs is None else f"_limit{args.limit_docs}"
    pages_path = folder / f"pages{suffix}.parquet"
    if args.skip_extract:
        pages = pq.read_table(pages_path).to_pylist()
    else:
        cache_dir = args.data_dir / "cache" / "pages"
        pages = extract_all(
            args.data_dir / "raw" / "financebench_pdfs", names, cache_dir, args.workers
        )
        pq.write_table(pa.Table.from_pylist(pages, schema=PAGE_SCHEMA), pages_path)
        log.info("wrote %s (%d pages)", pages_path.as_posix(), len(pages))

    count = make_counter(SPM_MODEL)
    summary = {}
    for variant in VARIANTS:
        chunks = build_chunks(pages, docs, variant, count)
        out = folder / f"{variant}{suffix}" / "corpus.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(chunks, schema=CORPUS_SCHEMA), out)
        log.info("wrote %s", out.as_posix())
        summary[variant] = log_stats(variant, chunks)
    if args.limit_docs is None:  # the numbers quoted in docs come from this file
        stats_path = args.results_dir / "chunking_stats.json"
        stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

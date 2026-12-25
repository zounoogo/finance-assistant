"""Download the FinanceBench PDFs: the `doc_link` first, then the official GitHub copy.

A file is accepted only if it starts with `%PDF-` and, when the server announces a length, has
exactly that size. Downloads go to a `.part` file and are renamed at the end, so an interrupted run
leaves no truncated PDF and a re-run skips the files already there (resume).
"""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

# Official copy of the PDFs, pinned to a commit (checked on 2026-12-15).
GITHUB_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
GITHUB_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/{commit}/pdfs/{name}.pdf"
USER_AGENT = "Mozilla/5.0 (compatible; finance-assistant-research/0.2)"
MIN_PDF_BYTES = 1024


@dataclass(frozen=True)
class PdfRecord:
    doc_name: str
    source: str  # "doc_link" | "github"
    url: str
    bytes: int
    sha256: str


class DownloadError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_valid_pdf(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < MIN_PDF_BYTES:
        return False
    with path.open("rb") as handle:
        return handle.read(5) == b"%PDF-"


def _download(client: httpx.Client, url: str, dest: Path) -> None:
    part = dest.with_suffix(".part")
    try:
        with client.stream("GET", url) as response:
            if response.status_code != 200:
                raise DownloadError(f"HTTP {response.status_code}")
            # With a content-encoding (gzip) the announced length is the compressed size.
            compressed = response.headers.get("content-encoding", "identity") != "identity"
            announced = None if compressed else response.headers.get("content-length")
            with part.open("wb") as handle:
                for block in response.iter_bytes(1 << 16):
                    handle.write(block)
        if announced is not None and part.stat().st_size != int(announced):
            raise DownloadError(f"size {part.stat().st_size} != content-length {announced}")
        if not is_valid_pdf(part):
            raise DownloadError("not a PDF (bad header or too small)")
        part.replace(dest)
    except httpx.HTTPError as exc:
        raise DownloadError(repr(exc)[:150]) from exc
    finally:
        part.unlink(missing_ok=True)


def fetch_pdf(
    client: httpx.Client, doc_name: str, doc_link: str, folder: Path, commit: str = GITHUB_COMMIT
) -> tuple[PdfRecord, list[str]]:
    """Return the record and the list of failures met on the way (for the manifest)."""
    dest = folder / f"{doc_name}.pdf"
    sidecar = dest.with_suffix(".pdf.json")  # where the file came from, kept for resumed runs
    if is_valid_pdf(dest):  # resume: keep the file
        info = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        record = PdfRecord(
            doc_name,
            info.get("source", "unknown"),
            info.get("url", ""),
            dest.stat().st_size,
            sha256_file(dest),
        )
        return record, info.get("failures", [])
    folder.mkdir(parents=True, exist_ok=True)
    candidates = [
        ("doc_link", doc_link),
        ("github", GITHUB_URL.format(commit=commit, name=doc_name)),
    ]
    failures: list[str] = []
    for source, url in candidates:
        try:
            _download(client, url, dest)
        except DownloadError as exc:
            failures.append(f"{source}: {exc}")
            log.warning("%s via %s failed: %s", doc_name, source, exc)
            continue
        info = {"source": source, "url": url, "failures": failures}
        sidecar.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8", newline="\n")
        record = PdfRecord(doc_name, source, url, dest.stat().st_size, sha256_file(dest))
        return record, failures
    raise DownloadError(f"{doc_name}: every source failed: {failures}")


def make_client(timeout_s: float = 60.0) -> httpx.Client:
    return httpx.Client(
        follow_redirects=True, timeout=timeout_s, headers={"User-Agent": USER_AGENT}
    )


def record_dict(record: PdfRecord) -> dict:
    return asdict(record)

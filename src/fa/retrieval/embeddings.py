"""Encode a corpus in chunks saved as float32 `.npy`, so that an interrupted run resumes."""

import hashlib
import json
import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

CHUNK_SIZE = 1024


def _fingerprint(texts: list[str], model_id: str, chunk_size: int) -> str:
    digest = hashlib.sha256(f"{model_id}|{chunk_size}|{len(texts)}".encode())
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _save_atomically(path: Path, array: np.ndarray) -> None:
    partial = path.with_suffix(".part.npy")
    np.save(partial, array)
    partial.replace(path)


def encode_corpus(
    texts: list[str],
    encode: Callable[[list[str]], np.ndarray],
    cache_dir: Path,
    model_id: str,
    chunk_size: int = CHUNK_SIZE,
) -> np.ndarray:
    """Embeddings of `texts`, reusing finished chunks of an identical earlier run."""
    meta = cache_dir / "meta.json"
    fingerprint = _fingerprint(texts, model_id, chunk_size)
    if meta.is_file() and json.loads(meta.read_text(encoding="utf-8")) != fingerprint:
        shutil.rmtree(cache_dir)  # other texts or model: the chunks are stale
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(fingerprint), encoding="utf-8")

    chunks, started, encoded = [], time.perf_counter(), 0
    for number, offset in enumerate(range(0, len(texts), chunk_size)):
        path = cache_dir / f"chunk_{number:05d}.npy"
        if not path.is_file():
            batch = texts[offset : offset + chunk_size]
            _save_atomically(path, encode(batch).astype(np.float32))
            encoded += len(batch)
            done = offset + len(batch)
            rate = encoded / (time.perf_counter() - started)
            log.info(
                "%d/%d passages, %.1f/s, about %.0f s left",
                done,
                len(texts),
                rate,
                (len(texts) - done) / rate,
            )
        chunks.append(np.load(path))
    return np.concatenate(chunks)

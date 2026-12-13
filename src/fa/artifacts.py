"""Artifact lock, download and sha256 verification.

``artifacts.lock.json``::

    {"version": "0.1.0", "files": [{"name", "path", "url", "sha256", "size"}, ...]}

``path`` is relative to the artifacts directory. A download is written to ``<path>.part``, hashed
while streaming, and only renamed into place when size and sha256 both match: a corrupted or
truncated file never ends up where the API would load it.

CLI::

    python -m fa.artifacts download [--lock artifacts.lock.json] [--dest artifacts]
    python -m fa.artifacts verify   [--lock artifacts.lock.json] [--dest artifacts]
"""

import argparse
import hashlib
import logging
import os
import sys
from pathlib import Path, PurePosixPath

import httpx
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

_CHUNK = 1024 * 1024


class ArtifactIntegrityError(RuntimeError):
    """A file is missing, or its size or sha256 differs from the lock."""


class ArtifactFile(BaseModel):
    name: str
    path: str
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def _relative_posix_path(cls, value: str) -> str:
        parts = PurePosixPath(value).parts
        if not parts or value.startswith("/") or "\\" in value or ".." in parts or ":" in value:
            raise ValueError(
                f"artifact path must be relative, POSIX style, without '..': {value!r}"
            )
        return value


class ArtifactLock(BaseModel):
    version: str | None = None
    files: list[ArtifactFile] = Field(default_factory=list)


def load_lock(path: Path) -> ArtifactLock:
    return ArtifactLock.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_lock(lock: ArtifactLock, path: Path) -> None:
    Path(path).write_text(lock.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _check(item: ArtifactFile, target: Path) -> None:
    if not target.is_file():
        raise ArtifactIntegrityError(f"{item.name}: missing file {target}")
    size = target.stat().st_size
    if size != item.size:
        raise ArtifactIntegrityError(f"{item.name}: size {size} != expected {item.size}")
    actual = sha256_file(target)
    if actual != item.sha256:
        raise ArtifactIntegrityError(f"{item.name}: sha256 {actual} != expected {item.sha256}")


def verify(lock: ArtifactLock, dest: Path) -> None:
    """Raise ArtifactIntegrityError on the first missing or corrupted file."""
    for item in lock.files:
        _check(item, Path(dest) / item.path)
        logger.info("verified %s", item.name)


def _is_valid(item: ArtifactFile, target: Path) -> bool:
    try:
        _check(item, target)
    except ArtifactIntegrityError:
        return False
    return True


def _fetch(item: ArtifactFile, target: Path, client: httpx.Client) -> None:
    part = target.with_name(target.name + ".part")
    digest, size = hashlib.sha256(), 0
    try:
        with client.stream("GET", item.url) as response, part.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_bytes(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != item.size or digest.hexdigest() != item.sha256:
            raise ArtifactIntegrityError(
                f"{item.name}: downloaded {size} bytes with sha256 {digest.hexdigest()}, "
                f"expected {item.size} bytes with sha256 {item.sha256} ({item.url})"
            )
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def download(
    lock: ArtifactLock, dest: Path, client: httpx.Client | None = None, timeout_s: float = 120.0
) -> list[str]:
    """Download every locked file that is missing or invalid. Returns the names downloaded."""
    own_client = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=timeout_s)
    fetched: list[str] = []
    try:
        for item in lock.files:
            target = Path(dest) / item.path
            if _is_valid(item, target):
                logger.info("up to date %s", item.name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            logger.info("downloading %s (%d bytes)", item.name, item.size)
            _fetch(item, target, client)
            fetched.append(item.name)
    finally:
        if own_client:
            client.close()
    return fetched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fa.artifacts", description=__doc__)
    parser.add_argument("command", choices=["download", "verify"])
    parser.add_argument("--lock", type=Path, default=Path("artifacts.lock.json"))
    parser.add_argument("--dest", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    lock = load_lock(args.lock)
    if not lock.files:
        logger.warning("%s lists no artifacts: nothing to %s", args.lock, args.command)
        return 0
    try:
        if args.command == "download":
            download(lock, args.dest)
        verify(lock, args.dest)
    except (ArtifactIntegrityError, httpx.HTTPError) as exc:
        logger.error("%s failed: %s", args.command, exc)
        return 1
    logger.info("%d artifacts OK in %s (version %s)", len(lock.files), args.dest, lock.version)
    return 0


if __name__ == "__main__":
    sys.exit(main())

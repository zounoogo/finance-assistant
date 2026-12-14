"""Artifact download and verification against a real HTTP server on 127.0.0.1 (no network)."""

import functools
import hashlib
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from fa.artifacts import (
    ArtifactFile,
    ArtifactIntegrityError,
    ArtifactLock,
    download,
    load_lock,
    main,
    save_lock,
    verify,
)

CONTENT = {"fiqa/bm25.bin": b"bm25 index \x00\x01" * 1000, "model/tokenizer.json": "{é}".encode()}


class _Handler(http.server.SimpleHTTPRequestHandler):
    """Serves files; /redirect/<path> answers 302 like GitHub Releases does."""

    def do_GET(self) -> None:
        if self.path.startswith("/redirect/"):
            self.send_response(302)
            self.send_header("Location", self.path.removeprefix("/redirect"))
            self.end_headers()
            return
        super().do_GET()

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server(tmp_path: Path) -> Iterator[str]:
    root = tmp_path / "remote"
    for rel, data in CONTENT.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    handler = functools.partial(_Handler, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _entry(base_url: str, rel: str, data: bytes | None = None, prefix: str = "") -> ArtifactFile:
    data = CONTENT[rel] if data is None else data
    return ArtifactFile(
        name=rel,
        path=rel,
        url=f"{base_url}{prefix}/{rel}",
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
    )


def _lock(base_url: str, prefix: str = "") -> ArtifactLock:
    return ArtifactLock(version="t1", files=[_entry(base_url, r, prefix=prefix) for r in CONTENT])


def test_download_with_correct_hash(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "artifacts"
    assert download(_lock(server), dest) == list(CONTENT)
    for rel, data in CONTENT.items():
        assert (dest / rel).read_bytes() == data
    verify(_lock(server), dest)
    assert not list(dest.rglob("*.part"))


def test_download_follows_redirects(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "artifacts"
    download(_lock(server, prefix="/redirect"), dest)
    verify(_lock(server), dest)


def test_second_download_skips_valid_files(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "artifacts"
    download(_lock(server), dest)
    assert download(_lock(server), dest) == []


def test_wrong_hash_fails_loudly_and_leaves_nothing(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "artifacts"
    rel = "fiqa/bm25.bin"
    bad = _entry(server, rel).model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ArtifactIntegrityError, match="expected .* sha256 0000"):
        download(ArtifactLock(version="t1", files=[bad]), dest)
    assert not (dest / rel).exists()
    assert not list(dest.rglob("*.part"))


def test_wrong_size_fails(server: str, tmp_path: Path) -> None:
    rel = "fiqa/bm25.bin"
    bad = _entry(server, rel).model_copy(update={"size": 1})
    with pytest.raises(ArtifactIntegrityError):
        download(ArtifactLock(files=[bad]), tmp_path / "artifacts")


def test_corrupted_local_file_is_redownloaded(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "artifacts"
    download(_lock(server), dest)
    target = dest / "fiqa/bm25.bin"
    target.write_bytes(b"corrupted")
    with pytest.raises(ArtifactIntegrityError, match="size"):
        verify(_lock(server), dest)
    assert download(_lock(server), dest) == ["fiqa/bm25.bin"]
    verify(_lock(server), dest)


def test_verify_detects_same_size_tampering(server: str, tmp_path: Path) -> None:
    dest = tmp_path / "artifacts"
    download(_lock(server), dest)
    target = dest / "fiqa/bm25.bin"
    data = bytearray(target.read_bytes())
    data[0] ^= 0xFF
    target.write_bytes(bytes(data))
    with pytest.raises(ArtifactIntegrityError, match="sha256"):
        verify(_lock(server), dest)


def test_verify_missing_file(tmp_path: Path) -> None:
    lock = ArtifactLock(files=[_entry("http://unused", "fiqa/bm25.bin")])
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        verify(lock, tmp_path)


def test_http_404_raises(server: str, tmp_path: Path) -> None:
    import httpx

    missing = _entry(server, "fiqa/bm25.bin").model_copy(update={"url": f"{server}/nope"})
    with pytest.raises(httpx.HTTPStatusError):
        download(ArtifactLock(files=[missing]), tmp_path / "artifacts")


@pytest.mark.parametrize("path", ["../escape.bin", "/abs.bin", "C:/abs.bin", "a\\b.bin", ""])
def test_lock_rejects_unsafe_paths(path: str) -> None:
    with pytest.raises(ValueError):
        ArtifactFile(name="x", path=path, url="http://x", sha256="a" * 64, size=1)


def test_lock_round_trip(tmp_path: Path) -> None:
    lock = _lock("http://example.invalid")
    save_lock(lock, tmp_path / "lock.json")
    assert load_lock(tmp_path / "lock.json") == lock
    assert b"\r\n" not in (tmp_path / "lock.json").read_bytes()


def test_repo_lock_lists_the_served_files() -> None:
    lock = load_lock(Path(__file__).parents[1] / "artifacts.lock.json")
    paths = {f.path for f in lock.files}
    assert {"encoder/model.onnx", "fiqa/dense.faiss", "sujet/passages.sqlite"} <= paths


def test_cli(server: str, tmp_path: Path) -> None:
    lock_path, dest = tmp_path / "lock.json", tmp_path / "artifacts"
    save_lock(_lock(server), lock_path)
    assert main(["verify", "--lock", str(lock_path), "--dest", str(dest)]) == 1
    assert main(["download", "--lock", str(lock_path), "--dest", str(dest)]) == 0
    assert main(["verify", "--lock", str(lock_path), "--dest", str(dest)]) == 0
    save_lock(ArtifactLock(), lock_path)
    assert main(["download", "--lock", str(lock_path), "--dest", str(dest)]) == 0

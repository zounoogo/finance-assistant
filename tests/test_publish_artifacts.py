import hashlib
from pathlib import Path

import pytest

from fa.artifacts import load_lock, verify
from pipelines.publish_artifacts import build_lock, gh_command, main, shell_join, stage_assets

REPO = "someone/finance-assistant"


@pytest.fixture
def artifacts_dir(tmp_path: Path) -> Path:
    root = tmp_path / "artifacts"
    for rel, data in {
        "fiqa/bm25.index": b"fiqa",
        "sujet/bm25.index": b"sujet",
        "models/e5/model.onnx": b"onnx",
        "_release/old__leftover": b"ignored",
        "fiqa/partial.bin.part": b"ignored",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def test_build_lock(artifacts_dir: Path) -> None:
    lock = build_lock(artifacts_dir, "0.1.0", REPO)
    assert [f.path for f in lock.files] == [
        "fiqa/bm25.index",
        "models/e5/model.onnx",
        "sujet/bm25.index",
    ]
    fiqa = lock.files[0]
    assert fiqa.sha256 == hashlib.sha256(b"fiqa").hexdigest()
    assert fiqa.size == 4
    assert fiqa.url == (
        "https://github.com/someone/finance-assistant/releases/download/"
        "artifacts-v0.1.0/fiqa__bm25.index"
    )
    verify(lock, artifacts_dir)


def test_staging_uses_flat_unique_names(artifacts_dir: Path) -> None:
    lock = build_lock(artifacts_dir, "0.1.0", REPO)
    staging = stage_assets(lock, artifacts_dir)
    assert sorted(p.name for p in staging.iterdir()) == [
        "fiqa__bm25.index",
        "models__e5__model.onnx",
        "sujet__bm25.index",
    ]
    assert (staging / "sujet__bm25.index").read_bytes() == b"sujet"


def test_gh_command_is_printed_not_run(
    artifacts_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock_path = tmp_path / "artifacts.lock.json"
    argv = ["--version", "0.1.0", "--repo", REPO, "--artifacts-dir", str(artifacts_dir)]
    assert main([*argv, "--lock", str(lock_path)]) == 0
    out = capsys.readouterr().out
    assert "NOT RUN" in out
    assert "gh release create artifacts-v0.1.0" in out
    assert '--title "Artifacts 0.1.0"' in out
    assert len(load_lock(lock_path).files) == 3


def test_gh_command_lists_every_asset(artifacts_dir: Path) -> None:
    lock = build_lock(artifacts_dir, "0.1.0", REPO)
    command = gh_command(lock, artifacts_dir / "_release", REPO)
    assert command[:4] == ["gh", "release", "create", "artifacts-v0.1.0"]
    assert sum(a.endswith(("bm25.index", "model.onnx")) for a in command) == 3
    assert shell_join(["a", "b c"]) == 'a "b c"'


def test_empty_artifacts_dir_fails(tmp_path: Path) -> None:
    (tmp_path / "artifacts").mkdir()
    argv = ["--version", "0.1.0", "--repo", REPO, "--artifacts-dir", str(tmp_path / "artifacts")]
    assert main([*argv, "--lock", str(tmp_path / "lock.json")]) == 1

"""Prepare a GitHub Release of the artifacts: hash files, update the lock, print the gh command.

Every file under the artifacts directory (except the staging folder and *.part leftovers) becomes
one release asset. GitHub names an asset after its file name only, so ``fiqa/bm25.index`` and
``sujet/bm25.index`` would collide: each file is staged under a flat name (``fiqa__bm25.index``)
in ``<artifacts>/_release/`` (hard link when possible, else copy).

This script NEVER runs ``gh``: it prints the command to run after a human check.

    uv run python pipelines/publish_artifacts.py --version 0.1.0 --repo OWNER/finance-assistant
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

from fa.artifacts import ArtifactFile, ArtifactLock, save_lock, sha256_file

STAGING_DIRNAME = "_release"


def release_tag(version: str) -> str:
    return f"artifacts-v{version}"


def asset_name(relative_path: str) -> str:
    return relative_path.replace("/", "__")


def collect_files(artifacts_dir: Path) -> list[Path]:
    files = [
        p
        for p in artifacts_dir.rglob("*")
        if p.is_file()
        and STAGING_DIRNAME not in p.relative_to(artifacts_dir).parts
        and not p.name.endswith(".part")
    ]
    return sorted(files, key=lambda p: p.relative_to(artifacts_dir).as_posix())


def build_lock(artifacts_dir: Path, version: str, repo: str) -> ArtifactLock:
    base_url = f"https://github.com/{repo}/releases/download/{release_tag(version)}"
    entries = []
    for path in collect_files(artifacts_dir):
        relative = path.relative_to(artifacts_dir).as_posix()
        entries.append(
            ArtifactFile(
                name=relative,
                path=relative,
                url=f"{base_url}/{asset_name(relative)}",
                sha256=sha256_file(path),
                size=path.stat().st_size,
            )
        )
    names = [asset_name(e.path) for e in entries]
    if len(names) != len(set(names)):
        raise ValueError("two artifacts map to the same flat asset name")
    return ArtifactLock(version=version, files=entries)


def stage_assets(lock: ArtifactLock, artifacts_dir: Path) -> Path:
    staging = artifacts_dir / STAGING_DIRNAME
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for item in lock.files:
        source, target = artifacts_dir / item.path, staging / asset_name(item.path)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    return staging


def gh_command(lock: ArtifactLock, staging: Path, repo: str) -> list[str]:
    assert lock.version is not None
    tag = release_tag(lock.version)
    assets = [(staging / asset_name(item.path)).as_posix() for item in lock.files]
    return [
        "gh", "release", "create", tag, *assets,
        "--repo", repo,
        "--title", f"Artifacts {lock.version}",
        "--notes", f"Prebuilt artifacts {lock.version}. See artifacts.lock.json for sha256.",
    ]  # fmt: skip


def shell_join(args: list[str]) -> str:
    """Join for copy-paste: double quotes work the same in PowerShell and bash here."""
    return " ".join(f'"{a}"' if " " in a else a for a in args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="artifacts version, e.g. 0.1.0")
    parser.add_argument("--repo", required=True, help="GitHub repository OWNER/NAME")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/serve"))
    parser.add_argument("--lock", type=Path, default=Path("artifacts.lock.json"))
    args = parser.parse_args(argv)

    lock = build_lock(args.artifacts_dir, args.version, args.repo)
    if not lock.files:
        print(f"No files under {args.artifacts_dir}: nothing to publish.", file=sys.stderr)
        return 1
    staging = stage_assets(lock, args.artifacts_dir)
    save_lock(lock, args.lock)

    total_mb = sum(f.size for f in lock.files) / 1e6
    print(
        f"Updated {args.lock}: {len(lock.files)} files, {total_mb:.1f} MB, version {lock.version}"
    )
    for item in lock.files:
        print(f"  {item.sha256[:12]}  {item.size:>12}  {item.path}")
    print("\nNOT RUN. After checking, publish with:\n")
    print(shell_join(gh_command(lock, staging, args.repo)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

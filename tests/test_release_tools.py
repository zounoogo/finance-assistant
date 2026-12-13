from pathlib import Path

import httpx
import pytest

from pipelines import gate, release_notes
from pipelines.wait_for_deploy import wait_for_sha

CHANGELOG = """# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-20
### Added
- Search API.

## [0.0.1] - 2026-12-01
- Skeleton.
"""

README = """# finance-assistant
<!-- RESULTS:START -->
| profile | nDCG@10 |
|---|---|
| demo | 0.5 |
<!-- RESULTS:END -->
"""


# --- release notes ---------------------------------------------------------------------------


def test_changelog_section_stops_at_next_version() -> None:
    assert release_notes.changelog_section(CHANGELOG, "0.1.0") == "### Added\n- Search API."


def test_missing_or_empty_section_fails() -> None:
    with pytest.raises(ValueError, match="0.2.0"):
        release_notes.changelog_section(CHANGELOG, "0.2.0")
    with pytest.raises(ValueError, match="Unreleased"):
        release_notes.changelog_section(CHANGELOG, "Unreleased")


def test_notes_include_results_table() -> None:
    notes = release_notes.build_notes(CHANGELOG, README, "0.1.0")
    assert notes.startswith("### Added")
    assert "## Results\n\n| profile | nDCG@10 |" in notes


def test_notes_without_table() -> None:
    assert "## Results" not in release_notes.build_notes(CHANGELOG, "# no table", "0.1.0")


# --- gate --------------------------------------------------------------------------------------


def test_gate_skips_without_baseline(tmp_path: Path) -> None:
    assert gate.main(["--baseline", str(tmp_path / "missing.json")]) == 0


def test_gate_fails_if_baseline_exists_but_not_implemented(tmp_path: Path) -> None:
    (tmp_path / "baseline.json").write_text("{}", encoding="utf-8")
    assert gate.main(["--baseline", str(tmp_path / "baseline.json")]) == 1


# --- wait for deploy ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _client(responses: list) -> httpx.Client:
    items = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        item = next(items)
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.Client(base_url="http://render.test", transport=httpx.MockTransport(handler))


def _version(sha: str) -> httpx.Response:
    return httpx.Response(200, json={"git_sha": sha, "profile": "demo", "artifacts": {}})


def test_waits_through_errors_until_new_sha() -> None:
    clock = FakeClock()
    responses = [
        httpx.ConnectError("asleep"),
        httpx.Response(502, text="bad gateway"),
        _version("old"),
        _version("new"),
    ]
    assert wait_for_sha(_client(responses), "new", 20, 900, clock, clock.sleep)
    assert clock.now == 60


def test_times_out_if_sha_never_changes() -> None:
    clock = FakeClock()
    responses = [_version("old")] * 100
    assert not wait_for_sha(_client(responses), "new", 20, 100, clock, clock.sleep)
    assert clock.now <= 100

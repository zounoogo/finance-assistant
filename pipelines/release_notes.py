"""Build GitHub Release notes: the CHANGELOG section of a version + the README results table.

python pipelines/release_notes.py --version 0.1.0 > notes.md
"""

import argparse
import re
import sys
from pathlib import Path

RESULT_BLOCKS = {  # README marker -> heading in the release notes
    "RESULTS": "Results",
    "P2-RETRIEVAL": "Retrieval on the RAG corpora",
    "P2-GENERATION": "Generation",
}


def changelog_section(changelog: str, version: str) -> str:
    """Text under '## [version]' up to the next '## [' heading."""
    pattern = rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)"
    match = re.search(pattern, changelog, flags=re.MULTILINE | re.DOTALL)
    if not match or not match.group(1).strip():
        raise ValueError(f"no non-empty '## [{version}]' section in CHANGELOG.md")
    return match.group(1).strip()


def results_table(readme: str, block: str = "RESULTS") -> str | None:
    marker = f"<!-- {block}:START -->"
    start, end = readme.find(marker), readme.find(f"<!-- {block}:END -->")
    if start == -1 or end == -1 or end < start:
        return None
    table = readme[start + len(marker) : end].strip()
    return table or None


def build_notes(changelog: str, readme: str, version: str) -> str:
    notes = changelog_section(changelog, version)
    for block, heading in RESULT_BLOCKS.items():
        if table := results_table(readme, block):
            notes += f"\n\n## {heading}\n\n{table}"
    return notes + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="version without the leading v")
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args(argv)
    try:
        notes = build_notes(
            args.changelog.read_text(encoding="utf-8"),
            args.readme.read_text(encoding="utf-8"),
            args.version,
        )
    except (OSError, ValueError) as exc:
        print(f"release notes: {exc}", file=sys.stderr)
        return 1
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())

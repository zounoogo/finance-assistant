"""Build the README results table from `eval/results/*.json`, and nothing else.

Only full test-split runs appear: validation runs, `--limit` samples and other JSON files are
skipped.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"
NO_RESULTS = "_No results yet._"
HEADERS = [
    "Corpus",
    "Profile",
    "Run",
    "Mode",
    "Model",
    "nDCG@10",
    "Recall@10",
    "Recall@100",
    "MRR@10",
    "p50 (ms)",
    "p95 (ms)",
    "Peak RAM (MiB)",
]
TEXT_COLUMNS = 5


def load_results(results_dir: Path) -> list[dict[str, Any]]:
    results = []
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            isinstance(data, dict)
            and {"run_name", "profile", "corpus", "split", "metrics"} <= data.keys()
        ):
            if data.get("suite") == "p2":  # P2 results have their own tables (report_p2.py)
                continue
            if data["split"] == "test" and data.get("limit") is None:
                results.append(data)
    return sorted(results, key=lambda r: (r["corpus"], r["profile"], r["run_name"]))


def _row(result: dict[str, Any]) -> list[str]:
    metrics, latency = result["metrics"], result["latency"]
    return [
        result["corpus"],
        result["profile"],
        result["run_name"],
        result["mode"],
        result["model"] or "-",
        *(f"{metrics[m]:.4f}" for m in ("ndcg@10", "recall@10", "recall@100", "mrr@10")),
        f"{latency['p50_ms']:.1f}",
        f"{latency['p95_ms']:.1f}",
        f"{result['peak_rss_mib']:.0f}",
    ]


def render_table(results: Sequence[dict[str, Any]]) -> str:
    if not results:
        return NO_RESULTS
    align = [":---"] * TEXT_COLUMNS + ["---:"] * (len(HEADERS) - TEXT_COLUMNS)
    rows = [HEADERS, align, *(_row(r) for r in results)]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in rows)


def update_readme(readme: str, table: str) -> str:
    start, end = readme.find(START), readme.find(END)
    if start < 0 or end < start:
        raise ValueError(f"README must contain {START} followed by {END}")
    return f"{readme[: start + len(START)]}\n{table}\n{readme[end:]}"

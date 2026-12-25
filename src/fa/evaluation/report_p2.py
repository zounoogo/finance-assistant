"""README tables of the P2 retrieval runs (`eval/results/p2__*.json`), and nothing else.

Dev (or Sujet validation) runs only appear in the retrieval blocks; samples (`--limit`) never do.
Every cell is read from the JSON files.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

START = "<!-- P2-RETRIEVAL:START -->"
END = "<!-- P2-RETRIEVAL:END -->"
NO_RESULTS = "_No P2 retrieval results yet._"
MODE_ORDER = {"bm25": 0, "dense": 1, "hybrid": 2}
PROFILE_ORDER = {"local": 0, "demo": 1}
PAGE_COLUMNS = [
    "page_hit@1",
    "page_hit@5",
    "page_hit@10",
    "page_recall@5",
    "doc_hit@5",
    "doc_hit@10",
]
RANK_COLUMNS = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]


def load_p2_results(
    results_dir: Path, splits: Sequence[str] = ("dev", "val")
) -> list[dict[str, Any]]:
    results = []
    for path in sorted(results_dir.glob("p2__*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("suite") == "p2" and data["split"] in splits and data.get("limit") is None:
            results.append(data)
    return results


def _reranker_label(result: dict[str, Any]) -> str:
    reranker = result.get("reranker")
    if not reranker:
        return "-"
    return f"{reranker['name']} (n={reranker['top_n_in']})"


def _sort_key(result: dict[str, Any]) -> tuple:
    return (
        result["corpus"],
        result.get("variant") or "",
        result["scope"],
        _reranker_label(result),
        MODE_ORDER.get(result["mode"], 9),
        PROFILE_ORDER.get(result.get("profile", "local"), 9),
    )


def _table(headers: list[str], rows: list[list[str]], text_columns: int) -> str:
    align = [":---"] * text_columns + ["---:"] * (len(headers) - text_columns)
    return "\n".join("| " + " | ".join(r) + " |" for r in [headers, align, *rows])


def render_page_table(results: Sequence[dict[str, Any]]) -> str:
    rows = [
        [
            r["variant"],
            r["scope"],
            r["mode"],
            r.get("profile", "local"),
            _reranker_label(r),
            *(f"{r['metrics'][c]:.3f}" for c in PAGE_COLUMNS),
            f"{r['latency']['p50_ms']:.0f}",
        ]
        for r in sorted(results, key=_sort_key)
    ]
    columns = [*map(_display, PAGE_COLUMNS), "p50 (ms)"]
    return _table(["Chunking", "Scope", "Mode", "Profile", "Reranker", *columns], rows, 5)


def render_ranking_table(results: Sequence[dict[str, Any]]) -> str:
    rows = [
        [
            r["corpus"],
            r["split"],
            r["mode"],
            r.get("profile", "local"),
            _reranker_label(r),
            *(f"{r['metrics'][c]:.4f}" for c in RANK_COLUMNS),
            f"{r['latency']['p50_ms']:.0f}",
        ]
        for r in sorted(results, key=_sort_key)
    ]
    headers = [
        "Corpus",
        "Split",
        "Mode",
        "Profile",
        "Reranker",
        "nDCG@10",
        "Recall@10",
        "Recall@100",
        "MRR@10",
    ]
    return _table([*headers, "p50 (ms)"], rows, 5)


def _display(column: str) -> str:
    return (
        column.replace("page_hit", "PageHit")
        .replace("page_recall", "PageRecall")
        .replace("doc_hit", "DocHit")
    )


def render_p2_retrieval(results: Sequence[dict[str, Any]]) -> str:
    """One table for FinanceBench (page metrics) and one for Qonto and Sujet (ranking metrics)."""
    pages = [r for r in results if r["corpus"] == "financebench"]
    ranking = [r for r in results if r["corpus"] != "financebench"]
    if not pages and not ranking:
        return NO_RESULTS
    parts = []
    if pages:
        n = pages[0]["n_queries"]
        parts.append(f"**FinanceBench, dev ({n} questions)**\n\n{render_page_table(pages)}")
    if ranking:
        parts.append(
            f"**Qonto (dev) and Sujet-FR (validation)**\n\n{render_ranking_table(ranking)}"
        )
    return "\n\n".join(parts)


def update_block(readme: str, table: str) -> str:
    start, end = readme.find(START), readme.find(END)
    if start < 0 or end < start:
        raise ValueError(f"README must contain {START} followed by {END}")
    return f"{readme[: start + len(START)]}\n{table}\n{readme[end:]}"


def has_block(readme: str) -> bool:
    return START in readme and END in readme


GENERATION_START = "<!-- P2-GENERATION:START -->"
GENERATION_END = "<!-- P2-GENERATION:END -->"
NO_GENERATION = "_No generation results yet._"
CONFIG_ORDER = ("closed_book", "dense", "hybrid", "hybrid_rerank", "best", "demo", "oracle")
GENERATION_COLUMNS = {  # key in the JSON -> header
    "accuracy": "Accuracy",
    "correct_refusal_rate": "Correct refusals",
    "unjustified_refusal_rate": "Unjustified refusals",
    "grounded_rate": "Grounded numbers",
    "page_hit": "PageHit",
}


def load_rag_results(results_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(results_dir.glob("rag__*.json"))
    ]


def _cell(value: float | None, form: str = ".3f") -> str:
    return "-" if value is None else format(value, form)


def _generation_row(result: dict[str, Any]) -> list[str]:
    scores = result["overall"]
    return [
        result["config"],
        str(scores["n"]),
        *(_cell(scores[key]) for key in GENERATION_COLUMNS),
        _cell(scores["latency_p50_ms"], ".0f"),
        _cell(scores["input_tokens_mean"], ".0f"),
        str(result["calls"]["generation"] + result["calls"]["judge"]),
    ]


def render_p2_generation(results: Sequence[dict[str, Any]]) -> str:
    """One table per split, with the generator and the judge that produced it."""
    parts = []
    headers = ["Config", "n", *GENERATION_COLUMNS.values(), "p50 (ms)", "Input tokens", "Calls"]
    for split in ("dev", "test"):
        rows = [r for r in results if r["split"] == split]
        if not rows:
            continue
        rows.sort(key=lambda r: CONFIG_ORDER.index(r["config"]))
        models = f"generator `{rows[0]['generator']}`, judge `{rows[0]['judge']}`"
        table = _table(headers, [_generation_row(r) for r in rows], 1)
        parts.append(f"**Generation, {split}** ({models})\n\n{table}")
    return "\n\n".join(parts) if parts else NO_GENERATION


def update_generation_block(readme: str, table: str) -> str:
    start, end = readme.find(GENERATION_START), readme.find(GENERATION_END)
    if start < 0 or end < start:
        raise ValueError(f"README must contain {GENERATION_START} followed by {GENERATION_END}")
    return f"{readme[: start + len(GENERATION_START)]}\n{table}\n{readme[end:]}"

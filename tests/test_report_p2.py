import json
from pathlib import Path

import pytest

from fa.evaluation import report_p2
from fa.evaluation.p2_runner import Timing, build_result, result_path, run_page_eval, write_result
from fa.evaluation.report import load_results


def _fake_page_search(query, mask):
    return [("c1", 1.0), ("c2", 0.5), ("c3", 0.1)]


PAGE_OF = {"c1": ("A", 9), "c2": ("A", 3), "c3": ("B", 1)}


def _questions():
    evidence = [{"doc_name": "A", "evidence_page_num": 3}]
    return [
        {"financebench_id": "q1", "question": "x", "doc_name": "A", "evidence": evidence},
        {
            "financebench_id": "q2",
            "question": "y",
            "doc_name": "B",
            "evidence": [{"doc_name": "B", "evidence_page_num": 7}],
        },
    ]


def test_run_page_eval_uses_masks_and_times_every_query() -> None:
    seen = []

    def search(query, mask):
        seen.append(mask)
        return _fake_page_search(query, mask)

    metrics, latency = run_page_eval(search, _questions(), PAGE_OF, lambda q: q["doc_name"])
    assert seen == ["A", "B"]  # the mask of each question is passed to the search
    assert metrics["page_hit@1"] == 0.0 and metrics["page_hit@3"] == 0.5
    assert metrics["doc_hit@1"] == 0.5
    assert latency.queries == 2 and latency.p95_ms >= latency.p50_ms >= 0


def _result(**changes):
    base = {
        "run_name": "hybrid",
        "profile": "local",
        "corpus": "financebench",
        "variant": "plain",
        "mode": "hybrid",
        "scope": "full",
        "split": "dev",
        "reranker": None,
        "metrics": {c: 0.5 for c in report_p2.PAGE_COLUMNS},
        "latency": Timing(p50_ms=12.0, p95_ms=30.0, queries=50),
        "n_queries": 50,
        "limit": None,
    }
    return build_result(**{**base, **changes})


def test_result_file_name_and_content(tmp_path: Path) -> None:
    result = _result()
    path = write_result(result, tmp_path)
    assert path.name == "p2__financebench__plain__hybrid__full__dev.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["suite"] == "p2" and data["metrics"]["page_hit@5"] == 0.5
    sample = result_path(_result(limit=20), tmp_path)
    assert sample.name.endswith("__limit20.json")


def test_p2_report_tables_and_filters(tmp_path: Path) -> None:
    write_result(_result(), tmp_path)
    write_result(_result(mode="bm25", run_name="bm25"), tmp_path)
    write_result(_result(limit=20), tmp_path)  # a sample: never in the table
    write_result(_result(split="test"), tmp_path)  # test results are not dev tables
    write_result(
        _result(
            corpus="qonto",
            variant=None,
            scope="-",
            mode="dense",
            run_name="dense",
            metrics={c: 0.25 for c in report_p2.RANK_COLUMNS},
        ),
        tmp_path,
    )
    results = report_p2.load_p2_results(tmp_path)
    assert len(results) == 3
    table = report_p2.render_p2_retrieval(results)
    assert "FinanceBench, dev (50 questions)" in table
    assert table.index("| plain | full | bm25 |") < table.index("| plain | full | hybrid |")
    assert "PageHit@5" in table and "| qonto | dev | dense | local | - | 0.2500 |" in table
    assert report_p2.render_p2_retrieval([]) == report_p2.NO_RESULTS


def test_v01_report_ignores_p2_results(tmp_path: Path) -> None:
    write_result(_result(split="test"), tmp_path)  # would crash the v0.1 table if it were read
    assert load_results(tmp_path) == []


def test_update_block_requires_markers() -> None:
    readme = f"a\n{report_p2.START}\nold\n{report_p2.END}\nb"
    assert "new" in report_p2.update_block(readme, "new") and "old" not in report_p2.update_block(
        readme, "new"
    )
    with pytest.raises(ValueError, match="P2-RETRIEVAL"):
        report_p2.update_block("no markers", "x")


def test_the_generation_table_lists_configs_in_order_and_dashes_the_missing() -> None:
    scores = dict.fromkeys(report_p2.GENERATION_COLUMNS, 0.5)
    scores |= {"n": 4, "latency_p50_ms": 12.0, "input_tokens_mean": 100.0, "page_hit": None}
    results = [
        {"config": name, "split": "dev", "generator": "g", "judge": "j", "overall": scores}
        | {"calls": {"generation": 4, "judge": 3}}
        for name in ("oracle", "closed_book")
    ]
    table = report_p2.render_p2_generation(results)
    assert table.index("closed_book") < table.index("oracle")
    assert "| - |" in table
    assert report_p2.render_p2_generation([]) == report_p2.NO_GENERATION

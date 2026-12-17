import pytest

from fa.evaluation.rag_scores import summarize
from fa.rag.schemas import Citation, Passage, RagResult
from fa.settings import Settings
from pipelines.eval_rag import estimate, gold_url_cited, main, page_hit, report
from pipelines.rag_eval import CONFIG_NAMES, Case, load_config


def row(kind: str, verdict: str | None, refused: bool = False, **extra: object) -> dict:
    base = {
        "kind": kind,
        "corpus": "financebench",
        "verdict": verdict,
        "refused": refused,
        "grounded": True,
        "page_hit": None,
        "gold_url_cited": None,
        "parse_error": False,
        "latency_ms": 10.0,
        "input_tokens": 100,
        "output_tokens": 10,
        "llm_calls": 1,
    }
    return {**base, **extra}


def test_refusals_are_split_between_correct_and_unjustified() -> None:
    rows = [
        row("answerable", "correct"),
        row("answerable", "incorrect", grounded=False),
        row("answerable", "refused"),  # a refusal the pipeline did not flag
        row("answerable", None, refused=True),
        row("off_topic", None, refused=True),
        row("absent_company", "incorrect"),
    ]
    scores = summarize(rows)
    assert scores["accuracy"] == 0.25
    assert scores["unjustified_refusal_rate"] == 0.5
    assert scores["correct_refusal_rate"] == 0.5
    assert scores["refusal_rate"] == 0.5
    assert scores["grounded_rate"] == 0.6667
    assert scores["page_hit"] is None


def test_unjudged_rows_give_no_accuracy() -> None:
    scores = summarize([row("answerable", None, corpus="sujet")])
    assert scores["accuracy"] is None
    assert scores["refusal_rate"] == 0.0


def test_page_hit_and_gold_url_compare_with_the_evidence() -> None:
    passage = Passage(doc_id="g", text="t", doc="A_10K", page=3, url="https://x/faq")
    result = RagResult(
        answer="a",
        refused=False,
        citations=[Citation(n=1, doc=None, page=None, url="https://x/faq", excerpt="t")],
        passages=[passage],
    )
    case = Case("c", "financebench", "answerable", "q", "r", evidence=(("A_10K", 2),))
    assert page_hit(case, result) is True
    assert gold_url_cited(case, result) is None
    qonto = Case("c", "qonto", "answerable", "q", "r", gold_ids=("g",))
    assert gold_url_cited(qonto, result) is True
    assert page_hit(qonto, result) is None


def test_sujet_is_not_judged_and_the_report_counts_calls() -> None:
    cases = [Case("1", "sujet", "answerable", "q", ""), Case("2", "qonto", "answerable", "q", "r")]
    assert estimate(cases) == {"generation": 2, "judge": 1}
    models = {"generator": "g", "judge": "j"}
    summary = report("dense", "dev", [row("answerable", "correct")], models, judge_calls=1)
    assert summary["calls"] == {"generation": 1, "judge": 1}
    assert set(summary["by_corpus"]) == {"financebench"}


def test_the_separator_that_poe_forwards_is_ignored() -> None:
    with pytest.raises(SystemExit) as stop:
        main(["--", "--help"])
    assert stop.value.code == 0


def test_the_demo_config_follows_the_demo_profile_and_stays_out_of_all() -> None:
    config = load_config("demo")
    corpora = Settings(profile="demo").corpora
    assert "demo" not in CONFIG_NAMES and config.profile == "demo"
    for name, choice in config.corpora.items():
        assert (choice.mode, choice.chunking) == (corpora[name].mode, corpora[name].chunking)

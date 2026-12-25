import json
from pathlib import Path

import httpx
import pytest
import yaml

from fa.data.financebench import (
    build_documents,
    build_questions,
    has_fallback_instruction,
    mentions_period,
    select_removed_document_questions,
)
from fa.data.pdfs import DownloadError, fetch_pdf, is_valid_pdf
from fa.data.qonto import build_qonto, clean, french_ratio
from fa.data.splits import rank_split, split_financebench, split_qonto

ROOT = Path(__file__).resolve().parents[1]

# --- splits --------------------------------------------------------------------------------------


def test_financebench_split_is_exactly_50_100_and_deterministic() -> None:
    ids = [f"financebench_id_{i:05d}" for i in range(150)]
    split = split_financebench(ids)
    assert sum(v == "dev" for v in split.values()) == 50
    assert sum(v == "test" for v in split.values()) == 100
    assert split == split_financebench(reversed(ids))  # independent of the input order


def test_rank_split_has_no_overlap_and_keeps_every_key() -> None:
    keys = [f"k{i}" for i in range(40)]
    split = rank_split(keys, 12)
    assert set(split) == set(keys)
    assert sorted(set(split.values())) == ["dev", "test"]


def test_rank_split_rejects_impossible_sizes() -> None:
    with pytest.raises(ValueError, match="dev_size"):
        rank_split(["a", "b"], 2)


def test_qonto_split_is_30_percent() -> None:
    split = split_qonto(f"https://x/{i}" for i in range(310))
    assert sum(v == "dev" for v in split.values()) == 93


# --- FinanceBench --------------------------------------------------------------------------------


def _row(i: int, company: str = "ACME", doc: str = "ACME_2022_10K", period: int = 2022, **kw):
    row = {
        "financebench_id": f"financebench_id_{i:05d}",
        "company": company,
        "doc_name": doc,
        "doc_link": f"https://example.com/{doc}.pdf",
        "doc_type": "10k",
        "doc_period": period,
        "question": f"What is the FY{period} figure {i}?",
        "answer": "1",
        "justification": "j",
        "question_type": "metrics-generated",
        "question_reasoning": None,
        "evidence": [
            {
                "doc_name": doc,
                "evidence_page_num": 3,
                "evidence_text": "text",
                "evidence_text_full_page": "full text",
            }
        ],
    }
    return row | kw


def test_build_questions_keeps_evidence_and_assigns_splits() -> None:
    rows = [_row(i) for i in range(60)]
    questions = build_questions(rows)
    assert len(questions) == 60
    assert {q["split"] for q in questions} == {"dev", "test"}
    evidence = json.loads(questions[0]["evidence"])
    assert evidence[0]["evidence_page_num"] == 3  # stored as given, convention settled later
    assert questions[0]["question_reasoning"] is None


def test_build_questions_rejects_evidence_of_another_document() -> None:
    row = _row(1)
    row["evidence"][0]["doc_name"] = "OTHER"
    with pytest.raises(AssertionError, match="evidence doc"):
        build_questions([row, *[_row(i) for i in range(2, 60)]])


def test_build_documents_one_record_per_pdf() -> None:
    docs = build_documents([_row(1), _row(2), _row(3, doc="B_2021_10K", period=2021)])
    assert [d["doc_name"] for d in docs] == ["ACME_2022_10K", "B_2021_10K"]


def test_period_and_fallback_detectors() -> None:
    assert mentions_period("Revenue in FY2022?") and mentions_period("growth in FY22")
    assert mentions_period("the Q2 results") and not mentions_period("Is the dividend stable?")
    assert has_fallback_instruction("If it is not outlined then state 0.")
    assert has_fallback_instruction("If margin is not useful, then state that and explain.")
    assert not has_fallback_instruction("What is the margin? State the answer in millions.")


def test_removed_document_selection_rules() -> None:
    rows = [
        _row(1, "A", "A_2022_10K", 2022),  # latest and unique -> qualifies
        _row(2, "A", "A_2021_10K", 2021),  # a later filing repeats its figures
        _row(3, "B", "B_2022_10K", 2022),
        _row(4, "B", "B_2022_8K", 2022),  # same period twice: not unique
        _row(5, "C", "C_2022_10K", 2022, question="Is the trend stable?"),  # no period
        _row(6, "D", "D_2022_10K", 2022, question="In FY2022, if unknown then state 0."),
        _row(7, "E", "E_2022_10K", 2022),
        _row(8, "E", "E_2022_10K", 2022, question="Another FY2022 question?"),  # same document
    ]
    questions = build_questions(rows + [_row(i, "Z", "Z_2022_10K") for i in range(20, 70)])
    for q in questions:  # force every question into dev: only the rules are under test
        q["split"] = "dev"
    chosen = select_removed_document_questions(questions, build_documents(rows), 10)
    assert sorted(q["doc_name"] for q in chosen if q["company"] != "Z") == [
        "A_2022_10K",
        "E_2022_10K",
    ]
    assert len({q["doc_name"] for q in chosen}) == len(chosen)  # distinct documents


def test_removed_document_selection_only_uses_dev() -> None:
    questions = build_questions([_row(i) for i in range(60)])
    chosen = select_removed_document_questions(questions, build_documents([_row(0)]), 10)
    assert all(q["split"] == "dev" for q in chosen)


# --- Qonto ---------------------------------------------------------------------------------------


def _qonto_rows(n: int = 40):
    return [
        {
            "Question": f"Comment faire la chose numéro {i} ?",
            "Answer": f"Pour faire la chose {i}, ouvrez l’application et suivez les étapes.",
            "Link": f"https://help.qonto.com/fr/articles/{i}-chose",
        }
        for i in range(n)
    ]


def test_qonto_indexes_the_answer_only() -> None:
    rows = _qonto_rows()
    data = build_qonto(rows)
    indexed = {d["text"] for d in data.corpus}
    assert indexed == {clean(r["Answer"]) for r in rows}
    queries = {q["text"] for split in data.queries.values() for q in split}
    assert queries == {clean(r["Question"]) for r in rows}
    assert not any(q in text for q in queries for text in indexed)  # no question text indexed


def test_qonto_cleaning_dedup_and_qrels() -> None:
    rows = _qonto_rows(30)
    rows.append(dict(rows[0], Link="https://help.qonto.com/fr/articles/dup"))  # same answer
    rows.append({"Question": "", "Answer": "a", "Link": "u"})  # empty question
    data = build_qonto(rows)
    assert data.stats["entries"] == 30
    assert data.stats["duplicate_answers_dropped"] == 1
    assert data.stats["empty_rows_dropped"] == 1
    for split in ("dev", "test"):
        docs = {d["doc_id"] for d in data.corpus}
        assert {r["doc_id"] for r in data.qrels[split]} <= docs
        assert {r["qid"] for r in data.qrels[split]} == {q["qid"] for q in data.queries[split]}
    dev = {q["qid"] for q in data.queries["dev"]}
    assert not dev & {q["qid"] for q in data.queries["test"]}


def test_clean_removes_zero_width_and_nbsp() -> None:
    assert clean("a​  b\xa0c\n d") == "a b c d"


def test_french_ratio_tells_languages_apart() -> None:
    assert french_ratio("Vous pouvez ouvrir le compte dans la page de votre profil") > 0
    assert french_ratio("You can open the account in the page of your profile") < 0


# --- PDF download --------------------------------------------------------------------------------

PDF = b"%PDF-1.7\n" + b"x" * 2000


def _client(routes: dict[str, httpx.Response]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(str(request.url), httpx.Response(404))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_pdf_uses_doc_link_then_resumes(tmp_path: Path) -> None:
    client = _client({"https://a/x.pdf": httpx.Response(200, content=PDF)})
    record, failures = fetch_pdf(client, "X", "https://a/x.pdf", tmp_path)
    assert (record.source, record.bytes, failures) == ("doc_link", len(PDF), [])
    assert is_valid_pdf(tmp_path / "X.pdf") and not list(tmp_path.glob("*.part"))
    offline = _client({})  # a second run must not need the network
    again, _ = fetch_pdf(offline, "X", "https://a/x.pdf", tmp_path)
    assert (again.source, again.sha256) == ("doc_link", record.sha256)


def test_fetch_pdf_falls_back_to_github_and_reports_failures(tmp_path: Path) -> None:
    from fa.data.pdfs import GITHUB_URL

    github = GITHUB_URL.format(commit="c", name="X")
    client = _client(
        {
            "https://a/x.pdf": httpx.Response(200, content=b"<html>" + b"x" * 2000),
            github: httpx.Response(200, content=PDF),
        }
    )
    record, failures = fetch_pdf(client, "X", "https://a/x.pdf", tmp_path, commit="c")
    assert record.source == "github"
    assert len(failures) == 1 and "not a PDF" in failures[0]


def test_fetch_pdf_rejects_truncated_download_and_raises_when_all_fail(tmp_path: Path) -> None:
    truncated = httpx.Response(200, content=PDF, headers={"content-length": str(len(PDF) + 5)})
    with pytest.raises(DownloadError, match="every source failed"):
        fetch_pdf(_client({"https://a/x.pdf": truncated}), "X", "https://a/x.pdf", tmp_path)
    assert not (tmp_path / "X.pdf").exists() and not list(tmp_path.glob("*.part"))


# --- unanswerable questions ----------------------------------------------------------------------


def _unanswerable() -> list[dict]:
    path = ROOT / "eval" / "datasets" / "unanswerable.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]


def test_unanswerable_file_structure() -> None:
    items = _unanswerable()
    assert len(items) == 20
    assert len({i["id"] for i in items}) == 20
    kinds = {
        k: sum(i["kind"] == k for i in items)
        for k in ("removed_document", "off_topic", "absent_company")
    }
    assert kinds == {"removed_document": 8, "off_topic": 6, "absent_company": 6}
    for item in items:
        assert item["corpus"] in {"financebench", "qonto", "sujet"} and item["question"].strip()
        assert item["use"] == ("dev" if item["kind"] == "removed_document" else "both")
        assert (item["kind"] == "removed_document") == ("removed_doc" in item)


def test_removed_documents_exist_in_financebench_dev() -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    path = ROOT / "data" / "processed" / "financebench" / "questions.parquet"
    if not path.is_file():
        pytest.skip("run `uv run poe data-p2` first")
    questions = {q["financebench_id"]: q for q in pq.read_table(path).to_pylist()}
    for item in (i for i in _unanswerable() if i["kind"] == "removed_document"):
        real = questions[item["financebench_id"]]
        assert real["split"] == "dev"
        assert real["doc_name"] == item["removed_doc"]
        assert " ".join(real["question"].split()) == item["question"]

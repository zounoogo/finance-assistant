"""Pick the reference queries and collect failures of the served (demo, hybrid) search.

uv run python -m pipelines.inspect_demo

Writes eval/golden/search.yaml (3 validation queries per corpus whose document is in the top 5)
and eval/results/demo_failures.json (test queries with no relevant document in the top 10).
"""

import json
import random
import sys
from pathlib import Path

import yaml

from fa.evaluation.runner import load_split
from fa.retrieval.loading import load_service
from fa.settings import Settings

SEED = 42
GOLDEN_PER_CORPUS = 3
FAILURES_PER_CORPUS = 5
TEXT_CHARS = 500


def shuffled(queries: dict[str, str]) -> list[str]:
    qids = sorted(queries)
    random.Random(SEED).shuffle(qids)
    return qids


def main() -> int:
    settings = Settings(profile="demo")
    service = load_service(settings)
    golden, failures = [], []
    for corpus in settings.corpora:
        store = service.corpora[corpus].store
        queries, qrels = load_split(settings.data_dir, corpus, "val")
        found = 0
        for qid in shuffled(queries):
            top = [h.doc_id for h in service.search(queries[qid], corpus, "hybrid", 5).hits]
            hit = next((d for d in top if qrels[qid].get(d, 0) > 0), None)
            if hit:
                golden.append({"query": queries[qid], "corpus": corpus, "doc_id": hit})
                found += 1
            if found == GOLDEN_PER_CORPUS:
                break
        queries, qrels = load_split(settings.data_dir, corpus, "test")
        missed = []
        for qid in shuffled(queries):
            hits = service.search(queries[qid], corpus, "hybrid", 10).hits
            relevant = [d for d, score in qrels[qid].items() if score > 0]
            if any(h.doc_id in relevant for h in hits):
                continue
            expected = store.texts(relevant[:1])
            missed.append(
                {
                    "corpus": corpus,
                    "qid": qid,
                    "query": queries[qid],
                    "expected": [
                        {"doc_id": d, "text": t[:TEXT_CHARS]} for d, t in expected.items()
                    ],
                    "returned": [
                        {"doc_id": h.doc_id, "text": h.text[:TEXT_CHARS]} for h in hits[:3]
                    ],
                }
            )
            if len(missed) == FAILURES_PER_CORPUS:
                break
        failures += missed
    path = Path("eval/golden/search.yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump({"queries": golden}, allow_unicode=True, sort_keys=False, width=1000)
    path.write_text(text, encoding="utf-8", newline="\n")
    Path("eval/results/demo_failures.json").write_text(
        json.dumps(failures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

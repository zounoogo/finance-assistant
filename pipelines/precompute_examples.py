"""Answer the demo examples offline with the served artifacts and the real model.

    uv run python -m pipelines.precompute_examples

Writes `artifacts/serve/examples.json`. It goes through `/v1/ask` itself, so the page shows exactly
what the API would return; an example that comes back degraded stops the build.
"""

import json
import sys
import time
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from fa.api.main import EXAMPLES_FILE, create_app
from fa.retrieval.loading import load_service
from fa.settings import Settings

QUESTIONS = Path("eval/datasets/demo_examples.yaml")
ATTEMPTS = 6  # an overloaded model answers 503 for a while
RETRY_AFTER_S = 60


def answer(client: TestClient, body: dict) -> dict:
    """The answer of `/v1/ask`, asked again while it comes back degraded."""
    for attempt in range(1, ATTEMPTS + 1):
        response = client.post("/v1/ask", json=body).raise_for_status().json()
        if not response["degraded"] or attempt == ATTEMPTS:
            break
        print(f"{response['degraded_reason']}, attempt {attempt}: {body}", file=sys.stderr)
        time.sleep(RETRY_AFTER_S)
    return response


def main() -> int:
    settings = Settings(profile="demo", ask_rate_limit="100/minute")
    examples = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["examples"]

    def loader(config: Settings) -> dict:
        return {"service": load_service(config)}  # no lock check: the lock is written afterwards

    done = []
    with TestClient(create_app(settings, loader=loader)) as client:
        while client.get("/ready").status_code != 200:
            time.sleep(1)
        for example in examples:
            body = {"question": example["question"], "corpus": example["corpus"]}
            response = answer(client, body)
            if response["degraded"]:
                print(f"degraded ({response['degraded_reason']}): {body}", file=sys.stderr)
                return 1
            done.append({**body, "response": response})
            time.sleep(60 / settings.llm.rpm)  # under the per-minute limit
    out = settings.artifacts_dir / EXAMPLES_FILE
    text = json.dumps(done, ensure_ascii=False, indent=1) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{out}: {len(done)} examples, {sum(d['response']['refused'] for d in done)} refusals")
    return 0


if __name__ == "__main__":
    sys.exit(main())

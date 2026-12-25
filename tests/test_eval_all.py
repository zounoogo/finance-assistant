from datetime import UTC, datetime

from pipelines.eval_all import classify, next_reset, progress


def test_the_next_reset_is_today_before_eight_and_tomorrow_after() -> None:
    assert next_reset(datetime(2026, 12, 17, 6, 0, tzinfo=UTC)) == datetime(
        2026, 12, 17, 8, 1, tzinfo=UTC
    )
    assert next_reset(datetime(2026, 12, 17, 9, 0, tzinfo=UTC)) == datetime(
        2026, 12, 18, 8, 1, tzinfo=UTC
    )


def test_stops_are_sorted_into_wait_for_the_reset_retry_or_give_up() -> None:
    budget = "stopped: daily budget of 480 calls used up for model-x"
    assert classify(budget) == "budget"
    assert classify("stopped: gemini HTTP 503: high demand") == "transient"
    assert classify("Traceback (most recent call last): KeyError") == "fatal"


def test_progress_counts_the_cases_of_a_run() -> None:
    log = "INFO eval_rag: dense 1/143\nINFO eval_rag: dense 2/143\nINFO other: x 3/4\n"
    assert progress(log) == 2

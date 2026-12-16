"""Limits shared by every LLM call of the process: requests per minute and calls per day.

Gemini quotas are per project and per model, so both limits are kept per (backend, model).
The limiter is a sliding window (never more than `rpm` calls in any 60 s), which is stricter than
a token bucket: a bucket that starts full can let twice the rate through in its first minute.
The daily counter is a local safety net persisted in SQLite, so that an interrupted and restarted
evaluation keeps counting; the day is the UTC date.
"""

import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

WINDOW_S = 60.0


class LLMError(RuntimeError):
    """Non-retryable LLM failure."""


class RateLimited(LLMError):
    """The per-minute limit is reached and the caller asked not to wait."""


class BudgetExceeded(LLMError):
    """The daily number of calls is used up."""


class RateLimiter:
    def __init__(
        self,
        rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, wait: bool) -> None:
        """Take one slot. With `wait`, sleep until one is free; else raise `RateLimited`."""
        while True:
            with self._lock:
                now = self._clock()
                while self._calls and now - self._calls[0] >= WINDOW_S:
                    self._calls.popleft()
                if len(self._calls) < self.rpm:
                    self._calls.append(now)
                    return
                delay = WINDOW_S - (now - self._calls[0])
            if not wait:
                raise RateLimited(f"{self.rpm} requests per minute reached, free in {delay:.0f}s")
            self._sleep(delay)


_limiters: dict[tuple[str, str], RateLimiter] = {}
_limiters_lock = threading.Lock()


def limiter_for(backend: str, model: str, rpm: int) -> RateLimiter:
    """The process-wide limiter of one model (the first `rpm` given wins)."""
    with _limiters_lock:
        return _limiters.setdefault((backend, model), RateLimiter(rpm))


def utc_day() -> str:
    return datetime.now(UTC).date().isoformat()


_USAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_usage (
    day TEXT NOT NULL,
    model TEXT NOT NULL,
    calls INTEGER NOT NULL,
    PRIMARY KEY (day, model)
)
"""


class DailyBudget:
    """At most `limit` calls per day for one model; in memory when `path` is None."""

    def __init__(
        self, limit: int, model: str, path: Path | None = None, today: Callable[[], str] = utc_day
    ) -> None:
        self.limit = limit
        self.model = model
        self.path = None if path is None else Path(path)
        self._today = today
        self._memory: dict[str, int] = {}
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                conn.execute(_USAGE_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        assert self.path is not None
        with closing(sqlite3.connect(self.path)) as conn, conn:  # closed: Windows locks files
            yield conn

    def used(self) -> int:
        day = self._today()
        if self.path is None:
            return self._memory.get(day, 0)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT calls FROM llm_usage WHERE day = ? AND model = ?", (day, self.model)
            ).fetchone()
        return row[0] if row else 0

    def ensure_available(self) -> None:
        if self.used() >= self.limit:
            raise BudgetExceeded(f"daily budget of {self.limit} calls used up for {self.model}")

    def consume(self) -> None:
        """Count one call, atomically; raise `BudgetExceeded` when none is left."""
        day = self._today()
        with self._lock:
            self.ensure_available()
            if self.path is None:
                self._memory[day] = self._memory.get(day, 0) + 1
                return
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO llm_usage (day, model, calls) VALUES (?, ?, 1) "
                    "ON CONFLICT (day, model) DO UPDATE SET calls = calls + 1",
                    (day, self.model),
                )

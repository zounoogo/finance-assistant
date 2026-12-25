"""Deterministic train/validation split, grouped by passage.

Shared by the data preparation pipeline and the Kaggle fine-tuning script (step 1.7):
both must call `is_val_passage` so that a passage and all its questions land in the same split.
"""

import hashlib
from collections.abc import Iterable

VAL_PERCENT = 5


def is_val_passage(passage_id: str, val_percent: int = VAL_PERCENT) -> bool:
    """True if the passage (and therefore every question about it) belongs to validation."""
    return int(hashlib.sha1(passage_id.encode("utf-8")).hexdigest(), 16) % 100 < val_percent


# --- P2: fixed splits of the small datasets (FinanceBench, Qonto) -------------------------------

FINANCEBENCH_DEV_SIZE = 50
QONTO_DEV_FRACTION = 0.3


def rank_split(keys: Iterable[str], dev_size: int) -> dict[str, str]:
    """Map each key to "dev" or "test": the `dev_size` keys with the smallest sha1 are dev.

    Deterministic and independent of the input order, and exactly `dev_size` keys land in dev
    (a plain hash threshold would give an approximate size, which matters with 150 questions).
    """
    unique = sorted(set(keys))
    if not 0 < dev_size < len(unique):
        raise ValueError(f"dev_size must be in (0, {len(unique)}), got {dev_size}")
    ranked = sorted(unique, key=lambda k: (hashlib.sha1(k.encode("utf-8")).hexdigest(), k))
    dev = set(ranked[:dev_size])
    return {key: ("dev" if key in dev else "test") for key in unique}


def split_financebench(financebench_ids: Iterable[str]) -> dict[str, str]:
    """50 dev / the rest test, by hash rank of `financebench_id`."""
    return rank_split(financebench_ids, FINANCEBENCH_DEV_SIZE)


def split_qonto(entry_keys: Iterable[str]) -> dict[str, str]:
    """30 % dev / 70 % test, by hash rank of the entry key (its source URL)."""
    keys = list(entry_keys)
    return rank_split(keys, round(len(set(keys)) * QONTO_DEV_FRACTION))

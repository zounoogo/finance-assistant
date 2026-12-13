"""Deterministic train/validation split, grouped by passage.

Shared by the data preparation pipeline and the Kaggle fine-tuning script (step 1.7):
both must call `is_val_passage` so that a passage and all its questions land in the same split.
"""

import hashlib

VAL_PERCENT = 5


def is_val_passage(passage_id: str, val_percent: int = VAL_PERCENT) -> bool:
    """True if the passage (and therefore every question about it) belongs to validation."""
    return int(hashlib.sha1(passage_id.encode("utf-8")).hexdigest(), 16) % 100 < val_percent

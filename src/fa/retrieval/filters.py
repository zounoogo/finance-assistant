"""Exact filters on the documents a search may return (applied before ranking, not after).

A mask is a boolean array with one entry per indexed row (True = may be returned). It serves two
needs of P2: restrict a FinanceBench question to its own report ("document given"), and remove a
report from the index at evaluation time ("removed document"), without re-indexing.
"""

from collections.abc import Collection, Sequence

import numpy as np


def doc_mask(
    row_doc_names: Sequence[str],
    include: Collection[str] | None = None,
    exclude: Collection[str] | None = None,
) -> np.ndarray:
    """Rows whose document is in `include` (if given) and not in `exclude` (if given)."""
    names = np.asarray(row_doc_names, dtype=object)
    mask = np.ones(len(names), dtype=bool)
    if include is not None:
        mask &= np.isin(names, list(include))
    if exclude is not None:
        mask &= ~np.isin(names, list(exclude))
    return mask

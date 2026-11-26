"""Top-K ranking metrics. ``recs`` is an ordered list, ``relevant`` a set."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def recall_at_k(recs: Sequence, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(recs[:k]) & relevant) / len(relevant)


def ndcg_at_k(recs: Sequence, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / np.log2(i + 2) for i, r in enumerate(recs[:k]) if r in relevant)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg


def mrr_at_k(recs: Sequence, relevant: set, k: int) -> float:
    for i, r in enumerate(recs[:k]):
        if r in relevant:
            return 1.0 / (i + 1)
    return 0.0


def average_precision_at_k(recs: Sequence, relevant: set, k: int) -> float:
    """AP@K normalised by min(|relevant|, K)."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, r in enumerate(recs[:k]):
        if r in relevant:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(relevant), k)


def catalog_coverage(all_recs: Iterable[Sequence], catalog_size: int, k: int) -> float:
    """Fraction of the catalog appearing in at least one user's top-K."""
    seen = set()
    for recs in all_recs:
        seen.update(recs[:k])
    return len(seen) / catalog_size if catalog_size else 0.0

"""Find rows that are far from everything else.

A row's bucket size is not a sign of this: it says how the cuts fell, not how near the row's
neighbours are. In a planted test (newsgroup posts hidden among 60,000 filing paragraphs or
arXiv abstracts, oddest 1% flagged) the smallest buckets caught about 1% and 12% of the posts;
:func:`loneliness_scores` caught about 98% and 96%.
"""

import numpy as np

__all__ = ["loneliness_scores"]

_ROW_CHUNK = 4096


def loneliness_scores(
    embeddings: np.ndarray,
    k: int = 10,
    sample_size: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Score each row by how far it is from its nearest neighbours in a random sample.

    The score is 1 minus the mean cosine similarity to the ``k`` most similar of
    ``sample_size`` sampled rows, so higher means lonelier. A row is never its own neighbour.
    Needs no index and no fit.

    Read the top of the ranking as candidates to look at, not as a verdict: every collection
    has a loneliest 1%. Scores are comparable within one call, not between collections.

    Outliers that come in numbers have each other for company. A stray notice stored a
    thousand times does not look lonely, so merge near-copies first
    (:func:`dyf.near_duplicate_clusters`) and score the representatives.

    Args:
        embeddings: (n, d) array. Rows need not be normalised.
        k: Neighbours to average over. Capped at the sampled rows available.
        sample_size: Rows to compare with. Time grows with n * sample_size * d, and memory
            with sample_size (about 3 GB at 100,000).
        seed: Seed for the sample.

    Returns:
        (n,) float32 array. Rows holding NaN or infinity score NaN and are left out of the
        sample. An all-zero row scores 1.

    Example:
        >>> scores = loneliness_scores(embeddings)
        >>> loneliest = np.argsort(-scores)[:50]
    """
    X = np.asarray(embeddings)
    if X.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape {X.shape}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if sample_size < 2:
        raise ValueError(f"sample_size must be at least 2, got {sample_size}")

    n = len(X)
    scores = np.full(n, np.nan, np.float32)
    usable = np.concatenate(
        [np.isfinite(X[a : a + _ROW_CHUNK]).all(axis=1) for a in range(0, n, _ROW_CHUNK)] or [np.zeros(0, bool)]
    )
    pool = np.flatnonzero(usable)
    if len(pool) < 2:
        return scores

    m = min(sample_size, len(pool))
    sampled = np.random.default_rng(seed).choice(pool, m, replace=False)
    column = np.full(n, -1)
    column[sampled] = np.arange(m)
    sample = _unit(X[sampled]).T
    k = min(k, m - 1)

    for a in range(0, n, _ROW_CHUNK):
        rows = np.flatnonzero(usable[a : a + _ROW_CHUNK]) + a
        if len(rows) == 0:
            continue
        sims = _unit(X[rows]) @ sample
        own = column[rows]
        hit = np.flatnonzero(own >= 0)
        sims[hit, own[hit]] = -np.inf
        scores[rows] = 1 - np.partition(sims, m - k, axis=1)[:, m - k :].mean(axis=1)
    return scores


def _unit(rows: np.ndarray) -> np.ndarray:
    # Scale by the largest entry first, so very large or tiny rows don't overflow when squared.
    # That has to happen before float64 input is narrowed, which would overflow too.
    if rows.dtype not in (np.float16, np.float32):
        rows = rows.astype(np.float64)
    top = np.abs(rows).max(axis=1, keepdims=True, initial=0)
    rows = (rows / np.where(top > 0, top, 1)).astype(np.float32)
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norm > 0, norm, 1)

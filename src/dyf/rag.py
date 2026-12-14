"""
Anchor-based RAG index for two-tier approximate nearest neighbour search.

`BridgeIndex` picks maximally spread anchors by farthest-point sampling over all
points, precomputes each anchor's neighbourhood, and answers a query from the
neighbourhoods of its nearest anchors.

The name is historical. Until 2026-12-14 anchors were drawn only from LSH "bridge"
points and seeded with "super connectors"; both lost recall to plain farthest-point
sampling over every point at about the same number of points scanned (recall@10 at
200 anchors, 10k points: banking77 0.956 → 0.979, ag_news 0.860 → 0.918, sec10quant
0.834 → 0.945; `benchmarks/super_connector_seed_value_2026_12_14.py`), so both were
removed.

Example:
    >>> from dyf import BridgeIndex
    >>> index = BridgeIndex()
    >>> index.fit(embeddings)
    >>> candidates = index.query(query_embedding, k=10)
    >>> print(index.summary())

Tuning (recall@10 / points scanned per query, measured on 30k-point samples of ag_news and
sec10quant text embeddings and all 13k of banking77;
`benchmarks/bridge_index_presets_2026_12_14.py`). Recall depends on the corpus; check yours
with `evaluate_recall`:
    - Speed: n_anchors=1000, n_query_anchors=10, expansion_k=200
      → 0.94–1.00 recall, 1,000–1,600 points
    - Balanced: n_anchors=1500, n_query_anchors=20, expansion_k=400
      → 0.998–1.00 recall, 2,300–4,900 points
    - Quality: n_anchors=1500, n_query_anchors=30, expansion_k=500
      → 1.00 recall, 3,400–7,900 points

Facet Diversification:
    >>> from dyf import diversify_by_facet
    >>> # Get one result per semantic facet (bucket)
    >>> diverse = diversify_by_facet(query, candidates, embeddings, bucket_ids, k=10)
    >>> # Returns indices of k items from k different buckets
"""

import logging
from dataclasses import dataclass, field

import numpy as np

from .search_result import SearchResult

logger = logging.getLogger(__name__)

try:
    from dyf_rs import BridgeAnalysis, DensityClassifier  # noqa: F401

    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False
    # Fall back to Python implementation
    from .classifier import DensityClassifier


@dataclass
class OrthogonalAnchorResult:
    """
    Result of orthogonal anchor selection.

    Orthogonal anchors are maximally spread points selected using greedy
    farthest-point sampling. Starting from any seed points given, each
    subsequent anchor is chosen to maximize minimum distance from all
    previously selected anchors.

    Attributes:
        indices: Array of selected anchor indices
        seed_indices: Initial seed indices (empty when none were given)
        candidate_source: Source of candidates ('bridges', 'all', or 'custom')
    """

    indices: np.ndarray
    seed_indices: np.ndarray
    candidate_source: str

    def __len__(self) -> int:
        return len(self.indices)


#: Default percentile of a corpus's own centroid-similarity distribution used as the bridge
#: cut. See :func:`_relative_bridge_threshold` for why this is not an absolute constant.
DEFAULT_BRIDGE_PERCENTILE = 10.0


def _derive_num_bits(n_points: int, min_bucket_size: int, cap: int = 12) -> int:
    """Bucket resolution scaled to corpus size, so dense buckets can actually exist.

    Now used for bridge detection and sparse-bucket anchors; the history below is from
    ``find_super_connectors`` (removed 2026-12-14), where the defect was found.

    Faceting only runs inside buckets that clear ``min_bucket_size``. A *fixed* bit count
    fixes the bucket count at ``2**bits`` regardless of ``n``, so below some corpus size no
    bucket ever qualifies and the dense-bucket gate closes completely. Measured with the old
    ``global_num_bits=12`` default (4096 buckets, ``min_bucket_size=20``):

    =========  =======  ==============  =============  ================
    data       n        largest bucket  dense buckets  super connectors
    =========  =======  ==============  =============  ================
    isotropic      500               2              0                 0
    isotropic   30,000              20              0                 0
    clustered    2,000              18              0                 0
    clustered    8,000             113            112                50
    =========  =======  ==============  =============  ================

    So the feature was silently inert below ~8k points, and on isotropic data at every size
    tested. Targeting a mean occupancy of ``2 * min_bucket_size`` puts the upper quartile of
    buckets clear of the gate at any ``n``; the cap preserves the previous behaviour on large
    corpora, where 12 bits was already in the right regime.

    This is the same failure as an absolute cosine threshold (see
    :func:`_relative_bridge_threshold`) with *corpus size* as the axis that does not
    transfer rather than anisotropy.
    """
    if n_points <= 0:
        return 2
    target_buckets = max(n_points / max(2 * min_bucket_size, 1), 4.0)
    return int(np.clip(int(np.log2(target_buckets)), 2, cap))


def _relative_bridge_threshold(clf, percentile: float = DEFAULT_BRIDGE_PERCENTILE) -> float:
    """Bridge cut as a percentile of *this* corpus's centroid-similarity distribution.

    `DensityClassifier.analyze_bridges` treats a point as a bridge when its centroid
    similarity falls below `bridge_threshold`, whose 0.5 default is an **absolute cosine**.
    Embedding anisotropy varies enormously, so no constant transfers. Measured over
    4,000-point samples:

    ==========================  ==================  ================
    corpus                      % below cosine 0.5  bridges flagged
    ==========================  ==================  ================
    SEC 768d unit-norm text                   0.0%                0
    CMU MoCap 62d                             0.4%               14
    isotropic gaussian 64d                   92.3%    3,693 of 4,000
    ==========================  ==================  ================

    So the default finds nothing or nearly everything. A percentile lands in a usable regime
    on every corpus. Every `analyze_bridges` call in this module routes through here; passing
    ``percentile=0`` reproduces the old absolute-floor behaviour for comparison.
    """
    cs = np.asarray(clf.get_centroid_similarities(), dtype=np.float64)
    if len(cs) == 0:
        return 0.5
    return float(np.percentile(cs, percentile))


def _precompute_neighborhoods(
    anchor_indices: np.ndarray,
    embeddings: np.ndarray,
    expansion_k: int,
) -> dict[int, np.ndarray]:
    """
    Precompute k-nearest-neighbor neighborhoods for each anchor point.

    For each anchor, computes cosine similarities against all embeddings
    and stores the top-k nearest neighbor indices.

    Args:
        anchor_indices: Array of anchor point indices
        embeddings: Normalized embeddings (n_points, dim)
        expansion_k: Number of nearest neighbors per anchor

    Returns:
        Dict mapping each anchor index to its top-k neighbor indices
    """
    neighborhoods: dict[int, np.ndarray] = {}
    for anchor_idx in anchor_indices:
        sims = embeddings @ embeddings[anchor_idx]
        top_k = np.argsort(sims)[-expansion_k:][::-1]
        neighborhoods[anchor_idx] = top_k
    return neighborhoods


@dataclass
class BridgeIndex:
    """
    Two-tier RAG index over farthest-point anchors.

    Instead of indexing all embeddings, BridgeIndex selects a small set of
    "anchor" points that provide good coverage of the embedding space.
    Queries first find nearby anchors, then expand to their neighborhoods.

    Anchors are chosen by greedy farthest-point sampling over every point. The
    name is historical: anchors used to be restricted to LSH bridge points and
    seeded with super connectors, and both cost recall (see the module docstring).

    Attributes:
        n_anchors: Number of anchor points to use
        n_query_anchors: Number of anchors to retrieve per query
        expansion_k: Size of neighborhood to expand from each anchor
        global_num_bits: LSH bits for the bucketing that ``include_sparse_points`` uses
            (default None = derive from corpus size); unused otherwise
        include_sparse_points: Extra random anchors drawn from the smallest LSH buckets
        seed: Random seed for reproducibility

    Example:
        >>> index = BridgeIndex(n_anchors=1000)
        >>> index.fit(embeddings)
        >>>
        >>> # Single query
        >>> candidates, scores = index.query(query_vec, k=10)
        >>>
        >>> # Batch queries
        >>> results = index.query_batch(query_vecs, k=10)
    """

    # Configuration
    n_anchors: int = 1000
    n_query_anchors: int = 10
    expansion_k: int = 200
    global_num_bits: int | None = None
    min_bucket_size: int = 20
    include_sparse_points: int = 0  # Number of sparse region points to add
    seed: int = 42

    # Fitted state (populated by fit())
    _embeddings: np.ndarray | None = field(default=None, repr=False)
    _anchor_indices: np.ndarray | None = field(default=None, repr=False)
    _anchor_embeddings: np.ndarray | None = field(default=None, repr=False)
    _neighborhoods: dict[int, np.ndarray] | None = field(default=None, repr=False)
    _fitted: bool = field(default=False, repr=False)

    def fit(self, embeddings: np.ndarray, verbose: bool = True) -> "BridgeIndex":
        """
        Build the bridge index from embeddings.

        Args:
            embeddings: (n, d) array of embedding vectors (will be L2-normalized)
            verbose: Print progress information

        Returns:
            self (for chaining)
        """
        embeddings = np.array(embeddings, dtype=np.float32)

        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.where(norms > 0, norms, 1)

        self._embeddings = embeddings
        n_points, dim = embeddings.shape

        # Resolve bucket resolution against the corpus we were actually handed, and record
        # it, so `global_num_bits` reads back as the value that was used rather than None.
        if self.global_num_bits is None:
            self.global_num_bits = _derive_num_bits(n_points, self.min_bucket_size)

        if verbose:
            logger.info(f"Building BridgeIndex: {n_points:,} points, dim={dim}")

        # Step 1: farthest-point anchors over every point. No seeds, no bridge candidates:
        # both lost recall on all three corpora measured (module docstring).
        if verbose:
            logger.info(f"  Selecting {self.n_anchors} orthogonal anchors...")

        anchor_result = select_orthogonal_anchors(
            embeddings,
            k=self.n_anchors - self.include_sparse_points,
            seed=self.seed,
        )

        anchor_indices = list(anchor_result.indices)

        # Step 2: Add sparse region points if requested
        if self.include_sparse_points > 0:
            if verbose:
                logger.info(f"  Adding {self.include_sparse_points} sparse region points...")

            clf = DensityClassifier(embedding_dim=dim, num_bits=self.global_num_bits, seed=self.seed)
            clf.fit(embeddings)
            bucket_sizes = clf.get_bucket_sizes()
            sparse_mask = bucket_sizes < np.percentile(bucket_sizes, 25)
            sparse_indices = np.where(sparse_mask)[0]

            # Filter out points already selected
            anchor_set = set(anchor_indices)
            sparse_candidates = [i for i in sparse_indices if i not in anchor_set]

            if sparse_candidates:
                # Select spread-out sparse points
                rng = np.random.default_rng(self.seed)
                n_sparse = min(self.include_sparse_points, len(sparse_candidates))
                sparse_selected = rng.choice(sparse_candidates, n_sparse, replace=False)
                anchor_indices.extend(sparse_selected)

        self._anchor_indices = np.array(anchor_indices)
        self._anchor_embeddings = embeddings[self._anchor_indices]

        if verbose:
            logger.info(f"    Final anchors: {len(self._anchor_indices):,}")

        # Step 3: Precompute neighborhoods for each anchor
        if verbose:
            logger.info(f"  Precomputing {self.expansion_k}-NN neighborhoods...")

        self._neighborhoods = _precompute_neighborhoods(self._anchor_indices, embeddings, self.expansion_k)

        self._fitted = True

        if verbose:
            storage_mb = self._estimate_storage_mb()
            logger.info(f"  Index built: {storage_mb:.1f} MB")

        return self

    def query(
        self, query: np.ndarray, k: int = 10, n_query_anchors: int | None = None, return_scores: bool = True
    ) -> SearchResult:
        """
        Retrieve top-k candidates for a query embedding.

        Returns the same :class:`SearchResult` as `LazyIndex.search` and
        `DenseSearchIndex.search`, so every retriever in the package answers with one
        shape. It unpacks as a 2-tuple, so `indices, scores = index.query(...)` keeps
        working.

        Args:
            query: (d,) query embedding vector
            k: Number of results to return
            n_query_anchors: Override default number of anchors to probe
            return_scores: Whether to compute similarity scores (`scores` is None if not)

        Returns:
            SearchResult whose `indices` are the top-k candidate indices
            and scores are their cosine similarities (or None if return_scores=False)
        """
        if not self._fitted:
            raise ValueError("Must call fit() first")

        query = np.array(query, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)

        # Normalize query
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm
        query = query.flatten()

        n_anchors = n_query_anchors or self.n_query_anchors

        # Find nearest anchors
        anchor_sims = query @ self._anchor_embeddings.T
        top_anchor_local = np.argsort(anchor_sims)[-n_anchors:][::-1]
        top_anchors = self._anchor_indices[top_anchor_local]

        # Collect candidates from anchor neighborhoods
        candidate_set = set()
        for anchor_idx in top_anchors:
            candidate_set.update(self._neighborhoods[anchor_idx])

        candidates = np.array(list(candidate_set))

        # Score candidates
        candidate_sims = query @ self._embeddings[candidates].T

        # Return top-k
        top_k_local = np.argsort(candidate_sims)[-k:][::-1]
        top_k_indices = candidates[top_k_local]

        top_k_scores = candidate_sims[top_k_local] if return_scores else None
        return SearchResult(indices=top_k_indices, scores=top_k_scores)

    def query_batch(self, queries: np.ndarray, k: int = 10, n_query_anchors: int | None = None) -> list[SearchResult]:
        """
        Batch query for multiple embeddings.

        Args:
            queries: (n_queries, d) array of query embeddings
            k: Number of results per query
            n_query_anchors: Override default number of anchors to probe

        Returns:
            List of SearchResult, one per query. Each unpacks as (indices, scores).
        """
        return [self.query(query, k=k, n_query_anchors=n_query_anchors) for query in queries]

    def get_anchors(self) -> np.ndarray:
        """Return the anchor point indices."""
        if not self._fitted:
            raise ValueError("Must call fit() first")
        return self._anchor_indices.copy()

    def _estimate_storage_mb(self) -> float:
        """Estimate storage size in MB."""
        if not self._fitted:
            return 0.0

        # Anchor embeddings
        anchor_bytes = self._anchor_embeddings.nbytes

        # Neighborhoods (assume int64 indices)
        neighborhood_bytes = sum(arr.nbytes for arr in self._neighborhoods.values())

        return (anchor_bytes + neighborhood_bytes) / (1024 * 1024)

    def summary(self) -> str:
        """Return a summary of the index."""
        if not self._fitted:
            return "BridgeIndex (not fitted)"

        n_points = len(self._embeddings)
        n_anchors = len(self._anchor_indices)
        storage_mb = self._estimate_storage_mb()

        avg_neighborhood = np.mean([len(v) for v in self._neighborhoods.values()])

        return (
            f"BridgeIndex: {n_points:,} points\n"
            f"  Anchors: {n_anchors:,} ({n_anchors / n_points * 100:.1f}%)\n"
            f"  Avg neighborhood: {avg_neighborhood:.0f}\n"
            f"  Storage: {storage_mb:.1f} MB"
        )

    def evaluate_recall(self, n_queries: int = 100, k: int = 10, seed: int = 42) -> dict[str, float]:
        """
        Evaluate recall against brute-force search.

        Args:
            n_queries: Number of random queries to test
            k: Number of results per query
            seed: Random seed for query selection

        Returns:
            Dict with 'recall', 'avg_candidates', 'speedup' metrics
        """
        if not self._fitted:
            raise ValueError("Must call fit() first")

        rng = np.random.default_rng(seed)
        query_indices = rng.choice(len(self._embeddings), n_queries, replace=False)

        total_recall = 0.0
        total_candidates = 0

        for query_idx in query_indices:
            query = self._embeddings[query_idx]

            # Brute force ground truth
            all_sims = query @ self._embeddings.T
            all_sims[query_idx] = -np.inf  # Exclude self
            gt_indices = set(np.argsort(all_sims)[-k:])

            # Index results, with the query point itself excluded exactly as in the ground
            # truth. Until 2026-12-14 the index side kept it: the query is its own top hit,
            # so one of k slots was always "wrong" and recall could not exceed (k-1)/k —
            # every preset read exactly 0.900 at k=10 once the index was good enough.
            idx_indices, _ = self.query(query, k=k + 1)
            idx_set = set([int(i) for i in idx_indices if i != query_idx][:k])

            # Calculate recall
            recall = len(gt_indices & idx_set) / k
            total_recall += recall

            # Count candidates (proxy via neighborhood expansion)
            anchor_sims = query @ self._anchor_embeddings.T
            top_anchors = self._anchor_indices[np.argsort(anchor_sims)[-self.n_query_anchors :]]
            candidates = set()
            for anchor in top_anchors:
                candidates.update(self._neighborhoods[anchor])
            total_candidates += len(candidates)

        avg_recall = total_recall / n_queries
        avg_candidates = total_candidates / n_queries
        speedup = len(self._embeddings) / avg_candidates if avg_candidates > 0 else 0

        return {"recall": avg_recall, "avg_candidates": avg_candidates, "speedup": speedup}


def _farthest_point_subset(embeddings: np.ndarray, pool: list[int], k: int) -> list[int]:
    """Greedy farthest-point selection of ``k`` indices from ``pool`` (cosine distance),
    starting from the pool's first element. Used to cut a seed set down to ``k``."""
    if k <= 0 or not pool:
        return []
    chosen = [pool[0]]
    rest = pool[1:]
    min_d = 1 - embeddings[rest] @ embeddings[pool[0]]
    while len(chosen) < k and rest:
        j = int(np.argmax(min_d))
        chosen.append(rest[j])
        rest.pop(j)
        min_d = np.delete(min_d, j)
        if rest:
            min_d = np.minimum(min_d, 1 - embeddings[rest] @ embeddings[chosen[-1]])
    return chosen


def select_orthogonal_anchors(
    embeddings: np.ndarray,
    k: int,
    seed_indices: np.ndarray | None = None,
    candidate_indices: np.ndarray | None = None,
    use_bridges: bool = False,
    global_num_bits: int | None = None,
    seed: int = 42,
    min_bucket_size: int = 20,
) -> OrthogonalAnchorResult:
    """
    Select exactly ``k`` maximally spread anchors using greedy farthest-point sampling.

    ``k`` is the total count. Seeds are included first; when there are more seeds than
    ``k``, the same farthest-point rule picks ``k`` of them, so the result is always
    ``min(k, available points)`` long.

    The defaults are no seeds and every point as a candidate. Until 2026-12-14 the
    defaults were super-connector seeds and bridge-point candidates; measured as
    ``BridgeIndex`` recall@10 at 200 anchors on 10k points, both lost to plain
    farthest-point sampling on all three corpora (banking77, ag_news, sec10quant;
    ``benchmarks/super_connector_seed_value_2026_12_14.py``), and super connectors
    were removed.

    Args:
        embeddings: Normalized embeddings (n_points, dim)
        k: Number of anchors to select (exact)
        seed_indices: Initial seed points (default: none; selection starts from the
            first candidate)
        candidate_indices: Pool to select from (default: all points, or bridge points
            when ``use_bridges``)
        use_bridges: If True and candidate_indices is None, restrict candidates to LSH
            bridge points. Off by default: it lowered recall where measured.
        global_num_bits: LSH bits for bridge detection when ``use_bridges``. Default
            derives the resolution from ``n_points`` (see :func:`_derive_num_bits`).
        seed: Random seed for bridge detection
        min_bucket_size: Used when deriving ``global_num_bits``.

    Returns:
        OrthogonalAnchorResult with selected indices
    """
    n_points, dim = embeddings.shape
    if global_num_bits is None:
        global_num_bits = _derive_num_bits(n_points, min_bucket_size)

    if seed_indices is None:
        seed_indices = np.array([], dtype=np.int64)

    # Get candidates
    if candidate_indices is None:
        if use_bridges:
            clf = DensityClassifier(embedding_dim=dim, num_bits=global_num_bits, seed=seed)
            clf.fit(embeddings)
            bridge_analysis = clf.analyze_bridges(embeddings, bridge_threshold=_relative_bridge_threshold(clf))
            candidate_indices = np.array(bridge_analysis.bridge_indices)
            candidate_source = "bridges"
            # Fall back to all points if no bridges found. Before the threshold was made
            # relative this fired on EVERY unit-norm text corpus, so `use_bridges=True`
            # silently produced output identical to `use_bridges=False` — measured on 3k SEC
            # sections, 60 anchors either way, with no warning.
            if len(candidate_indices) == 0:
                logger.warning(
                    "use_bridges=True found no bridges; falling back to all %d points. "
                    "If this repeats, the corpus may need a larger bridge percentile.",
                    n_points,
                )
                candidate_indices = np.arange(n_points)
                candidate_source = "all"
        else:
            candidate_indices = np.arange(n_points)
            candidate_source = "all"
    else:
        candidate_source = "custom"
        # Handle empty custom candidates
        if len(candidate_indices) == 0:
            candidate_indices = np.arange(n_points)
            candidate_source = "all"

    # Initialize with seeds (if any). More seeds than k: keep the k most spread of them,
    # chosen by the same farthest-point rule, so k stays an exact count.
    seed_list = [int(s) for s in seed_indices] if len(seed_indices) > 0 else []
    if len(seed_list) > k:
        seed_list = _farthest_point_subset(embeddings, seed_list, k)
    selected = seed_list
    selected_set = set(selected)
    candidates = [c for c in candidate_indices if c not in selected_set]

    # Initialize min distances
    min_distances = np.full(n_points, np.inf)
    if selected:
        # Initialize from seeds
        for s in selected:
            dists = 1 - np.dot(embeddings, embeddings[s])
            min_distances = np.minimum(min_distances, dists)
    else:
        # No seeds - start with a random point (first candidate)
        if candidates:
            first = candidates.pop(0)
            selected.append(first)
            selected_set.add(first)
            dists = 1 - np.dot(embeddings, embeddings[first])
            min_distances = np.minimum(min_distances, dists)

    # Greedy farthest-point selection
    while len(selected) < k and candidates:
        # Find candidate farthest from all selected
        candidate_dists = min_distances[candidates]
        best_local = np.argmax(candidate_dists)
        best_idx = candidates[best_local]

        # Add to selected
        selected.append(best_idx)
        candidates.pop(best_local)

        # Update min distances
        dists = 1 - np.dot(embeddings, embeddings[best_idx])
        min_distances = np.minimum(min_distances, dists)

    return OrthogonalAnchorResult(
        indices=np.array(selected), seed_indices=seed_indices, candidate_source=candidate_source
    )


@dataclass
class FacetDiverseResult:
    """
    Result of facet-based diversification.

    Facet diversification selects one item per semantic bucket, providing
    "different perspectives on the same topic" rather than "different things".

    Attributes:
        indices: Selected item indices (one per facet)
        bucket_ids: Bucket ID for each selected item
        similarities: Query similarity for each selected item
        buckets_covered: Number of unique buckets in result
    """

    indices: np.ndarray
    bucket_ids: np.ndarray
    similarities: np.ndarray
    buckets_covered: int

    def __len__(self) -> int:
        return len(self.indices)


def diversify_by_facet(
    query: np.ndarray,
    candidate_indices: np.ndarray,
    embeddings: np.ndarray,
    bucket_ids: np.ndarray,
    k: int = 10,
    similarity_weight: float = 0.0,
) -> FacetDiverseResult:
    """
    Select k items from k different semantic facets (buckets).

    Unlike MMR which maximizes geometric diversity ("different things"),
    facet diversification maximizes semantic coverage ("different perspectives").
    Each result comes from a different DYF bucket, ensuring coverage of distinct
    semantic regions.

    This is preferred 2:1 over MMR for queries with high topical redundancy
    (same concept appearing in multiple results).

    Args:
        query: Query embedding vector (d,)
        candidate_indices: Indices of candidate items to diversify
        embeddings: Full embedding matrix (n, d)
        bucket_ids: DYF bucket IDs for all items (from classifier.get_bucket_ids())
        k: Number of diverse results to return
        similarity_weight: Weight for similarity vs bucket order (0.0 = pure bucket
            diversity, 1.0 = similarity-weighted selection within buckets)

    Returns:
        FacetDiverseResult with selected indices and metadata

    Example:
        >>> from dyf import DensityClassifier, diversify_by_facet
        >>>
        >>> # Fit classifier
        >>> clf = DensityClassifier(embedding_dim=dim)
        >>> clf.fit(embeddings)
        >>> bucket_ids = clf.get_bucket_ids()
        >>>
        >>> # Get initial candidates (e.g., top-100 by similarity)
        >>> sims = query @ embeddings.T
        >>> candidates = np.argsort(sims)[-100:][::-1]
        >>>
        >>> # Diversify by facet
        >>> result = diversify_by_facet(query, candidates, embeddings, bucket_ids, k=10)
        >>> print(f"Selected {len(result)} items from {result.buckets_covered} buckets")
    """
    query = np.array(query, dtype=np.float32).flatten()
    if np.linalg.norm(query) > 0:
        query = query / np.linalg.norm(query)

    candidate_indices = np.array(candidate_indices)
    if len(candidate_indices) == 0:
        return FacetDiverseResult(
            indices=np.array([], dtype=np.int64),
            bucket_ids=np.array([], dtype=np.int64),
            similarities=np.array([], dtype=np.float32),
            buckets_covered=0,
        )

    # Compute similarities for candidates
    candidate_embeddings = embeddings[candidate_indices]
    similarities = candidate_embeddings @ query

    # Sort candidates by similarity (descending)
    sorted_order = np.argsort(similarities)[::-1]
    sorted_candidates = candidate_indices[sorted_order]
    sorted_sims = similarities[sorted_order]

    # Select one per bucket
    selected_indices = []
    selected_bucket_ids = []
    selected_sims = []
    seen_buckets = set()

    for i, (idx, sim) in enumerate(zip(sorted_candidates, sorted_sims)):
        bid = bucket_ids[idx]
        if bid not in seen_buckets:
            selected_indices.append(idx)
            selected_bucket_ids.append(bid)
            selected_sims.append(sim)
            seen_buckets.add(bid)

            if len(selected_indices) >= k:
                break

    return FacetDiverseResult(
        indices=np.array(selected_indices, dtype=np.int64),
        bucket_ids=np.array(selected_bucket_ids, dtype=np.int64),
        similarities=np.array(selected_sims, dtype=np.float32),
        buckets_covered=len(seen_buckets),
    )

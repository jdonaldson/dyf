"""Near-duplicate detection for ingest-time deduplication.

**Not recommended for text.** Embeddings barely move when only a number changes, so passages with
different prices, doses, codes or dates pass the 0.99 cutoff and one hides the other. On half a
million MS MARCO passages, 27 of 80 sampled merges whose wording differed joined different facts,
and search did no better than after removing passages with the same words. Match the words instead.
It suits rows where a tiny difference is noise, such as adjacent motion-capture frames.

The SEC figures below count those wrong merges as duplicates, so they are not a safe saving.

Motivation, measured on a 229,243-section SEC 10-Q corpus
(``benchmarks/sequence_arc/sec_dedup_ingest.py``, ``sec_dedup_metric.py``):

- **29.4% of that corpus is near-duplicate content** at cosine > 0.99. Two independent
  methods agree: LSH clustering finds 32.0% transitively / 29.4% with star clustering, and
  a tree-blocked within-leaf scan finds 29.1%.
- Weighed `.dyf` files: **418.5 MB → 311.3 MB, 25.6% smaller (107 MB saved)**, with the
  ``dup_members`` field adding only 0.41 MB. Note the file saving (25.6%) is *less* than the
  point saving (29.4%): every tree node carries a dim-length centroid and leaf count only
  fell ~10%, so header overhead does not shrink proportionally.
- Retrieval **improves** once measured against the right target. Raw ``recall@10`` versus
  brute-force kNN puts a mean of **2.97 duplicate slots in every true top-10** (83% of
  queries affected), so it pays for returning redundant copies. Scored on distinct content
  instead, dedup wins at every budget tested but the largest, where it reaches parity.

**Measure your corpus before enabling this.** The duplicate rate is wildly corpus-dependent
and the win tracks it closely (`benchmarks/sequence_arc/sec_dedup_corpora.py`, weighed
`.dyf` files, cosine > 0.99):

===================  ==========  ============
corpus               dup rate    file saving
===================  ==========  ============
CMU MoCap 62d            88.3%         77.1%
SEC 10-Q 768d            29.4%         25.6%
news MiniLM 384d          1.0%         -3.1%
tweets MiniLM 384d        0.1%         -3.1%
arxiv MiniLM 384d         0.0%         -3.3%
wikipedia MiniLM 384d     0.0%         -3.9%
===================  ==========  ============

Curated document collections have almost no near-duplicates; templated corpora (SEC
boilerplate) and temporally oversampled ones (adjacent motion-capture frames) have many.
These rates were measured with the method used before 0.20, which missed many near-copies in
repetitive corpora, so the rates for MoCap and SEC are probably low.

Where duplicates exist, **file saving is reliably ~0.87x the duplicate rate** -- the shortfall
is tree overhead, since every node stores a dim-length centroid and leaf count falls more
slowly than point count. Where they do not, :func:`dedup_for_index` omits its bookkeeping
fields so the cost is zero rather than the -3% seen when they were added unconditionally.

:func:`near_duplicate_clusters` is itself the cheap diagnostic: ~1s per 100k points, so
measure first and enable accordingly rather than by default.

Only numpy is used, so this stays importable on the core dependency set.

Cosine similarity is the comparison; embeddings are unit-normalised internally, so callers
may pass raw vectors. Zero-norm rows are treated as singletons rather than matching
everything.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "DedupForIndexResult",
    "DedupResult",
    "decode_members",
    "dedup_for_index",
    "near_duplicate_clusters",
]


@dataclass
class DedupResult:
    """Near-duplicate clustering of a point set.

    Attributes:
        labels: (n,) int64. ``labels[i]`` is the index of the representative point that
            stands for point ``i``. A singleton's label is itself.
        representatives: (n_clusters,) int64, sorted. The points to actually index.
        threshold: Cosine similarity above which two points were called duplicates.
        n_points: Size of the original point set.
    """

    labels: np.ndarray
    representatives: np.ndarray
    threshold: float
    n_points: int

    @property
    def n_removed(self) -> int:
        """How many points dedup eliminates."""
        return self.n_points - len(self.representatives)

    @property
    def removed_fraction(self) -> float:
        return self.n_removed / self.n_points if self.n_points else 0.0

    def mask(self) -> np.ndarray:
        """Boolean (n,) array, True for representatives — index ``embeddings[result.mask()]``."""
        m = np.zeros(self.n_points, dtype=bool)
        m[self.representatives] = True
        return m

    def members(self) -> dict[int, np.ndarray]:
        """Map representative index -> all point indices it stands for (including itself)."""
        if self.n_points == 0:
            return {}
        order = np.argsort(self.labels, kind="stable")
        lab = self.labels[order]
        starts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])
        ends = np.r_[starts[1:], len(lab)]
        return {int(lab[s]): order[s:e] for s, e in zip(starts, ends)}

    def cluster_sizes(self) -> np.ndarray:
        """Size of each cluster, aligned with ``representatives``."""
        _, counts = np.unique(self.labels, return_counts=True)
        return counts

    def member_field(self) -> np.ndarray:
        """Extra member indices per representative, as a `stored_fields`-ready utf8 array.

        Aligned with ``representatives``, so it pairs with ``embeddings[result.mask()]``.
        Each entry is a comma-separated list of the OTHER point indices the representative
        stands for; singletons get an empty string. The representative's own index is
        omitted because `write_lazy_index` already records it as ``item_index``.

        `.dyf` stored fields support utf8 but not list types, so a packed string is used.
        That keeps this a pure convention on top of the existing format -- no schema change,
        no regenerated flatbuffers, and no change to the rust reader.
        """
        mem = self.members()
        out = []
        for r in self.representatives:
            grp = mem.get(int(r), np.array([r]))
            extras = grp[grp != r]
            out.append(",".join(str(int(x)) for x in extras))
        return np.array(out, dtype=object)


def decode_members(value: str) -> np.ndarray:
    """Inverse of the per-row encoding in :meth:`DedupResult.member_field`."""
    if not value:
        return np.zeros(0, dtype=np.int64)
    return np.fromstring(value, dtype=np.int64, sep=",")


_EXACT_BELOW = 2048  # few enough points to compare every pair
_MAX_ROUNDS = 20
_THREADS = min(10, os.cpu_count() or 1)


def _in_threads(work, items) -> list:
    """Results of work(item), in the order of the items. numpy lets go of the GIL in the heavy steps."""
    if _THREADS == 1 or len(items) < 2:
        return [work(x) for x in items]
    with ThreadPoolExecutor(min(_THREADS, len(items))) as pool:
        return list(pool.map(work, items))


def _identical_rows(E: np.ndarray, good: np.ndarray, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First position, group number and group size of identical rows, as np.unique gives them.

    np.unique makes several full copies of the vectors; this sorts row numbers instead.
    """
    o = np.argsort(E[good].view(np.dtype((np.void, E.shape[1] * E.itemsize))).ravel(), kind="stable")
    starts = np.ones(len(o), dtype=bool)
    for s in range(1, len(o), chunk):
        e = min(s + chunk, len(o))
        starts[s:e] = (E[good[o[s:e]]] != E[good[o[s - 1 : e - 1]]]).any(1)
    at = np.flatnonzero(starts)
    same = np.empty(len(o), dtype=np.int64)
    same[o] = np.cumsum(starts) - 1
    return o[at], same, np.diff(np.append(at, len(o)))


def _popcount_table() -> np.ndarray:
    t = np.arange(1 << 16, dtype=np.uint32)
    t = t - ((t >> 1) & 0x5555)
    t = (t & 0x3333) + ((t >> 2) & 0x3333)
    t = (t + (t >> 4)) & 0x0F0F
    return ((t + (t >> 8)) & 0x1F).astype(np.uint8)


_BITS_IN_16 = _popcount_table()  # numpy < 2.0 has no bitwise_count


def _bits_that_differ(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Differing bits between rows of two (n, words) uint64 fingerprint arrays."""
    x = np.ascontiguousarray(a ^ b)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).sum(1, dtype=np.int64)
    return _BITS_IN_16[x.view(np.uint16)].sum(1, dtype=np.int64)


def _pairs_above(E: np.ndarray, a: np.ndarray, b: np.ndarray, threshold: float, chunk: int = 20_000) -> np.ndarray:
    """Exact check: which of the row pairs (a, b) have cosine above the threshold."""
    ok = np.zeros(len(a), dtype=bool)

    def check(s):
        ok[s : s + chunk] = np.einsum("ij,ij->i", E[a[s : s + chunk]], E[b[s : s + chunk]]) > threshold

    _in_threads(check, range(0, len(a), chunk))
    return ok


def _fingerprints(E: np.ndarray, rows: np.ndarray, threshold: float, n_bits: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Sign bits of random projections of the centred rows, and how many may differ from a near-copy's.

    Centring spreads the bits on data with a strong common direction, but it also widens the
    angle between two near-copies, most for rows close to the mean. So every row gets its own
    limit, worked out from its centred length: the expected count plus five standard
    deviations. The limit only saves exact checks, and should almost never lose a pair.
    """
    H = rng.standard_normal((E.shape[1], n_bits)).astype(np.float32)
    mean = E[rows].mean(0, dtype=np.float64).astype(np.float32)
    bits = np.empty((len(rows), n_bits), dtype=bool)
    length = np.empty(len(rows), dtype=np.float32)
    for s in range(0, len(rows), 50_000):
        C = E[rows[s : s + 50_000]] - mean
        bits[s : s + 50_000] = C @ H > 0
        length[s : s + 50_000] = np.linalg.norm(C, axis=1)
    half_chord = np.sqrt(max(2.0 - 2.0 * threshold, 0.0)) / 2.0
    p = 2.0 * np.arcsin(np.minimum(1.0, half_chord / np.maximum(length, 1e-12))) / np.pi
    return bits, np.minimum(n_bits, np.ceil(n_bits * p + 5.0 * np.sqrt(n_bits * p * (1.0 - p)))).astype(np.int64)


def _candidate_pairs(bits, words, alive, limit, n_tables, window, rng) -> tuple[np.ndarray, np.ndarray]:
    """Rows that sit close together in at least one shuffled sort order and differ in few bits."""
    n = len(bits)
    # drawn before any thread starts, so the result never depends on their timing
    draws = []
    for _ in range(n_tables):
        alive = rng.permutation(alive)  # rows with equal codes meet different neighbours each time
        draws.append((alive, rng.permutation(bits.shape[1])[:64]))

    def one_order(draw):
        alive, order = draw
        code = np.packbits(bits[np.ix_(alive, order)], axis=1).view(">u8").ravel()
        o = alive[np.argsort(code.astype(np.uint64), kind="stable")]
        found = [np.empty(0, dtype=np.int64)]
        for w in range(1, min(window, len(o) - 1) + 1):
            a, b = o[:-w], o[w:]
            close = _bits_that_differ(words[a], words[b]) <= np.maximum(limit[a], limit[b])
            lo, hi = np.minimum(a[close], b[close]), np.maximum(a[close], b[close])
            found.append(lo.astype(np.int64) * n + hi)
        return np.concatenate(found)

    keys = np.sort(np.concatenate(_in_threads(one_order, draws)))  # much faster here than np.unique
    keys = keys[np.diff(keys, prepend=-1) > 0]
    return keys // n, keys % n


def _pairs_of_largest(E, rows, leader, threshold) -> tuple[np.ndarray, np.ndarray]:
    """Exact comparison of the representatives of most different rows with all representatives.

    Thousands of rows can be near one row and not near each other. Each sort order shows that
    row only a few of them, so the fingerprint rounds alone leave most behind.
    """
    size = np.bincount(leader, minlength=len(leader))
    heads = np.flatnonzero(size > 1)
    heads = heads[np.argsort(-size[heads], kind="stable")[:_EXACT_BELOW]]
    alive = np.flatnonzero(size)
    H = E[rows[heads]].T
    found_a, found_b = [], []
    for s in range(0, len(alive), 20_000):
        part = alive[s : s + 20_000]
        i, j = np.nonzero(threshold < E[rows[part]] @ H)
        a, b = part[i], heads[j]
        different = a != b
        found_a.append(a[different])
        found_b.append(b[different])
    return np.concatenate(found_a), np.concatenate(found_b)


def _join_stars(E, rows, leader, weight, a, b, threshold) -> np.ndarray:
    """One round of star clustering over verified pairs (a, b) of current leaders.

    The leader standing for most points goes first and takes its free neighbours. Points those
    neighbours stood for move along only if they are themselves above the threshold to the new
    leader; the rest keep a leader of their own. So every member stays above the threshold to
    the point that represents it, however many rounds are run.
    """
    n = len(leader)
    src, dst = np.concatenate([a, b]), np.concatenate([b, a])
    o = np.argsort(src, kind="stable")
    dst = dst[o]
    start = np.searchsorted(src[o], np.arange(n + 1))
    by_leader = np.argsort(leader, kind="stable")
    first = np.searchsorted(leader[by_leader], np.arange(n + 1))
    size = np.bincount(leader, weights=weight, minlength=n)
    active = np.flatnonzero(start[1:] > start[:-1])
    new = leader.copy()
    taken = np.zeros(n, dtype=bool)
    for i in active[np.argsort(-size[active], kind="stable")]:
        if taken[i]:
            continue
        taken[i] = True
        near = dst[start[i] : start[i + 1]]
        near = near[~taken[near]]
        taken[near] = True
        new[near] = i
        for j in near:
            old = by_leader[first[j] : first[j + 1]]
            if len(old) == 1:
                continue
            old = old[old != j]
            fits = E[rows[old]] @ E[rows[i]] > threshold
            new[old[fits]] = i
            rest = old[~fits]
            while len(rest):
                mine = E[rows[rest]] @ E[rows[rest[0]]] > threshold
                mine[0] = True
                new[rest[mine]] = rest[0]
                rest = rest[~mine]
    return new


def near_duplicate_clusters(
    embeddings,
    threshold: float = 0.99,
    n_tables: int = 10,
    n_bits: int = 128,
    seed: int = 42,
    window: int = 6,
) -> DedupResult:
    """Cluster near-duplicate points using sorted random-projection fingerprints.

    STAR clustering, not transitive: a point joins a representative only if it is itself
    within ``threshold`` of *that representative*. Transitive union-find was measured on the
    SEC corpus to chain a 541-member "duplicate" cluster -- A~B~C~...~Z where A and Z are
    not similar at all -- and cost 5pp of recall where star clustering gained 2.6pp. Star
    guarantees every member is within ``threshold`` of the vector that represents it.

    How pairs are found: identical rows are collapsed first. Every other row gets an
    ``n_bits`` fingerprint of random-projection signs. The rows are sorted by ``n_tables``
    random orderings of those bits, and each is compared with its ``window`` next neighbours in
    every ordering; pairs whose fingerprints nearly agree are checked on the real vectors.
    Representatives go round again while more than 1% of them merge, and after that the ones
    still in a pair do, until no pair is left among them, so clusters that belong together can
    still join. Then the 2,048 largest clusters are compared with every other representative. Up to 2,048 rows, every pair is compared instead.

    No group of rows is skipped for being too large. The method before 0.20 dropped buckets of
    over 4,000 rows without a warning and never joined two existing clusters, which left a
    near-copy beside one in five representatives on 392,000 filing paragraphs (cosine > 0.985).

    Meant for near-identical rows. Below a threshold of about 0.95 the rows of a pair agree on
    fewer bits, sort further apart, and more pairs are missed.

    Args:
        embeddings: (n, dim) array-like. Normalised internally; raw vectors are fine.
        threshold: Cosine similarity above which points are duplicates. Text above
            0.99 can still differ in a number or a name; see the module notes. Loosen with care,
            since members inherit a representative.
            Identical rows are merged at any threshold; at 1.0 nothing else is, except
            rows that become identical when normalised, such as ``x`` and ``2 * x``.
        n_tables: Sort orders tried in each round. More finds more pairs, linear cost.
        n_bits: Fingerprint length, a multiple of 64.
        seed: Seed for projections and orderings. Fixed by default so ingest is reproducible.
        window: Neighbours each row is compared with, in each sort order. Linear cost.

    Returns:
        :class:`DedupResult`.

    Raises:
        ValueError: If ``embeddings`` is not 2-D, ``threshold`` is outside (-1, 1], or
            ``n_tables``, ``n_bits`` or ``window`` is out of range.
    """
    given = np.asarray(embeddings)
    with np.errstate(over="ignore"):  # float64 rows too large for float32 are handled below
        E = given.astype(np.float32, copy=False)
    if E.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape {E.shape}")
    if not -1.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (-1, 1], got {threshold}")
    if n_bits < 64 or n_bits % 64:
        raise ValueError(f"n_bits is the fingerprint length and must be a multiple of 64, got {n_bits}")
    if n_tables < 1 or window < 1:
        raise ValueError(f"n_tables and window must be at least 1, got {n_tables} and {window}")
    n = len(E)
    if n == 0:
        return DedupResult(np.zeros(0, np.int64), np.zeros(0, np.int64), threshold, 0)

    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(E, axis=1)
    usable = (norms > 1e-12) & (norms < 1e18)
    En = np.zeros_like(E)
    np.divide(E, norms[:, None], out=En, where=usable[:, None])  # in place: these arrays can be large
    # squares of very large or tiny entries don't fit float32, so scale those rows first
    odd = np.flatnonzero(~usable)
    for at in (odd[s : s + 4096] for s in range(0, len(odd), 4096)):
        rows = given[at].astype(np.float64)
        top = np.abs(rows).max(axis=1, initial=0)
        fine = np.isfinite(top) & (top > 0)
        rows = rows[fine] / top[fine, None]
        En[at[fine]] = rows / np.linalg.norm(rows, axis=1, keepdims=True)
        usable[at] = fine
    good = np.flatnonzero(usable)
    # rows without a direction stay out and remain their own singletons
    labels = np.arange(n, dtype=np.int64)
    if len(good) == 0:
        return DedupResult(labels, labels.copy(), threshold, n)
    En += 0.0  # turns -0.0 into 0.0, so equal rows have equal bytes

    first, same, times = _identical_rows(En, good)
    # number the different rows by where they first appear, so results don't hang on byte order
    by_place = np.argsort(first)
    rank = np.empty(len(first), dtype=np.int64)
    rank[by_place] = np.arange(len(first))
    rows, same, times = good[first[by_place]], rank[np.ravel(same)], times[by_place]

    m = len(rows)
    leader = np.arange(m, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if m > _EXACT_BELOW:
        bits, limit = _fingerprints(En, rows, threshold, n_bits, rng)
        words = np.ascontiguousarray(np.packbits(bits, axis=1)).view(np.uint64)
    # Rounds over all representatives while many still merge, then only over those in the last
    # round's pairs, until no pair is left among them. Stopping on the share merged alone left a
    # small crowd inside a large collection half merged. Different rows never merge at 1.0, where
    # rounding of the dot products would decide.
    pool, everyone, compared_largest = leader.copy(), True, m <= _EXACT_BELOW
    for r in range(_MAX_ROUNDS if threshold < 1.0 else 0):
        if len(pool) <= _EXACT_BELOW:
            V = En[rows[pool]]
            a, b = np.nonzero(np.triu(threshold < V @ V.T, 1))
            a, b = pool[a], pool[b]
        else:
            a, b = _candidate_pairs(bits, words, pool, limit, n_tables, window, rng)
            ok = _pairs_above(En, rows[a], rows[b], threshold)
            a, b = a[ok], b[ok]
        if len(a) == 0 and not compared_largest:
            a, b = _pairs_of_largest(En, rows, leader, threshold)
            compared_largest, everyone = True, False
        if len(a) == 0:
            break
        was = leader == np.arange(m)
        leader = _join_stars(En, rows, leader, times, a, b, threshold)
        now = leader == np.arange(m)
        logger.debug("dedup round %d: %d pairs among %d, %d representatives", r + 1, len(a), len(pool), int(now.sum()))
        everyone = everyone and was.sum() - now.sum() >= 0.01 * was.sum()
        touched = now & ~was  # split off from a cluster whose representative joined another
        touched[a] = touched[b] = True
        pool = np.flatnonzero(now if everyone else now & touched)
    else:
        if threshold < 1.0:
            logger.warning("dedup: stopped after %d rounds with near-duplicates possibly left", _MAX_ROUNDS)

    labels[good] = rows[leader[same]]
    reps = np.unique(labels)
    logger.info(
        "dedup: %d representatives from %d points (%.1f%% removed) at cosine > %.3f",
        len(reps),
        n,
        100.0 * (n - len(reps)) / n,
        threshold,
    )
    return DedupResult(labels, reps, threshold, n)


@dataclass
class DedupForIndexResult:
    """Result of :func:`dedup_for_index` — deduped inputs ready for ``write_lazy_index``.

    Replaces a 3-tuple that was half-typed: its third element was already a
    :class:`DedupResult` while the first two stayed positional, in the same module whose
    sibling :func:`near_duplicate_clusters` returned a clean object.

    ``bookkeeping_added`` is the fact the tuple could not express. When nothing collapses,
    ``origin_field`` and ``member_field`` are deliberately omitted — they would be the
    identity map and a list of empties, and measured on four curated corpora adding them
    made the ``.dyf`` 3-4% *larger*. A caller previously had to probe ``stored_fields``
    for the key to find out whether that happened.

    Composes :class:`DedupResult` rather than extending it: ``near_duplicate_clusters``
    has no embeddings or fields to report, and optional attributes that are meaningless
    on half the call sites are the shape this whole pass is removing.

    Unpacks as the original ``(embeddings, stored_fields, result)`` tuple.
    """

    embeddings: np.ndarray
    stored_fields: dict
    dedup: DedupResult
    bookkeeping_added: bool

    def _as_tuple(self):
        return (self.embeddings, self.stored_fields, self.dedup)

    def __iter__(self):
        """Backward-compatible unpacking of the original 3-tuple."""
        return iter(self._as_tuple())

    def __getitem__(self, key):
        """Backward-compatible positional access. Prefer the named attributes."""
        return self._as_tuple()[key]

    @property
    def n_removed(self) -> int:
        """Points eliminated. Delegates to :attr:`dedup`."""
        return self.dedup.n_removed

    @property
    def removed_fraction(self) -> float:
        """Fraction of the input eliminated. Delegates to :attr:`dedup`."""
        return self.dedup.removed_fraction

    def summary(self) -> str:
        if self.n_removed == 0:
            return f"No duplicates in {self.dedup.n_points:,} points; bookkeeping fields omitted."
        return (
            f"{self.n_removed:,} of {self.dedup.n_points:,} points collapsed "
            f"({self.removed_fraction:.1%}) at cosine > {self.dedup.threshold}."
        )


def dedup_for_index(
    embeddings,
    stored_fields=None,
    threshold: float = 0.99,
    member_field: str = "dup_members",
    origin_field: str = "orig_index",
    **kwargs,
) -> DedupForIndexResult:
    """Dedup an ingest batch: subset embeddings AND stored fields to representatives.

    The piece every ingest path needs. Subsetting embeddings alone would silently
    de-align every parallel stored-field list, so this does both together and adds the
    fields that make the written index self-describing:

    * ``origin_field`` -- each row's index in the ORIGINAL pre-dedup input.
    * ``member_field`` -- the other original indices that row stands for.

    Both refer to the pre-dedup input, not to rows of the written file, because the whole
    point is to let a caller map back to data that is no longer stored. ``item_index`` in
    the file still refers to rows of the deduped array, and since the stored fields are
    subset in lockstep, row-to-field alignment stays correct.

    Args:
        embeddings: (n, dim) array-like.
        stored_fields: Optional mapping of field name to a length-n sequence, subset in
            lockstep with the embeddings.
        threshold: Cosine duplicate threshold, passed to
            :func:`near_duplicate_clusters`.
        member_field: Stored-field name for the member lists. Pass ``None`` to omit.
        origin_field: Stored-field name for each row's original index. Pass ``None`` to
            omit.
        **kwargs: Forwarded to :func:`near_duplicate_clusters` (``n_tables``, ``n_bits``,
            ``seed``, ``window``).

    Returns:
        :class:`DedupForIndexResult`. Feed ``.embeddings`` and ``.stored_fields`` straight
        to `write_lazy_index`; ``.dedup`` is the :class:`DedupResult` for reporting, and
        ``.bookkeeping_added`` says whether the origin/member fields were written. Unpacks
        as the original ``(embeddings, stored_fields, result)`` tuple.

    Raises:
        ValueError: If a stored field's length does not match ``len(embeddings)``, or its
            name is ``origin_field`` or ``member_field``.
    """
    E = np.asarray(embeddings)
    for name in (origin_field, member_field):
        if name and name in (stored_fields or {}):
            raise ValueError(
                f"stored field {name!r} would be overwritten; rename it, or pass another origin_field or member_field"
            )
    result = near_duplicate_clusters(E, threshold=threshold, **kwargs)
    reps = result.representatives

    out_fields: dict = {}
    if stored_fields:
        for name, values in stored_fields.items():
            if len(values) != len(E):
                raise ValueError(
                    f"stored field {name!r} has length {len(values)}, expected {len(E)} to match embeddings"
                )
            if hasattr(values, "__array__"):  # by position: a pandas Series indexes by label
                out_fields[name] = np.asarray(values)[reps]
            else:
                out_fields[name] = [values[i] for i in reps]
    # When nothing was collapsed, the bookkeeping fields are pure overhead: orig_index is
    # the identity and every dup_members entry is empty. Measured on four curated text
    # corpora with ~0% duplicates, adding them anyway made the .dyf 3-4% LARGER. Skip them.
    if result.n_removed == 0:
        logger.info("dedup: no duplicates found, omitting %r/%r fields", origin_field, member_field)
        return DedupForIndexResult(
            embeddings=np.ascontiguousarray(E[reps]),
            stored_fields=out_fields,
            dedup=result,
            bookkeeping_added=False,
        )

    if origin_field:
        out_fields[origin_field] = reps.astype(np.int64)
    if member_field:
        out_fields[member_field] = result.member_field()

    return DedupForIndexResult(
        embeddings=np.ascontiguousarray(E[reps]),
        stored_fields=out_fields,
        dedup=result,
        bookkeeping_added=bool(origin_field or member_field),
    )

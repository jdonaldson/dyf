"""Tests for ingest-time near-duplicate detection."""

import numpy as np
import pytest

from dyf.dedup import DedupResult, decode_members, dedup_for_index, near_duplicate_clusters


def _clustered(n_clusters=20, per=4, dim=32, jitter=0.0, seed=0):
    """n_clusters groups of `per` near-identical unit vectors, plus optional jitter."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    X = np.repeat(centers, per, axis=0)
    if jitter:
        X = X + rng.standard_normal(X.shape).astype(np.float32) * jitter
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32)


def test_exact_duplicates_collapse():
    X = _clustered(n_clusters=20, per=4, jitter=0.0)
    r = near_duplicate_clusters(X, n_tables=6)
    assert len(r.representatives) == 20
    assert r.n_removed == 60
    assert r.removed_fraction == pytest.approx(0.75)


def test_distinct_points_are_untouched():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 32)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    r = near_duplicate_clusters(X)
    assert len(r.representatives) == 200
    assert r.n_removed == 0


def test_star_property_every_member_near_its_representative():
    """The star guarantee: members sit within threshold OF THE REPRESENTATIVE, not a chain."""
    X = _clustered(n_clusters=15, per=5, jitter=0.02, seed=3)
    thresh = 0.99
    r = near_duplicate_clusters(X, threshold=thresh, n_tables=6)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    checked = 0
    for rep, grp in r.members().items():
        sims = Xn[grp] @ Xn[rep]
        others = sims[grp != rep]
        if len(others):
            checked += 1
            assert others.min() > thresh, f"member of {rep} only reached cos {others.min():.4f}"
    # The star property is only tested where a cluster actually has more than one member.
    # Without this, a run that produced nothing but singletons would pass having checked
    # nothing at all — the guard would simply never open.
    assert checked > 0, "no multi-member clusters formed; the star property went untested"


def test_mask_and_representatives_agree():
    X = _clustered(n_clusters=10, per=3)
    r = near_duplicate_clusters(X, n_tables=6)
    m = r.mask()
    assert m.sum() == len(r.representatives)
    assert np.array_equal(np.flatnonzero(m), r.representatives)


def test_members_partition_the_input():
    X = _clustered(n_clusters=12, per=3, jitter=0.01)
    r = near_duplicate_clusters(X, n_tables=6)
    seen = np.concatenate(list(r.members().values()))
    assert np.array_equal(np.sort(seen), np.arange(len(X)))


def test_member_field_roundtrip_excludes_representative():
    X = _clustered(n_clusters=8, per=3)
    r = near_duplicate_clusters(X, n_tables=6)
    field = r.member_field()
    assert len(field) == len(r.representatives)
    mem = r.members()
    for rep, encoded in zip(r.representatives, field):
        decoded = decode_members(encoded)
        expected = mem[int(rep)]
        expected = expected[expected != rep]
        assert np.array_equal(np.sort(decoded), np.sort(expected))
        assert int(rep) not in decoded.tolist()


def test_member_field_is_a_valid_stored_field_type():
    """utf8 is what `.dyf` stored fields support; lists are not."""
    from dyf.lazy_index import _infer_arrow_type

    X = _clustered(n_clusters=5, per=2)
    r = near_duplicate_clusters(X, n_tables=6)
    _, tname = _infer_arrow_type(r.member_field())
    assert tname == "utf8"


def test_threshold_controls_aggressiveness():
    X = _clustered(n_clusters=10, per=4, jitter=0.05, seed=7)
    loose = near_duplicate_clusters(X, threshold=0.90, n_tables=6)
    tight = near_duplicate_clusters(X, threshold=0.999, n_tables=6)
    assert loose.n_removed >= tight.n_removed


def test_zero_norm_rows_are_singletons_not_universal_matches():
    X = _clustered(n_clusters=5, per=2)
    X = np.vstack([X, np.zeros((3, X.shape[1]), np.float32)])
    r = near_duplicate_clusters(X, n_tables=6)
    zero_ids = list(range(len(X) - 3, len(X)))
    for z in zero_ids:
        assert r.labels[z] == z, "a zero-norm row must not be absorbed into a cluster"


def test_empty_and_single_input():
    empty = near_duplicate_clusters(np.zeros((0, 8), np.float32))
    assert empty.n_points == 0 and empty.n_removed == 0
    one = near_duplicate_clusters(np.ones((1, 8), np.float32))
    assert len(one.representatives) == 1


def test_raw_unnormalised_input_is_handled():
    X = _clustered(n_clusters=10, per=3) * np.linspace(1, 50, 30)[:, None]
    r = near_duplicate_clusters(X, n_tables=6)
    # scaling does not change direction, so the same 10 clusters must be found
    assert len(r.representatives) == 10


def test_reproducible_for_a_fixed_seed():
    X = _clustered(n_clusters=12, per=3, jitter=0.01)
    a = near_duplicate_clusters(X, seed=5)
    b = near_duplicate_clusters(X, seed=5)
    assert np.array_equal(a.labels, b.labels)


def test_validation():
    with pytest.raises(ValueError, match="2-D"):
        near_duplicate_clusters(np.zeros(10, np.float32))
    with pytest.raises(ValueError, match="threshold"):
        near_duplicate_clusters(np.zeros((4, 4), np.float32), threshold=1.5)


def test_cluster_sizes_sum_to_n():
    X = _clustered(n_clusters=9, per=4, jitter=0.01)
    r = near_duplicate_clusters(X, n_tables=6)
    assert r.cluster_sizes().sum() == len(X)
    assert len(r.cluster_sizes()) == len(r.representatives)


def test_dataclass_is_constructible_directly():
    r = DedupResult(np.array([0, 0, 2]), np.array([0, 2]), 0.99, 3)
    assert r.n_removed == 1
    assert r.members()[0].tolist() == [0, 1]


def test_end_to_end_dedup_then_index_roundtrip():
    """The whole point of member_field(): survive write -> read with NO format change.

    Builds a tree over representatives only, stores the member lists as an ordinary utf8
    stored field, reads them back through LazyIndex, and checks the decoded members
    reconstruct the original point set exactly.
    """
    import os
    import tempfile

    pytest.importorskip("dyf_rs")
    from dyf.dyf_tree import build_dyf_tree
    from dyf.lazy_index import LazyIndex, write_lazy_index

    X = _clustered(n_clusters=25, per=4, dim=32, jitter=0.001, seed=11)
    r = near_duplicate_clusters(X, n_tables=6)
    assert r.n_removed > 0, "fixture must actually contain duplicates"

    reps = r.representatives
    Xr = np.ascontiguousarray(X[reps])
    tree = build_dyf_tree(Xr, max_depth=3, num_bits=3, min_leaf_size=2, seed=42)

    with tempfile.NamedTemporaryFile(suffix=".dyf", delete=False) as f:
        path = f.name
    try:
        write_lazy_index(
            tree,
            Xr,
            path,
            stored_fields={
                "dup_members": r.member_field(),
                "orig_index": reps.astype(np.int64),
            },
        )
        idx = LazyIndex(path)
        assert "dup_members" in idx.stored_field_names

        res = idx.search(Xr[0], k=len(reps), nprobe=len(reps))
        got_orig = res.fields["orig_index"]
        got_members = res.fields["dup_members"]
        assert len(got_orig) > 0

        # every returned row reconstructs its own cluster
        truth = r.members()
        for orig, enc in zip(got_orig, got_members):
            expanded = np.concatenate([[int(orig)], decode_members(enc)])
            assert np.array_equal(np.sort(expanded), np.sort(truth[int(orig)]))
    finally:
        if os.path.exists(path):
            os.unlink(path)


class TestDedupForIndex:
    """`dedup_for_index` must keep embeddings and stored fields aligned.

    Subsetting embeddings without subsetting the parallel field lists is the failure that
    would silently mislabel every row of a written index, so it is tested directly.
    """

    def _fixture(self):
        X = _clustered(n_clusters=10, per=3, dim=16, jitter=0.001, seed=21)
        labels = [f"pt{i}" for i in range(len(X))]
        nums = np.arange(len(X), dtype=np.int64)
        return X, {"label": labels, "num": nums}

    def test_returns_a_named_result_that_still_unpacks(self):
        """The 3-tuple was half-typed — element 3 was already a DedupResult."""
        from dyf.dedup import DedupForIndexResult, DedupResult, dedup_for_index

        X, sf = self._fixture()
        result = dedup_for_index(X, sf)

        assert isinstance(result, DedupForIndexResult)
        assert isinstance(result.dedup, DedupResult)

        # Existing positional callers must be unaffected.
        Xr, sfr, r = result
        assert Xr is result.embeddings
        assert sfr is result.stored_fields
        assert r is result.dedup
        assert result[0] is result.embeddings

    def test_bookkeeping_added_reports_the_conditional_field_write(self):
        """Whether the origin/member fields were written was previously undiscoverable.

        `dedup_for_index` omits them when nothing collapses — they would be an identity
        map and a list of empties, and adding them measured 3-4% LARGER files on curated
        corpora. A caller had to probe `stored_fields` for the key to find out.
        """
        from dyf.dedup import dedup_for_index

        X, sf = self._fixture()
        collapsed = dedup_for_index(X, sf)
        assert collapsed.n_removed > 0, "fixture must actually contain duplicates"
        assert collapsed.bookkeeping_added is True
        assert "orig_index" in collapsed.stored_fields

        rng = np.random.default_rng(3)
        Y = rng.standard_normal((200, 32)).astype(np.float32)
        Y /= np.linalg.norm(Y, axis=1, keepdims=True)
        distinct = dedup_for_index(np.ascontiguousarray(Y), {"label": [f"p{i}" for i in range(len(Y))]})
        assert distinct.n_removed == 0
        assert distinct.bookkeeping_added is False
        assert "orig_index" not in distinct.stored_fields
        assert "dup_members" not in distinct.stored_fields

    def test_delegates_the_common_dedup_stats(self):
        from dyf.dedup import dedup_for_index

        X, sf = self._fixture()
        result = dedup_for_index(X, sf)
        assert result.n_removed == result.dedup.n_removed
        assert result.removed_fraction == result.dedup.removed_fraction

    def test_embeddings_and_fields_stay_aligned(self):
        from dyf.dedup import dedup_for_index

        X, sf = self._fixture()
        Xr, sfr, r = dedup_for_index(X, sf)
        assert len(Xr) == len(r.representatives)
        for name in ("label", "num"):
            assert len(sfr[name]) == len(Xr), f"{name} de-aligned from embeddings"
        # each surviving row's fields are the ORIGINAL row's fields
        for row, orig in enumerate(sfr["orig_index"]):
            assert sfr["label"][row] == f"pt{orig}"
            assert sfr["num"][row] == orig
            assert np.allclose(Xr[row], X[orig])

    def test_list_and_ndarray_fields_both_work(self):
        from dyf.dedup import dedup_for_index

        X, sf = self._fixture()
        _, sfr, _ = dedup_for_index(X, sf)
        assert isinstance(sfr["num"], np.ndarray)
        assert isinstance(sfr["label"], list)

    def test_added_fields_reconstruct_the_original_set(self):
        from dyf.dedup import dedup_for_index

        X, sf = self._fixture()
        _, sfr, _ = dedup_for_index(X, sf)
        recovered = []
        for orig, enc in zip(sfr["orig_index"], sfr["dup_members"]):
            recovered.append(int(orig))
            recovered.extend(decode_members(enc).tolist())
        assert np.array_equal(np.sort(np.array(recovered)), np.arange(len(X)))

    def test_length_mismatch_is_rejected(self):
        from dyf.dedup import dedup_for_index

        X, _ = self._fixture()
        with pytest.raises(ValueError, match="length"):
            dedup_for_index(X, {"bad": ["only", "three", "items"]})

    def test_added_fields_can_be_suppressed(self):
        from dyf.dedup import dedup_for_index

        X, sf = self._fixture()
        _, sfr, _ = dedup_for_index(X, sf, member_field=None, origin_field=None)
        assert set(sfr) == {"label", "num"}

    def test_no_duplicates_means_no_bookkeeping_overhead(self):
        """Adding orig_index/dup_members when nothing collapsed made files 3-4% LARGER."""
        from dyf.dedup import dedup_for_index

        rng = np.random.default_rng(2)
        X = rng.standard_normal((120, 16)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Xr, sfr, r = dedup_for_index(X, {"label": [str(i) for i in range(120)]})
        assert r.n_removed == 0
        assert set(sfr) == {"label"}, "bookkeeping fields must be omitted when nothing deduped"
        assert len(Xr) == len(X)

    def test_works_with_no_stored_fields(self):
        from dyf.dedup import dedup_for_index

        X, _ = self._fixture()
        Xr, sfr, r = dedup_for_index(X)
        assert len(Xr) == len(r.representatives)
        assert set(sfr) == {"orig_index", "dup_members"}

    def test_output_is_writable_as_an_index(self):
        import os
        import tempfile

        pytest.importorskip("dyf_rs")
        from dyf.dedup import dedup_for_index
        from dyf.dyf_tree import build_dyf_tree
        from dyf.lazy_index import LazyIndex, write_lazy_index

        X, sf = self._fixture()
        Xr, sfr, _ = dedup_for_index(X, sf)
        tree = build_dyf_tree(Xr, max_depth=3, num_bits=3, min_leaf_size=2, seed=42)
        with tempfile.NamedTemporaryFile(suffix=".dyf", delete=False) as f:
            path = f.name
        try:
            write_lazy_index(tree, Xr, path, stored_fields=sfr)
            idx = LazyIndex(path)
            assert {"label", "num", "orig_index", "dup_members"} <= set(idx.stored_field_names)
        finally:
            if os.path.exists(path):
                os.unlink(path)


def test_full_recovery_of_original_point_set():
    """Representatives plus decoded members must cover every original point exactly once."""
    X = _clustered(n_clusters=18, per=5, jitter=0.002, seed=13)
    r = near_duplicate_clusters(X, n_tables=6)
    recovered = []
    for rep, enc in zip(r.representatives, r.member_field()):
        recovered.append(int(rep))
        recovered.extend(decode_members(enc).tolist())
    assert np.array_equal(np.sort(np.array(recovered)), np.arange(len(X)))


def _share_still_near(X, r, threshold):
    """Share of representatives that still have another representative above the threshold."""
    V = X[r.representatives] / np.linalg.norm(X[r.representatives], axis=1, keepdims=True)
    S = V @ V.T
    np.fill_diagonal(S, -1.0)
    return float((S.max(1) > threshold).mean())


def _jittered_copies(centers, per, cosine, rng):
    """`per` copies of each unit center, each at about `cosine` to it."""
    Z = rng.standard_normal((len(centers) * per, centers.shape[1])).astype(np.float32)
    C = np.repeat(centers, per, axis=0)
    Z -= (Z * C).sum(1, keepdims=True) * C
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    return (cosine * C + np.sqrt(1 - cosine**2) * Z).astype(np.float32)


class TestLargeInputs:
    """Above 2,048 different rows pairs are found by fingerprint, not by comparing them all."""

    def test_a_crowded_region_is_not_skipped(self):
        """Rows sharing a strong common direction used to fall into one oversized bucket.

        Buckets over 4,000 rows were skipped without a warning, so none of these copies was found.
        """
        rng = np.random.default_rng(0)
        common = np.zeros(64, np.float32)
        common[0] = 1.0
        centers = _jittered_copies(common[None], 3000, 0.97, rng)  # all alike, none within .99 of another
        X = _jittered_copies(centers, 3, 0.9985, rng)
        r = near_duplicate_clusters(X, threshold=0.99)
        assert abs(len(r.representatives) - 3000) <= 60, len(r.representatives)
        assert _share_still_near(X, r, 0.99) <= 0.02

    def test_no_near_copies_left_side_by_side(self):
        """Clusters formed early used to be closed to each other, leaving near-copies among representatives."""
        rng = np.random.default_rng(1)
        centers = rng.standard_normal((500, 64)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        X = _jittered_copies(centers, 20, 0.994, rng)  # copies sit around .988 to each other
        r = near_duplicate_clusters(X, threshold=0.985)
        assert r.n_removed > 0
        assert _share_still_near(X, r, 0.985) <= 0.02

    def test_star_property_survives_several_rounds(self):
        """Merging two clusters may not leave a member below the threshold to its new representative."""
        rng = np.random.default_rng(2)
        centers = rng.standard_normal((100, 32)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        X = _jittered_copies(centers, 60, 0.992, rng)
        r = near_duplicate_clusters(X, threshold=0.985)
        V = X / np.linalg.norm(X, axis=1, keepdims=True)
        moved = r.labels != np.arange(len(X))
        assert moved.sum() > 1000, "fixture must merge many rows"
        assert (V[moved] * V[r.labels[moved]]).sum(1).min() > 0.985 - 1e-5
        assert np.array_equal(r.labels[r.representatives], r.representatives)

    def test_thousands_of_identical_rows_collapse_to_one(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((3000, 32)).astype(np.float32)
        X = np.concatenate([X, np.repeat(X[:1], 9000, axis=0)])
        r = near_duplicate_clusters(X)
        assert len(r.representatives) == 3000
        assert r.cluster_sizes().max() == 9001

    def test_thousands_of_near_identical_rows_collapse(self):
        """More near-copies than one pass over neighbours can reach."""
        rng = np.random.default_rng(4)
        center = np.ones((1, 48), np.float32) / np.sqrt(48)
        X = np.concatenate(
            [_jittered_copies(center, 8000, 0.9999, rng), rng.standard_normal((2500, 48)).astype(np.float32)]
        )
        r = near_duplicate_clusters(X)
        assert len(r.representatives) <= 2500 + 5

    def test_reproducible_and_leaves_distinct_rows_alone(self):
        rng = np.random.default_rng(5)
        X = rng.standard_normal((5000, 32)).astype(np.float32)
        r = near_duplicate_clusters(X)
        assert r.n_removed == 0
        Y = np.concatenate([X, _jittered_copies(X / np.linalg.norm(X, axis=1, keepdims=True), 1, 0.998, rng)])
        a, b = near_duplicate_clusters(Y, seed=9), near_duplicate_clusters(Y, seed=9)
        assert a.n_removed > 4800
        assert np.array_equal(a.labels, b.labels)


class TestCrowdsMergeCompletely:
    """Stopping once a round merged under 1% of ALL rows left these half done."""

    def test_small_tight_group_inside_a_large_distinct_collection(self):
        rng = np.random.default_rng(10)
        X = rng.standard_normal((30_000, 64)).astype(np.float32)
        group = _jittered_copies(X[:1] / np.linalg.norm(X[:1]), 290, 0.9999, rng)
        r = near_duplicate_clusters(np.concatenate([X[1:], group]))
        assert len(np.unique(r.labels[-290:])) == 1
        assert len(r.representatives) == 30_000

    @pytest.mark.parametrize("n", [2000, 2100, 6000])  # either side of the exact comparison's limit
    def test_a_crowd_that_splits_while_merging(self, n):
        """Members sit at .995 to one centre, .990 to each other: joining two clusters often splits off others."""
        rng = np.random.default_rng(11)
        center = np.ones((1, 384), np.float32) / np.sqrt(384)
        X = _jittered_copies(center, n, 0.995, rng)
        r = near_duplicate_clusters(X, threshold=0.99)
        assert len(r.representatives) <= 60, len(r.representatives)
        assert _share_still_near(X, r, 0.99) <= 0.1
        moved = r.labels != np.arange(n)
        assert (X[moved] * X[r.labels[moved]]).sum(1).min() > 0.99 - 1e-5

    def test_many_rows_near_one_row_but_not_each_other(self):
        rng = np.random.default_rng(15)
        X = rng.standard_normal((20_000, 64)).astype(np.float32)
        hub = X[:1] / np.linalg.norm(X[:1])
        r = near_duplicate_clusters(np.concatenate([X[1:], hub, _jittered_copies(hub, 3000, 0.992, rng)]))
        assert len(np.unique(r.labels[-3001:])) <= 5

    def test_pairs_close_to_the_average_row(self):
        """Centring widens their angle most; one bit limit for all rows dropped them before the exact check."""
        rng = np.random.default_rng(12)
        common = np.zeros((1, 384), np.float32)
        common[0, 0] = 1.0
        near = _jittered_copies(common, 300, 0.998, rng)
        X = np.concatenate([_jittered_copies(common, 20_000, 0.9, rng), near, _jittered_copies(near, 1, 0.9925, rng)])
        r = near_duplicate_clusters(X, threshold=0.99)
        top = r.representatives[r.representatives >= 20_000]
        S = X[top] @ X[top].T
        np.fill_diagonal(S, -1.0)
        assert (S.max(1) > 0.99).sum() <= 15


def test_rows_beyond_every_internal_chunk_are_compared():
    """Fingerprints are made 50,000 rows at a time and pairs checked 100,000 at a time."""
    rng = np.random.default_rng(13)
    X = rng.standard_normal((60_000, 24)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    r = near_duplicate_clusters(np.concatenate([X, _jittered_copies(X, 1, 0.9999, rng)]), threshold=0.999)
    joined = r.labels[60_000:] == r.labels[:60_000]
    assert joined[:5000].mean() > 0.99 and joined[-5000:].mean() > 0.99


def test_the_row_standing_for_most_points_represents():
    """b is near both a and c, which are not near each other. Repeats decide who leads."""

    def at(degrees):
        return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))], np.float32)

    X = np.stack([at(0), at(7), at(14)] + [at(14)] * 5)
    assert near_duplicate_clusters(X).labels.tolist() == [0, 2, 2, 2, 2, 2, 2, 2]
    X = np.stack([at(0), at(7), at(14)] + [at(7)] * 5)
    assert near_duplicate_clusters(X).labels.tolist() == [1] * 8


def test_seed_decides_the_result_when_it_can_vary():
    """A crowd has many valid clusterings, so this fails if the seed is not used."""
    X = _jittered_copies(np.ones((1, 64), np.float32) / 8.0, 6000, 0.995, np.random.default_rng(16))
    a, b, c = (near_duplicate_clusters(X, seed=s).labels for s in (1, 1, 2))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


class TestFindingCandidates:
    """The parts that find pairs: failures here only lose a few pairs, which end-to-end tests can miss."""

    def test_window_and_shuffled_ties(self):
        from dyf.dedup import _candidate_pairs

        n = 200
        bits = np.zeros((n, 128), dtype=bool)  # all tied, so the neighbours depend on the shuffle alone
        words, limit = np.zeros((n, 2), np.uint64), np.zeros(n, np.int64)

        def count(n_tables, window):
            return len(
                _candidate_pairs(bits, words, np.arange(n), limit, n_tables, window, np.random.default_rng(0))[0]
            )

        assert count(1, 1) == n - 1
        assert count(1, 3) == (n - 1) + (n - 2) + (n - 3)
        assert count(5, 1) > 4 * (n - 1)

    def test_fingerprints_are_centred_with_a_limit_for_every_row(self):
        from dyf.dedup import _fingerprints

        rng = np.random.default_rng(17)
        common = np.zeros((1, 256), np.float32)
        common[0, 0] = 1.0
        X = np.concatenate([_jittered_copies(common, 4000, 0.8, rng), _jittered_copies(common, 20, 0.99, rng)])
        bits, limit = _fingerprints(X, np.arange(len(X)), 0.99, 128, rng)
        ones = bits[:4000].mean(0)
        assert ones.min() > 0.2 and ones.max() < 0.8  # uncentred, the common direction sets most bits for every row
        assert limit[-20:].min() > limit[:4000].max()  # closest to the mean, so the widest angles

    def test_exact_check_covers_every_chunk(self):
        from dyf.dedup import _pairs_above

        E = np.eye(4, dtype=np.float32)
        a, b = np.zeros(25, np.int64), np.arange(25) % 4
        assert np.array_equal(_pairs_above(E, a, b, 0.5, chunk=10), b == 0)


def test_zero_and_negative_zero_are_identical():
    X = np.array([[1.0, 0.0], [1.0, 2.0**-31], [1.0, -0.0]], np.float32)  # the middle row's bytes sort between the two
    assert near_duplicate_clusters(X, threshold=1.0).labels.tolist() == [0, 1, 0]


def test_threshold_one_merges_only_identical_rows():
    rng = np.random.default_rng(14)
    X = rng.standard_normal((1000, 32)).astype(np.float32)
    X = np.concatenate([X, X * (1 + 1e-4 * rng.standard_normal(X.shape).astype(np.float32))])
    assert near_duplicate_clusters(X, threshold=1.0).n_removed == 0


def test_identical_rows_merge_at_threshold_one():
    X = np.repeat(np.random.default_rng(6).standard_normal((5, 16)).astype(np.float32), 3, axis=0)
    assert len(near_duplicate_clusters(X, threshold=1.0).representatives) == 5


def test_non_finite_rows_are_singletons():
    X = _clustered(n_clusters=5, per=2)
    X[3] = np.nan
    X[7, 0] = np.inf
    r = near_duplicate_clusters(X)
    assert r.labels[3] == 3 and r.labels[7] == 7
    assert len(r.representatives) == 7  # three whole pairs, and the two broken pairs as four single rows


def test_old_bucket_settings_are_refused():
    """`n_bits` was bits per bucket (12). Taken as a fingerprint length it would ruin the result quietly."""
    X = _clustered(n_clusters=5, per=2)
    with pytest.raises(ValueError, match="multiple of 64"):
        near_duplicate_clusters(X, n_bits=12)
    with pytest.raises(ValueError, match="at least 1"):
        near_duplicate_clusters(X, window=0)


def test_bit_count_without_numpy_2(monkeypatch):
    from dyf import dedup

    rng = np.random.default_rng(7)
    a, b = rng.integers(0, 2**63, (500, 2), dtype=np.uint64), rng.integers(0, 2**63, (500, 2), dtype=np.uint64)
    expected = [sum(bin(int(x) ^ int(y)).count("1") for x, y in zip(p, q)) for p, q in zip(a, b)]
    assert dedup._bits_that_differ(a, b).tolist() == expected
    monkeypatch.delattr(np, "bitwise_count", raising=False)
    assert dedup._bits_that_differ(a, b).tolist() == expected


@pytest.mark.parametrize("scale", [1e-60, 1e-30, 1e-14, 1.0, 1e19, 1e30, 1e60])
def test_identical_rows_merge_at_any_scale(scale):
    X = np.random.default_rng(0).normal(size=(300, 16))
    X = np.concatenate([X, X]) * scale
    assert len(near_duplicate_clusters(X).representatives) == 300


def test_rows_without_a_direction_stay_single():
    X = np.ones((6, 4))
    X[1], X[2], X[3, 0], X[4, 0] = 0, 0, np.nan, np.inf
    assert near_duplicate_clusters(X).labels.tolist() == [0, 1, 2, 3, 4, 0]


def test_empty_result():
    r = near_duplicate_clusters(np.zeros((0, 4)))
    assert r.members() == {} and len(r.member_field()) == 0


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_series_fields_are_taken_by_position(library):
    lib = pytest.importorskip(library)
    X = np.random.default_rng(0).normal(size=(3, 8))
    X = np.concatenate([X, X[:2]])
    words = ["r0", "r1", "r2", "r3", "r4"]
    field = lib.Series(words, index=[4, 3, 2, 1, 0]) if library == "pandas" else lib.Series(words)
    assert dedup_for_index(X, {"a": field}).stored_fields["a"].tolist() == words[:3]


@pytest.mark.parametrize("name", ["orig_index", "dup_members"])
def test_bookkeeping_never_replaces_a_field(name):
    with pytest.raises(ValueError, match=name):
        dedup_for_index(np.ones((3, 4)), {name: [1, 2, 3]})

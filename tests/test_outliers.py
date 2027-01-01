"""Tests for dyf.outliers, and that the README's classifier calls exist."""

import re
from pathlib import Path

import numpy as np
import pytest

import dyf
from dyf import loneliness_scores

ROOT = Path(__file__).parent.parent


def _crowds(n=3000, d=32, groups=6, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(groups, d))
    return (centres[rng.integers(groups, size=n)] + 0.2 * rng.normal(size=(n, d))).astype(np.float32)


def _by_hand(X, k, sample_size, seed):
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    at = np.random.default_rng(seed).choice(len(X), min(sample_size, len(X)), replace=False)
    return np.array([1 - np.sort([U[i] @ U[j] for j in at if j != i])[-k:].mean() for i in range(len(X))])


@pytest.mark.parametrize("sample_size", [50, 10_000])
def test_matches_a_plain_loop(sample_size):
    X = _crowds(n=300)
    got = loneliness_scores(X, k=7, sample_size=sample_size, seed=3)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, _by_hand(X, 7, sample_size, 3), atol=1e-5)


def test_strays_rank_first():
    strays = np.random.default_rng(1).normal(size=(5, 32)).astype(np.float32)
    X = np.concatenate([_crowds(), strays])
    assert set(np.argsort(-loneliness_scores(X))[:5]) == set(range(3000, 3005))


def test_a_sampled_row_is_not_its_own_neighbour():
    """With every row sampled, a stray would otherwise find a perfect match: itself."""
    X = np.concatenate([np.tile([1.0, 0.0], (20, 1)), [[0.0, 1.0]]])
    scores = loneliness_scores(X, k=1, sample_size=21)
    np.testing.assert_allclose(scores, [0.0] * 20 + [1.0], atol=1e-6)


def test_row_length_does_not_matter():
    X = _crowds(n=500)
    scale = np.random.default_rng(2).choice([1e-25, 1.0, 1e25], size=(500, 1)).astype(np.float32)
    np.testing.assert_allclose(loneliness_scores(X * scale), loneliness_scores(X), atol=1e-5)


def test_broken_rows_score_nan_and_do_not_spoil_the_rest():
    X = _crowds(n=5000)
    X[[3, 4500]] = np.nan
    X[7, 0] = np.inf
    X[9] = 0
    scores = loneliness_scores(X, sample_size=5000)
    assert np.flatnonzero(np.isnan(scores)).tolist() == [3, 7, 4500]
    assert scores[9] == 1


def test_small_inputs():
    assert loneliness_scores(np.zeros((0, 4), np.float32)).shape == (0,)
    assert np.isnan(loneliness_scores(np.ones((1, 4)))).all()
    np.testing.assert_allclose(loneliness_scores(np.ones((3, 4))), 0, atol=1e-6)


def test_seed_and_input_left_alone():
    X = _crowds(n=2500)
    before = X.copy()
    a, b, c = (loneliness_scores(X, sample_size=100, seed=s) for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(X, before)


@pytest.mark.parametrize("bad", [{"k": 0}, {"sample_size": 1}])
def test_bad_arguments(bad):
    with pytest.raises(ValueError):
        loneliness_scores(np.ones((5, 4)), **bad)
    with pytest.raises(ValueError):
        loneliness_scores(np.ones(5))


@pytest.mark.parametrize("page", ["README.md", "docs/getting-started.qmd", "CLUSTERING_NOTES.md"])
def test_documented_classifier_calls_exist(page):
    """These pages called get_dense, get_bridge and get_orphans long after they were removed."""
    called = set(re.findall(r"\bclassifier\.(\w+)\(", (ROOT / page).read_text()))
    known = set(dir(dyf.DensityClassifier)) | set(dir(dyf.DensityClassifierFull))
    assert called and called <= known, called - known


@pytest.mark.parametrize("big", [1e39, 1e-60])
def test_float64_rows_outside_float32_range(big):
    X = _crowds(n=300).astype(np.float64)
    expected = loneliness_scores(X)
    X[7] *= big
    np.testing.assert_allclose(loneliness_scores(X), expected, atol=1e-5)

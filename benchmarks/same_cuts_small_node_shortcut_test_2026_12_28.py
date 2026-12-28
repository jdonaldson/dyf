"""Same cuts, cheaper: for nodes with fewer points than dimensions, get the main directions from the n x n matrix of products between
points instead of the d x d covariance. Mathematically the same directions, so quality should not change. Follow-up, no rules;
suggested by the cold reader of fast_directions_at_dyf_default_three_bits_test_2026_12_28.py.

"same"  nodes of at most d / 2 points use a full eigendecomposition of the n x n matrix; larger ones use dyf-core unchanged.
All at build_dyf_tree's default minimum leaf size of 4, real builder.

time     default threads, 2 builds each, lower kept; also whether the leaves are the same groups as dyf-core's
cluster  ARI on sets with labels: exact, same, the approximate quick solver on all points (3 seeds), and dyf-core's fit seeing
         a random 90% of each node (3 seeds) as the size of change that means nothing

Usage: ... time DATASET... | cluster DATASET...
"""

import json
import sys
import time

import fast_directions_at_dyf_default_three_bits_test_2026_12_28 as t
import numpy as np
from fast_directions_three_bits_followups_build_time_and_jitter_2026_12_28 import Jitter

import dyf


class Same(t.Quick):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.kw = kw

    def fit_raw_pca(self, X):
        n, d = X.shape
        if n > d // 2 or n <= self.bits:
            c = t.EXACT(**self.kw)
            c.fit_raw_pca(X)
            self.W, self.ids, self.sims, self.ev = (
                c.get_hyperplanes(),
                np.asarray(c.get_bucket_ids()),
                c.get_centroid_similarities(),
                c.get_eigenvalues(),
            )
            return
        k = min(self.bits, n - 1)
        nrm = np.sqrt(np.einsum("ij,ij->i", X, X))
        Z = X / np.where(nrm > 0, nrm, 1)[:, None]
        R = Z - Z.mean(0)
        e, U = np.linalg.eigh(R @ R.T)
        W = R.T @ U[:, ::-1][:, :k]
        W /= np.maximum(np.linalg.norm(W, axis=0), 1e-12)
        self.W, self.ev = W.T, e[::-1][:k]
        self.ids = ((Z @ W > 0) << np.arange(k)).sum(1)
        self.sims = np.zeros(n, np.float32)
        for b in np.unique(self.ids):
            i = np.flatnonzero(self.ids == b)
            c = Z[i].mean(0)
            self.sims[i] = Z[i] @ (c / max(float(np.linalg.norm(c)), 1e-12))


def use(fit, seed=0):
    t.use(fit if fit in ("exact", "all") else "fast", seed)
    if fit in ("same", "jitter"):
        t.dyf_rs.DensityClassifier = t.gate.DensityClassifier = Same if fit == "same" else Jitter


def timing(name):
    X = t.one.load(name)[0]
    s, L = {}, {}
    for r in range(2):
        for fit in ("exact", "same", "all") if r == 0 else ("all", "same", "exact"):
            use(fit, r)
            a = time.perf_counter()
            tree = dyf.build_dyf_tree(X, t.one.DEPTH, 3)
            s.setdefault(fit, []).append(time.perf_counter() - a)
            L[fit] = {v.tobytes(): len(v) for v in map(np.sort, t.leaves(tree))}
            del tree
    keep = {f: sum(c for v, c in L[f].items() if v in L["exact"]) / len(X) for f in ("same", "all")}
    b = {f: min(v) for f, v in s.items()}
    print(
        f"{name:13s} exact {b['exact']:.2f} s, same {b['same']:.2f} s ({b['exact'] / b['same']:.2f}x), all {b['all']:.2f} s ({b['exact'] / b['all']:.2f}x) | points in an identical leaf: same {keep['same']:.1%}, all {keep['all']:.1%}",
        flush=True,
    )
    (t.OUT / f"same_cuts_time_{name}.json").write_text(json.dumps(dict(seconds=s, identical=keep)))


def cluster(name):
    X, _, y = t.one.load(name)
    res = {}
    for fit, seeds in (("exact", 1), ("same", 1), ("all", 3), ("jitter", 3)):
        for seed in range(seeds):
            use(fit, 50 + seed)
            res.setdefault(fit, []).append(t.one.cluster_ari(X, t.one.tree(X, 3, 4, False), y)[0])
        print(
            f"{name:13s} ARI at min_leaf 4: {fit:6s} {np.round(res[fit], 3)} mean {np.mean(res[fit]):.3f}", flush=True
        )
    (t.OUT / f"same_cuts_cluster_{name}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    for n in sys.argv[2:]:
        dict(time=timing, cluster=cluster)[sys.argv[1]](n)

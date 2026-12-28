"""Follow-ups to fast_directions_at_dyf_default_three_bits_test_2026_12_28.py, written AFTER its results. No rules; verdicts stand.

time    Where build_dyf_tree's seconds go: inside dyf-core's fit, or in dyf's Python around it. Also times the builder with its
        per-point margin loop replaced by an equivalent dict(zip(...)), checking that the tree is identical.
jitter  How much recall moves when dyf-core's OWN fit sees a random 90% of each node's points (3 seeds): the size of change that
        means nothing about the solver.

Usage: ... time | jitter
"""

import inspect
import json
import sys
import time

import fast_directions_at_dyf_default_three_bits_test_2026_12_28 as t
import numpy as np

import dyf.dyf_tree as dt

spent = [0.0]


class Timed:
    def __init__(self, **kw):
        self.c = t.EXACT(**kw)

    def fit_raw_pca(self, X):
        a = time.perf_counter()
        self.c.fit_raw_pca(X)
        spent[0] += time.perf_counter() - a

    def __getattr__(self, k):
        return getattr(self.c, k)


class Jitter:
    def __init__(self, **kw):
        self.kw = kw

    def fit_raw_pca(self, X):
        c, n = t.EXACT(**self.kw), len(X)
        c.fit_raw_pca(X[np.sort(t.MODE["rng"].choice(n, max(4, int(0.9 * n)), replace=False))])
        p = X @ np.asarray(c.get_hyperplanes(), np.float32).T > 0
        self.ids = (p << np.arange(p.shape[1])).sum(1)

    def get_bucket_ids(self):
        return self.ids


def same(a, b):
    if (
        a["point_margin_map"] != b["point_margin_map"]
        or not np.array_equal(a["indices"], b["indices"])
        or len(a["children"]) != len(b["children"])
    ):
        return False
    return all(same(x, y) for x, y in zip(a["children"], b["children"]))


def timing():
    src = inspect.getsource(dt._build_dyf_tree)
    old = "    point_margin_map = {}\n    for i, gidx in enumerate(point_indices):\n        point_margin_map[int(gidx)] = float(centroid_sims[i])\n"
    assert src.count(old) == 1
    slow, space = dt._build_dyf_tree, dict(vars(dt))
    exec(
        src.replace(
            old, "    point_margin_map = dict(zip(point_indices.tolist(), np.asarray(centroid_sims).tolist()))\n"
        ),
        space,
    )  # noqa: S102
    quick, res = space["_build_dyf_tree"], {}
    for name in ("wiki_1024d", "arxiv", "swda", "oasst1", "arxiv_627409"):
        if name == "arxiv_627409":
            X, m = (
                np.array(
                    np.load(
                        t.one.HOME / ".cache/dyf_arxiv_628k_minilm_2026_12_27/arxiv_all_minilm_l6_v2_shuffled.npy",
                        mmap_mode="r",
                    )[1000:]
                ),
                t.saved("arxiv")["min_leaf"],
            )
        else:
            X, m = t.one.load(name)[0], t.saved(name)["min_leaf"]
        rows, kept = {k: [] for k in ("now", "in fit", "loop fixed", "loop fixed + fast fit")}, {}
        for r in range(3):
            for label in ("now", "loop fixed", "loop fixed + fast fit"):
                t.use("fast" if "fast" in label else "exact", r)
                if "fast" not in label:
                    t.dyf_rs.DensityClassifier, spent[0] = Timed, 0.0
                space["_build_dyf_tree"] = quick
                a = time.perf_counter()
                tree = (slow if label == "now" else quick)(X, np.arange(len(X)), t.one.DEPTH, 3, m, 42)
                rows[label].append(time.perf_counter() - a)
                if label == "now":
                    rows["in fit"].append(spent[0])
                if r == 0 and "fast" not in label:
                    kept[label] = tree
                del tree
            if r == 0:
                assert same(kept["now"], kept["loop fixed"]), "the faster loop changed the tree"
                kept.clear()
        res[name] = {k: float(np.median(v)) for k, v in rows.items()}
        v = res[name]
        print(
            name,
            {k: round(x, 2) for k, x in v.items()},
            f"| loop fixed {v['now'] / v['loop fixed']:.2f}x, plus fast fit {v['now'] / v['loop fixed + fast fit']:.2f}x, tree identical",
            flush=True,
        )
    (t.OUT / "followup_build_time.json").write_text(json.dumps(res))


def jitter():
    res = {}
    for name in t.one.SEARCH:
        X, Q, _ = t.one.load(name)
        nn, d = np.argpartition(-(Q @ X.T), t.one.NN, 1)[:, : t.one.NN], []
        for seed in range(3):
            t.use("fast", 100 + seed)
            t.gate.DensityClassifier = Jitter
            L = t.one.tree(X, 3, t.saved(name)["min_leaf"], False)
            d.append(
                float(t.gate.recall(np.argsort(-(Q @ t.one.centres(X, L).T), 1, kind="stable"), L, nn, len(X)).mean())
                - t.saved(name)["recall"]
            )
        res[name] = d
        print(f"{name:13s} mean {np.mean(d):+.3f}  seeds {np.round(d, 3)}", flush=True)
    print(
        f"mean over sets {np.mean([np.mean(v) for v in res.values()]):+.4f}, worst set {min(np.mean(v) for v in res.values()):+.4f}, worst run {min(min(v) for v in res.values()):+.4f}"
    )
    (t.OUT / "followup_jitter.json").write_text(json.dumps(res))


if __name__ == "__main__":
    dict(time=timing, jitter=jitter)[sys.argv[1]]()

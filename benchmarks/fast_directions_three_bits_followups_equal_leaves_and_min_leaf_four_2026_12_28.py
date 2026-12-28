"""Second follow-ups to fast_directions_at_dyf_default_three_bits_test_2026_12_28.py, prompted by its cold reader. No rules.

equal   Recall of fast and quick-solver-on-all-points trees against dyf-core's exact fit AT THE SAME NUMBER OF LEAVES, five new
        seeds: exact is built at seven minimum leaf sizes and read by interpolation at each tree's leaf count.
four    Build time (default threads, real build_dyf_tree) and recall at min_leaf_size=4, build_dyf_tree's actual default.
        Exact, fast, and the quick solver on all points; two builds each, the lower time kept.

Usage: ... equal DATASET... | four DATASET...
"""

import json
import sys
import time

import fast_directions_at_dyf_default_three_bits_test_2026_12_28 as t
import numpy as np

import dyf


def score(X, Q, nn, L):
    return float(t.gate.recall(np.argsort(-(Q @ t.one.centres(X, L).T), 1, kind="stable"), L, nn, len(X)).mean())


def near(X, Q):
    return np.argpartition(-(Q @ X.T), t.one.NN, 1)[:, : t.one.NN]


def equal(name):
    X, Q, _ = t.one.load(name)
    nn, m, line = near(X, Q), t.saved(name)["min_leaf"], []
    for f in (0.75, 0.83, 0.91, 1, 1.1, 1.2, 1.33):
        t.use("exact")
        L = t.one.tree(X, 3, round(m * f), False)
        line.append((len(L), score(X, Q, nn, L)))
    line.sort()
    x, y = np.log([a for a, _ in line]), [b for _, b in line]
    res = {"exact": line}
    for fit in ("fast", "all"):
        res[fit] = []
        for seed in range(20, 25):
            t.use(fit, seed)
            L = t.one.tree(X, 3, m, False)
            r = score(X, Q, nn, L)
            res[fit].append((len(L), r - t.saved(name)["recall"], r - float(np.interp(np.log(len(L)), x, y))))
        v = np.array(res[fit])
        out = int(((v[:, 0] < line[0][0]) | (v[:, 0] > line[-1][0])).sum())
        print(
            f"{name:13s} {fit:4s} leaves {v[:, 0].astype(int)} vs {t.saved(name)['leaves']}  same min_leaf {v[:, 1].mean():+.4f}  same leaves {v[:, 2].mean():+.4f} (sd {v[:, 2].std(ddof=1):.4f}, {out} outside range)",
            flush=True,
        )
    (t.OUT / f"followup_equal_leaves_{name}.json").write_text(json.dumps(res))


def four(name):
    X, Q, _ = t.one.load(name)
    nn, res = near(X, Q), {}
    for r in range(2):
        for fit in ("exact", "fast", "all") if r == 0 else ("all", "fast", "exact"):
            t.use(fit, 30 + r)
            a = time.perf_counter()
            tree = dyf.build_dyf_tree(X, t.one.DEPTH, 3)
            s = time.perf_counter() - a
            L = t.leaves(tree)
            res.setdefault(fit, []).append((s, len(L), score(X, Q, nn, L)))
    print(
        f"{name:13s} min_leaf 4: "
        + " | ".join(
            f"{f} {min(v)[0]:.2f} s, {v[0][1]} leaves, recall {np.mean([w[2] for w in v]):.3f}" for f, v in res.items()
        )
        + f" | fast {min(res['exact'])[0] / min(res['fast'])[0]:.2f}x, all {min(res['exact'])[0] / min(res['all'])[0]:.2f}x",
        flush=True,
    )
    (t.OUT / f"followup_min_leaf_four_{name}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    for n in sys.argv[2:]:
        dict(equal=equal, four=four)[sys.argv[1]](n)

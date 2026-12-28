"""Should build_dyf_tree cut at the node average (fit_centered_pca) instead of at 0 (fit_raw_pca) by default?

Rule fixed before running (2026-12-27): at num_bits=3 (the default), recall at equal scanning must be no worse than
-0.01 on EVERY dataset and at least +0.03 on at least TWO of the seven. num_bits=1 is reported, not gated.
Primary recall = mean over scan budgets of 1% and 3% of the points, leaves visited by centre cosine, 32 true cosine
neighbours, 1,000 held-out queries. Secondary: leaves visited by the tree's own margins.
Leaf counts are matched near n / 64 by bisecting min_leaf_size separately for each arm.

The /Volumes/Models bench was not mounted, so four of its seven datasets were replaced with local ones, chosen before
any result: CIFAR-100 CLIP, DailyDialog, Wikipedia (nomic) and sec10quant filings. lm_states (SmolLM2 hidden states)
is where the effect was found, so it is a reference and does not count toward the rule.

Usage: centred_cut_default_gate_2026_12_27.py run DATASET... | summary
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from dyf_rs import DensityClassifier

HOME, REPO = Path.home(), Path(__file__).resolve().parents[1]
BENCH, PROJ = HOME / ".cache/dyf_intent_bench", REPO.parent
OUT = HOME / ".cache/dyf_centred_cut_gate_2026_12_27"
GATED = ["mnist", "fashion_mnist", "ag_news", "cifar100", "dailydialog", "wikipedia", "sec10quant_filings"]
CAP, NQ, NN, DEPTH = 100_000, 1000, 32, 20


def load(name):
    if name in ("mnist", "fashion_mnist", "ag_news"):
        X = np.load(BENCH / f"{name}_X.npy")
    elif name == "dailydialog":
        X = np.load(BENCH / "dailydialog_X_bge_base.npy")
    elif name == "cifar100":
        X = np.load(REPO / "demo/cifar100.npz")["embeddings"]
    elif name == "wikipedia":
        X = np.load(PROJ / "semantic-proprioception-paper/experiments/data/wikipedia_nomic_embeddings.npy")
    elif name == "sec10quant_filings":
        X = np.load(PROJ / "sec10quant/data/filing_embeddings.npz")["embeddings"]
    else:
        X = np.load(HOME / ".cache/dyf_nn_growth_2026_12/news_fit.npz")["keys"].astype(np.float32)
        X -= X.mean(0)
    X = X[np.sort(np.random.default_rng(0).permutation(len(X))[: CAP + NQ])].astype(np.float32)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    X = (X / np.maximum(nrm, 1e-12))[nrm[:, 0] > 0]
    q = np.zeros(len(X), bool)
    q[np.random.default_rng(1).choice(len(X), NQ, replace=False)] = True
    return np.ascontiguousarray(X[~q]), X[q]


def grow(X, idx, depth, bits, m, centred, leaves, Q=None, cost=None, costs=None):
    """dyf's recursion and stopping rule with dyf-core's own fits; optionally the margin cost of each leaf per query."""

    def leaf():
        leaves.append(idx)
        if Q is not None:
            costs.append(cost)

    if depth == 0 or len(idx) < 2 * m:
        return leaf()
    c = DensityClassifier(embedding_dim=X.shape[1], num_bits=bits, seed=42, skip_isolation=True)
    (c.fit_centered_pca if centred else c.fit_raw_pca)(X[idx])
    b = np.asarray(c.get_bucket_ids()).astype(np.int64)
    u = np.unique(b)
    if len(u) <= 1:
        return leaf()
    if Q is not None:
        off = np.asarray(c.get_offsets(), np.float32) if centred else 0.0
        p = Q @ np.asarray(c.get_hyperplanes(), np.float32).T - off
    for v in u:
        k = None
        if Q is not None:
            side = (int(v) >> np.arange(p.shape[1])) & 1
            k = cost + np.where((p > 0) != side, np.abs(p), 0).sum(1)
        grow(X, idx[b == v], depth - 1, bits, m, centred, leaves, Q, k, costs)


def recall(order, leaves, nn, n):
    sz = np.array([len(v) for v in leaves])
    cell, pos = np.empty(n, int), np.empty(n, int)
    for j, v in enumerate(leaves):
        cell[v], pos[v] = j, np.random.default_rng(j).permutation(len(v))
    before = np.empty(order.shape)
    np.put_along_axis(before, order, np.cumsum(sz[order], 1) - sz[order], 1)
    rank = np.take_along_axis(before, cell[nn], 1) + pos[nn]
    return ((rank < 0.01 * n).mean(1) + (rank < 0.03 * n).mean(1)) / 2


def run(name):
    X, Q = load(name)
    n, res, t0 = len(X), {"n": len(X), "dim": X.shape[1]}, time.time()
    nn = np.argpartition(-(Q @ X.T), NN, 1)[:, :NN]
    for bits in (3, 1):
        per = {}
        for arm in ("origin", "average"):
            lo, hi, best = 2, 512, None
            for _ in range(8):
                m, L = int(round((lo * hi) ** 0.5)), []
                grow(X, np.arange(n), DEPTH, bits, m, arm == "average", L)
                gap = abs(len(L) - n / 64)
                if best is None or gap < best[0]:
                    best = (gap, m)
                if gap < 0.05 * n / 64 or hi - lo <= 1:
                    break
                lo, hi = (m, hi) if len(L) > n / 64 else (lo, m)
            m, L, K = best[1], [], []
            grow(X, np.arange(n), DEPTH, bits, m, arm == "average", L, Q, np.zeros(len(Q), np.float32), K)
            if name == "cifar100" and arm == "origin":  # the replica must be dyf's own tree
                import dyf

                size = lambda t: (  # noqa: E731
                    [len(t["indices"])] if not t["children"] else [s for c in t["children"] for s in size(c)]  # noqa: B023
                )  # noqa: E731
                assert sorted(size(dyf.build_dyf_tree(X, DEPTH, bits, m))) == sorted(len(v) for v in L)
            cen = np.stack([X[v].mean(0) for v in L])
            cen /= np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-9)
            sz = np.array([len(v) for v in L])
            r = recall(np.argsort(-(Q @ cen.T), 1, kind="stable"), L, nn, n)
            rm = recall(np.argsort(np.stack(K, 1), 1, kind="stable"), L, nn, n)
            per[arm] = r, rm
            res[f"{bits}/{arm}"] = {
                "leaves": len(L),
                "min_leaf": m,
                "largest": int(sz.max()),
                "in_oversized": float(sz[sz > max(512, 4 * m)].sum() / n),
                "recall": float(r.mean()),
                "recall_margin": float(rm.mean()),
            }
            print(f"[{time.time() - t0:4.0f}s] {name} bits {bits} {arm}: {res[f'{bits}/{arm}']}", flush=True)
        for j, key in enumerate(("diff", "diff_margin")):
            d = per["average"][j] - per["origin"][j]
            b = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
            res[f"{bits}/{key}"] = [float(d.mean()), *map(float, np.quantile(b, [0.025, 0.975]))]
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res))


def summary():
    R = {k: json.loads((OUT / f"{k}.json").read_text()) for k in [*GATED, "lm_states"]}
    for bits in (3, 1):
        print(
            f"\nnum_bits={bits}: leaves and largest leaf (origin > average) | recall origin > average, difference [95%] | difference by margins"
        )
        for k, r in R.items():
            o, a, d, e = (r[f"{bits}/{x}"] for x in ("origin", "average", "diff", "diff_margin"))
            print(
                f"{k:19s} {o['leaves']:5d} > {a['leaves']:5d}  {o['largest']:6d} > {a['largest']:4d} | {o['recall']:.3f} > {a['recall']:.3f}  {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]"
            )
    d = [R[k]["3/diff"][0] for k in GATED]
    print(
        "\nGATE at 3 bits: worst",
        round(min(d), 4),
        "| datasets at or above +0.03:",
        sum(v >= 0.03 for v in d),
        "->",
        "PASS" if min(d) >= -0.01 and sum(v >= 0.03 for v in d) >= 2 else "FAIL",
    )


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else [run(n) for n in sys.argv[2:]]

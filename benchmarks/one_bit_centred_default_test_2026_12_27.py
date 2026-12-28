"""Should dyf's default tree become 1 bit per level cut at the average, instead of 3 bits cut at 0?

Confirmatory test of a lead noticed post hoc in centred_cut_default_gate_2026_12_27.py. Rule fixed before running; the
new default must pass ALL THREE:
  SEARCH      eight datasets not used in that gate; same recall measure. No dataset worse than -0.01, and at least
              +0.03 on at least four of the eight.
  CLUSTERING  ARI against labels of dyf's shipped clustering (leaf-centroid Louvain k=10, resolution 1, then
              _reassign_points), averaged over three leaf sizes. Mean change over nine labelled sets at least -0.01,
              and no set worse than -0.05. Four of the nine appeared in the gate, but only for search.
  COST        build time: median ratio at most 2, worst at most 3, timed alone. Routing: plane products per point,
              median ratio at most 1.5.
3 bits cut at the average is reported alongside, not judged. Leaf counts are matched near n / 64 as in the gate.

Usage: one_bit_centred_default_test_2026_12_27.py run DATASET... | time | summary
"""

import json
import sys
import time
from pathlib import Path  # noqa: F401

import numpy as np
import polars as pl
from centred_cut_default_gate_2026_12_27 import BENCH, CAP, DEPTH, HOME, NN, NQ, PROJ, REPO, grow, recall

OUT = HOME / ".cache/dyf_one_bit_default_test_2026_12_27"
SEARCH = ["clinc150", "newsgroups20", "banking77", "swda", "wiki_1024d", "arxiv", "oasst1", "caltech101"]
CLUSTER = [
    "clinc150",
    "newsgroups20",
    "banking77",
    "swda",
    "caltech101",
    "mnist",
    "fashion_mnist",
    "ag_news",
    "cifar100",
]
ARMS = {"3bit_origin": (3, False), "1bit_average": (1, True), "3bit_average": (3, True)}
OLD, NEW = "3bit_origin", "1bit_average"


def load(name):
    meta = lambda c, f=name: pl.read_parquet(BENCH / f"{f}_meta.parquet")[c].to_numpy()  # noqa: E731
    doc, y = PROJ / "dyf-core/docs", None
    if name == "clinc150":
        X, y = np.load(BENCH / "clinc150_X_mpnet.npy"), meta("intent")
    elif name == "banking77":
        X, y = np.load(BENCH / "banking77_X_bge_base.npy"), meta("intent")
    elif name == "swda":
        X, y = np.load(BENCH / "swda_X_bge_small.npy"), meta("damsl_act_tag")
    elif name in ("newsgroups20", "mnist", "fashion_mnist", "ag_news"):
        X, y = np.load(BENCH / f"{name}_X.npy"), meta("intent")
    elif name == "cifar100":
        z = np.load(REPO / "demo/cifar100.npz")
        X, y = z["embeddings"], z["fine"]
    elif name == "caltech101":
        X, y = (
            np.load(doc / "caltech101_cache/embeddings.npy"),
            np.load(doc / "caltech101_cache/labels.npy", allow_pickle=True),
        )
    else:
        X = np.load(
            {
                "wiki_1024d": doc / "wiki_embeddings.npy",
                "arxiv": PROJ / "semantic-proprioception-paper/experiments/data/arxiv_nomic_embeddings.npy",
                "oasst1": PROJ / "semantic-proprioception/demo/benchmarks/oasst1_embeddings.npy",
            }[name],
            mmap_mode="r",
        )
    keep = np.sort(np.random.default_rng(0).permutation(len(X))[: CAP + NQ])
    X = np.asarray(X[keep], np.float32)
    nrm = np.linalg.norm(X, axis=1)
    ok = nrm > 0
    X = X[ok] / nrm[ok, None]
    q = np.zeros(len(X), bool)
    q[np.random.default_rng(1).choice(len(X), NQ, replace=False)] = True
    y = None if y is None else np.unique(np.asarray(y)[keep][ok][~q], return_inverse=True)[1]
    return np.ascontiguousarray(X[~q]), X[q], y


def tree(X, bits, m, centred):
    L = []
    grow(X, np.arange(len(X)), DEPTH, bits, m, centred, L)
    return L


def match(X, bits, centred):
    n, (lo, hi), best = len(X), (2, 512), (np.inf, 2)
    for _ in range(8):
        m = int(round((lo * hi) ** 0.5))
        k = len(tree(X, bits, m, centred))
        best = min(best, (abs(k - n / 64), m))
        if best[0] < 0.05 * n / 64 or hi - lo <= 1:
            break
        lo, hi = (m, hi) if k > n / 64 else (lo, m)
    return best[1]


def centres(X, L):
    c = np.stack([X[v].mean(0) for v in L])
    return (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def cluster_ari(X, L, y):
    from sklearn.metrics import adjusted_rand_score

    from dyf.agglomerate import _reassign_points, _run_louvain_on_centroids

    lab = np.unique(
        np.asarray(_run_louvain_on_centroids(centres(X, L), k=10, resolution=1.0, similarity_threshold=0.5)[0]),
        return_inverse=True,
    )[1]
    pt = np.empty(len(X), np.int32)
    for v, c in zip(L, lab):
        pt[v] = c
    pt = np.asarray(_reassign_points(pt, X))
    return float(adjusted_rand_score(y, pt)), len(np.unique(pt))


def run(name):
    X, Q, y = load(name)
    n, res, r, t0 = len(X), {"n": len(X), "dim": X.shape[1]}, {}, time.time()
    nn = np.argpartition(-(Q @ X.T), NN, 1)[:, :NN]
    for arm, (bits, cen) in ARMS.items():
        m = match(X, bits, cen)
        L = tree(X, bits, m, cen)
        o = res[arm] = {"min_leaf": m, "leaves": len(L), "largest": max(map(len, L))}
        if name in SEARCH:
            r[arm] = recall(np.argsort(-(Q @ centres(X, L).T), 1, kind="stable"), L, nn, n)
            o["recall"] = float(r[arm].mean())
        if name in CLUSTER:
            o["ari"], o["k"] = zip(
                *(
                    cluster_ari(X, v, y)
                    for v in (L, tree(X, bits, max(2, round(m * 0.67)), cen), tree(X, bits, round(m * 1.5), cen))
                )
            )
        print(f"[{time.time() - t0:4.0f}s] {name} {arm} {o}", flush=True)
    for arm in r:
        d = r[arm] - r[OLD]
        b = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
        res[arm]["recall_diff"] = [float(d.mean()), *map(float, np.quantile(b, [0.025, 0.975]))]
    (OUT / f"{name}.json").write_text(json.dumps(res))


def depth_products(X, bits, m, centred):
    """Plane products needed per point to reach its leaf, from the same recursion."""
    import centred_cut_default_gate_2026_12_27 as gate

    total, core = [0], gate.DensityClassifier

    class Counting:  # wraps the core classifier, which cannot be subclassed
        def __init__(self, **kw):
            self.c = core(**kw)

        def __getattr__(self, name):
            return getattr(self.c, name)

        def add(self, Z):  # a node that fails to split costs nothing at query time
            total[0] += len(Z) * bits * (len(np.unique(np.asarray(self.c.get_bucket_ids()))) > 1)

        def fit_raw_pca(self, Z):
            self.c.fit_raw_pca(Z)
            self.add(Z)

        def fit_centered_pca(self, Z):
            self.c.fit_centered_pca(Z)
            self.add(Z)

    gate.DensityClassifier = Counting
    try:
        tree(X, bits, m, centred)
    finally:
        gate.DensityClassifier = core
    return total[0] / len(X)


def timing():
    res = {}
    for name in SEARCH:
        X, _, _ = load(name)
        done, res[name] = json.loads((OUT / f"{name}.json").read_text()), {}
        for arm, (bits, cen) in ARMS.items():
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                tree(X, bits, done[arm]["min_leaf"], cen)
                ts.append(time.perf_counter() - t)
            res[name][arm] = {"build_s": float(np.median(ts))}
            res[name][arm]["products"] = depth_products(X, bits, done[arm]["min_leaf"], cen)
        print(name, res[name], flush=True)
    (OUT / "timing.json").write_text(json.dumps(res))


def summary():
    R = {k: json.loads((OUT / f"{k}.json").read_text()) for k in dict.fromkeys(SEARCH + CLUSTER)}
    T = json.loads((OUT / "timing.json").read_text())
    print("SEARCH: recall 3bit@0 > 1bit@avg, difference [95%] | 3bit@avg difference | leaves")
    ds = []
    for k in SEARCH:
        r = R[k]
        d = r[NEW]["recall_diff"]
        ds.append(d[0])
        print(
            f"  {k:13s} {r[OLD]['recall']:.3f} > {r[NEW]['recall']:.3f}  {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {r['3bit_average']['recall_diff'][0]:+.3f} | {r[OLD]['leaves']} > {r[NEW]['leaves']}, largest {r[OLD]['largest']} > {r[NEW]['largest']}"
        )
    p1 = min(ds) >= -0.01 and sum(d >= 0.03 for d in ds) >= 4
    print(f"  worst {min(ds):+.3f}; {sum(d >= 0.03 for d in ds)}/8 at +0.03 or more -> {'PASS' if p1 else 'FAIL'}")
    print("CLUSTERING: mean ARI 3bit@0 > 1bit@avg (3bit@avg) | per leaf size | clusters found")
    cs = []
    for k in CLUSTER:
        a = {m: np.array(R[k][m]["ari"]) for m in ARMS}
        cs.append(a[NEW].mean() - a[OLD].mean())
        print(
            f"  {k:13s} {a[OLD].mean():.3f} > {a[NEW].mean():.3f} ({a['3bit_average'].mean():.3f})  {cs[-1]:+.3f} | {a[OLD].round(3)} > {a[NEW].round(3)} | {R[k][OLD]['k']} > {R[k][NEW]['k']}"
        )
    p2 = np.mean(cs) >= -0.01 and min(cs) >= -0.05
    print(f"  mean {np.mean(cs):+.3f}, worst {min(cs):+.3f} -> {'PASS' if p2 else 'FAIL'}")
    print("COST: build seconds and ratio | plane products per point and ratio")
    b, q = [], []
    for k, t in T.items():
        o, w = t[OLD], t[NEW]
        b.append(w["build_s"] / o["build_s"])
        q.append(w["products"] / o["products"])
        print(
            f"  {k:13s} {o['build_s']:.2f} > {w['build_s']:.2f} x{b[-1]:.2f} | {o['products']:.1f} > {w['products']:.1f} x{q[-1]:.2f}"
        )
    p3 = np.median(b) <= 2 and max(b) <= 3 and np.median(q) <= 1.5
    print(
        f"  build median x{np.median(b):.2f} worst x{max(b):.2f}; routing median x{np.median(q):.2f} -> {'PASS' if p3 else 'FAIL'}"
    )
    print("OVERALL", "PASS" if p1 and p2 and p3 else "FAIL")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"summary": summary, "time": timing}[sys.argv[1]]() if len(sys.argv) == 2 else [run(k) for k in sys.argv[2:]]

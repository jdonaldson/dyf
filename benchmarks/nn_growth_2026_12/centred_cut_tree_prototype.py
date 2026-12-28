"""Prototype of offset cuts for dyf trees (development only, descriptive). Same directions as dyf; only the cut moves.

  centred_cut_tree_prototype.py build ARM           trees near 1,031 leaves (dyf's tree1) on the warm-up states
  centred_cut_tree_prototype.py memory ARM STREAM.. fixed-tree token-count memory, as experiment 1's dyf_fixed arm
  centred_cut_tree_prototype.py score               index quality, and memory gain against dyf_fixed / kmeans_fixed

Arms: origin (dyf's rule, must reproduce build_dyf_tree), mean, valley (deepest density valley with >= 5% per side,
else mean), rescue (origin unless a side has < 5% of the points, then mean).
"""

import pickle  # noqa: I001
import sys
import time

import numpy as np
from dyf_rs import DensityClassifier
from stream_memory_arms import C, W, Tree, leaf_centres, load, pieces, tree_leaves

ARMS = ("origin", "mean", "valley", "rescue")
STREAMS = [f"{o}-{s}" for o in ("SXPS", "XPSX", "PSXP") for s in (0, 1)]
TARGET, DEPTH, SIDE = 1031, 20, 0.05


def valley_cut(p):
    s = np.sort(p)
    lo, hi = s[int(SIDE * len(s))], s[int((1 - SIDE) * len(s))]
    bw = 0.9 * min(p.std(), np.subtract(*np.quantile(p, [0.75, 0.25])) / 1.34) * len(p) ** -0.2
    if not (hi > lo and bw > 0):
        return p.mean()
    g = np.linspace(s[0], s[-1], 256)
    h, e = np.histogram(p, 1024)
    f = (np.exp(-0.5 * ((g[:, None] - (e[1:] + e[:-1]) / 2) / bw) ** 2) * h).sum(1)
    low = np.minimum(np.maximum.accumulate(f), np.maximum.accumulate(f[::-1])[::-1])
    depth = np.where((g >= lo) & (g <= hi), 1 - f / low, 0)
    i = int(np.argmax(depth))
    return g[i] if depth[i] > 0.05 else p.mean()


def cut(p, arm):
    if arm == "origin":
        return 0.0
    if arm == "mean":
        return float(p.mean())
    if arm == "valley":
        return float(valley_cut(p))
    share = (p > 0).mean()
    return 0.0 if min(share, 1 - share) >= SIDE else float(p.mean())


def grow(X, idx, depth, m, arm):
    leaf = {"children": [], "indices": idx}
    if depth == 0 or len(idx) < 2 * m:
        return leaf
    c = DensityClassifier(embedding_dim=X.shape[1], num_bits=1, seed=42, skip_isolation=True)
    Z = X[idx]
    c.fit_raw_pca(Z)
    w = np.asarray(c.get_hyperplanes(), np.float32)
    p = Z @ w[0]
    b = cut(p, arm)
    up = p > b
    if up.all() or not up.any():
        return leaf
    kids = [grow(X, idx[side], depth - 1, m, arm) for side in (~up, up)]
    return {"children": kids, "indices": idx, "hyperplanes": w, "offset": b, "bucket_id_to_child": {0: 0, 1: 1}}


def build(arm):
    X, *_ = load("news_fit")
    lo, hi, best, t0 = 8, 512, None, time.time()
    for _ in range(8):
        m = (lo + hi) // 2
        t = grow(X, np.arange(len(X)), DEPTH, m, arm)
        n = len(tree_leaves(t))
        if best is None or abs(n - TARGET) < abs(best[0] - TARGET):
            best = (n, m, t)
        lo, hi = (m, hi) if n > TARGET else (lo, m)
    pickle.dump(best, open(C / f"cut_tree_{arm}.pkl", "wb"))
    print(arm, "leaves", best[0], "min_leaf", best[1], f"{time.time() - t0:.0f}s", flush=True)


class OffsetTree(Tree):
    def __init__(self, t, X, y):
        self.tree = t
        super().__init__(t, X, y)

    def start(self, X, y):
        b = []

        def walk(n):  # same visiting order as Tree.__init__
            b.append(n.get("offset", 0.0))
            for c in n["children"]:
                walk(c)

        walk(self.tree)
        assert len(b) == len(self.b)
        self.b = b
        super().start(X, y)


def memory(arm, streams):
    X0, y0, _, mean = load("news_fit")
    t = pickle.load(open(C / f"cut_tree_{arm}.pkl", "rb"))[2]
    for s in streams:
        parts = [load(p, mean) for p in pieces(s)]
        X, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]).tolist()
        m = OffsetTree(t, X0, y0.tolist())
        F, N = np.empty(len(y)), np.empty(len(y))
        for a in range(0, len(y), W):
            q = slice(a, a + W)
            c = m.route(X[q])
            F[q], N[q] = m.read(c, y[q])
            m.update(X[q], y[q], c, np.zeros(W))
        np.savez(C / f"arm_{s}_cut_{arm}.npz", F=F, N=N)
        print(s, arm, "done", flush=True)


def score():
    X, _, _, mean = load("news_fit")
    dev = sorted({p for s in STREAMS for p in pieces(s)})
    Q = np.concatenate([load(p, mean)[0][16::256] for p in dev])
    nn = np.concatenate([np.argpartition(-(q @ X.T), 32, 1)[:, :32] for q in np.array_split(Q, 12)])
    fits = pickle.load(open(C / "fits.pkl", "rb"))
    km = fits["km1"]
    parts = {"dyf today": [np.asarray(v["indices"]) for v in tree_leaves(fits["tree1"])]}
    cen = {"dyf today": leaf_centres(fits["tree1"], X)}
    for a in ARMS:
        t = pickle.load(open(C / f"cut_tree_{a}.pkl", "rb"))[2]
        parts[a], cen[a] = [v["indices"] for v in tree_leaves(t)], leaf_centres(t, X)
    lab = ((km**2).sum(1) - 2 * X @ km.T).argmin(1)
    parts["k-means"], cen["k-means"] = [np.flatnonzero(lab == j) for j in range(len(km))], km
    print(
        f"{len(Q)} dev queries; recall of 32 true neighbours when exactly 1% / 3% / 10% of states are scanned, leaves by centre cosine"
    )
    for n, P in parts.items():
        sz = np.array([len(v) for v in P])
        cell, pos = np.empty(len(X), int), np.empty(len(X), int)
        for j, v in enumerate(P):
            cell[v], pos[v] = j, np.random.default_rng(j).permutation(len(v))
        c = cen[n] / np.maximum(np.linalg.norm(cen[n], axis=1, keepdims=True), 1e-9)
        o = np.argsort(-(Q @ c.T), 1)
        before = np.empty(o.shape)
        np.put_along_axis(before, o, np.cumsum(sz[o], 1) - sz[o], 1)
        rank = np.take_along_axis(before, cell[nn], 1) + pos[nn]
        r = [(rank < f * len(X)).mean() for f in (0.01, 0.03, 0.1)]
        print(
            f"  {n:10s} leaves {len(P):4d} largest {sz.max():5d}  states in leaves over 500: {sz[sz > 500].sum() / len(X):.3f}  recall {r[0]:.3f} {r[1]:.3f} {r[2]:.3f}"
        )

    lm = {
        s: np.concatenate([np.load(C / f"{p}.npz")["lp"] for p in pieces(s)]).astype(float) for s in ["tune", *STREAMS]
    }

    def loss(s, a, lam, tau):
        z = np.load(C / f"arm_{s}_{a}.npz")
        w = lam * z["N"] / np.maximum(z["N"] + tau, 1e-9)
        return -np.log((1 - w) * np.exp(lm[s]) + w * z["F"])

    blk = np.concatenate([[f"{p}:{i // 5120}" for p in pieces(s) for i in range(196 * W)] for s in STREAMS])
    inv = np.unique(blk, return_inverse=True)[1]
    k = inv.max() + 1
    bw = np.random.default_rng(0).multinomial(k, np.ones(k) / k, 2000)
    G = {}
    for a in ["dyf_fixed", "kmeans_fixed", *(f"cut_{x}" for x in ARMS)]:
        grid = [(lam, tau) for lam in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4) for tau in (0, 1, 4, 16, 64, 256, 1024)]
        st = min(grid, key=lambda g: loss("tune", a, *g).mean())
        G[a] = np.concatenate([-lm[s] - loss(s, a, *st) for s in STREAMS])
        out = f"  {a:13s} setting {st} gain {G[a].mean():+.4f}"
        for ref in ("dyf_fixed", "kmeans_fixed"):
            if a not in ("dyf_fixed", "kmeans_fixed"):
                d = G[a] - G[ref]
                b = (bw @ np.bincount(inv, d)) / (bw @ np.bincount(inv))
                out += f" | vs {ref} {d.mean():+.4f} [{np.quantile(b, 0.025):+.4f}, {np.quantile(b, 0.975):+.4f}] {(d.reshape(6, -1).mean(1) > 0).sum()}/6"
        print(out, flush=True)


if __name__ == "__main__":
    {"build": lambda: build(sys.argv[2]), "memory": lambda: memory(sys.argv[2], sys.argv[3:]), "score": score}[
        sys.argv[1]
    ]()

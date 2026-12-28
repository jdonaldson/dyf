"""Runtime of origin vs average cuts: build, routing, and states scanned per search at equal recall. Medians of 3."""

import pickle
import time

import numpy as np
from dyf_rs import DensityClassifier
from stream_memory_arms import C, leaf_centres, load, tree_leaves

X, _, _, mean = load("news_fit")
Q = np.concatenate([load(p, mean)[0][16::256] for p in ("S0", "S2", "X0", "X2", "P0", "P2")])
nn = np.argpartition(-(Q @ X.T), 32, 1)[:, :32]


def timed(f, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
    return np.median(ts), out


def grow(idx, depth, m, centred, stat):
    """Same recursion and core fits as build_dyf_tree; only the fit method differs."""
    if depth == 0 or len(idx) < 2 * m:
        return 1
    c = DensityClassifier(embedding_dim=X.shape[1], num_bits=1, seed=42, skip_isolation=True)
    (c.fit_centered_pca if centred else c.fit_raw_pca)(X[idx])
    stat[0] += 1
    stat[1] += len(idx)
    b = np.asarray(c.get_bucket_ids())
    if b.min() == b.max():
        return 1
    return sum(grow(idx[b == v], depth - 1, m, centred, stat) for v in (0, 1))


def flatten(t):
    w, off, kid = [], [], []

    def add(n):
        i = len(w)
        w.append(np.zeros(X.shape[1], np.float32)), off.append(0.0), kid.append((i, i))
        if n["children"]:
            w[i], off[i] = np.asarray(n["hyperplanes"], np.float32)[0], n["offset"]
            kid[i] = tuple(add(c) for c in n["children"])
        return i

    add(t)
    return np.stack(w), np.array(off, np.float32), np.array(kid)


def route(w, off, kid, use_offset):
    node, steps = np.zeros(len(Q), int), 0
    while True:
        live = np.flatnonzero(kid[node, 0] != node)
        if not len(live):
            return steps / len(Q)
        steps += len(live)
        n = node[live]
        p = np.einsum("ij,ij->i", Q[live], w[n])
        node[live] = kid[n, (p > (off[n] if use_offset else 0)).astype(int)]


def scanned(P, cen):
    """Mean states scanned to reach recall targets, leaves visited in centre-cosine order."""
    sz = np.array([len(v) for v in P])
    cell, pos = np.empty(len(X), int), np.empty(len(X), int)
    for j, v in enumerate(P):
        cell[v], pos[v] = j, np.random.default_rng(j).permutation(len(v))
    c = cen / np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-9)
    o = np.argsort(-(Q @ c.T), 1)
    before = np.empty(o.shape)
    np.put_along_axis(before, o, np.cumsum(sz[o], 1) - sz[o], 1)
    rank = np.take_along_axis(before, cell[nn], 1) + pos[nn]
    return [int(np.quantile(rank, r)) + 1 for r in (0.8, 0.9, 0.95)]


print("BUILD (dyf-core fits, min_leaf 50)")
for name, cen in (("origin", False), ("average", True)):
    st = [0, 0]
    s, n = timed(lambda c=cen, st=st: (st.__setitem__(slice(None), [0, 0]), grow(np.arange(len(X)), 20, 50, c, st))[1])
    print(f"  {name:8s} {s:.2f}s  leaves {n}  splits tried {st[0]}  states processed {st[1] / 1e3:.0f}k", flush=True)

print(f"ROUTING ({len(Q)} queries, numpy)")
for a in ("origin", "mean"):
    f = flatten(pickle.load(open(C / f"cut_tree_{a}.pkl", "rb"))[2])
    s0, d = timed(lambda: route(*f, False), 5)  # noqa: B023
    s1, d1 = timed(lambda: route(*f, True), 5)  # noqa: B023
    print(
        f"  {a:8s} tree: mean depth {d1:.1f}; with offset {1e6 * s1 / len(Q):.2f} us/query"
        + (f"; without {1e6 * s0 / len(Q):.2f}" if a == "origin" else "")
    )
    print(f"           extra storage {f[1].nbytes / 1024:.1f} KB on {f[0].nbytes / 1e6:.1f} MB of planes")

print("SEARCH: states scanned (of 70,144) for 80 / 90 / 95% of true neighbours")
fits = pickle.load(open(C / "fits.pkl", "rb"))
for a in ("origin", "mean"):
    t = pickle.load(open(C / f"cut_tree_{a}.pkl", "rb"))[2]
    print(f"  {a:8s}", scanned([v["indices"] for v in tree_leaves(t)], leaf_centres(t, X)))
km = fits["km1"]
lab = ((km**2).sum(1) - 2 * X @ km.T).argmin(1)
print("  k-means ", scanned([np.flatnonzero(lab == j) for j in range(len(km))], km))

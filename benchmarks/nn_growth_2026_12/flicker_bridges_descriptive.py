"""Descriptive, development pieces only, NOT pre-registered: do points that flicker between cells mean anything?

Outcomes fixed before the probe (2026-12-27, in conversation): next-token model loss; per-token kNN gain
(experiment 1's exact all-past-states memory, lam .1, T .02); and being in the first 40 windows (20,480
tokens) after a domain switch. The bar: information beyond the model's own entropy and top probability,
beyond local density (mean cosine to the 32 nearest warm-up states, the free byproduct), and beyond the same
features built from k-means.

R refits, each on a different 80% subsample of the warm-up with a different seed. Every sampled token is
routed to a cell, and so are its 32 exact nearest warm-up states. together_r = share of those neighbours in
the token's cell. Features: mean over refits (low = split from its neighbours) and sd over refits (flicker).
Fit on sample 0 (pieces *0, *1 and streams -0), scored on sample 1 (pieces *2, *3 and streams -1).

Usage: flicker_bridges_descriptive.py [STRIDE] [DEVICE] [R]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stream_memory_arms import C, W, load, pieces, tree_leaves

import dyf

STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 8
DEV = sys.argv[2] if len(sys.argv) > 2 else "mps"
R = int(sys.argv[3]) if len(sys.argv) > 3 else 5
NN, LEAVES, SUB = 32, 1024, 0.8
LAM, TEMP, SWITCH = 0.1, 0.02, 40 * W
STREAMS = [f"{o}-{s}" for o in ("SXPS", "XPSX", "PSXP") for s in (0, 1)]
OUT = Path(__file__).parent / "flicker-bridges-descriptive-dev-2026-12-27.json"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def tt(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)


def nearest(Z, c, chunk=32768):
    cn = (c * c).sum(1)
    return torch.cat([(cn[None] - 2 * Z[a : a + chunk] @ c.T).argmin(1) for a in range(0, len(Z), chunk)])


def kmeans(Z, k, iters=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = Z[torch.randperm(len(Z), generator=g)[:k].to(DEV)].clone()
    for _ in range(iters):
        a = nearest(Z, c)
        s = torch.zeros_like(c).index_add_(0, a, Z)
        n = torch.zeros(k, device=DEV).index_add_(0, a, torch.ones(len(Z), device=DEV))[:, None]
        c = torch.where(n > 0, s / n.clamp(min=1), c)
    return c


def router(tree):
    """sign(w.x) at each node, as stream_memory_arms.Tree.route; returns leaf rank in tree_leaves order."""
    w, kid, rank = [], [], {}

    def add(node):
        i = len(w)
        w.append(None)
        kid.append(None)
        if node["children"]:
            w[i] = np.asarray(node["hyperplanes"], np.float32)[0]
            ks = [add(c) for c in node["children"]]
            m = node["bucket_id_to_child"]
            kid[i] = (ks[m[0]], ks[m[1]])
        else:
            rank[i] = len(rank)
        return i

    add(tree)

    def route(X):
        leaf = np.empty(len(X), np.int64)
        stack = [(0, np.arange(len(X)))]
        while stack:
            i, r = stack.pop()
            if kid[i] is None:
                leaf[r] = rank[i]
                continue
            up = X[r] @ w[i] > 0
            for side in (0, 1):
                q = r[up == side]
                if len(q):
                    stack.append((kid[i][side], q))
        return leaf

    return route


X0, y0, _, mean = load("news_fit")
X0t = tt(X0)
n0 = len(X0)

# ---- refits ----
dyf_cells, km_cells, min_leaf = [], [], None
for r in range(R):
    sub = np.sort(np.random.default_rng(100 + r).choice(n0, int(SUB * n0), replace=False))
    Xs = X0[sub]
    if min_leaf is None:  # bisect min_leaf_size once, on the first subsample, to hit ~LEAVES leaves
        lo, hi, best = 8, 1024, None
        for _ in range(9):
            m = (lo + hi) // 2
            t = dyf.build_dyf_tree(Xs, max_depth=20, num_bits=1, min_leaf_size=m, seed=r)
            n = len(tree_leaves(t))
            if best is None or abs(n - LEAVES) < abs(best[0] - LEAVES):
                best = (n, m, t)
            lo, hi = (m, hi) if n > LEAVES else (lo, m)
        min_leaf, t = best[1], best[2]
    else:
        t = dyf.build_dyf_tree(Xs, max_depth=20, num_bits=1, min_leaf_size=min_leaf, seed=r)
    route = router(t)
    own = np.empty(len(Xs), np.int64)
    for j, leaf in enumerate(tree_leaves(t)):
        own[np.asarray(leaf["indices"])] = j
    agree = float((route(Xs) == own).mean())
    sizes = np.bincount(own)
    log(
        f"refit {r}: dyf leaves {len(sizes)} (min_leaf {min_leaf}), largest {sizes.max()}, routing agrees with tree on {agree:.4f} of its points"
    )
    dyf_cells.append(route)
    c = kmeans(tt(Xs), len(sizes), seed=r)
    km_cells.append(lambda X, c=c: nearest(tt(X), c).cpu().numpy())
    log(f"refit {r}: k-means {len(sizes)} cells")

warm_cells = {"dyf": [f(X0) for f in dyf_cells], "kmeans": [f(X0) for f in km_cells]}


# ---- per-piece features on sampled tokens ----
def piece_features(p):
    x, y, lp, _ = load(p, mean)
    pos = np.arange(STRIDE // 2, len(x), STRIDE)
    q = x[pos]
    sims, idx = [], []
    for a in range(0, len(q), 4096):
        s, i = (tt(q[a : a + 4096]) @ X0t.T).topk(NN, 1)
        sims.append(s.cpu().numpy())
        idx.append(i.cpu().numpy())
    sims, idx = np.concatenate(sims), np.concatenate(idx)
    f = {"pos": pos, "loss": -lp[pos].astype(np.float64), "density": sims.mean(1)}
    for part, fns in (("dyf", dyf_cells), ("kmeans", km_cells)):
        tog = np.stack([(warm_cells[part][r][idx] == fns[r](q)[:, None]).mean(1) for r in range(R)], 1)
        f[f"{part}_together"], f[f"{part}_flicker"] = tog.mean(1), tog.std(1)
        big = [np.bincount(warm_cells[part][r]).argmax() for r in range(R)]
        f[f"{part}_biggest"] = np.mean([fns[r](q) == big[r] for r in range(R)], 0)
    assert (pos % W > 0).all()
    f["token"] = y[pos - 1]  # current input token (the previous target in the same window)
    conf = np.load(C / f"{p}_confidence.npz")
    f["entropy"], f["top"] = conf["entropy"][pos].astype(np.float64), conf["top"][pos].astype(np.float64)
    return f


need = sorted({p for s in STREAMS for p in pieces(s)})
assert not any("f" in p for p in need), need
F = {}
for p in need:
    F[p] = piece_features(p)
    log(
        p,
        "tokens",
        len(F[p]["pos"]),
        "dyf together",
        F[p]["dyf_together"].mean().round(3),
        "kmeans together",
        F[p]["kmeans_together"].mean().round(3),
    )

np.savez(C / "flicker_features_dev.npz", **{f"{p}/{k}": v for p in need for k, v in F[p].items()})


def stack(keys, rows):
    return np.column_stack([np.concatenate([r[k] for r in rows]) for k in keys])


# ---- per-stream rows: add kNN gain and the switch flag ----
def stream_rows(s):
    z = np.load(C / f"arm_{s}_knn.npz")
    rows = []
    for seg, p in enumerate(pieces(s)):
        f = dict(F[p])
        g = seg * 100_352 + f["pos"]
        S, M = z["S"][g].astype(np.float64), z["M"][g]
        w = np.exp((S - S.max(1, keepdims=True)) / TEMP)
        pm = (w * M).sum(1) / w.sum(1)
        plm = np.exp(-f["loss"])
        f["knn_gain"] = np.log((1 - LAM) * plm + LAM * pm) + f["loss"]
        f["after_switch"] = ((seg > 0) & (f["pos"] < SWITCH)).astype(np.float64)
        rows.append(f)
    return rows


BASE = ["entropy", "top", "density"]
SETS = {
    "model": ["entropy", "top"],
    "model+density": BASE,
    "+dyf": BASE + ["dyf_together", "dyf_flicker"],
    "+kmeans": BASE + ["kmeans_together", "kmeans_flicker"],
    "+both": BASE + ["dyf_together", "dyf_flicker", "kmeans_together", "kmeans_flicker"],
}


def design(rows, keys):
    X = stack(keys, rows)
    if "entropy" in keys:
        X = np.column_stack([X, X[:, 0] ** 2])
    return np.column_stack([np.ones(len(X)), X])


def auc(score, label):
    r = np.argsort(np.argsort(score)) + 1.0
    n1 = label.sum()
    n0_ = len(label) - n1
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0_))


res = {}
for outcome, level in (("loss", "piece"), ("knn_gain", "stream"), ("after_switch", "stream")):
    if level == "piece":
        tr = [F[p] for p in need if p[1] in "01"]
        te = [F[p] for p in need if p[1] in "23"]
    else:
        tr = [r for s in STREAMS if s.endswith("-0") for r in stream_rows(s)]
        te = [r for s in STREAMS if s.endswith("-1") for r in stream_rows(s)]
    ytr, yte = stack([outcome], tr)[:, 0], stack([outcome], te)[:, 0]
    out = {}
    for name, keys in SETS.items():
        A, B = design(tr, keys), design(te, keys)
        mu, sd = A[:, 1:].mean(0), A[:, 1:].std(0) + 1e-12
        A[:, 1:], B[:, 1:] = (A[:, 1:] - mu) / sd, (B[:, 1:] - mu) / sd
        beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
        pred = B @ beta
        r2 = 1 - ((yte - pred) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
        out[name] = {"heldout_r2": float(r2)}
        if outcome == "after_switch":
            out[name]["heldout_auc"] = auc(pred, yte)
    # descriptive: outcome mean by quintile of dyf / kmeans togetherness, held-out sample
    for part in ("dyf", "kmeans"):
        tog = stack([f"{part}_together"], te)[:, 0]
        qs = np.quantile(tog, [0.2, 0.4, 0.6, 0.8])
        b = np.searchsorted(qs, tog, side="right")
        out[f"{part}_quintile_means"] = [float(yte[b == i].mean()) for i in range(5)]
        out[f"{part}_quintile_edges"] = qs.tolist()
    res[outcome] = out
    print(f"\n{outcome} (held out, n={len(yte)}, mean {yte.mean():.4f})")
    for name in SETS:
        extra = f"  auc {out[name]['heldout_auc']:.4f}" if "heldout_auc" in out[name] else ""
        print(f"  {name:14s} R2 {out[name]['heldout_r2']:+.5f}{extra}")
    for part in ("dyf", "kmeans"):
        print(
            f"  {part:7s} by togetherness quintile (low = split from neighbours):",
            " ".join(f"{v:+.4f}" for v in out[f"{part}_quintile_means"]),
        )

corr = {}
allrows = [F[p] for p in need]
for a, b in (
    ("dyf_together", "kmeans_together"),
    ("dyf_flicker", "kmeans_flicker"),
    ("dyf_together", "density"),
    ("dyf_flicker", "dyf_together"),
):
    corr[f"{a}~{b}"] = float(np.corrcoef(stack([a], allrows)[:, 0], stack([b], allrows)[:, 0])[0, 1])
print("\ncorrelations:", json.dumps({k: round(v, 3) for k, v in corr.items()}))
json.dump(
    {"stride": STRIDE, "refits": R, "min_leaf": min_leaf, "results": res, "correlations": corr},
    open(OUT, "w"),
    indent=1,
)
log("wrote", OUT.name)

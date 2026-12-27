"""Online trust gate for a kNN memory. See tree-trust-gate-for-knn-preregistration.md.

tree_trust_gate.py paths            route the six streams through the frozen and growing trees (cached)
tree_trust_gate.py run ARM...       all six streams, whole grid, saves per-window losses
tree_trust_gate.py score            G1-G3
"""

import json  # noqa: I001
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from stream_memory_arms import C, PROV, SPLITS_PER_WINDOW, W, Flat, Tree, load, pieces

STREAMS = [f"{o}-{s}" for o in ("SXPS", "XPSX", "PSXP") for s in (0, 1)]
ARMS = [
    "global",
    "features",
    "tree_only",
    "features+path",
    "features+leaf",
    "features+kmeans",
    "features+grown",
    "features+shuffled",
]
TEMPS, RATE_W, RATE_B = (0.01, 0.02, 0.05), (0.03, 0.1, 0.3), (0.03, 0.1, 0.3)


def ancestors(parent, leaf):
    """(tokens, depth) node ids from leaf up to root, padded with -1."""
    out, cur = [], leaf.copy()
    while (cur >= 0).any():
        out.append(cur)
        cur = np.where(cur >= 0, parent[cur], -1)
    return np.stack(out, 1)


def parents(tree):
    par = np.full(len(tree.w), -1)
    for i, k in enumerate(tree.kid):
        if k is not None:
            par[list(k)] = i
    return par


def paths():
    X0, y0, _, mean = load("news_fit")
    fits = pickle.load(open(C / "fits.pkl", "rb"))
    for s in STREAMS:
        t0, parts = time.time(), [load(p, mean) for p in pieces(s)]
        X, y, lp = (np.concatenate([p[i] for p in parts]) for i in range(3))
        fixed, km = Tree(fits["tree1"], X0, y0.tolist()), Flat(fits["km1"], X0, y0.tolist())
        leaf, cell = fixed.route(X), km.route(X)
        g, yl, made, grown = Tree(fits["tree0"], X0, y0.tolist(), "error"), y.tolist(), 0, []
        for w in range(len(y) // W):
            q = slice(w * W, (w + 1) * W)
            c = g.route(X[q])  # leaves as they stood before this window was seen
            grown.append(c)
            f, n = g.read(c, yl[q])
            a = PROV[0] * n / (n + PROV[1])
            g.update(X[q], yl[q], c, -np.log((1 - a) * np.exp(lp[q]) + a * f))
            due = int((w + 1) * SPLITS_PER_WINDOW) - made
            g.grow(due)
            made += due
        np.savez(
            C / f"gate_paths_{s}.npz",
            fixed=ancestors(parents(fixed), leaf),
            kmeans=cell[:, None],
            grown=ancestors(parents(g), np.concatenate(grown)),
        )
        print(s, f"{time.time() - t0:.0f}s", flush=True)


def features(s, T):
    z = np.load(C / f"arm_{s}_knn.npz")
    S = z["S"].astype(np.float64)
    w = np.exp((S - S[:, :1]) / T)
    pk = (w * z["M"]).sum(1) / w.sum(1)
    c = [np.load(C / f"{p}_confidence.npz") for p in pieces(s)]
    # fixed scalings, so nothing is estimated from the stream
    x = np.stack(
        [
            (S[:, 0] - 0.7) / 0.15,
            (S.mean(1) - 0.6) / 0.15,
            (S[:, 0] - S[:, -1] - 0.1) / 0.05,
            (np.concatenate([q["entropy"] for q in c]) - 2.5) / 1.5,
            (np.concatenate([q["top"] for q in c]) - 0.5) / 0.3,
        ],
        1,
    )
    x = np.clip(x, -4, 4)
    return pk, np.concatenate([np.ones((len(x), 1)), x, x**2 / 4], 1)


def nodes_for(arm, s):
    if arm in ("global", "features"):
        return None
    z = np.load(C / f"gate_paths_{s}.npz")
    if arm == "features+kmeans":
        return z["kmeans"]
    if arm == "features+grown":
        return z["grown"]
    p = z["fixed"]
    if arm == "features+leaf":
        return p[:, :1]
    if arm == "features+shuffled":
        return p[np.random.default_rng(0).permutation(len(p))]
    return p


def stream_loss(p, pk, x, nodes, rw, rb):
    """Mean loss per window; every weight is updated only after its window has been scored."""
    v, gv = np.zeros(x.shape[1]), np.full(x.shape[1], 1e-6)
    v[0] = -2.0  # start near g = .12
    if nodes is not None:
        size = nodes.max() + 2  # last slot absorbs the -1 padding and is forced back to 0
        b, gb = np.zeros(size), np.full(size, 1e-6)
    out = np.empty(len(p) // W)
    for w in range(len(out)):
        q = slice(w * W, (w + 1) * W)
        a = x[q] @ v + (b[nodes[q]].sum(1) if nodes is not None else 0)
        g = 1 / (1 + np.exp(-a))
        mix = (1 - g) * p[q] + g * pk[q]
        out[w] = -np.log(mix).mean()
        d = -(pk[q] - p[q]) / mix * g * (1 - g)  # dloss/da
        dv = d @ x[q] / W
        gv += dv**2
        v -= rw * dv / np.sqrt(gv)
        if nodes is not None:
            db = np.zeros(size)
            np.add.at(db, nodes[q], np.broadcast_to(d[:, None], nodes[q].shape))
            db[-1] = 0.0
            db /= W
            gb += db**2
            b -= rb * db / np.sqrt(gb + 1e-6)  # 1e-6 keeps a leaf's first few tokens from moving it a full step
    return out


def run(arm):
    t0, L = time.time(), {}
    for s in STREAMS:
        p = np.exp(np.concatenate([np.load(C / f"{q}.npz")["lp"] for q in pieces(s)]).astype(np.float64))
        nodes = nodes_for(arm, s)
        for T in TEMPS:
            pk, x = features(s, T)
            if arm in ("global", "tree_only"):
                x = x[:, :1]
            for rw in RATE_W:
                for rb in RATE_B if nodes is not None else (0.0,):
                    L.setdefault((T, rw, rb), []).append(stream_loss(p, pk, x, nodes, rw, rb))
    keys = list(L)
    A = np.stack([np.stack(L[k]) for k in keys])  # setting, stream, window
    best = int(A.mean((1, 2)).argmin())
    np.savez(C / f"gate_{arm}.npz", loss=A[best], setting=np.array(keys[best]))
    print(
        f"{arm:18s} loss {A[best].mean():.4f} setting (T, rate w, rate b) {keys[best]} {time.time() - t0:.0f}s",
        flush=True,
    )


def score():
    lm = np.stack(
        [-np.concatenate([np.load(C / f"{q}.npz")["lp"] for q in pieces(s)]).reshape(-1, W).mean(1) for s in STREAMS]
    ).astype(float)
    L = {a: np.load(C / f"gate_{a}.npz")["loss"] for a in ARMS}
    block = np.array([[f"{q}:{i // 10}" for q in pieces(s) for i in range(196)] for s in STREAMS]).ravel()
    u, inv = np.unique(block, return_inverse=True)
    n, rng = np.bincount(inv), np.random.default_rng(0)
    draw, out = rng.integers(0, len(u), (4000, len(u))), {}

    def diff(d):
        t = np.bincount(inv, d.ravel())[draw].sum(1) / n[draw].sum(1)
        lo, hi = np.percentile(t, [2.5, 97.5])
        return d.mean(), lo, hi, int((d.mean(1) > 0).sum())

    print(f"model alone {lm.mean():.4f}")
    for a in ARMS:
        m, lo, hi, k = diff(lm - L[a])
        out[f"gain {a}"] = [m, lo, hi, k]
        print(f"  {a:18s} gain {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    def test(tag, a, b, bar, runs=0):
        m, lo, hi, k = diff(L[b] - L[a])
        ok = m >= bar and lo > 0 and k >= runs
        out[f"{tag} {a} vs {b}"] = [m, lo, hi, k, ok]
        print(f"{tag} {a} vs {b}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] {k}/6 {'PASS' if ok else 'FAIL'}")

    cand = "features+path"
    test("G1", cand, "features", 0.003, 6)
    test("G2", cand, "features+leaf", 0.001)
    test("G2", cand, "features+kmeans", 0.001)
    test("G3", "features+grown", cand, 0.001)
    test("null", "features+shuffled", "features", 0.0)
    test("info", "features", "global", 0.0)
    test("info", "tree_only", "global", 0.0)
    f = Path(__file__).with_name("tree-trust-gate-screen-scores-2026-12-26.json")
    f.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "paths":
        paths()
    elif sys.argv[1] == "score":
        score()
    else:
        for arm in sys.argv[2:]:
            run(arm)

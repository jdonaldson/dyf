"""Descriptive pass, development streams only, NOT pre-registered: compressed kNN memory keys.

Question: at experiment 2's 20 MB budget (10,261 fp16 states), do compressed keys, which let the same
budget hold more recent states, recover the gap to an unlimited exact memory? And is a dyf leaf a better
coarse quantiser than a k-means centre? Every quantiser is fit on the warm-up states only, and its
parameters (codebooks, centres, hyperplanes) are charged against the budget. Fresh test streams
(-f0..-f3) are not read.

Each scheme reconstructs its keys; similarity = cosine of the live (full-precision) query with the
normalised reconstruction; top 32, softmax at T, mixed with the model at lam, as in experiment 2.
Queries are every STRIDE-th token; keys come only from earlier 512-token windows.

Usage: compressed_knn_keys_descriptive.py [STRIDE] [DEVICE]
"""

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stream_memory_arms import C, W, leaf_centres, load, pieces

STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 64
DEV = sys.argv[2] if len(sys.argv) > 2 else "mps"
K = 32
N_20MB, N_130MB = 10_261, 67_486
BUDGET = N_20MB * 1924  # 960 fp16 values + a 4-byte target per state
LAMS = (0.05, 0.1, 0.2, 0.3)
TEMPS = (0.01, 0.02, 0.05, 0.1)
STREAMS = [f"{o}-{s}" for o in ("SXPS", "XPSX", "PSXP") for s in (0, 1)]
OUT = Path(__file__).parent / "compressed-knn-keys-descriptive-dev-2026-12-27.json"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def tt(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)


def nearest(Z, c, chunk=32768):
    cn = (c * c).sum(1)
    return torch.cat([(cn[None] - 2 * Z[a : a + chunk] @ c.T).argmin(1) for a in range(0, len(Z), chunk)])


def kmeans(Z, k, iters=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = Z[torch.randperm(len(Z), generator=g)[:k].to(DEV)].clone()
    for _ in range(iters):
        a = nearest(Z, c)
        s = torch.zeros_like(c).index_add_(0, a, Z)
        n = torch.zeros(k, device=DEV).index_add_(0, a, torch.ones(len(Z), device=DEV))[:, None]
        c = torch.where(n > 0, s / n.clamp(min=1), c)
    return c


class Identity:
    bytes = 0

    def __call__(self, Z):
        return Z


class SQ:
    """Per-dimension uniform scalar quantiser, range = warm-up 0.1 / 99.9 percentiles."""

    def __init__(self, Z, bits):
        lo, hi = np.percentile(Z.cpu().numpy(), [0.1, 99.9], axis=0)
        self.lo, self.span, self.L = tt(lo), tt(np.maximum(hi - lo, 1e-6)), 2**bits - 1
        self.bytes = 2 * Z.shape[1] * 4

    def __call__(self, Z):
        q = ((Z - self.lo) / self.span * self.L).round().clamp(0, self.L)
        return self.lo + q / self.L * self.span


class PQ:
    def __init__(self, Z, m=32):
        self.s = Z.shape[1] // m
        self.cb = [kmeans(Z[:, i * self.s : (i + 1) * self.s].contiguous(), 256, seed=i) for i in range(m)]
        self.bytes = m * 256 * self.s * 2

    def __call__(self, Z):
        out = torch.empty_like(Z)
        for i, cb in enumerate(self.cb):
            sl = slice(i * self.s, (i + 1) * self.s)
            out[:, sl] = cb[nearest(Z[:, sl].contiguous(), cb)]
        return out


class Residual:
    """Coarse cell (2-byte id) + an inner quantiser on the residual to the cell centre."""

    def __init__(self, Z, centres, assign, inner, extra_bytes):
        self.c, self.assign = centres, assign
        self.inner = inner(Z - centres[assign(Z)])
        self.bytes = self.inner.bytes + extra_bytes

    def __call__(self, Z):
        c = self.c[self.assign(Z)]
        return c + self.inner(Z - c)


class SimHash:
    def __init__(self, d, bits=256, seed=0):
        self.R = tt(np.random.default_rng(seed).standard_normal((bits, d)))
        self.bytes = 0  # regenerated from the seed

    def __call__(self, Z):
        return torch.sign(Z @ self.R.T) @ self.R


class ITQ:
    """Top-`bits` principal directions (uncentred second moment) + ITQ rotation, sign codes."""

    def __init__(self, Z, bits=256, iters=50, seed=0):
        X = Z.cpu().numpy().astype(np.float64)
        _, vec = np.linalg.eigh(X.T @ X / len(X))
        P = vec[:, ::-1][:, :bits]
        V = X @ P
        R = np.linalg.qr(np.random.default_rng(seed).standard_normal((bits, bits)))[0]
        for _ in range(iters):
            U, _, Vh = np.linalg.svd(V.T @ np.sign(V @ R))
            R = U @ Vh
        self.P, self.R = tt(P), tt(R)
        self.bytes = (P.size + R.size) * 2

    def __call__(self, Z):
        return torch.sign(Z @ self.P @ self.R) @ self.R.T @ self.P.T


def dyf_router(tree):
    """Route by the tree's own hyperplanes (as stream_memory_arms.Tree.route); returns leaf rank in tree_leaves order."""
    w, kid, rank = [], [], {}

    def add(node):
        i = len(w)
        w.append(None), kid.append((-1, -1))
        if node["children"]:
            w[i] = np.asarray(node["hyperplanes"], np.float32)[0]
            ks = [add(c) for c in node["children"]]
            m = node["bucket_id_to_child"]
            kid[i] = (ks[m[0]], ks[m[1]])
        else:
            rank[i] = len(rank)
        return i

    add(tree)
    d = next(x for x in w if x is not None).shape[0]
    Wt = tt(np.stack([x if x is not None else np.zeros(d, np.float32) for x in w]))
    left = torch.tensor([k[0] for k in kid], device=DEV)
    right = torch.tensor([k[1] for k in kid], device=DEV)
    rk = torch.tensor([rank.get(i, -1) for i in range(len(w))], device=DEV)
    n_internal = sum(x is not None for x in w)

    def route(Z, chunk=32768):
        out = []
        for a in range(0, len(Z), chunk):
            z = Z[a : a + chunk]
            node = torch.zeros(len(z), dtype=torch.long, device=DEV)
            while True:
                internal = left[node] >= 0
                if not bool(internal.any()):
                    break
                up = (z * Wt[node]).sum(1) > 0
                node = torch.where(internal, torch.where(up, right[node], left[node]), node)
            out.append(rk[node])
        return torch.cat(out)

    return route, n_internal * d * 2


# ---- fit every quantiser on the warm-up states ----
X0, y0, _, mean = load("news_fit")
X0t = tt(X0)
D = X0.shape[1]
fits = pickle.load(open(C / "fits.pkl", "rb"))
km = tt(fits["km1"])
leafc = tt(leaf_centres(fits["tree1"], X0))
route, plane_bytes = dyf_router(fits["tree1"])
near_km = lambda Z: nearest(Z, km)  # noqa: E731
near_leaf = lambda Z: nearest(Z, leafc)  # noqa: E731
cbytes_km, cbytes_leaf = km.numel() * 2, leafc.numel() * 2
leaf_sizes = torch.bincount(route(X0t).cpu(), minlength=len(leafc))
log(
    f"warm-up {len(X0)}; k-means cells {len(km)}; dyf leaves {len(leafc)}, routed sizes min/max {leaf_sizes.min()}/{leaf_sizes.max()}"
)

# name -> (quantiser, code bytes per state or None for unlimited, fixed capacity or None)
S = {
    "exact_all": (Identity(), None, 10**9),
    "fp16_recent_130MB": (Identity(), 1920, N_130MB),
    "fp16_recent_20MB": (Identity(), 1920, None),
    "int8": (SQ(X0t, 8), 960, None),
    "int4": (SQ(X0t, 4), 480, None),
    "kmeans+int4res": (Residual(X0t, km, near_km, lambda R: SQ(R, 4), cbytes_km), 482, None),
    "dyfnear+int4res": (Residual(X0t, leafc, near_leaf, lambda R: SQ(R, 4), cbytes_leaf), 482, None),
    "dyfroute+int4res": (Residual(X0t, leafc, route, lambda R: SQ(R, 4), cbytes_leaf + plane_bytes), 482, None),
    "pq32": (PQ(X0t), 32, None),
    "kmeans+pq32res": (Residual(X0t, km, near_km, PQ, cbytes_km), 34, None),
    "dyfnear+pq32res": (Residual(X0t, leafc, near_leaf, PQ, cbytes_leaf), 34, None),
    "dyfroute+pq32res": (Residual(X0t, leafc, route, PQ, cbytes_leaf + plane_bytes), 34, None),
    "simhash256": (SimHash(D), 32, None),
    "itq256": (ITQ(X0t), 32, None),
}
cap = {}
for name, (q, b, fixed) in S.items():
    cap[name] = fixed if fixed is not None else (BUDGET - q.bytes) // (b + 4)
    log(f"{name:18s} code {b} B/state, params {q.bytes / 1e6:.2f} MB, capacity {cap[name]:,}")
log("fitted")

# ---- data: development pieces only ----
need = sorted({p for s in STREAMS for p in pieces(s)})
assert not any("f" in p for p in need), need
raw, tgt, lps = {"news_fit": X0}, {"news_fit": y0}, {}
for p in need:
    x, y, lp, _ = load(p, mean)
    raw[p], tgt[p], lps[p] = x, y, lp

# accelerator check: similarities on DEV must match CPU
a = raw[need[0]][:256]
ref = a @ X0[:2048].T
got = (tt(a) @ X0t[:2048].T).cpu().numpy()
log("max |sim diff| vs CPU", float(np.abs(ref - got).max()))
assert np.abs(ref - got).max() < 1e-4

n0 = len(X0)
qpos = np.arange(STRIDE // 2, 4 * 100_352, STRIDE)
res, exact_idx = {}, {}
for name, (q, b, _) in S.items():
    rec = {}
    for p in ["news_fit", *need]:
        r = q(tt(raw[p]))
        rec[p] = r / r.norm(dim=1, keepdim=True).clamp(min=1e-12)
    fid = float(np.mean([(rec[p] * tt(raw[p])).sum(1).mean().item() for p in need]))
    out = {}
    for s in STREAMS:
        ps = pieces(s)
        Kall = torch.cat([rec["news_fit"], *[rec[p] for p in ps]])
        yall = torch.from_numpy(np.concatenate([y0, *[tgt[p] for p in ps]])).to(DEV)
        Q = tt(np.concatenate([raw[p] for p in ps])[qpos])
        yq = yall[n0 + qpos]
        lpq = np.concatenate([lps[p] for p in ps])[qpos]
        hi_all = torch.from_numpy(n0 + (qpos // W) * W).to(DEV)
        Ss, Ms, Is = [], [], []
        for c0 in range(0, len(qpos), 512):
            hi = hi_all[c0 : c0 + 512]
            lo = (hi - cap[name]).clamp(min=0)
            a0, b0 = int(lo.min()), int(hi.max())
            sim = Q[c0 : c0 + 512] @ Kall[a0:b0].T
            col = torch.arange(a0, b0, device=DEV)
            sim.masked_fill_((col[None] < lo[:, None]) | (col[None] >= hi[:, None]), -4.0)
            sv, si = sim.topk(K, 1)
            gi = si + a0
            Ss.append(sv.cpu().numpy())
            Ms.append((yall[gi] == yq[c0 : c0 + 512, None]).cpu().numpy())
            Is.append(gi.cpu().numpy())
        Sv, Mv, Iv = np.concatenate(Ss), np.concatenate(Ms), np.concatenate(Is)
        assert Sv.min() > -2, "a query had fewer than 32 keys"
        if name == "exact_all":
            exact_idx[s] = Iv
        recall = float(np.mean([len(np.intersect1d(u, v)) / K for u, v in zip(Iv, exact_idx[s])]))
        plm = np.exp(lpq.astype(np.float64))
        grid = {}
        for T in TEMPS:
            z = Sv.astype(np.float64) / T
            wts = np.exp(z - z.max(1, keepdims=True))
            pm = (wts * Mv).sum(1) / wts.sum(1)
            for lam in LAMS:
                grid[f"{lam}/{T}"] = float(np.mean(-lpq - -np.log((1 - lam) * plm + lam * pm)))
        out[s] = {"recall_at_32_vs_exact_all": recall, "gain": grid}
        del Kall
    res[name] = {
        "code_bytes": b,
        "param_bytes": q.bytes,
        "capacity": cap[name],
        "mean_cosine_to_true_key": fid,
        "streams": out,
    }
    log(f"{name:18s} cos {fid:.4f}  recall {np.mean([out[s]['recall_at_32_vs_exact_all'] for s in STREAMS]):.3f}")
    del rec
    if DEV == "mps":
        torch.mps.empty_cache()

# ---- summary: each scheme at its own best (lam, T) on the mean of the six streams; and at the incumbent's ----
inc = "fp16_recent_20MB"


def best(name):
    keys = res[name]["streams"][STREAMS[0]]["gain"].keys()
    return max(keys, key=lambda k: np.mean([res[name]["streams"][s]["gain"][k] for s in STREAMS]))


kinc = best(inc)
summ = {}
print(f"\nqueries per stream {len(qpos)} (stride {STRIDE}); incumbent setting lam/T {kinc}")
print(
    f"{'scheme':18s} {'cap':>9s} {'cos':>6s} {'rec':>5s} {'best':>9s} {'gain':>7s} {'vs20MB':>7s} {'>0':>4s} {'@inc':>7s}"
)
for name in S:
    kb = best(name)
    g = np.array([res[name]["streams"][s]["gain"][kb] for s in STREAMS])
    gi = np.array([res[inc]["streams"][s]["gain"][kinc] for s in STREAMS])
    gat = np.mean([res[name]["streams"][s]["gain"][kinc] for s in STREAMS])
    rec = np.mean([res[name]["streams"][s]["recall_at_32_vs_exact_all"] for s in STREAMS])
    summ[name] = {
        "best_setting": kb,
        "gain": g.mean(),
        "per_stream": g.tolist(),
        "vs_20MB_per_stream": (g - gi).tolist(),
        "gain_at_incumbent_setting": gat,
    }
    print(
        f"{name:18s} {res[name]['capacity']:9,} {res[name]['mean_cosine_to_true_key']:6.3f} {rec:5.3f} {kb:>9s} {g.mean():+7.4f} {(g - gi).mean():+7.4f} {int((g - gi > 0).sum()):>2d}/6 {gat:+7.4f}"
    )
json.dump(
    {"stride": STRIDE, "budget_bytes": BUDGET, "streams": STREAMS, "summary": summ, "detail": res},
    open(OUT, "w"),
    indent=1,
)
log("wrote", OUT.name)

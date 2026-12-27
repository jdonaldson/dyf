"""Exact top-32 past states per token (cosine), causal at window granularity. Saves similarity and match flag.

Works per (query piece, key piece) pair, since the three rotations of a sample reuse the same pieces.
Usage: knn_over_all_past_states.py tune|0|1 [device]
"""

import sys
import time

import numpy as np
import torch
from stream_memory_arms import C, W, load, pieces

K, which, dev = 32, sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "mps"
streams = ["tune"] if which == "tune" else [f"{o}-{which}" for o in ("SXPS", "XPSX", "PSXP")]
Xw, yw, _, mean = load("news_fit")
data = {"news_fit": (torch.from_numpy(Xw).to(dev), torch.from_numpy(yw).to(dev))}
for p in sorted({p for s in streams for p in pieces(s)}):
    x, y, *_ = load(p, mean)
    data[p] = (torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev))


def pair(q, d):
    (X, y), (D, yd) = data[q], data[d]
    S, M = [], []
    for a in range(0, len(X), W * 8):
        sim = X[a : a + W * 8] @ D.T
        if q == d:  # only keys from earlier windows
            start = (torch.arange(a, a + len(sim), device=dev) // W) * W
            sim.masked_fill_(torch.arange(len(D), device=dev)[None] >= start[:, None], -2.0)
        s, i = sim.topk(K, 1)
        S.append(s.cpu().numpy())
        M.append((yd[i] == y[a : a + W * 8, None]).cpu().numpy())
    return np.concatenate(S), np.concatenate(M)


# accelerator check: top-k of a small slice must match CPU numpy
q = pieces(streams[0])[0]
ref = np.sort(data[q][0][:256].cpu().numpy() @ Xw.T, 1)[:, ::-1][:, :K]
got = (data[q][0][:256] @ data["news_fit"][0].T).topk(K, 1)[0].cpu().numpy()
print("max |sim diff| vs CPU", np.abs(ref - got).max(), flush=True)
assert np.abs(ref - got).max() < 1e-4

memo = {}
for s in streams:
    t0, ps, S, M = time.time(), pieces(s), [], []
    for i, p in enumerate(ps):
        for d in ["news_fit"] + ps[: i + 1]:
            if (p, d) not in memo:
                memo[p, d] = pair(p, d)
        a = np.concatenate([memo[p, d][0] for d in ["news_fit"] + ps[: i + 1]], 1)
        b = np.concatenate([memo[p, d][1] for d in ["news_fit"] + ps[: i + 1]], 1)
        o = np.argsort(-a, 1)[:, :K]
        S.append(np.take_along_axis(a, o, 1))
        M.append(np.take_along_axis(b, o, 1))
    np.savez(C / f"arm_{s}_knn.npz", S=np.concatenate(S), M=np.concatenate(M))
    print(s, f"{time.time() - t0:.0f}s", flush=True)

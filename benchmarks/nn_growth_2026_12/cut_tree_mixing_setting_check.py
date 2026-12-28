"""Development only: are the cut-rule memory differences due to the tree, or to the mixing setting tuned on Wikipedia?

Every arm at the same settings, at its best development setting (optimistic for all), and its top Wikipedia settings.
"""

import numpy as np
from stream_memory_arms import C, pieces

S = [f"{o}-{s}" for o in ("SXPS", "XPSX", "PSXP") for s in (0, 1)]
ARMS = ["dyf_fixed", "cut_mean", "cut_valley", "cut_rescue", "kmeans_fixed"]
GRID = [(lam, tau) for lam in (0.02, 0.05, 0.1, 0.15) for tau in (0, 16, 64, 256, 1024)]
plm = {
    s: np.exp(np.concatenate([np.load(C / f"{p}.npz")["lp"] for p in pieces(s)]).astype(float)) for s in ["tune", *S]
}
G = {}
for a in ARMS:
    for s in plm:
        z = np.load(C / f"arm_{s}_{a}.npz")
        N, F = z["N"], z["F"]
        for g in GRID:
            w = g[0] * N / np.maximum(N + g[1], 1e-9)
            G[a, s, g] = np.log((1 - w) + w * F / plm[s]).mean()
print("gain at shared settings:", *ARMS)
for g in [(0.02, 16), (0.02, 64), (0.02, 256), (0.05, 64), (0.05, 256), (0.1, 1024)]:
    print(g, *(f"{np.mean([G[a, s, g] for s in S]):+.4f}" for a in ARMS))
print("best development setting per arm, gain, per-stream difference from k-means at its best")
top = {a: max(GRID, key=lambda g: np.mean([G[a, s, g] for s in S])) for a in ARMS}
for a in ARMS:
    d = [G[a, s, top[a]] - G["kmeans_fixed", s, top["kmeans_fixed"]] for s in S]
    print(f"{a:13s} {top[a]} {np.mean([G[a, s, top[a]] for s in S]):+.4f} ", " ".join(f"{v:+.4f}" for v in d))
print("Wikipedia (tuning) top 3 settings and gains")
for a in ARMS:
    o = sorted(GRID, key=lambda g: -G[a, "tune", g])[:3]
    print(f"{a:13s}", [(g, round(float(G[a, "tune", g]), 5)) for g in o])

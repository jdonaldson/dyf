"""Descriptive, development only: is cosine to the stuck blob's centre special, or would any centre predict kNN gain?

Compares held-out R2 added over the controls by cosine to: the blob centre; 60 random k-means centres; the 11 next
largest stuck leaves' centres; 60 random directions; and the first principal components of the warm-up.
"""

import contextlib
import io
import pickle

import numpy as np
from stream_memory_arms import C, load, pieces, tree_leaves

with contextlib.redirect_stdout(io.StringIO()):
    import flicker_bridges_confound_controls as ctl

X, _, _, mean = load("news_fit")
fits = pickle.load(open(C / "fits.pkl", "rb"))
leaves = sorted((np.asarray(v["indices"]) for v in tree_leaves(fits["tree1"])), key=len, reverse=True)
g = np.random.default_rng(0)
pcs = np.linalg.eigh(X.T @ X)[1][:, ::-1][:, :10].T
groups = {
    "blob centre": X[leaves[0]].mean(0)[None],
    "next 11 stuck leaves": np.stack([X[v].mean(0) for v in leaves[1:12]]),
    "k-means centres": fits["km1"][g.choice(1024, 60, replace=False)],
    "random directions": g.standard_normal((60, X.shape[1])),
    "top 10 PCs": pcs,
}
D = np.concatenate(list(groups.values())).astype(np.float32)
D /= np.linalg.norm(D, axis=1, keepdims=True)
proj = {}
for p in np.unique(np.r_[ctl.tr["piece"], ctl.te["piece"]]):
    proj[p] = load(str(p), mean)[0][ctl.z[f"{p}/pos"]] @ D.T
P = [np.concatenate([proj[p] for o in ctl.ORDERS for p in pieces(f"{o}-{s}")]) for s in (0, 1)]
ctrl = ctl.base + ["dX", "dP", "tokgain"]
e0 = ((ctl.y - ctl.predict(ctrl)) ** 2).sum()


def gain(j):
    ctl.tr["v"], ctl.te["v"] = P[0][:, j], P[1][:, j]
    return 1000 * (e0 - ((ctl.y - ctl.predict([*ctrl, "v"])) ** 2).sum()) / ctl.tss.sum()


a = 0
for n, d in groups.items():
    v = np.array([gain(j) for j in range(a, a + len(d))])
    a += len(d)
    print(f"{n:22s} n={len(v):2d} median {np.median(v):+.2f}  90th pct {np.quantile(v, 0.9):+.2f}  max {v.max():+.2f}")
ctl.tr["v"], ctl.te["v"] = P[0][:, 0], P[1][:, 0]
print(
    "corr(blob cosine, gain), test:",
    round(float(np.corrcoef(ctl.te["v"], ctl.y)[0, 1]), 3),
    "| cos(blob centre, PC1..3):",
    (D[0] @ pcs[:3].T).round(2),
)

"""Follow-up chosen AFTER the broadening result: why did shuffled communities gain .010 on k-means groups?

Hypothesis: a shuffled community still contains the query's own group. So split it: `own` = same group only;
`shuffled_no_own` = shuffled communities with the own-group bonus removed. If the harness is sound the second is ~0.
Same items, split, groups, L and weight grid as broadening_all_signals_test_2026_12_27.py.
Usage: ... DATASET SEED
"""

import sys

import numpy as np
from bridge_sort_density_entropy_search_test_2026_12_27 import Index
from broadening_all_signals_test_2026_12_27 import CAP, NT, NV, W, load
from group_stability_under_growth_test_2026_12_27 import SplitTree
from sklearn.cluster import KMeans

from dyf.agglomerate import _run_louvain_on_centroids

name, seed = sys.argv[1], int(sys.argv[2])
X, _, y = load(name)
rng = np.random.default_rng(200 + seed)
keep = rng.permutation(len(X))[:CAP]
X, y = np.ascontiguousarray(X[keep]), np.unique(y[keep], return_inverse=True)[1]
n, k = len(X), len(X) // 64
q = rng.permutation(n)[: NT + NV]
same = y[q][:, None] == y[None]
Ls = [max(5, n // (y.max() + 1) // 2), max(10, n // (y.max() + 1))]
cos = X[q] @ X.T
base = (cos - cos.mean()) / cos.std()
base[np.arange(len(q)), q] = -np.inf
half = (slice(0, NT), slice(NT, NT + NV))


def score(s, h):
    s, t = s[half[h]], same[half[h]]
    o = np.argsort(-s, 1)[:, : Ls[1]]
    g = np.take_along_axis(t, o, 1)
    return float(np.mean([g[:, :L].mean() for L in Ls]))


def tuned(fs):
    b = max(((score(base + w * f, 0), i, w) for i, f in enumerate(fs) for w in W), key=lambda z: z[0])
    return score(base + b[2] * fs[b[1]], 1) if b[0] > score(base, 0) else score(base, 1)


z = lambda f: (f - f.mean()) / (f.std() + 1e-9)  # noqa: E731
ex = score(base, 1)
for kind in ("dyf", "kmeans"):
    raw = (
        SplitTree("dyf_avg").step(X, k)
        if kind == "dyf"
        else KMeans(k, init="random", n_init=1, max_iter=25, random_state=seed).fit(X).labels_
    )
    ix = Index(X, raw, np.random.default_rng(seed))
    cell, own = ix.cell, ix.cell[q]
    U = (ix.C / ix.norm[:, None]).astype(np.float32)
    mine = (own[:, None] == cell[None]).astype(np.float32)
    lou, shuf, bare = [], [], []
    for r in (0.5, 1.0, 2.0, 4.0):
        com = np.asarray(_run_louvain_on_centroids(U, k=10, resolution=r, similarity_threshold=0.5)[0])
        sh = rng.permutation(com)
        lou.append(z((com[own][:, None] == com[None])[:, cell].astype(np.float32)))
        f = (sh[own][:, None] == sh[None])[:, cell].astype(np.float32)
        shuf.append(z(f))
        bare.append(z(f * (1 - mine)))
    print(
        f"{name:14s} s{seed} {kind:6s} gain over exact: louvain {tuned(lou) - ex:+.3f}  own group {tuned([z(mine)]) - ex:+.3f}  shuffled {tuned(shuf) - ex:+.3f}  shuffled without own group {tuned(bare) - ex:+.3f}",
        flush=True,
    )

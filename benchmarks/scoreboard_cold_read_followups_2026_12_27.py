"""Two checks asked for by the cold read of dyf-vs-k-means-scoreboard-2026-12-27.md (descriptive, no rule).

frozen DATASET  dyf's shipped growth path (extend_lazy_index: rows added to a frozen tree, no splits) against k-means
                with frozen centres. Neither moves an old point. Same data, batches and recall as
                group_stability_under_growth_test_2026_12_27.py; its Refit/SplitTree bases at 25% of the points.
ties DATASET SEED  the bridge test rescored with exactly b points read and any item as close as the true tenth
                neighbour counted as found, at the settings saved by the bridge test (not retuned).
"""

import json
import sys

import group_stability_under_growth_test_2026_12_27 as G
import numpy as np
from bridge_sort_density_entropy_search_test_2026_12_27 import OUT, WORK, Index, budget, spread
from one_bit_centred_default_test_2026_12_27 import centres, load
from sklearn.cluster import KMeans

mode, arg = sys.argv[1:3]
if mode == "frozen":
    X, Q, y = load(arg)
    for seed in (0, 1, 2):
        rng = np.random.default_rng(100 + seed)
        keep = rng.permutation(len(X))[: G.CAP]
        Y, q = X[keep], Q[: G.NQ]
        topic = y[keep] if y is not None else KMeans(20, n_init=1, random_state=seed).fit_predict(Y)
        n = len(Y)
        for order in ("shuffled", "topics"):
            Z = Y if order == "shuffled" else Y[np.argsort(rng.permutation(topic.max() + 1)[topic], kind="stable")]
            nn, e = np.argsort(-(q @ Z.T), 1)[:, :10], n // 4
            for arm in ("dyf_today", "dyf_avg", "kmeans"):
                if arm == "kmeans":
                    C = (
                        KMeans(e // G.SIZE, init="random", n_init=1, max_iter=25, random_state=0)
                        .fit(Z[:e])
                        .cluster_centers_.astype(np.float32)
                    )
                    lab = G.nearest(Z, C)
                else:
                    t = G.SplitTree(arm)
                    t.step(Z[:e], e // G.SIZE)
                    lab = t.route(Z)
                L = [np.flatnonzero(lab == j) for j in np.unique(lab)]
                r = G.recall(np.argsort(-(q @ centres(Z, L).T), 1), L, nn, n).mean()
                print(f"FROZEN {arg} s{seed} {order} {arm} {r:.4f}", flush=True)
else:
    name, seed = arg, int(sys.argv[3])
    X, Q, _ = load(name)
    n = len(X)
    Q = Q[np.random.default_rng(50 + seed).permutation(len(Q))[:1000]][500:]
    cos = Q @ X.T
    kth = -np.partition(-cos, 9, 1)[:, 9]
    saved = json.loads((OUT / f"{name}_{seed}.json").read_text())
    for kind in ("dyf", "kmeans"):
        arms = ("plain", "bridge", "pca8", "all")
        need, tree, ixs = {saved[f"{kind}/{a}"]["cfg"][0] for a in arms}, G.SplitTree("dyf_avg"), {}
        for sz in (256, 128, 64, 32):
            if kind == "dyf":
                lab = tree.step(X, n // sz)
            elif sz in need:
                lab = KMeans(n // sz, init="random", n_init=1, max_iter=15, random_state=seed).fit(X).labels_
            if sz in need:
                ixs[sz] = Index(X, lab, np.random.default_rng(seed))
        for arm in arms:
            sz, how, F, zk, T, a = saved[f"{kind}/{arm}"]["cfg"]
            ix, how = ixs[sz], how if isinstance(how, str) else tuple(how)
            S, key = Q @ ix.C.T, {"all": "bridge"}.get(arm, arm)
            before, P, out = ix.order(S, how), Q @ ix.P, []
            z = spread(S, zk, T) if zk else None
            for w in WORK:
                b, hit = budget(ix, w, key, F, z, a), 0
                for i in range(500):
                    m, s = int(b[i]), S[i]
                    if m < 1:
                        continue
                    rank = before[i][ix.cell] + ix.pos
                    pool = np.flatnonzero(rank < F * m)
                    if key == "plain":
                        g = -rank[pool]
                    else:
                        g = s[ix.cell[pool]]
                        g = g + (ix.Z[pool] @ P[i] if key == "pca8" else ix.t[pool] * (s[ix.B[pool]] - g))
                    top = pool[np.argsort(-g, kind="stable")[:m]]
                    hit += min(10, int((cos[i, top] >= kth[i] - 1e-6).sum()))
                out.append(hit / 5000)
            print(
                f"TIES {name} s{seed} {kind} {arm} saved {saved[f'{kind}/{arm}']['recall']:.4f} rescored {np.mean(out):.4f}",
                flush=True,
            )

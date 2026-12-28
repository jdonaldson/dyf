"""Broadening a search: every structural signal in one scoring model, on one task.

Task ("more like this"): the query is an indexed item; return a list of L others; score = share with the query's label.
L = half the mean class size and the mean class size, averaged. Nine labelled sets, at most 20k points, 1,000 query
items per seed: 400 tune all settings, 600 give the verdict. Groups at n/64: dyf (1 bit + average cut) and k-means.

Every method ranks points by  cos(query, point) + sum of w * signal  (signals in standard-deviation units), so w = 0 is
exact nearest-neighbour search, the method to beat. Signals:
  expand     cosine to the mean of the query's own top m neighbours (classic query expansion; no groups; m tuned)
  centre     cosine from the query to the centre of the point's group
  bits       how narrowly the query missed the cuts on the way to the point's leaf (dyf groups only)
  hierarchy  minus log size of the smallest branch holding both (dyf: its tree; k-means: Ward tree over the centres)
  louvain    same community (dyf's own Louvain over group centres; resolution tuned)
  walk       log of a random walk with restart over the group graph (restart tuned)
  bridge     the point's lean score s_A + t (s_B - s_A)
  density    minus the spread of the point's group (weight may be negative)
  shuffled   louvain with communities permuted over groups (null)
  all        every signal except shuffled, weights by two rounds of coordinate search on the tuning queries
  -x         `all` with signal x's weight set to 0, others kept
Entropy is absent: it is one number per query, so it can set how much to read but cannot change a ranking.

RULE (written before any run; two seeds averaged)
  A signal helps broadening if cos + signal beats exact search by >= .01 on >= 6/9 sets AND is at least as good as
  cos + expand on >= 6/9 sets.
  Together is better if `all` beats the best single signal (by mean over sets) by >= .01 on >= 6/9 sets.
  dyf's hierarchy is special if it helps by the first rule and beats k-means' hierarchy on >= 6/9 sets.
  shuffled must stay within .005 of exact search on average, or the harness is broken.

Usage: ... run DATASET SEED | summary
"""

import json
import sys

import numpy as np
from bridge_sort_density_entropy_search_test_2026_12_27 import Index
from group_stability_under_growth_test_2026_12_27 import SplitTree
from one_bit_centred_default_test_2026_12_27 import CLUSTER, HOME, load
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import KMeans

from dyf.agglomerate import _run_louvain_on_centroids

OUT = HOME / ".cache/dyf_broadening_2026_12_27"
CAP, NT, NV, W = 20_000, 400, 600, (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SIGNALS = ["expand", "centre", "bits", "hierarchy", "louvain", "walk", "bridge", "density"]
COLS = ["exact", *SIGNALS, "shuffled", "all"]


def tree_branches(tree, cell_of_node, size):
    """Smallest-branch size for each pair of leaves, and a function giving the margin cost of each leaf per query."""
    k = len(size)
    M, stack, kids_of = np.zeros((k, k)), [0], {}

    def leaves(j):
        if tree.nodes[j] is None:
            return [cell_of_node[j]] if j in cell_of_node else []
        if j not in kids_of:
            kids_of[j] = [c for x in tree.nodes[j][2].values() for c in leaves(x)]
        return kids_of[j]

    while stack:
        j = stack.pop()
        L = np.array(leaves(j))
        M[np.ix_(L, L)] = size[L].sum()
        if tree.nodes[j] is not None:
            stack += list(tree.nodes[j][2].values())

    def cost(Q):
        out, st = np.zeros((len(Q), k), np.float32), [(0, np.zeros(len(Q), np.float32))]
        while st:
            j, c = st.pop()
            if tree.nodes[j] is None:
                out[:, cell_of_node[j]] = c
                continue
            w, b, kids = tree.nodes[j]
            p = Q @ w.T - b
            for code, child in kids.items():
                side = (code >> np.arange(len(b))) & 1
                st.append((child, c + np.where((p > 0) != side, np.abs(p), 0).sum(1)))
        return out

    return M, cost


def ward_branches(C, size):
    Z, k = linkage(C, "ward"), len(C)
    members = [[i] for i in range(k)]
    for a, b in Z[:, :2].astype(int):
        members.append(members[a] + members[b])
    M = np.zeros((k, k))
    for m in reversed(members):
        M[np.ix_(m, m)] = size[m].sum()
    return M


def walk(C, a):
    U = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    G = np.zeros_like(S)
    nb = np.argpartition(-S, 10, 1)[:, :10]
    np.put_along_axis(G, nb, np.maximum(np.take_along_axis(S, nb, 1), 1e-6), 1)
    G = np.maximum(G, G.T)
    P = G / G.sum(1, keepdims=True)
    return np.log(a * np.linalg.inv(np.eye(len(C)) - (1 - a) * P) + 1e-9)


def run(name, seed):
    X, _, y = load(name)
    rng = np.random.default_rng(200 + seed)
    keep = rng.permutation(len(X))[:CAP]
    X, y = np.ascontiguousarray(X[keep]), np.unique(y[keep], return_inverse=True)[1]
    n, k = len(X), len(X) // 64
    q = rng.permutation(n)[: NT + NV]
    Q, half = X[q], (slice(0, NT), slice(NT, NT + NV))
    same = y[q][:, None] == y[None]
    Ls = [max(5, n // (y.max() + 1) // 2), max(10, n // (y.max() + 1))]
    cos = Q @ X.T
    scale = lambda f: ((f - f.mean()) / (f.std() + 1e-9)).astype(np.float32)  # noqa: E731
    base = scale(cos)
    base[np.arange(len(q)), q] = -np.inf

    def score(s, h):
        s, t, v = s[half[h]] if len(s) == len(q) else s, same[half[h]], []  # noqa: F841
        o = np.argpartition(-s, Ls[1], 1)[:, : Ls[1]]
        o = np.take_along_axis(o, np.argsort(-np.take_along_axis(s, o, 1), 1), 1)
        g = np.take_along_axis(t, o, 1)
        return float(np.mean([g[:, :L].mean() for L in Ls]))

    tuneable = {"expand": {}}
    near = np.argsort(-np.where(np.isfinite(base), cos, -np.inf), 1)[:, :50]
    for m in (5, 10, 20, 50):
        tuneable["expand"][m] = scale(X[near[:, :m]].mean(1) @ X.T)
    res = {}
    for kind in ("dyf", "kmeans"):
        tree = SplitTree("dyf_avg")
        raw = (
            tree.step(X, k)
            if kind == "dyf"
            else KMeans(k, init="random", n_init=1, max_iter=25, random_state=seed).fit(X).labels_
        )
        ix = Index(X, raw, np.random.default_rng(seed))
        cell, own, size, S = ix.cell, ix.cell[q], ix.size, Q @ ix.C.T
        F = dict(tuneable)
        F["centre"] = {0: scale((S / ix.norm)[:, cell])}
        if kind == "dyf":
            M, cost = tree_branches(tree, {int(u): j for j, u in enumerate(np.unique(raw))}, size)
            F["bits"] = {0: scale(-cost(Q)[:, cell])}
        else:
            M = ward_branches(ix.C, size)
        F["hierarchy"] = {0: scale(-np.log(M[own])[:, cell])}
        F["louvain"], F["shuffled"] = {}, {}
        U = (ix.C / ix.norm[:, None]).astype(np.float32)
        for r in (0.5, 1.0, 2.0, 4.0):
            com = np.asarray(_run_louvain_on_centroids(U, k=10, resolution=r, similarity_threshold=0.5)[0])
            F["louvain"][r] = scale((com[own][:, None] == com[None])[:, cell].astype(np.float32))
            sh = rng.permutation(com)
            F["shuffled"][r] = scale((sh[own][:, None] == sh[None])[:, cell].astype(np.float32))
        F["walk"] = {a: scale(walk(ix.C, a)[own][:, cell]) for a in (0.1, 0.3, 0.6)}
        F["bridge"] = {0: scale(np.stack([s[cell] + ix.t * (s[ix.B] - s[cell]) for s in S]))}
        F["density"] = {0: scale(np.broadcast_to(-ix.r[cell], cos.shape))}
        out = {"exact": (score(base, 1), None)}
        t_exact, best = score(base, 0), {}
        for f, opts in F.items():
            b = (t_exact, next(iter(opts)), 0.0)
            for o, v in opts.items():
                for w in W + (tuple(-x for x in W) if f == "density" else ()):
                    b = max(b, (score(base[half[0]] + w * v[half[0]], 0), o, w), key=lambda z: z[0])
            best[f] = b
            out[f] = (score(base + b[2] * F[f][b[1]], 1), b)
        names = [f for f in SIGNALS if f in F]
        V, w, top = {f: F[f][best[f][1]] for f in names}, dict.fromkeys(names, 0.0), t_exact
        for _ in range(2):
            for f in sorted(names, key=lambda f: -best[f][0]):
                rest = base[half[0]] + sum(w[g] * V[g][half[0]] for g in names if g != f)
                for x in (0.0, *W) + (tuple(-x for x in W) if f == "density" else ()):
                    v = score(rest + x * V[f][half[0]], 0)
                    if v > top:
                        top, w[f] = v, x
        full = base + sum(w[g] * V[g] for g in names)
        out["all"] = (score(full, 1), (top, w))
        for f in names:
            out[f"-{f}"] = (score(full - w[f] * V[f], 1) if w[f] else out["all"][0], w[f])
        res[kind] = out
        for a, (v, c) in out.items():
            print(f"{name} s{seed} {kind:6s} {a:11s} {v:.3f} {c}", flush=True)
    res["L"] = Ls
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}_{seed}.json").write_text(json.dumps(res, default=float))


def summary():
    M = {}
    for kind in ("dyf", "kmeans"):
        cols = [c for c in COLS if not (kind == "kmeans" and c == "bits")]
        print(
            f"\n== {kind} groups: share of the returned list with the query's label\n{'':14s}"
            + "".join(f"{c:>10s}" for c in cols)
        )
        drop = {}
        for s in CLUSTER:
            runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{s}_[0-9].json"))]
            for c in cols:
                M[kind, c, s] = np.mean([r[kind][c][0] for r in runs])
            for c in cols[1:-2]:
                drop.setdefault(c, []).append(np.mean([r[kind]["all"][0] - r[kind][f"-{c}"][0] for r in runs]))
            print(
                f"{s:14s}" + "".join(f"{M[kind, c, s]:10.3f}" for c in cols) + f"  L {runs[0]['L']} ({len(runs)} seeds)"
            )
        mean = {c: np.mean([M[kind, c, s] for s in CLUSTER]) for c in cols}
        print(f"{'mean':14s}" + "".join(f"{mean[c]:10.3f}" for c in cols))
        print(f"{'lost if cut':14s}{'':10s}" + "".join(f"{np.mean(drop[c]):10.3f}" for c in cols[1:-2]))
        d = lambda a, b: np.array([M[kind, a, s] - M[kind, b, s] for s in CLUSTER])  # noqa: E731, B023
        for c in cols[1:-1]:
            e, x = d(c, "exact"), d(c, "expand")
            print(
                f"  {c:10s} vs exact {e.mean():+.3f} [{e.min():+.3f}, {e.max():+.3f}] >=.01 on {(e >= 0.01).sum()}/9 | vs expand {x.mean():+.3f}, level or ahead {(x >= 0).sum()}/9 -> {'HELPS' if (e >= 0.01).sum() >= 6 and (x >= 0).sum() >= 6 and c != 'shuffled' else '-'}"
            )
        single = max(cols[1:-2], key=mean.get)
        a = d("all", single)
        print(
            f"  all vs best single ({single}) {a.mean():+.3f} [{a.min():+.3f}, {a.max():+.3f}] >=.01 on {(a >= 0.01).sum()}/9 -> {'TOGETHER BETTER' if (a >= 0.01).sum() >= 6 else '-'}"
        )
    for c in ("centre", "hierarchy", "louvain", "walk", "bridge", "all"):
        e = np.array([M["dyf", c, s] - M["kmeans", c, s] for s in CLUSTER])
        print(f"dyf - kmeans {c:10s} {e.mean():+.3f} [{e.min():+.3f}, {e.max():+.3f}] dyf ahead {(e > 0).sum()}/9")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else run(sys.argv[2], int(sys.argv[3]))

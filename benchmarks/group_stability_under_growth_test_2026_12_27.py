"""When an index grows, how many old points change group: dyf vs k-means refit vs k-means that only splits?

Data: the eight search sets of one_bit_centred_default_test_2026_12_27.py, at most 50k points, 500 held-out queries.
Start with 25% of the points, add six equal batches. Cells = points / 64 at every step.
Arrival orders: "shuffled" (random) and "topics" (whole topics arrive one after another; labels where the set has
them, otherwise 20 k-means groups).

Arms
  dyf_avg     1 bit, cut at the average. Planes frozen; the largest leaves split until the cell count is met.
  dyf_today   3 bits, cut at 0 (dyf's default fit), same growth policy.
  dyf_refit   dyf's default recursion rebuilt from scratch each step (min leaf size matched once, on the base).
  km_refit    k-means from scratch each step, 25 iterations.
  km_warm     k-means continued from the previous centres plus random new points as extra centres, 5 iterations.
  km_split    k-means base, centres frozen; largest cells split by 2-means; only the split cell's points are relabelled.
  bisect      a tree like dyf_avg whose cuts come from 2-means. Same guarantee as dyf_avg.
  rand_tree   a tree like dyf_avg with random directions (null: stability that any split-only tree gets).
dyf has no growth function: the growing arms are prototypes on dyf-core's own fits.

Measures
  moved    share of old points whose group id changed in a step, ids matched to maximise overlap (same for all arms);
           mean over six steps.
  crossed  share of old points now in a group whose largest old block is not theirs (0 for pure splitting).
  recall   recall@10 after the last step, mean of 1% and 3% of vectors scored, cells ranked by centre, all arms.

RULE (written before any run; per order, seeds averaged)
  A "dyf beats refit": dyf_avg moved <= half of km_refit moved on >= 6/8 sets. Expected; any split-only method can.
  B "dyf has an edge of its own": against km_split AND against bisect, on >= 6/8 sets each, dyf_avg either has moved
    lower by >= .01 with recall no worse than -.01, or recall higher by >= .01 with moved no more than +.005.
  dyf earns a stability claim only if A and B hold in both orders. dyf_today is reported, not judged.

Usage: ... run DATASET SEED | summary
"""

import heapq
import json
import sys
import time

import numpy as np
from centred_cut_default_gate_2026_12_27 import recall
from one_bit_centred_default_test_2026_12_27 import DEPTH, HOME, SEARCH, centres, load, match, tree  # noqa: F401
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from dyf import DensityClassifier

OUT = HOME / ".cache/dyf_group_stability_2026_12_27"
CAP, NQ, STEPS, SIZE = 50_000, 500, 6, 64
ARMS = ["dyf_avg", "dyf_today", "dyf_refit", "km_refit", "km_warm", "km_split", "bisect", "rand_tree"]


def two_means(X, seed):
    c = KMeans(2, n_init=1, max_iter=10, random_state=seed).fit(X).cluster_centers_
    return c.astype(np.float32)


def cut(kind, X, seed):
    """Planes (rows) and offsets of one split."""
    if kind in ("dyf_avg", "dyf_today"):
        c = DensityClassifier(
            embedding_dim=X.shape[1], num_bits=1 if kind == "dyf_avg" else 3, seed=42, skip_isolation=True
        )
        (c.fit_centered_pca if kind == "dyf_avg" else c.fit_raw_pca)(X)
        W = np.asarray(c.get_hyperplanes(), np.float32)
        return W, np.asarray(c.get_offsets(), np.float32) if kind == "dyf_avg" else np.zeros(len(W), np.float32)
    if kind == "bisect":
        a, b = two_means(X, seed)
        return (b - a)[None], np.array([(b @ b - a @ a) / 2], np.float32)
    w = np.random.default_rng(seed).standard_normal(X.shape[1]).astype(np.float32)[None]
    return w, (X @ w.T).mean(0)


class SplitTree:
    def __init__(self, kind):
        self.kind, self.nodes, self.lab, self.k, self.dead = kind, [None], np.zeros(0, int), 1, {}

    def route(self, X):
        out, stack = np.zeros(len(X), int), [(0, np.arange(len(X)))]
        while stack:
            j, i = stack.pop()
            if self.nodes[j] is None:
                out[i] = j
            elif len(i):
                W, b, kids = self.nodes[j]
                p = X[i] @ W.T - b
                codes = np.array(list(kids))
                bits = (codes[:, None] >> np.arange(len(b))) & 1
                miss = np.stack([np.where((p > 0) != s, np.abs(p) + 1e-9, 0).sum(1) for s in bits], 1).argmin(1)
                stack += [(kids[c], i[miss == a]) for a, c in enumerate(codes)]
        return out

    def step(self, X, k):
        self.lab = np.concatenate([self.lab, self.route(X[len(self.lab) :])])
        size = np.bincount(self.lab, minlength=len(self.nodes))
        heap = [(-s, j) for j, s in enumerate(size) if self.nodes[j] is None and s > 1 and self.dead.get(j) != s]
        heapq.heapify(heap)
        while heap and self.k < k:
            s, j = heapq.heappop(heap)
            i = np.flatnonzero(self.lab == j)
            W, b = cut(self.kind, X[i], j)
            code = ((X[i] @ W.T - b > 0) << np.arange(len(b))).sum(1)
            u = np.unique(code)
            if len(u) < 2:
                self.dead[j] = -s
                continue
            kids = {int(c): len(self.nodes) + a for a, c in enumerate(u)}
            self.nodes[j] = (W, b, kids)
            self.nodes += [None] * len(u)
            for c, child in kids.items():
                self.lab[i[code == c]] = child
                heapq.heappush(heap, (-int((code == c).sum()), child))
            self.k += len(u) - 1
        return self.lab.copy()


class SplitKMeans:
    def __init__(self):
        self.C, self.lab = None, np.zeros(0, int)

    def step(self, X, k):
        if self.C is None:
            f = KMeans(k, init="random", n_init=1, max_iter=25, random_state=0).fit(X)
            self.C, self.lab = list(f.cluster_centers_.astype(np.float32)), f.labels_.astype(int)
            return self.lab.copy()
        self.lab = np.concatenate([self.lab, nearest(X[len(self.lab) :], np.stack(self.C))])
        heap = [(-s, j) for j, s in enumerate(np.bincount(self.lab, minlength=len(self.C))) if s > 1]
        heapq.heapify(heap)
        while heap and len(self.C) < k:
            _, j = heapq.heappop(heap)
            i = np.flatnonzero(self.lab == j)
            c = two_means(X[i], j)
            side = nearest(X[i], c)
            if side.min() == side.max():
                continue
            self.C[j], new = c[0], len(self.C)
            self.C.append(c[1])
            self.lab[i[side == 1]] = new
            heapq.heappush(heap, (-int((side == 0).sum()), j))
            heapq.heappush(heap, (-int((side == 1).sum()), new))
        return self.lab.copy()


def nearest(X, C):
    return (X @ C.T - (C**2).sum(1) / 2).argmax(1)


class Refit:
    def __init__(self, kind, seed):
        self.kind, self.m, self.C, self.rng = kind, None, None, np.random.default_rng(seed)

    def step(self, X, k):
        if self.kind == "dyf_refit":
            self.m = self.m or match(X, 3, False)
            lab = np.empty(len(X), int)
            for j, v in enumerate(tree(X, 3, self.m, False)):
                lab[v] = j
            return lab
        if self.kind == "km_refit" or self.C is None:
            f = KMeans(k, init="random", n_init=1, max_iter=25, random_state=0).fit(X)
        else:
            extra = X[self.rng.choice(np.arange(self.n, len(X)), k - len(self.C), replace=False)]
            f = KMeans(k, init=np.concatenate([self.C, extra]), n_init=1, max_iter=5).fit(X)
        self.C, self.n = f.cluster_centers_, len(X)
        return f.labels_.astype(int)


def make(arm, seed):
    if arm == "km_split":
        return SplitKMeans()
    return Refit(arm, seed) if arm in ("dyf_refit", "km_refit", "km_warm") else SplitTree(arm)


def change(old, new):
    a, b = np.unique(old, return_inverse=True)[1], np.unique(new[: len(old)], return_inverse=True)[1]
    T = np.zeros((a.max() + 1, b.max() + 1), np.int32)
    np.add.at(T, (a, b), 1)
    r, c = linear_sum_assignment(-T)
    return 1 - T[r, c].sum() / len(a), 1 - T.max(0).sum() / len(a)


def run(name, seed):
    X, Q, y = load(name)
    rng = np.random.default_rng(100 + seed)
    keep = rng.permutation(len(X))[:CAP]
    X, Q = X[keep], Q[:NQ]
    topic = y[keep] if y is not None else KMeans(20, n_init=1, random_state=seed).fit_predict(X)
    n, res = len(X), {}
    ends = np.linspace(n // 4, n, STEPS + 1).astype(int)
    for order in ("shuffled", "topics"):
        Z = X if order == "shuffled" else X[np.argsort(rng.permutation(topic.max() + 1)[topic], kind="stable")]
        Z = np.ascontiguousarray(Z)
        nn = np.argsort(-(Q @ Z.T), 1)[:, :10]
        for arm in ARMS:
            model, old, moved, crossed, secs, base = make(arm, seed), None, [], [], [], None  # noqa: F841
            for e in ends:
                t0 = time.perf_counter()
                lab = model.step(Z[:e], e // SIZE)
                secs.append(time.perf_counter() - t0)
                if old is not None:
                    m, c = change(old, lab)
                    moved.append(m)
                    crossed.append(c)
                old = lab
            L = [v for v in np.split(np.argsort(lab, kind="stable"), np.cumsum(np.bincount(lab))[:-1]) if len(v)]
            r = float(recall(np.argsort(-(Q @ centres(Z, L).T), 1), L, nn, n).mean())
            res[f"{order}/{arm}"] = dict(
                moved=moved,
                crossed=crossed,
                recall=r,
                cells=len(L),
                largest=max(map(len, L)),
                base_s=secs[0],
                grow_s=sum(secs[1:]),
            )
            print(
                f"{name} s{seed} {order:8s} {arm:9s} moved {np.mean(moved):.3f} crossed {np.mean(crossed):.3f} recall {r:.3f} cells {len(L)}/{n // SIZE} largest {max(map(len, L))} grow {sum(secs[1:]):.1f}s",
                flush=True,
            )
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}_{seed}.json").write_text(json.dumps(res))


def summary():
    ok = {}
    for order in ("shuffled", "topics"):
        v = {}
        for s in SEARCH:
            runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{s}_[0-9].json"))]
            v[s] = {
                a: [
                    np.mean([np.mean(r[f"{order}/{a}"][k]) for r in runs])
                    for k in ("moved", "crossed", "recall", "cells", "largest", "grow_s")
                ]
                for a in ARMS
            }
        print(f"\n== {order}: moved % / recall  ({len(runs)} seeds)\n{'':13s}" + "".join(f"{a:>13s}" for a in ARMS))
        for s in SEARCH:
            print(f"{s:13s}" + "".join(f"{100 * v[s][a][0]:6.1f} /{v[s][a][2]:.3f}" for a in ARMS))
        for i, lab in enumerate(["moved", "crossed", "recall", "cells", "largest", "grow_s"]):
            print(f"mean {lab:8s}" + "".join(f"{np.mean([v[s][a][i] for s in SEARCH]):13.3f}" for a in ARMS))
        d = {s: v[s]["dyf_avg"] for s in SEARCH}
        A = sum(d[s][0] <= v[s]["km_refit"][0] / 2 for s in SEARCH)
        B = {}
        for a in ("km_split", "bisect"):
            dm = {s: d[s][0] - v[s][a][0] for s in SEARCH}
            dr = {s: d[s][2] - v[s][a][2] for s in SEARCH}
            B[a] = sum((dm[s] <= -0.01 and dr[s] >= -0.01) or (dr[s] >= 0.01 and dm[s] <= 0.005) for s in SEARCH)
            print(
                f"dyf_avg - {a}: moved {np.mean(list(dm.values())):+.4f} [{min(dm.values()):+.4f}, {max(dm.values()):+.4f}]  recall {np.mean(list(dr.values())):+.3f} [{min(dr.values()):+.3f}, {max(dr.values()):+.3f}]  wins {B[a]}/8"
            )
        ok[order] = (A >= 6, min(B.values()) >= 6)
        print(f"A {A}/8 {'PASS' if A >= 6 else 'FAIL'}   B {B} {'PASS' if min(B.values()) >= 6 else 'FAIL'}")
    print("\nOVERALL", "PASS" if all(a and b for a, b in ok.values()) else "FAIL")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else run(sys.argv[2], int(sys.argv[3]))

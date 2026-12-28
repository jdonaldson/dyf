"""Alternating k-means and hashing: one k-means pass, fit hash cuts to its centres, use the hash to assign points, repeat.

Groups: k = n / 64, started from random points. All loops share the same first k-means pass. Every "round" below assigns all
points once and recomputes the centres. Single thread throughout (set VECLIB_MAXIMUM_THREADS=1).

The hash is a top-down tree over the CENTRES (weighted by their number of points), ending at a few centres per leaf.
  gap      direction: leading principal direction of the centres in the node; cut in the widest gap between projected centres
           among those that leave 30% to 70% of the points on each side
  avg      same direction, cut at the average (dyf's average cut, applied to centres)
  random   random direction, cut at the median centre
A point follows the cuts, also visits the leaves it missed by the smallest margin, and takes the nearest centre found there.

Loops
  km           plain k-means: every point compared with every centre
  suggest      hash (gap) proposes candidate centres, nearest one wins; suggest_avg and suggest_rand use the other trees
  twolevel     the standard shortcut: about sqrt(k) super-centres over the centres, open the nearest few
  decide       tree with one centre per leaf; the leaf IS the group. A tree refitted to its own groups returns the same
               groups, so each round first makes one full k-means pass, then lets the hash decide.
  dyf_avg      dyf's average-cut tree on the points, no loop
Leaf size and number of leaves (or super-centres opened) are picked once per loop: the fastest that sends at least 95% of 2,000
sample points to their true nearest centre of the first pass.

Outcomes: recall@10 of plain group search at 3% and 6% counted work (rank rule tuned on 400 queries, 600 scored), after 1, 2, 4
and 8 passes in all; share of points in their true nearest group; time to place one point, one at a time (compiled); and time
to place all points at once, where plain k-means may use matrix products.

RULES (written before any run), >= 6/8 sets each
  Hash can carry k-means: suggest after 8 passes within .005 recall of km after 8, and placing single points >= 2x faster.
  It pays for whole builds: suggest's time for all points is below plain k-means' with matrix products.
  Hash beats the standard shortcut: suggest places single points >= 1.1x faster than twolevel.
  Fitting to centres matters: suggest places single points >= 1.1x faster than suggest_rand.
  Gaps matter: >= 1.05x faster than suggest_avg.
  k-means improves dyf's hash: decide after 8 passes >= dyf_avg + .01 recall.
  Looping helps decide: decide after 8 passes >= decide after 2 + .005.
  One pass is nearly enough (km after 1 pass within .01 of 8): reported, not a goal.

Prior art, from memory: approximate k-means with a tree or two-level index for assignment (Philbin et al. 2007), ITQ's
alternation between codes and rotation (2011).

Usage: ... run DATASET... | show
"""

import json
import sys
import time

import numba as nb
import numpy as np
from bridge_sort_density_entropy_search_test_2026_12_27 import PLAIN, Index
from group_stability_under_growth_test_2026_12_27 import SplitTree
from hash_codes_dyf_groups_and_timing_test_2026_12_27 import dot, evaluate, queries
from one_bit_centred_default_test_2026_12_27 import HOME, SEARCH

OUT = HOME / ".cache/dyf_kmeans_hash_loop_2026_12_27"
PASSES, NT, GOAL = (1, 2, 4, 8), 400, 0.95
LOOPS = ["km", "suggest", "suggest_avg", "suggest_rand", "twolevel", "decide"]


def update(X, lab, C):
    """New centres; an emptied group keeps its old one."""
    size = np.bincount(lab, minlength=len(C))
    o = np.argsort(lab, kind="stable")
    S = np.add.reduceat(X[o], (np.cumsum(size) - size)[size > 0], axis=0)
    C = C.copy()
    C[size > 0] = S / size[size > 0, None]
    return C, size


def nearest(X, C):
    """Full comparison with matrix products."""
    h = (C**2).sum(1) / 2
    return np.concatenate([(X[a : a + 4096] @ C.T - h).argmax(1) for a in range(0, len(X), 4096)])


def tree(C, w, leaf, kind, rng):
    """Arrays W, cut, child (>= 0 node, < 0 leaf -1-i), and leaves as slices of `order`."""
    W, cut, child, order, first = [], [], [], [], [0]

    def grow(idx):
        if len(idx) <= leaf:
            order.extend(idx)
            first.append(len(order))
            return -len(first) + 1
        A, m = C[idx], np.maximum(w[idx], 1)
        mean = m @ A / m.sum()
        if kind == "random":
            u = rng.standard_normal(C.shape[1]).astype(np.float32)
        else:
            R = (A - mean) * np.sqrt(m)[:, None]
            u = np.linalg.eigh(R @ R.T)[1][:, -1] @ R if len(idx) <= C.shape[1] else np.linalg.eigh(R.T @ R)[1][:, -1]
        u = (u / max(np.linalg.norm(u), 1e-12)).astype(np.float32)
        p = A @ u
        o = np.argsort(p)
        s = p[o]
        if kind == "gap":
            share = np.cumsum(m[o])[:-1] / m.sum()
            ok = (share >= 0.3) & (share <= 0.7)
            ok = ok if ok.any() else np.arange(len(s) - 1) == len(s) // 2 - 1
            i = int(np.argmax(np.where(ok, np.diff(s), -1)))
            t = (s[i] + s[i + 1]) / 2
        else:
            t = float(mean @ u) if kind == "avg" else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
        right = p > t
        if right.all() or not right.any():
            right = np.zeros(len(p), bool)
            right[o[len(o) // 2 :]] = True
        me = len(W)
        W.append(u), cut.append(t), child.append([0, 0])
        child[me] = [grow(idx[~right]), grow(idx[right])]
        return me

    grow(np.arange(len(C)))
    return (
        np.array(W, np.float32),
        np.array(cut, np.float32),
        np.array(child, np.int64),
        np.array(order, np.int64),
        np.array(first, np.int64),
    )


@nb.njit(fastmath=True)
def tree_place(X, W, cut, child, order, first, CO, half, leaves, out):
    """Best-first over missed margins; CO and half hold the centres in leaf order."""
    todo, cost = np.empty(4096, np.int64), np.empty(4096, np.float32)
    products = 0
    for a in range(X.shape[0]):
        x, c, best, win = X[a], 1, nb.float32(-1e9), 0
        todo[0], cost[0] = 0, 0
        for _ in range(leaves):
            if c == 0:
                break
            y = 0
            for z in range(1, c):
                if cost[z] < cost[y]:
                    y = z
            node, base = todo[y], cost[y]
            c -= 1
            todo[y], cost[y] = todo[c], cost[c]
            while node >= 0:
                m = dot(x, W[node]) - cut[node]
                products += 1
                side = 1 if m > 0 else 0
                todo[c], cost[c] = child[node, 1 - side], max(base, abs(m))
                c += 1
                node = child[node, side]
            for i in range(first[-node - 1], first[-node]):
                v = dot(x, CO[i]) - half[i]
                products += 1
                if v > best:
                    best, win = v, order[i]
        out[a] = win
    return products


@nb.njit(fastmath=True)
def cell_place(X, S, shalf, order, first, CO, half, opened, out):
    s = np.empty(S.shape[0], np.float32)
    products = 0
    for a in range(X.shape[0]):
        x, best, win = X[a], nb.float32(-1e9), 0
        for j in range(S.shape[0]):
            s[j] = dot(x, S[j]) - shalf[j]
        products += S.shape[0]
        for _ in range(opened):
            j = 0
            for z in range(1, S.shape[0]):
                if s[z] > s[j]:
                    j = z
            s[j] = -1e9
            for i in range(first[j], first[j + 1]):
                v = dot(x, CO[i]) - half[i]
                products += 1
                if v > best:
                    best, win = v, order[i]
        out[a] = win
    return products


@nb.njit(fastmath=True)
def full_place(X, C, half, out):
    for a in range(X.shape[0]):
        best = nb.float32(-1e9)
        for i in range(C.shape[0]):
            v = dot(X[a], C[i]) - half[i]
            if v > best:
                best, out[a] = v, i


class Placer:
    def __init__(self, C, w, loop, size, opened, seed=0):
        self.opened, self.loop, half = opened, loop, ((C**2).sum(1) / 2).astype(np.float32)
        if loop == "twolevel":
            k1 = max(2, min(size, len(C) // 2))
            rng = np.random.default_rng(seed)
            S = C[rng.choice(len(C), k1, replace=False)]
            for _ in range(8):
                lab = nearest(C, S)
                S, n = update(C, lab, S)
            lab = nearest(C, S)
            self.order = np.argsort(lab, kind="stable")
            self.first = np.concatenate([[0], np.cumsum(np.bincount(lab, minlength=k1))])
            self.S, self.shalf, self.opened = S, ((S**2).sum(1) / 2).astype(np.float32), min(opened, k1)
        else:
            kind = {"suggest": "gap", "suggest_avg": "avg", "suggest_rand": "random", "decide": "gap"}[loop]
            self.W, self.cut, self.child, self.order, self.first = tree(C, w, size, kind, np.random.default_rng(seed))
        self.CO, self.half = np.ascontiguousarray(C[self.order]), half[self.order]

    def place(self, X):
        out = np.empty(len(X), np.int64)
        t = time.perf_counter()
        if self.loop == "twolevel":
            p = cell_place(X, self.S, self.shalf, self.order, self.first, self.CO, self.half, self.opened, out)
        else:
            p = tree_place(
                X, self.W, self.cut, self.child, self.order, self.first, self.CO, self.half, self.opened, out
            )
        self.seconds, self.products = time.perf_counter() - t, p / len(X)
        return out


def light(X, lab):
    """The parts of Index that plain search needs."""
    ix = Index.__new__(Index)
    u, ix.cell = np.unique(lab, return_inverse=True)
    ix.n, ix.d, ix.k = *X.shape, len(u)
    ix.C, ix.size = update(X, ix.cell, np.zeros((ix.k, ix.d), np.float32))
    ix.norm = np.maximum(np.linalg.norm(ix.C, axis=1), 1e-6)
    o = np.random.default_rng(0).permutation(ix.n)
    o = o[np.argsort(ix.cell[o], kind="stable")]
    ix.pos = np.empty(ix.n, int)
    ix.pos[o] = np.arange(ix.n) - (np.cumsum(ix.size) - ix.size)[ix.cell[o]]
    return ix


def run(name):
    t0 = time.time()
    X, Q, near = queries(name, 0)
    X = np.ascontiguousarray(X)
    n, k, rng = len(X), len(X) // 64, np.random.default_rng(0)
    tune, test = np.arange(NT), np.arange(NT, len(Q))

    def recall(lab):
        ix = light(X, lab)
        S = Q @ ix.C.T
        how = max(PLAIN, key=lambda h: evaluate(ix, S, near, h, tune, (1,))[0])
        return float(evaluate(ix, S, near, how, test, (1,))[0])

    C0 = X[np.sort(rng.choice(n, k, replace=False))].copy()
    lab1 = nearest(X, C0)
    C1, w1 = update(X, lab1, C0)
    first_recall = recall(lab1)
    some = X[rng.choice(n, min(n, 2000), replace=False)]
    true = nearest(some, C1)
    p = Placer(C1, w1, "suggest", 16, 10**6)  # every leaf opened: must equal the full comparison
    half = (C1**2).sum(1) / 2
    score = lambda lab: (some * C1[lab]).sum(1) - half[lab]  # noqa: E731
    assert np.abs(score(p.place(some)) - score(true)).max() < 1e-4
    out = np.empty(len(some), np.int64)
    full_place(some, C1, half.astype(np.float32), out)
    assert np.abs(score(out) - score(true)).max() < 1e-4
    res = {"n": n, "k": k, "dyf_avg": recall(SplitTree("dyf_avg").step(X, k)), "loops": {}}
    for loop in LOOPS:
        pick, best = (1, 1), None
        if loop in ("km", "decide"):
            pass
        else:
            sizes = (4, 8, 16, 32) if loop != "twolevel" else sorted({int(k**0.5 * f) for f in (0.5, 1, 2, 4)})
            for size in sizes:
                for opened in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
                    q = Placer(C1, w1, loop, size, opened)
                    hit = float((score(q.place(some)) >= score(true) - 1e-6).mean())
                    if hit >= GOAL:
                        t = min(q.seconds, (q.place(some), q.seconds)[1])
                        if best is None or t < best:
                            pick, best = (size, opened), t
                        break
            if best is None:
                pick = (sizes[-1], 128)
        C, w, lab, rec, build = C1, w1, lab1, {1: first_recall}, 0.0
        for r in range(2, max(PASSES) + 1):
            t = time.perf_counter()
            if loop in ("km", "decide"):
                lab = nearest(X, C)
            if loop == "decide":
                C, w = update(X, lab, C)
            if loop != "km":
                q = Placer(C, w, loop, *pick)
                lab = q.place(X)
            build += time.perf_counter() - t
            C, w = update(X, lab, C)
            if r in PASSES:
                rec[r] = recall(lab)
        # placing points against this loop's final centres
        true_end, h = nearest(some, C), ((C**2).sum(1) / 2).astype(np.float32)
        end = lambda lab: (some * C[lab]).sum(1) - h[lab]  # noqa: E731, B023
        if loop == "km":
            times = []
            for _ in range(5):
                t = time.perf_counter()
                full_place(some, C, h, out)
                times.append(time.perf_counter() - t)
            agree, products = 1.0, float(k)
        else:
            q = Placer(C, w, loop, *pick)
            times, lab_end = [], None
            for _ in range(5):
                lab_end = q.place(some)
                times.append(q.seconds)
            agree, products = float((end(lab_end) >= end(true_end) - 1e-6).mean()), float(q.products)
        size = np.bincount(lab, minlength=k)
        res["loops"][loop] = dict(
            recall=rec,
            pick=pick,
            us=1e6 * float(np.median(times)) / len(some),
            agree=agree,
            products=products,
            build=build / (max(PASSES) - 1),
            biggest=int(size.max()),
            empty=int((size == 0).sum()),
        )
        e = res["loops"][loop]
        print(
            f"{name} {loop:13s} recall "
            + " ".join(f"{e['recall'][r]:.3f}" for r in PASSES)
            + f"  place {e['us']:.1f} us, {products:.0f} products, {agree:.1%} right  all points {e['build']:.2f} s  setting {pick}  largest {e['biggest']} empty {e['empty']}",
            flush=True,
        )
    print(f"{name} k {k} dyf_avg recall {res['dyf_avg']:.3f}; done in {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res))


def show():
    R = {s: json.loads((OUT / f"{s}.json").read_text()) for s in SEARCH if (OUT / f"{s}.json").exists()}
    L = lambda key, loop: np.array([r["loops"][loop][key] for r in R.values()])  # noqa: E731
    rec = lambda loop, p: np.array([r["loops"][loop]["recall"][str(p)] for r in R.values()])  # noqa: E731
    dyf = np.array([r["dyf_avg"] for r in R.values()])
    print("mean recall after 1, 2, 4, 8 passes; mean us per point; share right; seconds per pass over all points")
    for x in LOOPS:
        print(
            f"  {x:13s}"
            + " ".join(f"{rec(x, p).mean():.3f}" for p in PASSES)
            + f"   {L('us', x).mean():7.1f}  {L('agree', x).mean():.3f}  {L('build', x).mean():.2f}"
        )
    print(f"  dyf_avg      {dyf.mean():.3f}")
    print("per set:", list(R))
    for t, v in {
        "suggest - km recall, 8 passes": rec("suggest", 8) - rec("km", 8),
        "decide - dyf_avg recall": rec("decide", 8) - dyf,
        "decide - km recall": rec("decide", 8) - rec("km", 8),
        "decide 8 - decide 2": rec("decide", 8) - rec("decide", 2),
        "km 1 - km 8": rec("km", 1) - rec("km", 8),
        **{
            f"{x} us / suggest us": L("us", x) / L("us", "suggest")
            for x in ("km", "twolevel", "suggest_rand", "suggest_avg")
        },
        "km s / suggest s, all points": L("build", "km") / L("build", "suggest"),
    }.items():
        print(f"  {t:32s}" + " ".join(f"{x:+8.3f}" for x in v))
    fast = lambda x: L("us", x) / L("us", "suggest")  # noqa: E731
    for t, ok in {
        "hash can carry k-means": (rec("suggest", 8) >= rec("km", 8) - 0.005) & (fast("km") >= 2),
        "pays for whole builds": L("build", "suggest") < L("build", "km"),
        "hash beats the standard shortcut": fast("twolevel") >= 1.1,
        "fitting to centres matters": fast("suggest_rand") >= 1.1,
        "gaps matter": fast("suggest_avg") >= 1.05,
        "k-means improves dyf's hash": rec("decide", 8) >= dyf + 0.01,
        "looping helps decide": rec("decide", 8) >= rec("decide", 2) + 0.005,
    }.items():
        print(f"RULE {t}: {ok.sum()}/{len(R)}  {'PASS' if ok.sum() >= 6 else 'FAIL'}")
    print(f"reported: one pass within .01 of eight on {(rec('km', 1) >= rec('km', 8) - 0.01).sum()}/{len(R)}")


if __name__ == "__main__":
    [run(x) for x in sys.argv[2:]] if sys.argv[1] == "run" else show()

"""Does giving each query its own reading budget beat a fixed budget, and beat skipping, on top of two-level search?

why_true_neighbours_are_missed_test_2026_12_28.py found that the hardest 10% of queries hold 60 to 71% of the misses. So: read few groups for
easy queries and many for hard ones. The idea is known (learned early termination, Li et al. 2020); the question is whether it pays here, over
the skipping we already have, and whether density helps it.

Every arm uses hierarchical k-means groups (one repair round) of about 64 or 128 points and two-level search with matrix products.
  fixed    read the best P groups
  skip     order the best P groups by centre score + beta * spread, pass over a group when size * chance of beating the current 10th best
           / (size + 8) is below eps (ours_kernel of group_skipping_vs_published_rivals_test_2026_12_27.py, here over two-level search)
  effort   read the best P0 groups, take six signals, set this query's own P in one formula, read the rest
  nodens   effort without the two signals that use spread (density): what does density add?
  both     effort, and pass over groups in the second part by skip's test
Signals after P0 groups: best centre score; best minus P0-th score; 10th best similarity so far; that minus the P0-th group's centre score; mean
spread of the groups read; the fourth divided by the fifth. Spread is one number per group, from the length of its centre.
Formula: finds in the p-th ranked group ~ exp(b + w . (signals, squares)) * p^-c, a Poisson regression on 3,000 training queries. Read while the
expected finds exceed eps, so P = (exp(b + w . f) / eps)^(1/c).

Data: arXiv 628,409 x 384, sec10quant filings 229,243 x 768. Each seed holds out its own 6,000 queries: 3,000 fit the formula, 1,000 pick settings,
2,000 are timed. Everything else is indexed.

STAGE 1, counts (seed 0, never judged): points read at 95% recall with every centre ranked, for the arms above, a boosted-tree version of
the formula, and an oracle that knows where each query's neighbours are. No rule.
STAGE 2, time (seeds 1 and 2): settings on the tuning time/recall frontier (at most 9 per arm) timed on the test queries, interleaved, median of 5,
one thread, one query at a time. Speedups at equal test recall are read two ways: a fitted curve, and straight lines between the fastest settings.
RULES, at 95% recall, on both sets and both seeds, by BOTH readings
  Effort pays:              effort at least 1.1x faster than the faster of fixed and skip.
  Density helps effort:     effort at least 1.05x faster than nodens.
Reported: 90% and 98%, skip over fixed.
Changed after stage 1 and before any timing: both dropped (it read no fewer points than effort), and skip given more settings (it missed 98% on arXiv).

Usage: ... exact NAME SEED | counts NAME | run NAME SEED | show
"""

import json
import sys
import time

import numba as nb
import numpy as np
import two_level_search_with_matrix_products_test_2026_12_28 as mx
from group_skipping_vs_published_rivals_test_2026_12_27 import BINS, TAIL, rough_order
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor

two, h, times = mx.two, mx.h, mx.times
OUT = two.c.HOME / ".cache/dyf_effort_per_query_2026_12_28"
FIT, TUNE, TEST = slice(0, 3000), slice(3000, 4000), slice(4000, 6000)
SIZES, GOALS = (64, 128), (0.90, 0.95, 0.98)
ARMS = ["fixed", "skip", "effort", "nodens"]
EPS = (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.08)
RATES = tuple(float(x) for x in np.geomspace(0.002, 0.2, 10))


# ---------------------------------------------------------------- kernels


@nb.njit(fastmath=True)
def rank_centres(q, S, shalf, order, first, opened, CO, mul, add, top, s, r, who):
    """s: product with the centre; r: minus the ranking score; both for the centres under the opened super-centres."""
    k1 = S.shape[0]
    times(S, q, top)
    for j in range(k1):
        top[j] = shalf[j] - top[j]
    cut = np.partition(top, opened - 1)[opened - 1]
    c, left = 0, opened
    for j in range(k1):
        if top[j] <= cut and left > 0:
            left -= 1
            x, y = first[j], first[j + 1]
            times(CO[x:y], q, s[c : c + y - x])
            for i in range(x, y):
                g = order[i]
                r[c], who[c] = -(s[c] * mul[g] + add[g]), g
                c += 1
    return c


@nb.njit(fastmath=True)
def read_one(q, V, a, b, out, val):
    for i in range(a, b):
        h.push(out, val, i, h.dot(q, V[i]))


@nb.njit(fastmath=True)
def fixed_kernel(Q, V, start, mul, add, P, out, S, shalf, order, first, opened, CO):
    """P: one budget per query."""
    k = CO.shape[0]
    top, s, r, who = (
        np.empty(S.shape[0], np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.int64),
    )
    total = 0
    for a in range(Q.shape[0]):
        c = rank_centres(Q[a], S, shalf, order, first, opened, CO, mul, add, top, s, r, who)
        left = min(P[a], c)
        cut = np.partition(r[:c], left - 1)[left - 1]
        val = np.full(10, nb.float32(-9))
        for x in range(c):
            if r[x] <= cut and left > 0:
                left -= 1
                i, j = start[who[x]], start[who[x] + 1]
                read_one(Q[a], V, i, j, out[a], val)
                total += j - i
    return total


@nb.njit(fastmath=True)
def skip_kernel(Q, V, start, mul, add, P, out, S, shalf, order, first, opened, CO, sd, beta, eps, tail):
    k = CO.shape[0]
    top, s, r, who = (
        np.empty(S.shape[0], np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.int64),
    )
    keep, rank = np.empty(P, np.int64), np.empty(P, np.float32)
    turn, bins, H = np.empty(P, np.int64), np.empty(P, np.int64), np.empty(BINS + 1, np.int64)
    total = 0
    for a in range(Q.shape[0]):
        c = rank_centres(Q[a], S, shalf, order, first, opened, CO, mul, add, top, s, r, who)
        most = min(P, c)
        cut, m = np.partition(r[:c], most - 1)[most - 1], 0
        for x in range(c):
            if r[x] <= cut and m < most:
                keep[m], rank[m] = x, s[x] + beta * sd[who[x]]
                m += 1
        rough_order(rank, m, turn, bins, H)
        val = np.full(10, nb.float32(-9))
        for y in range(m):
            x = keep[turn[y]]
            g = who[x]
            i, j = start[g], start[g + 1]
            if val[-1] > -5:
                z = int(((val[-1] - s[x]) / sd[g] + 4) * 100)
                if (j - i) * tail[min(max(z, 0), 1000)] < eps * (j - i + 8):
                    continue
            read_one(Q[a], V, i, j, out[a], val)
            total += j - i
    return total


@nb.njit(fastmath=True)
def effort_kernel(Q, V, start, mul, add, P0, out, S, shalf, order, first, opened, CO, sd, w, bias, power, eps, tail, F):
    """F: filled with the signals when it has rows, and then nothing more is read. eps > 0 also skips in the second part."""
    k = CO.shape[0]
    top, s, r, who = (
        np.empty(S.shape[0], np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.int64),
    )
    f, total, done = np.empty(6, np.float32), 0, nb.float32(-1e9)
    for a in range(Q.shape[0]):
        c = rank_centres(Q[a], S, shalf, order, first, opened, CO, mul, add, top, s, r, who)
        left = min(P0, c)
        used, cut = left, np.partition(r[:c], left - 1)[left - 1]
        val = np.full(10, nb.float32(-9))
        best, edge, spread = nb.float32(1e9), nb.float32(0), nb.float32(0)
        for x in range(c):
            if r[x] <= cut and left > 0:
                left -= 1
                g = who[x]
                read_one(Q[a], V, start[g], start[g + 1], out[a], val)
                total += start[g + 1] - start[g]
                best = min(best, r[x])
                spread += sd[g]
                if r[x] == cut:
                    edge = s[x]
                r[x] = done
        f[0], f[1], f[2], f[3], f[4] = -best, cut - best, val[-1], val[-1] - edge, spread / used
        f[5] = f[3] / f[4]
        if len(F):
            F[a] = f
            continue
        e = bias
        for x in range(6):
            e += f[x] * (w[x] + f[x] * w[6 + x])
        P = int(min(np.exp(min(e * power, 20.0)), float(c)))
        if P <= used:  # noqa: SIM300
            continue
        left, cut = P - used, np.partition(r[:c], P - 1)[P - 1]
        for x in range(c):
            if r[x] <= cut and r[x] > done and left > 0:
                left -= 1
                g = who[x]
                i, j = start[g], start[g + 1]
                if eps > 0:
                    z = int(((val[-1] - s[x]) / sd[g] + 4) * 100)
                    if (j - i) * tail[min(max(z, 0), 1000)] < eps * (j - i + 8):
                        continue
                read_one(Q[a], V, i, j, out[a], val)
                total += j - i
    return total


# ---------------------------------------------------------------- data and index


def load(name, seed):
    if name == "arxiv":
        X = np.array(np.load(h.DATA, mmap_mode="r"))
    else:
        X = np.load(two.c.HOME / "Projects/sec10quant/data/filing_embeddings.npz")["embeddings"].astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    held = np.random.default_rng(1000 + seed).choice(len(X), 6000, replace=False)
    q = np.zeros(len(X), bool)
    q[held] = True
    return np.ascontiguousarray(X[~q]), np.ascontiguousarray(X[held])


def exact(name, seed):
    X, Q = load(name, seed)
    ids, val = np.empty((6000, 10), np.int64), np.empty((6000, 10), np.float32)
    for a in range(0, 6000, 200):
        S = Q[a : a + 200] @ X.T
        i = np.argpartition(-S, 9, 1)[:, :10]
        v = np.take_along_axis(S, i, 1)
        o = np.argsort(-v, 1)
        ids[a : a + 200], val[a : a + 200] = np.take_along_axis(i, o, 1), np.take_along_axis(v, o, 1)
    np.savez(OUT / f"exact_{name}_seed{seed}.npz", ids=ids, val=val)
    print(name, seed, len(X), "points, mean 10th best", val[:, 9].mean().round(4), flush=True)


class Index:
    def __init__(self, X, Q, ids, val, size, seed):
        t = time.perf_counter()
        ((_, lab, _),) = h.rounds(X, lambda: h.split_hier(X, size, seed), {1: "hier1"})
        self.lab = np.unique(lab, return_inverse=True)[1]
        g = self.g = h.Groups(X, self.lab, seed)
        self.z = 2 * int(g.k**0.5)
        p = self.p = g.ranker("two", self.z)
        self.z, self.seconds = len(p.S), time.perf_counter() - t
        flat, S, zs = np.maximum(1 - g.norm**2, 0) / X.shape[1], Q[FIT][:200] @ g.C.T, []
        for a, row in enumerate(np.argsort(-S / g.norm, 1)[:, :5]):
            zs += [(g.V[g.start[j] : g.start[j + 1]] @ Q[a] - S[a, j]) / np.sqrt(flat[j] + 1e-10) for j in row]
        self.sd = np.sqrt(flat * (np.concatenate(zs) ** 2).mean() + 1e-10).astype(np.float32)
        self.models, score = {}, {}
        for how in ("dot", "cosine", "l2"):
            g.scale(how)
            score[how] = np.mean(
                [g.found(self.search(Q[TUNE], "fixed", P=P)[0], Q[TUNE], val[TUNE, 9]) for P in (4, 16, 48)]
            )
        self.how = max(score, key=lambda x: score[x])
        g.scale(self.how)
        self.true, self.Q = self.lab[ids], Q

    def search(self, Q, arm, P=0, opened=10**6, P0=0, rate=0.0, beta=0.0, eps=0.0, model=None, F=None):
        g, p, f = self.g, self.p, nb.float32
        out = np.full((len(Q), 10), -1, np.int64)
        over = (p.S, p.shalf, p.order, p.first, min(opened, self.z), p.CO)
        t = time.perf_counter()
        if arm == "fixed":
            P = np.full(len(Q), P) if np.ndim(P) == 0 else P
            n = fixed_kernel(Q, g.V, g.start, g.mul, g.add, P, out, *over)
        elif arm == "skip":
            n = skip_kernel(Q, g.V, g.start, g.mul, g.add, min(P, g.k), out, *over, self.sd, f(beta), f(eps), TAIL)
        else:
            w, b, power = model if model else (np.zeros(12, np.float32), 0.0, 1.0)
            F = np.empty((0, 6), np.float32) if F is None else F
            n = effort_kernel(
                Q,
                g.V,
                g.start,
                g.mul,
                g.add,
                P0,
                out,
                *over,
                self.sd,
                w,
                f(b - np.log(rate or 1)),
                f(power),
                f(eps),
                TAIL,
                F,
            )
        return out, 1000 * (time.perf_counter() - t) / len(Q), n / len(Q)

    def signals(self, Q, P0):
        F = np.empty((len(Q), 6), np.float32)
        self.search(Q, "effort", P0=P0, F=F)
        return F

    def finds(self, P0):
        """Mean finds per group in bins of rank beyond P0, for the training queries."""
        if not hasattr(self, "rank"):
            r = -(self.Q[FIT] @ self.g.C.T * self.g.mul + self.g.add)
            self.rank = np.stack([np.searchsorted(np.sort(row), row[t]) for row, t in zip(r, self.true[FIT])])
        edges = np.unique(np.geomspace(P0, min(768, self.g.k), 16).astype(int))
        got = np.stack([((self.rank >= a) & (self.rank < b)).sum(1) for a, b in zip(edges[:-1], edges[1:])], 1)
        return edges, got / np.diff(edges)

    def fit(self, P0, use):
        """Weights for raw signals and squares, constant, 1 / c."""
        key = (P0, tuple(use))
        if key not in self.models:
            edges, y = self.finds(P0)
            F = self.signals(self.Q[FIT], P0).astype(np.float64)
            mean, dev = F.mean(0), F.std(0) + 1e-9
            Z = ((F - mean) / dev)[:, use]
            Z = np.concatenate([Z, Z**2], 1)
            mid = np.log(np.sqrt(edges[:-1] * edges[1:]))
            A = np.concatenate([np.repeat(Z, len(mid), 0), np.tile(mid, len(Z))[:, None]], 1)
            m = PoissonRegressor(alpha=1e-6, max_iter=2000, tol=1e-7).fit(
                A, y.ravel(), sample_weight=np.tile(np.diff(edges), len(Z))
            )
            u, v, w, bias = m.coef_[: len(use)], m.coef_[len(use) : -1], np.zeros(12), m.intercept_
            mu, de = mean[use], dev[use]
            w[use], w[6 + np.array(use)] = u / de - 2 * v * mu / de**2, v / de**2
            bias += (-u * mu / de + v * mu**2 / de**2).sum()
            assert m.coef_[-1] < -0.2, m.coef_[-1]
            e = bias + F @ w[:6] + F**2 @ w[6:]
            assert np.abs(e - m.intercept_ - Z @ m.coef_[:-1]).max() < 1e-3
            self.models[key] = (w.astype(np.float32), float(bias), float(-1 / m.coef_[-1]))
        return self.models[key]


ALL, NODENS = [0, 1, 2, 3, 4, 5], [0, 1, 2, 3]


def check(ix, X, Q, val):
    """Everything read equals brute force; with one signal-free budget the effort arm equals the fixed arm; formula matches numpy."""
    q, g, k = Q[TUNE][:100], ix.g, ix.g.k
    flat = (np.zeros(12, np.float32), 0.0, 1.0)
    v = lambda o: -np.sort(-g.values(o, q), 1)  # noqa: E731
    for arm, kw in (("fixed", dict(P=k)), ("skip", dict(P=k)), ("effort", dict(P0=8, rate=1e-9, model=flat))):
        assert np.abs(v(ix.search(q, arm, **kw)[0]) - val[TUNE][:100]).max() < 1e-4, arm
    A, B = ix.search(q, "fixed", P=20, opened=16), ix.search(q, "effort", P0=8, rate=1 / 20.5, model=flat, opened=16)
    assert np.abs(v(A[0]) - v(B[0])).max() < 1e-5 and A[2] == B[2]
    w, b, power = ix.fit(8, ALL)
    F = ix.signals(q, 8).astype(float)
    P = np.maximum(8, np.exp((b - np.log(0.02) + F @ w[:6] + F**2 @ w[6:]) * power).clip(0, k).astype(int))
    A, B = ix.search(q, "fixed", P=P), ix.search(q, "effort", P0=8, rate=0.02, model=(w, b, power))
    assert abs(A[2] / B[2] - 1) < 0.02, (A[2], B[2])


# ---------------------------------------------------------------- stage 1


def lines(points, goal):
    """Cost at the goal recall by straight lines between the cheapest settings: log cost against -log(1 - recall)."""
    pts = sorted(p for p in points if p[0] < 1)
    front = [a for a in pts if not any(b[0] >= a[0] and b[1] < a[1] for b in pts)]
    r, m = np.array(front).T
    return (
        float(np.exp(np.interp(-np.log(1 - goal), -np.log(1 - r), np.log(m))))
        if r.min() <= goal <= r.max()
        else float("nan")
    )


def counts(name):
    X, Q = load(name, 0)
    e = np.load(OUT / f"exact_{name}_seed0.npz")
    two.c.warm(X)
    ix = Index(X, Q, e["ids"], e["val"], 64, 0)
    check(ix, X, Q, e["val"])
    q, tenth, g = Q[TEST], e["val"][TEST, 9], ix.g
    print(f"{name}: {len(X)} points, {g.k} groups, ranked by {ix.how}", flush=True)
    rows = {}

    def add(row, **kw):
        out, _, n = ix.search(q, **kw)
        rows.setdefault(row, []).append((g.found(out, q, tenth), n))

    for P in (6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384):
        add("fixed", arm="fixed", P=P)
    for P in (32, 96, 256):
        for beta in (0, 0.5, 1):
            for eps in EPS:
                add("skip", arm="skip", P=P, beta=beta, eps=eps)
    sets = {"scores only": [0, 1], "+ 10th best": NODENS, "+ density": ALL}
    for P0 in (4, 8, 16):
        for label, use in sets.items():
            m = ix.fit(P0, use)
            for rate in RATES:
                add(f"effort P0={P0} {label}", arm="effort", P0=P0, rate=rate, model=m)
                if label == "+ density":
                    for eps in (0.0003, 0.001, 0.003, 0.01):
                        add(f"both P0={P0}", arm="both", P0=P0, rate=rate, model=m, eps=eps)
        edges, y = ix.finds(P0)
        mid = np.log(np.sqrt(edges[:-1] * edges[1:]))
        stack = lambda F: np.concatenate([np.repeat(F, len(mid), 0), np.tile(mid, len(F))[:, None]], 1)  # noqa: B023, E731
        b = HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=200,
            monotonic_cst=[0] * 6 + [-1],
            random_state=0,
        )
        b.fit(stack(ix.signals(Q[FIT], P0)), y.ravel(), sample_weight=np.tile(np.diff(edges), 3000))
        lam = b.predict(stack(ix.signals(q, P0))).reshape(len(q), -1)
        for rate in RATES:
            more = lam >= rate
            add(
                f"boosted trees P0={P0}",
                arm="fixed",
                P=np.where(more.any(1), edges[1:][more.shape[1] - 1 - more[:, ::-1].argmax(1)], P0),
            )
    r = -(q @ g.C.T * g.mul + g.add)
    rank = np.sort(np.stack([np.searchsorted(np.sort(a), a[t]) for a, t in zip(r, ix.true[TEST])]), 1)
    for mu in np.geomspace(
        2, 2000, 16
    ):  # read to the rank that is best for this query when one find is worth mu groups
        gain = np.arange(1, 11) * mu - (rank + 1)
        add("oracle", arm="fixed", P=np.where(gain.max(1) > mu * 0, rank[np.arange(len(q)), gain.argmax(1)] + 1, 1))
    res = {a: {str(t): lines(v, t) for t in GOALS} for a, v in rows.items()}
    print(f"{'points read at':32s}" + "".join(f"{t:>9.0%}" for t in GOALS) + "   against fixed")
    for a, v in res.items():
        print(
            f"{a:32s}"
            + "".join(f"{v[str(t)]:9.0f}" for t in GOALS)
            + "   "
            + "  ".join(f"{v[str(t)] / res['fixed'][str(t)]:.2f}" for t in GOALS),
            flush=True,
        )
    (OUT / f"counts_{name}.json").write_text(json.dumps(dict(res=res, rows=rows)))


# ---------------------------------------------------------------- stage 2


def run(name, seed):
    began = time.time()
    X, Q = load(name, seed)
    e = np.load(OUT / f"exact_{name}_seed{seed}.npz")
    val = e["val"]
    two.c.warm(X)
    made, rows = {}, {a: [] for a in ARMS}
    for size in SIZES:
        ix = made[size] = Index(X, Q, e["ids"], val, size, seed)
        check(ix, X, Q, val)
        opens = [o for o in (8, 16, 32, 64) if o < ix.z]
        grid = [
            ("fixed", dict(P=P, opened=o))
            for P in (6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 192, 256)
            for o in opens
        ]
        grid += [
            ("skip", dict(P=P, opened=o, beta=b, eps=x))
            for P in (24, 48, 96, 192, 384)
            for o in opens
            for b in (0, 1)
            for x in EPS
        ]
        for P0 in (4, 8, 16):
            for o in opens:
                for rate in RATES:
                    kw = dict(P0=P0, opened=o, rate=rate)
                    grid += [("effort", kw), ("nodens", kw)]
        for arm, kw in grid:
            m = ix.fit(kw["P0"], NODENS if arm == "nodens" else ALL) if "P0" in kw else None
            out, ms, _ = ix.search(Q[TUNE], arm, model=m, **kw)
            rows[arm].append((ix.g.found(out, Q[TUNE], val[TUNE, 9]), ms, (size, kw)))
        print(
            f"{name} s{seed} size {size}: {ix.g.k} groups, ranked by {ix.how}, screened at {time.time() - began:.0f} s",
            flush=True,
        )
    picks = [(a, *p) for a in ARMS for p in two.c.frontier(rows[a], most=9)]
    ms, rec, read = np.zeros((5, len(picks))), np.zeros(len(picks)), np.zeros(len(picks))
    for r in range(5):
        for x in np.random.default_rng(r).permutation(len(picks)):
            arm, size, kw = picks[x]
            ix = made[size]
            m = ix.fit(kw["P0"], NODENS if arm == "nodens" else ALL) if "P0" in kw else None
            out, ms[r, x], read[x] = ix.search(Q[TEST], arm, model=m, **kw)
            if r == 0:
                rec[x] = ix.g.found(out, Q[TEST], val[TEST, 9])
    res = [
        dict(arm=a, key=s, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]), points=float(read[x]))
        for x, (a, s, kw) in enumerate(picks)
    ]
    (OUT / f"time_{name}_seed{seed}.json").write_text(
        json.dumps(dict(n=len(X), tried={a: len(v) for a, v in rows.items()}, res=res))
    )
    print(f"{name} s{seed} done in {time.time() - began:.0f} s", flush=True)


def show():
    pays, dens = [], []
    for p in sorted(OUT.glob("time_*_seed[12].json")):
        r = json.loads(p.read_text())
        print(f"{p.stem[5:]}  settings tried {r['tried']}")
        for how in ("curve", "lines"):
            T = {
                a: {
                    g: two.c.read(r["res"], a, g)[0]
                    if how == "curve"
                    else lines([(x["recall"], x["ms"]) for x in r["res"] if x["arm"] == a], g)
                    for g in GOALS
                }
                for a in ARMS
            }
            for g in GOALS:
                t = {a: T[a][g] for a in ARMS}
                best = min(t["fixed"], t["skip"])
                x, d = best / t["effort"], t["nodens"] / t["effort"]
                if g == 0.95:
                    pays.append(x)
                    dens.append(d)
                print(
                    f"  {how} {g:.0%}  "
                    + "  ".join(f"{a} {t[a]:.4f}" for a in ARMS)
                    + f" ms | effort over best rival {x:.2f}x, over nodens {d:.2f}x; skip over fixed {t['fixed'] / t['skip']:.2f}x"
                )
    ok = len(pays) == 8
    print("RULE effort pays:", "PASS" if ok and min(pays) >= 1.1 else "FAIL", np.round(pays, 2))
    print("RULE density helps effort:", "PASS" if ok and min(dens) >= 1.05 else "FAIL", np.round(dens, 2))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    what = sys.argv[1]
    if what == "show":
        show()
    elif what == "counts":
        counts(sys.argv[2])
    else:
        {"exact": exact, "run": run}[what](sys.argv[2], int(sys.argv[3]))

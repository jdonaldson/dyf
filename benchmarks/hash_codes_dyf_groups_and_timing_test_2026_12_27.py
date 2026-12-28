"""Hash codes inside groups, second test: do they also fix dyf's own groups, do they hold up against product
quantization, and do they save real time?

PART A (groups / show): the eight search sets, two seeds, 400 tuning and 600 verdict queries, group sizes, F grid, work
accounting and tie rule of hash_codes_inside_kmeans_groups_test_2026_12_27.py. Groups: k-means, and dyf leaves (1 bit +
average cut, largest split first) at equal counts. Keys, 8 bytes per point:
  rot64   signs along 64 leading principal directions of the offsets, randomly rotated
  pq      product quantization of the same 64 values: 8 codebooks of 256, trained on 30k points; its tables cost
          256 * 64 / d products per query on top of the 64 projections
  rand64  signs along 64 random directions, decoded by least squares (reported, not judged)
  null    rot64 with codes shuffled inside each group (must fall below plain)
RULES (written before any run; seeds averaged)
  Partition stops mattering: dyf + rot64 >= k-means + rot64 - .005 on >= 6/8 sets.
  Hash holds up against PQ (k-means groups): mean rot64 >= mean pq - .003, and within .005 on >= 6/8.

PART B (time / showtime): one thread, one dataset at a time. The same style of compiled kernel for both arms on k-means
groups, vectors stored group by group.
  plain   rank groups by centre, compare every vector in the best P groups
  hash    rank groups by centre, project the query, build 8 tables, 8 lookups per point in the best P groups, compare the
          best m in full
Group size, P and m are picked on 200 tuning queries: fastest setting reaching the recall target there. Time is the median
of 5 passes over the 600 verdict queries. dyf's search_ivf (Python) at plain's 95% setting is timed for reference only.
RULE  Worth building: hash at least 1.5x faster than plain at 95% recall on >= 6/8 sets.
"""

import json
import sys
import time

import numba as nb
import numpy as np
from bridge_sort_density_entropy_search_test_2026_12_27 import PLAIN, SIZES, WORK, Index
from group_stability_under_growth_test_2026_12_27 import SplitTree
from hash_codes_inside_kmeans_groups_test_2026_12_27 import FS, NT, directions, signs
from hash_codes_inside_kmeans_groups_test_2026_12_27 import OUT as FIRST
from native_search_kmeans_comparison_2026_12_27 import leaf
from one_bit_centred_default_test_2026_12_27 import HOME, SEARCH, load
from sklearn.cluster import KMeans

OUT = HOME / ".cache/dyf_hash_groups_timing_2026_12_27"
ARMS = ["plain", "rot64", "pq", "rand64", "null"]
PS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
# MS first ended at 640; hash picked that cap on wiki_1024d (and at 98% on clinc150 in the smoke run). Run stopped, MS
# extended to 5120, all sets retimed. Old log: time-stopped-m-cap-640.log. Rule unchanged. Part A was already complete.
# Second timing run stopped at newsgroups20 by Timed.check: points tied at the cutoff could use up m before better points
# were reached. Fixed, and np.partition replaced by a 1024-bin histogram cut (3x cheaper), both on the hash side only. All
# sets retimed. Old log: time-stopped-tie-bug.log.
MS = [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]
TARGETS = (0.90, 0.95, 0.98)


def queries(name, seed):
    X, Q, _ = load(name)
    Q = Q[np.random.default_rng(50 + seed).permutation(len(Q))[:1000]]
    cos = Q @ X.T
    return X, Q, cos >= (-np.partition(-cos, 9, 1)[:, 9] - 1e-6)[:, None]


def kmeans(X, k, seed):
    return KMeans(k, init="random", n_init=1, max_iter=15, random_state=seed).fit(X).labels_


# ---------------------------------------------------------------- part A


def guesses(X, Q, ix, rng):
    """key -> (guessed offset score per query and point, products per candidate, products per query)."""
    n, d = X.shape
    R = X - ix.C[ix.cell]
    W = directions(R, 64, "rot", rng)
    B = signs(R, W)
    yield "rot64", ((Q @ W) @ B.T, 8 / d, 64)
    o = np.argsort(ix.cell + rng.random(n))  # random order inside each group
    sh = np.empty(n, int)
    sh[np.argsort(ix.cell, kind="stable")] = o
    yield "null", ((Q @ W) @ B[sh].T, 8 / d, 64)
    Z, q, G = R @ W, Q @ W, np.zeros((len(Q), n), np.float32)
    fit = rng.permutation(n)[:30_000]
    for u in range(8):
        c = slice(8 * u, 8 * u + 8)
        km = KMeans(256, init="random", n_init=1, max_iter=10, random_state=u).fit(Z[fit, c])
        G += (q[:, c] @ km.cluster_centers_.T.astype(np.float32))[:, km.predict(Z[:, c])]
    yield "pq", (G, 8 / d, 64 + 256 * 64 / d)
    B = np.where(R @ directions(R, 64, "rand", rng) > 0, 1, -1).astype(np.float32)
    D = np.linalg.solve(B.T @ B + 1e-3 * n * np.eye(64), B.T @ R).astype(np.float32)
    yield "rand64", ((Q @ D.T) @ B.T, 8 / d, 64)


def evaluate(ix, S, near, how, q, F, G=None, cost=0.0, extra=0):
    before, n, out = ix.order(S[q], how), ix.n, np.zeros(len(F))
    for r, i in enumerate(q):
        rank = before[r][ix.cell] + ix.pos
        g = None if G is None else S[i][ix.cell] + G[i]
        for f, mult in enumerate(F):
            for w in WORK:
                b = int(max(w * n - ix.k - extra, 0) / (1 + mult * cost))
                if b < 1:
                    continue
                pool = np.flatnonzero(rank < (b if g is None else mult * b))
                if g is not None and b < len(pool):
                    pool = pool[np.argpartition(-g[pool], b - 1)[:b]]
                out[f] += min(10, near[i, pool].sum())
    return out / (10 * len(q) * len(WORK))


def groups(name, seed):
    X, Q, near = queries(name, seed)
    n, tune, test, res = len(X), np.arange(NT), np.arange(NT, len(Q)), {}
    for kind in ("kmeans", "dyf"):
        tree, best = SplitTree("dyf_avg"), {a: (-1.0,) for a in ARMS}
        for sz in SIZES:
            lab = kmeans(X, n // sz, seed) if kind == "kmeans" else tree.step(X, n // sz)
            rng = np.random.default_rng(seed)
            ix = Index(X, lab, rng)
            S = Q @ ix.C.T
            v = [evaluate(ix, S, near, h, tune, (1,))[0] for h in PLAIN]
            how = PLAIN[int(np.argmax(v))]
            if max(v) > best["plain"][0]:
                best["plain"] = (max(v), evaluate(ix, S, near, how, test, (1,))[0], sz, 1)
            for key, val in guesses(X, Q, ix, rng):
                v = evaluate(ix, S, near, how, tune, FS, *val)
                f = int(np.argmax(v))
                if v[f] > best[key][0]:
                    best[key] = (v[f], evaluate(ix, S, near, how, test, (FS[f],), *val)[0], sz, FS[f])
        res[kind] = best
        for a in ARMS:
            print(
                f"{name} s{seed} {kind:6s} {a:7s} tune {best[a][0]:.3f} test {best[a][1]:.3f} size {best[a][2]} F {best[a][3]}",
                flush=True,
            )
    first = json.loads((FIRST / f"{name}_{seed}.json").read_text())
    print(
        f"{name} s{seed} CHECK against first test: plain {res['kmeans']['plain'][1] - first['plain'][1]:+.4f} rot64 {res['kmeans']['rot64'][1] - first['rot64'][1]:+.4f}",
        flush=True,
    )
    (OUT / f"groups_{name}_{seed}.json").write_text(json.dumps(res, default=float))


def show():
    M = {}
    for kind in ("kmeans", "dyf"):
        print(f"\n== {kind} groups\n{'':13s}" + "".join(f"{a:>9s}" for a in ARMS))
        for s in SEARCH:
            runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"groups_{s}_[0-9].json"))]
            for a in ARMS:
                M[kind, a, s] = np.mean([r[kind][a][1] for r in runs])
            print(f"{s:13s}" + "".join(f"{M[kind, a, s]:9.3f}" for a in ARMS) + f"  ({len(runs)} seeds)")
        print(f"{'mean':13s}" + "".join(f"{np.mean([M[kind, a, s] for s in SEARCH]):9.3f}" for a in ARMS))

    def d(x, y):
        v = np.array([M[(*x, s)] - M[(*y, s)] for s in SEARCH])
        print(
            f"{' '.join(x):14s} - {' '.join(y):14s} mean {v.mean():+.4f} [{v.min():+.4f}, {v.max():+.4f}]  >=-.005 {(v >= -0.005).sum()}/8  >0 {(v > 0).sum()}/8"
        )
        return v

    print()
    a, b = d(("dyf", "rot64"), ("kmeans", "rot64")), d(("kmeans", "rot64"), ("kmeans", "pq"))
    (
        d(("dyf", "plain"), ("kmeans", "plain")),
        d(("dyf", "rot64"), ("kmeans", "plain")),
        d(("dyf", "rot64"), ("dyf", "pq")),
        d(("kmeans", "rot64"), ("kmeans", "rand64")),
    )
    print(
        "null below plain:", sum(M[k, "null", s] < M[k, "plain", s] for k in ("kmeans", "dyf") for s in SEARCH), "/16"
    )
    print("RULE partition stops mattering:", "PASS" if (a >= -0.005).sum() >= 6 else "FAIL")
    print("RULE hash holds up against pq:", "PASS" if b.mean() >= -0.003 and (b >= -0.005).sum() >= 6 else "FAIL")


# ---------------------------------------------------------------- part B


@nb.njit(fastmath=True, nogil=True)
def dot(a, b):
    s = nb.float32(0)
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s


@nb.njit(fastmath=True)
def best_groups(q, C, mul, add, P, s):
    k = C.shape[0]
    r = np.empty(k, np.float32)
    for j in range(k):
        s[j] = dot(q, C[j])
        r[j] = -(s[j] * mul[j] + add[j])
    if P >= k:  # noqa: SIM300
        return np.arange(k)
    cut = np.partition(r, P - 1)[P - 1]
    return np.flatnonzero(r <= cut)[:P]


@nb.njit(fastmath=True)
def push(ids, val, i, v):
    if v <= val[-1]:
        return
    j = len(val) - 1
    while j > 0 and val[j - 1] < v:
        val[j], ids[j] = val[j - 1], ids[j - 1]
        j -= 1
    val[j], ids[j] = v, i


@nb.njit(fastmath=True)
def plain_kernel(Q, V, start, C, mul, add, P, out):
    s = np.empty(C.shape[0], np.float32)
    for a in range(Q.shape[0]):
        val = np.full(10, -np.inf, np.float32)
        for j in best_groups(Q[a], C, mul, add, P, s):
            for i in range(start[j], start[j + 1]):
                push(out[a], val, i, dot(Q[a], V[i]))


@nb.njit(fastmath=True)
def hash_kernel(Q, V, start, C, mul, add, P, out, WT, alpha, codes, m):
    s = np.empty(C.shape[0], np.float32)
    T = np.zeros((8, 256), np.float32)
    est, who = np.empty(V.shape[0], np.float32), np.empty(V.shape[0], np.int64)
    H = np.zeros(1025, np.int64)
    for a in range(Q.shape[0]):
        cells = best_groups(Q[a], C, mul, add, P, s)
        for b in range(8):
            low = nb.float32(0)
            w = np.empty(8, np.float32)
            for e in range(8):
                x = dot(Q[a], WT[8 * b + e]) * alpha[8 * b + e]
                low -= x
                w[e] = 2 * x
            T[b, 0] = low
            for e in range(8):
                for v in range(1 << e):
                    T[b, v + (1 << e)] = T[b, v] + w[e]
        c = 0
        for j in cells:
            for i in range(start[j], start[j + 1]):
                z = codes[i]
                est[c] = -(
                    s[j]
                    + T[0, z[0]]
                    + T[1, z[1]]
                    + T[2, z[2]]
                    + T[3, z[3]]
                    + T[4, z[4]]
                    + T[5, z[5]]
                    + T[6, z[6]]
                    + T[7, z[7]]
                )
                who[c] = i
                c += 1
        val, lo, hi = np.full(10, -np.inf, np.float32), np.float32(np.inf), np.float32(-np.inf)
        if m >= c:
            for x in range(c):
                push(out[a], val, who[x], dot(Q[a], V[who[x]]))
            continue
        for x in range(c):
            lo, hi = min(lo, est[x]), max(hi, est[x])
        H[:] = 0
        f = 1023 / (hi - lo + np.float32(1e-12))
        for x in range(c):
            H[int((est[x] - lo) * f)] += 1
        cut, below = 0, 0
        while below + H[cut] < m:
            below += H[cut]
            cut += 1
        left = m - below  # places for points in the cutoff bin; every point in a better bin is compared
        for x in range(c):
            h = int((est[x] - lo) * f)
            if h < cut or (h == cut and left > 0):
                left -= h == cut
                push(out[a], val, who[x], dot(Q[a], V[who[x]]))


class Timed:
    def __init__(self, X, lab, seed):
        self.ix = ix = Index(X, lab, np.random.default_rng(seed))
        self.o = np.argsort(ix.cell, kind="stable")
        self.V = np.ascontiguousarray(X[self.o])
        self.start = np.concatenate([[0], np.cumsum(ix.size)])
        R = X - ix.C[ix.cell]
        W = directions(R, 64, "rot", np.random.default_rng(seed))
        p = R[self.o] @ W
        self.alpha = np.abs(p).mean(0).astype(np.float32)
        self.codes = np.packbits(p > 0, axis=1, bitorder="little")
        self.WT = np.ascontiguousarray(W.T)
        self.C = np.ascontiguousarray(ix.C)
        self.scale("dot")

    def scale(self, how):
        k = self.ix.k
        self.mul = (1 / self.ix.norm if how == "cosine" else np.ones(k)).astype(np.float32)
        self.add = (-(self.ix.norm**2) / 2 if how == "l2" else np.zeros(k)).astype(np.float32)

    def search(self, Q, P, m=None):
        out = np.full((len(Q), 10), -1, np.int64)
        t0 = time.perf_counter()
        if m is None:
            plain_kernel(Q, self.V, self.start, self.C, self.mul, self.add, P, out)
        else:
            hash_kernel(Q, self.V, self.start, self.C, self.mul, self.add, P, out, self.WT, self.alpha, self.codes, m)
        t = time.perf_counter() - t0
        return out, 1000 * t / len(Q)

    def found(self, out, near, q):
        ids = np.where(out >= 0, self.o[out], 0)
        return float(np.minimum(10, (np.take_along_axis(near[q], ids, 1) & (out >= 0)).sum(1)).mean() / 10)

    def check(self, Q, P=8, m=40):
        """Both kernels against plain numpy, by returned scores. For hash, points clearly better than the cutoff (by more
        than two histogram bins) must all have been compared; points around it may go either way."""
        S = Q @ self.C.T
        r = S * self.mul + self.add
        for mm in (None, m):
            out, _ = self.search(Q, P, mm)
            for a in range(len(Q)):
                cells = np.argsort(-r[a])[:P]
                p = np.concatenate([np.arange(self.start[j], self.start[j + 1]) for j in cells])
                got = np.sort(self.V[out[a][out[a] >= 0]] @ Q[a])[::-1]
                top = np.sort(self.V[p] @ Q[a])[::-1][:10]
                if mm is None or mm >= len(p):
                    assert len(got) == len(top) and np.abs(got - top).max() < 1e-4, (mm, a, got, top)
                    continue
                bits = np.unpackbits(self.codes[p], axis=1, bitorder="little") * 2.0 - 1
                g = S[a][self.ix.cell[self.o[p]]] + bits @ (self.alpha * (self.WT @ Q[a]))
                sure = p[g > np.sort(g)[-mm] + 2 * np.ptp(g) / 1023 + 1e-5]
                want = np.sort(self.V[sure] @ Q[a])[::-1][:10]
                assert (got[: len(want)] >= want - 1e-4).all() and (got <= top[: len(got)] + 1e-4).all(), (
                    mm,
                    a,
                    got,
                    want,
                    top,
                )


def timing(name):
    from dyf.lazy_index import LazyIndex, write_lazy_index

    X, Q, near = queries(name, 0)
    Q = np.ascontiguousarray(Q)
    n, tune, test = len(X), np.arange(200), np.arange(NT, len(Q))
    tried, made = {"plain": [], "hash": []}, {}
    for sz in SIZES:
        T = made[sz] = Timed(X, kmeans(X, n // sz, 0), 0)
        score = {}
        for how in PLAIN:
            T.scale(how)
            score[how] = np.mean([T.found(T.search(Q[tune], P)[0], near, tune) for P in (2, 8, 32)])
        T.scale(max(score, key=score.get))
        T.check(Q[:400])
        T.check(Q[:400], 32, 320)
        for P in PS:
            if P > T.ix.k:  # noqa: SIM300
                break
            for m in (None, *MS):
                t = min(T.search(Q[tune], P, m)[1] for _ in range(2))
                tried["plain" if m is None else "hash"].append(
                    (T.found(T.search(Q[tune], P, m)[0], near, tune), t, sz, P, m)
                )
    res = {"n": n, "d": X.shape[1]}
    for goal in TARGETS:
        for arm, rows in tried.items():
            ok = [r for r in rows if r[0] >= goal]
            if not ok:
                continue
            _, _, sz, P, m = min(ok, key=lambda r: r[1])
            runs = [made[sz].search(Q[test], P, m) for _ in range(5)]
            res[f"{arm}@{goal}"] = dict(
                ms=float(np.median([r[1] for r in runs])),
                recall=made[sz].found(runs[0][0], near, test),
                size=sz,
                P=P,
                m=m,
            )
            print(name, goal, arm, res[f"{arm}@{goal}"], flush=True)
    r = res.get("plain@0.95")
    if r:
        T, path = made[r["size"]], OUT / f"{name}_reference.dyf"
        L = [np.flatnonzero(T.ix.cell == j) for j in range(T.ix.k)]
        write_lazy_index(dict(leaf(np.arange(n)), depth=1, children=[leaf(v) for v in L]), X, str(path))
        with LazyIndex(str(path)) as f:
            for i in test[:200]:
                f.search_ivf(Q[i], k=10, nprobe=r["P"])
            t0 = time.perf_counter()
            for i in test[:200]:
                f.search_ivf(Q[i], k=10, nprobe=r["P"])
            res["search_ivf_ms"] = 5 * (time.perf_counter() - t0)
        path.unlink()
    (OUT / f"timing_{name}.json").write_text(json.dumps(res))


def showtime():
    R = {s: json.loads((OUT / f"timing_{s}.json").read_text()) for s in SEARCH}
    for goal in TARGETS:
        print(
            f"\n== {goal:.0%} recall target: ms per query (recall on verdict queries; group size, groups opened, compared in full)"
        )
        fast = []
        for s, r in R.items():
            p, h = r.get(f"plain@{goal}"), r.get(f"hash@{goal}")
            if not p or not h:
                print(f"{s:13s} not reached: {'plain ' if not p else ''}{'hash' if not h else ''}")
                continue
            fast.append(p["ms"] / h["ms"])
            print(
                f"{s:13s} plain {p['ms']:.3f} ({p['recall']:.3f}; {p['size']}, {p['P']})  hash {h['ms']:.3f} ({h['recall']:.3f}; {h['size']}, {h['P']}, {h['m']})  {fast[-1]:.2f}x"
            )
        print(f"median {np.median(fast):.2f}x, at least 1.5x on {sum(f >= 1.5 for f in fast)}/8")
        if goal == 0.95:
            print("RULE worth building:", "PASS" if sum(f >= 1.5 for f in fast) >= 6 else "FAIL")
    print(
        "\nreference, dyf search_ivf (Python) at plain's 95% setting, ms:",
        {s: round(r.get("search_ivf_ms", float("nan")), 2) for s, r in R.items()},
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mode, *a = sys.argv[1:]
    {
        "groups": lambda: groups(a[0], int(a[1])),
        "show": show,
        "time": lambda: [timing(x) for x in a],
        "showtime": showtime,
    }[mode]()

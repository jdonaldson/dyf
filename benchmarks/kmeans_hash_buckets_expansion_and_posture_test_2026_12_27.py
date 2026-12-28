"""Hash buckets inside k-means groups, stored bucket by bucket: does ordering, skipping and "posture" save real time?

Address of a point = k-means group + bucket (signs of its offset along the group's h most varied of 16 shared principal
directions). Points of a bucket sit next to each other in memory, so reading a bucket is reading in a row.
Data, queries and k-means as in hash_codes_dyf_groups_and_timing_test_2026_12_27.py (seed 0, one thread, compiled).

Arms, each step adding to the one before
  plain   k-means groups of about 256, 128, 64 or 32 points ranked by centre, best P read in full
  a       groups of 1024, 512 or 256; buckets of the best P groups ranked by their centre's guessed score (group centre
          product + 16 shared query projections); read until T points
  b       rank by guessed centre score + beta * spread toward the query (spread per direction, per group)
  c       order of b (beta may be 0); skip a bucket when expected finds per unit of work, count * chance of beating the
          current 10th best / (count + 8), is below eps. Chance from a normal curve.
  d       c + posture: the share of a bucket's points' true neighbours (among indexed points) that live in each other
          bucket, blended with its group's share (weight of 50 neighbours). The two best-ranked buckets add gamma * share / 2
          to the guessed score of their 16 main targets, themselves included, so another bucket can go first and unopened
          groups can be reached.
  null    d with each bucket given the posture of another bucket of the same group
Reported, not judged
  c_h0    c with no buckets, on plain's groups: is it the skipping rather than the buckets?
  c_km    c with buckets made by k-means inside each group instead of signs: are hash buckets special?

Settings are screened on 200 tuning queries. Every setting on an arm's time/recall frontier there is then timed on 600 other
queries, arms interleaved, median of 7 passes. log(time) against log(1 - recall) is fitted (quadratic) over those test
points and read at the target, so arms are compared at EQUAL TEST RECALL.

RULES (written before any run), all at 95% recall
  Each step (a over plain, b over a, c over b, d over c): at least 1.05x faster on >= 6/8 sets.
  Posture is real: d passes its step and is at least 1.03x faster than null on >= 6/8.
  Beats plain: the last step that passed is at least 1.1x faster than plain on >= 6/8.
  Worth building: at least 1.5x faster than plain on >= 6/8 (same bar as the hash test).

CHANGED AFTER A SMOKE RUN ON CALTECH-101, before any other set (log kept as smoke-caltech101.log)
  Real scores varied 1.4 to 2.1 times more than the guessed spread, so c skipped too early and never reached 95%. The spread
  is now multiplied by the root mean square of (score - guess) / spread over the five best-ranked buckets of 100 tuning
  queries, beta is 0, .5 or 1 instead of 0, 1 or 2, and the eps grid starts at .00001. The rules above are unchanged.
  Added rule: skipping alone helps if c_h0 is at least 1.1x faster than plain on >= 6/8. Caltech-101 had already shown a gain
  there (1.22x), so the count without it is reported too.

Usage: ... run DATASET... | show
"""

import json
import math
import sys
import time

import numba as nb
import numpy as np
from hash_codes_dyf_groups_and_timing_test_2026_12_27 import Timed, best_groups, dot, kmeans, push, queries
from hash_codes_inside_kmeans_groups_test_2026_12_27 import directions
from one_bit_centred_default_test_2026_12_27 import HOME, SEARCH
from sklearn.cluster import KMeans

OUT = HOME / ".cache/dyf_kmeans_hash_buckets_2026_12_27"
ARMS = ["plain", "a", "b", "c", "d", "null", "c_h0", "c_km"]
SHAPES = [(1024, 2), (1024, 4), (1024, 6), (512, 2), (512, 4), (512, 6), (256, 2), (256, 4)]
PLAIN_SIZES, PLAIN_PS = (256, 128, 64, 32), (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
PS = (2, 8, 32, 96)
TS = (64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
EPS = (0.00001, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.08)
GAMMAS = (0.02, 0.05, 0.1, 0.2)
D, TOP, KAPPA, BINS = 16, 16, 50, 256
TARGETS = (0.90, 0.95, 0.98)
TAIL = np.array(
    [0.5 * math.erfc((i / 100 - 4) / math.sqrt(2)) for i in range(1001)], np.float32
)  # chance above z, -4..6


@nb.njit(fastmath=True)
def bucket_kernel(
    Q, V, start, C, mul, add, P, out, W, mu, bmul, badd, s2, rest, B, T, beta, eps, gamma, who, share, tail
):
    """eps < 0: read until T points. eps >= 0: skip by expected finds. gamma > 0: posture."""
    k, dd = C.shape[0], W.shape[0]
    s, p, p2 = np.empty(k, np.float32), np.empty(dd, np.float32), np.empty(dd, np.float32)
    cap = P * B + 2 * who.shape[1]
    est, sd, rank = np.empty(cap, np.float32), np.empty(cap, np.float32), np.empty(cap, np.float32)
    ids, order = np.empty(cap, np.int64), np.empty(cap, np.int64)
    bins, at = np.empty(cap, np.int64), np.full(k, -1, np.int64)
    H = np.empty(BINS + 1, np.int64)
    compared = 0
    for a in range(Q.shape[0]):
        q = Q[a]
        cells = best_groups(q, C, mul, add, P, s)
        left = nb.float32(1)
        for e in range(dd):
            p[e] = dot(q, W[e])
            p2[e] = p[e] * p[e]
            left -= p2[e]
        left = max(left, nb.float32(0))
        c = 0
        for x in range(len(cells)):
            j = cells[x]
            at[j] = c
            sj = math.sqrt(dot(p2, s2[j]) + left * rest[j] + nb.float32(1e-10))
            for b in range(j * B, j * B + B):
                est[c] = s[j] + dot(p, mu[b])
                sd[c] = sj
                rank[c] = est[c] * bmul[b] + badd[b] + beta * sj
                ids[c] = b
                c += 1
        if gamma > 0:
            opened, one, two = c, -1, -1
            for x in range(c):
                if start[ids[x] + 1] == start[ids[x]]:
                    continue
                if one < 0 or rank[x] > rank[one]:
                    one, two = x, one
                elif two < 0 or rank[x] > rank[two]:
                    two = x
            for h in (one, two):
                if h < 0:
                    continue
                home = ids[h]
                for e in range(who.shape[1]):
                    b = who[home, e]
                    if b < 0:
                        break
                    j = b // B
                    y = -1
                    if at[j] >= 0:
                        y = at[j] + b - j * B
                    else:
                        for z in range(opened, c):
                            if ids[z] == b:
                                y = z
                    if y < 0:
                        y = c
                        sd[c] = math.sqrt(dot(p2, s2[j]) + left * rest[j] + nb.float32(1e-10))
                        est[c] = s[j] + dot(p, mu[b])
                        rank[c] = est[c] * bmul[b] + badd[b] + beta * sd[c]
                        ids[c] = b
                        c += 1
                    g = gamma * share[home, e] / 2
                    est[y] += g
                    rank[y] += g
        for x in range(len(cells)):
            at[cells[x]] = -1
        lo, hi = nb.float32(1e9), nb.float32(-1e9)
        for x in range(c):
            lo, hi = min(lo, rank[x]), max(hi, rank[x])
        f = (BINS - 1) / (hi - lo + nb.float32(1e-9))
        H[:] = 0
        for x in range(c):
            bins[x] = int((hi - rank[x]) * f)
            H[bins[x] + 1] += 1
        for x in range(BINS):
            H[x + 1] += H[x]
        for x in range(c):
            order[H[bins[x]]] = x
            H[bins[x]] += 1
        val, read = np.full(10, nb.float32(-9)), 0
        for y in range(c):
            x = order[y]
            u, v = start[ids[x]], start[ids[x] + 1]
            m = v - u
            if m == 0:
                continue
            if eps >= 0:
                if val[-1] > -5:
                    z = int(((val[-1] - est[x]) / sd[x] + 4) * 100)
                    if m * tail[min(max(z, 0), 1000)] < eps * (m + 8):
                        continue
            elif read >= T:
                break
            for i in range(u, v):
                push(out[a], val, i, dot(q, V[i]))
            read += m
        compared += read
    return compared


class Buckets:
    def __init__(self, X, lab, h, W, how="hash"):
        _, cell = np.unique(lab, return_inverse=True)
        n, d = X.shape
        k, B = cell.max() + 1, 1 << h
        size = np.bincount(cell)
        C = np.zeros((k, d), np.float32)
        np.add.at(C, cell, X)
        C /= size[:, None]
        Z = (X - C[cell]) @ W
        code = np.zeros(n, int)
        var = np.stack([np.bincount(cell, Z[:, e] ** 2, k) for e in range(D)], 1) / size[:, None]
        if how == "hash":
            pick = np.argsort(-var, 1)[:, :h]
            for e in range(h):
                code |= (Z[np.arange(n), pick[cell, e]] > 0).astype(int) << e
        else:
            for j in range(k):
                i = np.flatnonzero(cell == j)
                if len(i) > B:
                    code[i] = KMeans(B, init="random", n_init=1, max_iter=10, random_state=0).fit(Z[i]).labels_
        self.b = b = cell * B + code
        cnt = np.bincount(b, minlength=k * B)
        mu = np.stack([np.bincount(b, Z[:, e], k * B) for e in range(D)], 1) / np.maximum(cnt, 1)[:, None]
        inside = np.stack([np.bincount(cell, (Z[:, e] - mu[b, e]) ** 2, k) for e in range(D)], 1) / size[:, None]
        self.s2 = inside.astype(np.float32)
        self.rest = (np.maximum(1 - (C**2).sum(1) - var.sum(1), 0) / (d - D)).astype(np.float32)
        BC = np.zeros((k * B, d), np.float32)
        np.add.at(BC, b, X)
        self.bnorm = np.maximum(np.linalg.norm(BC / np.maximum(cnt, 1)[:, None], axis=1), 1e-6).astype(np.float32)
        self.o = np.argsort(b, kind="stable")
        self.V = np.ascontiguousarray(X[self.o])
        self.start = np.concatenate([[0], np.cumsum(cnt)])
        self.mu, self.C, self.W = np.ascontiguousarray(mu.astype(np.float32)), C, np.ascontiguousarray(W.T)
        self.B, self.k, self.cnt, self.norm = B, k, cnt, np.maximum(np.linalg.norm(C, axis=1), 1e-6)
        self.who, self.share = np.full((1, 1), -1, np.int64), np.zeros((1, 1), np.float32)
        self.scale("dot", "dot")

    @staticmethod
    def rule(how, norm):
        mul = 1 / norm if how == "cosine" else np.ones(len(norm))
        add = -(norm**2) / 2 if how == "l2" else np.zeros(len(norm))
        return mul.astype(np.float32), add.astype(np.float32)

    def scale(self, group, bucket):
        self.mul, self.add = self.rule(group, self.norm)
        self.bmul, self.badd = self.rule(bucket, self.bnorm)

    def posture(self, NN, shuffle):
        """who[b], share[b]: the TOP buckets holding most of the true neighbours of b's points, blended with b's group."""
        K = NN.shape[1]
        nb_ = self.k * self.B
        src, dst = np.repeat(self.b, K), self.b[NN].ravel()
        key, c = np.unique(src * nb_ + dst, return_counts=True)
        S, E = key // nb_, key % nb_
        gkey, gc = np.unique((src // self.B) * nb_ + dst, return_counts=True)
        gS, gE = gkey // nb_, gkey % nb_
        gtot = np.bincount(src // self.B, minlength=self.k) * 1.0
        gat = np.searchsorted(gS, np.arange(self.k + 1))
        at = np.searchsorted(S, np.arange(nb_ + 1))
        who, share = np.full((nb_, TOP), -1, np.int64), np.zeros((nb_, TOP), np.float32)
        for b in range(nb_):
            if self.cnt[b] == 0:
                continue
            j = b // self.B
            g = slice(gat[j], gat[j + 1])
            v = KAPPA * gc[g] / gtot[j]
            v[np.searchsorted(gE[g], E[at[b] : at[b + 1]])] += c[at[b] : at[b + 1]]
            v /= K * self.cnt[b] + KAPPA
            t = np.argsort(-v)[:TOP]
            who[b, : len(t)], share[b, : len(t)] = gE[g][t], v[t]
        if shuffle:
            rng, swap = np.random.default_rng(3), np.arange(nb_)
            for j in range(self.k):
                i = j * self.B + np.flatnonzero(self.cnt[j * self.B : (j + 1) * self.B])
                i = rng.permutation(i)
                swap[i] = np.roll(i, 1)
            who, share = who[swap], share[swap]
        self.who, self.share = who, share

    def search(self, Q, P, T=0, beta=0.0, eps=-1.0, gamma=0.0):
        out = np.full((len(Q), 10), -1, np.int64)
        t0 = time.perf_counter()
        self.compared = bucket_kernel(
            Q,
            self.V,
            self.start,
            self.C,
            self.mul,
            self.add,
            min(P, self.k),
            out,
            self.W,
            self.mu,
            self.bmul,
            self.badd,
            self.s2,
            self.rest,
            self.B,
            T,
            nb.float32(beta),
            nb.float32(eps),
            nb.float32(gamma),
            self.who,
            self.share,
            TAIL,
        )
        return out, 1000 * (time.perf_counter() - t0) / len(Q)

    found = Timed.found

    def values(self, out, Q):
        return np.where(out >= 0, np.einsum("ijk,ik->ij", self.V[np.maximum(out, 0)], Q), -9)

    def check(self, X, Q):
        """Against numpy, by returned scores."""
        exact = -np.sort(-(Q @ X.T), 1)[:, :10]
        for kw in (dict(T=10**9), dict(eps=0.0)):  # nothing cut: must equal brute force
            assert np.abs(self.values(self.search(Q, self.k, **kw)[0], Q) - exact).max() < 1e-4, kw
        S = Q @ self.C.T
        cell = np.arange(self.k * self.B) // self.B
        p = Q @ self.W.T
        est = S[:, cell] + p @ self.mu.T
        sd = np.sqrt((p**2) @ self.s2.T + np.maximum(1 - (p**2).sum(1), 0)[:, None] * self.rest + 1e-10)[:, cell]
        r = est * self.bmul + self.badd + 1.5 * sd
        P, T = min(8, self.k), 300
        got = self.values(self.search(Q, P, T=T, beta=1.5)[0], Q)
        G = np.argsort(-(S * self.mul + self.add), 1)[:, :P]
        real = Q @ self.V.T
        z = []
        for a in range(len(Q)):
            u = (G[a][:, None] * self.B + np.arange(self.B)).ravel()
            u = u[self.cnt[u] > 0]
            u = u[np.argsort(-r[a, u])]
            before = np.cumsum(self.cnt[u]) - self.cnt[u]
            last = r[a, u[before < T][-1]]
            sure = u[r[a, u] > last + 2 * np.ptp(r[a, u]) / (BINS - 1) + 1e-4]
            if len(sure):
                want = -np.sort(-np.concatenate([real[a, self.start[b] : self.start[b + 1]] for b in sure]))[:10]
                assert (got[a, : len(want)] >= want - 1e-4).all(), (a, got[a], want)
            for b in u[:5]:
                z.append((real[a, self.start[b] : self.start[b + 1]] - est[a, b]) / sd[a, b])
        z = np.concatenate(z)
        fix = float((z**2).mean())
        self.s2, self.rest = (self.s2 * fix).astype(np.float32), (self.rest * fix).astype(np.float32)
        return float(z.mean()), float(z.std())


def frontier(rows, lo=0.84, hi=0.996, most=12):
    """rows (recall, ms, setting) -> settings on the time/recall frontier inside [lo, hi], thinned evenly by recall."""
    keep, best = [], -1.0
    for r in sorted(rows, key=lambda r: (r[1], -r[0])):
        if r[0] > best:
            best = r[0]
            keep.append(r)
    keep = [r for r in keep if lo <= r[0] <= hi] or keep[-3:]
    if len(keep) > most:
        keep = [keep[i] for i in np.unique(np.linspace(0, len(keep) - 1, most).round().astype(int))]
    return [r[2] for r in keep]


def run(name):
    t0 = time.time()
    X, Q, near = queries(name, 0)
    Q = np.ascontiguousarray(Q)
    n, tune, test = len(X), np.arange(200), np.arange(400, len(Q))
    NN = np.empty((n, 10), np.int64)
    for a in range(0, n, 4096):
        S = X[a : a + 4096] @ X.T
        S[np.arange(len(S)), np.arange(a, a + len(S))] = -9
        NN[a : a + 4096] = np.argpartition(-S, 9, 1)[:, :10]
    labs = {sz: kmeans(X, n // sz, 0) for sz in sorted({*PLAIN_SIZES, *(s for s, _ in SHAPES)})}
    made, rows = {}, {a: [] for a in ARMS}

    def screen(arm, key, ix, **kw):
        out, ms = ix.search(Q[tune], **kw)
        rows[arm].append((ix.found(out, near, tune), ms, (key, kw)))

    W = {
        sz: directions(X - np.stack([X[lab == j].mean(0) for j in range(lab.max() + 1)])[lab], D, "pca", None)
        for sz, lab in labs.items()
    }
    how = {}
    for sz in PLAIN_SIZES:
        ix = made["plain", sz] = Timed(X, labs[sz], 0)
        v = {}
        for h in ("dot", "cosine", "l2"):
            ix.scale(h)
            v[h] = np.mean([ix.found(ix.search(Q[tune], P)[0], near, tune) for P in (2, 8, 32)])
        how[sz] = max(v, key=v.get)
        ix.scale(how[sz])
        for P in PLAIN_PS:
            if P <= ix.ix.k:  # noqa: SIM300
                screen("plain", ("plain", sz), ix, P=P)
        ix = made["h0", sz] = Buckets(X, labs[sz], 0, W[sz])
        ix.check(X, Q[tune[:100]])
        ix.scale(how[sz], "dot")
        for P in PS:
            for beta in (0, 0.5, 1):
                for eps in EPS:
                    screen("c_h0", ("h0", sz), ix, P=P, beta=beta, eps=eps)
    for sz, h in SHAPES:
        ix = made["hash", sz, h] = Buckets(X, labs[sz], h, W[sz])
        z = ix.check(X, Q[tune[:100]])
        v = {}
        for g in ("dot", "cosine", "l2"):
            for b in ("dot", "cosine", "l2"):
                ix.scale(g, b)
                v[g, b] = np.mean(
                    [ix.found(ix.search(Q[tune], P, T)[0], near, tune) for P, T in ((8, 512), (32, 2048))]
                )
        g, b = max(v, key=v.get)
        g0 = max(("dot", "cosine", "l2"), key=lambda g: v[g, "dot"])
        ix.rules = {"a": (g, b), "b": (g0, "dot")}
        print(
            f"{name} size {sz} bits {h} check ok; z of guessed scores mean {z[0]:+.2f} sd {z[1]:.2f}; rules {ix.rules}",
            flush=True,
        )
        for P in PS:
            if P > 4 * ix.k:  # noqa: SIM300
                continue
            ix.scale(g, b)
            for T in TS:
                if T < n:  # noqa: SIM300
                    screen("a", ("hash", sz, h), ix, P=P, T=T)
            ix.scale(g0, "dot")
            for beta in (0, 0.5, 1):
                for T in TS:
                    if beta and T < n:  # noqa: SIM300
                        screen("b", ("hash", sz, h), ix, P=P, T=T, beta=beta)
                for eps in EPS:
                    screen("c", ("hash", sz, h), ix, P=P, beta=beta, eps=eps)
    top = frontier(rows["c"])
    for key in {k for k, _ in top}:
        _, sz, h = key
        km = made["km", sz, h] = Buckets(X, labs[sz], h, W[sz], "km")
        km.check(X, Q[tune[:100]])
        km.scale(made[key].rules["b"][0], "dot")
        ix = made[key]
        ix.scale(ix.rules["b"][0], "dot")
        for kind in ("d", "null"):
            ix.posture(NN, kind == "null")
            for k2, kw in top:
                if k2 == key:
                    for P in sorted({kw["P"], max(1, kw["P"] // 4)}):
                        for m in (0.5, 1, 3):
                            for gamma in GAMMAS:
                                screen(kind, key, ix, **{**kw, "P": P, "eps": kw["eps"] * m}, gamma=gamma)
        for k2, kw in top:
            if k2 == key:
                for m in (0.5, 1, 2):
                    screen("c_km", ("km", sz, h), km, **{**kw, "eps": kw["eps"] * m})
    picks = [(a, key, kw) for a in ARMS for key, kw in frontier(rows[a])]
    post = {(key, a): None for a, key, _ in picks if a in ("d", "null")}
    for key, a in post:
        made[key].posture(NN, a == "null")
        post[key, a] = (made[key].who, made[key].share)
    ms, rec, work = np.zeros((7, len(picks))), np.zeros(len(picks)), np.zeros(len(picks))
    for r in range(7):
        for x in np.random.default_rng(r).permutation(len(picks)):
            a, key, kw = picks[x]
            ix = made[key]
            if key[0] == "hash":
                ix.scale(*ix.rules["a" if a == "a" else "b"])
                if a in ("d", "null"):
                    ix.who, ix.share = post[key, a]
            out, ms[r, x] = ix.search(Q[test], **kw)
            if r == 0:
                rec[x], work[x] = ix.found(out, near, test), getattr(ix, "compared", 0) / len(test)
    res = [
        dict(arm=a, key=key, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]), compared=float(work[x]))
        for x, (a, key, kw) in enumerate(picks)
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res))
    for a in ARMS:
        print(
            f"{name} {a:6s} "
            + "  ".join(f"{g:.0%}: {read(res, a, g)[0]:.4f} ms" for g in TARGETS)
            + f"  ({sum(r['arm'] == a for r in res)} settings timed)",
            flush=True,
        )
    print(f"{name} done in {time.time() - t0:.0f} s", flush=True)


def read(res, arm, goal):
    """Time at the target recall from a fit over the arm's test points, and the timed setting nearest the target."""
    pts = [r for r in res if r["arm"] == arm and 0.8 <= r["recall"] < 0.9995]
    x, y = np.array([-np.log(1 - r["recall"]) for r in pts]), np.log([r["ms"] for r in pts])
    g = -np.log(1 - goal)
    if len(pts) < 3 or not x.min() <= g <= x.max():
        return float("nan"), None
    return float(np.exp(np.polyval(np.polyfit(x, y, 2 if len(pts) >= 5 else 1), g))), pts[int(np.argmin(np.abs(x - g)))]


def show():
    R = {s: json.loads((OUT / f"{s}.json").read_text()) for s in SEARCH if (OUT / f"{s}.json").exists()}
    M = {g: {s: {a: read(r, a, g)[0] for a in ARMS} for s, r in R.items()} for g in TARGETS}
    steps = [
        ("a", "plain"),
        ("b", "a"),
        ("c", "b"),
        ("d", "c"),
        ("d", "null"),
        ("c", "c_h0"),
        ("c", "c_km"),
        ("a", "plain"),
        ("b", "plain"),
        ("c", "plain"),
        ("d", "plain"),
        ("c_h0", "plain"),
    ]
    for g in TARGETS:
        print(f"\n== {g:.0%} recall: ms per query at equal test recall\n{'':13s}" + "".join(f"{a:>8s}" for a in ARMS))
        for s in R:
            print(f"{s:13s}" + "".join(f"{M[g][s][a]:8.4f}" for a in ARMS))
        print("speedup      " + "".join(f"{x + '/' + y:>11s}" for x, y in steps))
        F = {(x, y): np.array([M[g][s][y] / M[g][s][x] for s in R]) for x, y in steps}
        for i, s in enumerate(R):
            print(f"{s:13s}" + "".join(f"{F[p][i]:11.2f}" for p in steps))
        print("median       " + "".join(f"{np.nanmedian(F[p]):11.2f}" for p in steps))
        if g == 0.95:
            J = F
    print("\nsetting nearest 95% (shape; settings; points compared):")
    for s, r in R.items():
        for a in ARMS:
            p = read(r, a, 0.95)[1]
            if p:
                print(
                    f"  {s:13s} {a:6s} {p['key'][1:]} {p['kw']} compared {p['compared']:.0f} recall {p['recall']:.3f}"
                )
    ok = lambda p, t: int((J[p] >= t).sum())  # noqa: E731
    last = None
    for x, y in steps[:4]:
        passed = ok((x, y), 1.05) >= 6
        last = x if passed else last
        print(f"RULE {x} over {y}: {ok((x, y), 1.05)}/{len(R)} at 1.05x  {'PASS' if passed else 'FAIL'}")
    print(
        f"RULE posture is real: over null {ok(('d', 'null'), 1.03)}/{len(R)} at 1.03x  {'PASS' if last == 'd' and ok(('d', 'null'), 1.03) >= 6 else 'FAIL'}"
    )
    v = J["c_h0", "plain"] >= 1.1
    others = [s != "caltech101" for s in R]
    print(
        f"RULE skipping alone (c_h0) over plain: {v.sum()}/{len(R)} at 1.1x, {v[others].sum()}/{sum(others)} without Caltech-101  {'PASS' if v.sum() >= 6 else 'FAIL'}"
    )
    if last:
        print(
            f"RULE beats plain ({last}): {ok((last, 'plain'), 1.1)}/{len(R)} at 1.1x  {'PASS' if ok((last, 'plain'), 1.1) >= 6 else 'FAIL'}"
        )
        print(
            f"RULE worth building ({last}): {ok((last, 'plain'), 1.5)}/{len(R)} at 1.5x  {'PASS' if ok((last, 'plain'), 1.5) >= 6 else 'FAIL'}"
        )
    else:
        print("RULE beats plain, worth building: FAIL (no step passed)")


if __name__ == "__main__":
    [run(x) for x in sys.argv[2:]] if sys.argv[1] == "run" else show()

"""Whole k-means groups, no buckets: do skipping, centrality and "posture" save real time?

Follow-up to kmeans_hash_buckets_expansion_and_posture_test_2026_12_27.py. When this was written that test had finished on
Caltech-101, CLINC150 and 20 Newsgroups, where hash buckets were slower than plain search, skipping on plain groups was 1.11x
to 1.22x faster, and posture beat its null. Those three sets are therefore not fresh; counts without them are reported too.
Uses k-means seed 1 and that seed's tuning/test split of the same 1,000 queries.

Arms
  plain     groups ranked by centre, best P read in full
  skip      groups ordered by centre score + beta * spread toward the query; a group is skipped when count * chance of
            beating the current 10th best / (count + 8) is below eps
  skip_iso  skip with one spread per group instead of 16 directions (cheaper: no query projections). Reported.
  pop       skip + delta * popularity. Popularity: neighbour links a group's points receive from points of OTHER groups,
            per point, log, standardised. The bonus is in units of the typical spread and raises both order and chance.
  pagerank  the same with PageRank over the links between groups (damping .85), per point, log, standardised
  popnull   pop with scores shuffled among groups of similar size (ten size classes)
  posture   skip + gamma * share: the two best-ranked groups pass a bonus to the 16 groups (themselves included) holding
            most of their points' true neighbours; unopened groups can be reached
  geo       posture with the same share values handed to the 16 nearest groups by centre instead (is it just geometry?)
  both      posture + popularity
True neighbours are among indexed points only; queries are never used.

Settings: skip is screened on 200 tuning queries, then its frontier is refined with eps x .5, 1, 2. Every later arm starts from
the frontier of the unrefined skip and gets the same eps refinement plus its own grid. Frontier settings are timed on 600
other queries, arms interleaved, median of 7 passes, and read at equal test recall as in the earlier test.

RULES (written before any run), at 95% recall, on >= 6/8 sets
  Skipping replicates: skip at least 1.1x faster than plain.
  Popularity helps: pop at least 1.05x faster than skip, and 1.03x faster than popnull.
  PageRank is worth its extra step: at least 1.03x faster than pop.
  Posture helps: at least 1.05x faster than skip. Posture is more than geometry: at least 1.03x faster than geo.
  They add up: both at least 1.03x faster than the better of pop and posture on that set.
  Worth building: the fastest of skip and the arms that passed is at least 1.5x faster than plain.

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
from kmeans_hash_buckets_expansion_and_posture_test_2026_12_27 import (
    EPS,
    GAMMAS,
    PLAIN_PS,
    TAIL,
    TARGETS,
    Buckets,
    frontier,
    read,
)
from one_bit_centred_default_test_2026_12_27 import HOME, SEARCH

OUT = HOME / ".cache/dyf_kmeans_group_centrality_2026_12_27"
ARMS = ["plain", "skip", "skip_iso", "pop", "pagerank", "popnull", "posture", "geo", "both"]
SIZES, PS, BETAS = (512, 256, 128, 64, 32), (2, 8, 32, 96), (0, 0.5, 1)
DELTAS, REFINE = (-0.25, 0.1, 0.25, 0.5, 1.0), (0.5, 1, 2)
D, TOP, BINS, SEED = 16, 16, 256, 1
SEEN = ("caltech101", "clinc150", "newsgroups20")


@nb.njit(fastmath=True)
def group_kernel(Q, V, start, C, mul, add, P, out, W, s2, rest, beta, eps, bias, gamma, who, share, tail):
    k, dd = C.shape[0], W.shape[0]
    s, p, p2 = np.empty(k, np.float32), np.empty(dd, np.float32), np.empty(dd, np.float32)
    cap = P + 2 * who.shape[1]
    est, sd, rank = np.empty(cap, np.float32), np.empty(cap, np.float32), np.empty(cap, np.float32)
    ids, order, bins = np.empty(cap, np.int64), np.empty(cap, np.int64), np.empty(cap, np.int64)
    at, H = np.full(k, -1, np.int64), np.empty(BINS + 1, np.int64)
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
            ids[c] = j
            sd[c] = math.sqrt(dot(p2, s2[j]) + left * rest[j] + nb.float32(1e-10))
            est[c] = s[j] + bias[j]
            rank[c] = est[c] + beta * sd[c]
            c += 1
        if gamma > 0:
            one, two = -1, -1
            for x in range(c):
                if one < 0 or rank[x] > rank[one]:
                    one, two = x, one
                elif two < 0 or rank[x] > rank[two]:
                    two = x
            for h in (one, two):
                if h < 0:
                    continue
                home = ids[h]
                for e in range(who.shape[1]):
                    j = who[home, e]
                    if j < 0:
                        break
                    if at[j] < 0:
                        at[j] = c
                        ids[c] = j
                        sd[c] = math.sqrt(dot(p2, s2[j]) + left * rest[j] + nb.float32(1e-10))
                        est[c] = s[j] + bias[j]
                        rank[c] = est[c] + beta * sd[c]
                        c += 1
                    g = gamma * share[home, e] / 2
                    est[at[j]] += g
                    rank[at[j]] += g
        lo, hi = nb.float32(1e9), nb.float32(-1e9)
        for x in range(c):
            at[ids[x]] = -1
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
        val = np.full(10, nb.float32(-9))
        for y in range(c):
            x = order[y]
            u, v = start[ids[x]], start[ids[x] + 1]
            if val[-1] > -5:
                z = int(((val[-1] - est[x]) / sd[x] + 4) * 100)
                if (v - u) * tail[min(max(z, 0), 1000)] < eps * (v - u + 8):
                    continue
            for i in range(u, v):
                push(out[a], val, i, dot(q, V[i]))


def standard(v):
    v = np.log(v + 0.1 * v.mean())
    return ((v - v.mean()) / (v.std() + 1e-9)).astype(np.float32)


class Groups:
    """One k-means partition with its spreads (calibrated by Buckets.check), links and scores."""

    def __init__(self, X, Q, lab, W, NN, how):
        b = self.b = Buckets(X, lab, 0, W)
        b.scale(how, "dot")
        b.check(X, Q[:100])  # multiplies the spreads to match real scores on 100 tuning queries
        self.V, self.start, self.C, self.W, self.o, self.k = b.V, b.start, b.C, b.W, b.o, b.k
        self.mul, self.add = b.mul, b.add
        d, size = X.shape[1], b.cnt
        self.tables = {"skip": (self.W, b.s2, b.rest)}
        flat = np.maximum(1 - (b.C**2).sum(1), 0) / d
        S = Q[:100] @ b.C.T
        z = []
        for a, row in enumerate(np.argsort(-(S * b.mul + b.add), 1)[:, :5]):
            z += [(self.V[self.start[j] : self.start[j + 1]] @ Q[a] - S[a, j]) / np.sqrt(flat[j] + 1e-10) for j in row]
        flat = (flat * (np.concatenate(z) ** 2).mean()).astype(np.float32)
        self.tables["skip_iso"] = (np.zeros((0, d), np.float32), np.zeros((self.k, 0), np.float32), flat)
        self.unit = float(np.sqrt(flat.mean()))
        cell = b.b
        L = np.zeros((self.k, self.k))
        np.add.at(L, (np.repeat(cell, NN.shape[1]), cell[NN].ravel()), 1)
        cross = L * (1 - np.eye(self.k))
        T = cross / np.maximum(cross.sum(1, keepdims=True), 1)
        r = np.full(self.k, 1 / self.k)
        for _ in range(100):
            r = 0.15 / self.k + 0.85 * (r @ T + r[cross.sum(1) == 0].sum() / self.k)
        self.pop, self.pagerank = standard(cross.sum(0) / size), standard(r / size)
        self.popnull, rng = self.pop.copy(), np.random.default_rng(3)
        for g in np.array_split(np.argsort(size, kind="stable"), 10):
            self.popnull[g] = self.pop[rng.permutation(g)]
        share = L / (NN.shape[1] * size[:, None])
        t = min(TOP, self.k)
        who = np.argsort(-share, 1, kind="stable")[:, :t]
        val = np.take_along_axis(share, who, 1).astype(np.float32)
        near = self.C / b.norm[:, None]
        near = near @ near.T
        gw, gv = who.copy(), val.copy()
        for j in range(
            self.k
        ):  # own share stays with itself; the other values go to the nearest centres, largest first
            order = np.argsort(-near[j], kind="stable")
            order = order[order != j]
            own = np.flatnonzero(who[j] == j)
            others = np.delete(np.arange(t), own)
            gw[j, others] = order[: len(others)]
        self.links = {"posture": (who.astype(np.int64), val), "geo": (gw.astype(np.int64), gv)}
        self.same = float(np.mean([len(np.intersect1d(who[j], gw[j])) / t for j in range(self.k)]))
        self.size = size

    def search(self, Q, P, beta, eps, arm="skip", delta=0.0, gamma=0.0):
        W, s2, rest = self.tables["skip_iso" if arm == "skip_iso" else "skip"]
        score = {"pagerank": self.pagerank, "popnull": self.popnull}.get(arm, self.pop)
        who, share = self.links["geo" if arm == "geo" else "posture"]
        bias = (delta * self.unit * score).astype(np.float32)
        out = np.full((len(Q), 10), -1, np.int64)
        t0 = time.perf_counter()
        group_kernel(
            Q,
            self.V,
            self.start,
            self.C,
            self.mul,
            self.add,
            min(P, self.k),
            out,
            W,
            s2,
            rest,
            nb.float32(beta),
            nb.float32(eps),
            bias,
            nb.float32(gamma),
            who,
            share,
            TAIL,
        )
        return out, 1000 * (time.perf_counter() - t0) / len(Q)

    found = Timed.found

    def check(self, X, Q):
        """Nothing skipped must equal brute force; without bonuses must equal the earlier test's kernel."""
        exact = -np.sort(-(Q @ X.T), 1)[:, :10]
        for kw in (
            dict(arm="skip"),
            dict(arm="skip_iso"),
            dict(arm="both", delta=0.5, gamma=0.1),
            dict(arm="geo", gamma=0.1),
        ):
            got = self.b.values(self.search(Q, self.k, 0.5, 0.0, **kw)[0], Q)
            assert np.abs(got - exact).max() < 1e-4, kw
        old = self.b.values(self.b.search(Q, 32, beta=0.5, eps=0.003)[0], Q)
        assert np.abs(self.b.values(self.search(Q, 32, 0.5, 0.003)[0], Q) - old).max() < 1e-4


def run(name):
    t0 = time.time()
    X, Q, near = queries(name, SEED)
    Q = np.ascontiguousarray(Q)
    n, tune, test = len(X), np.arange(200), np.arange(400, len(Q))
    NN = np.empty((n, 10), np.int64)
    for a in range(0, n, 4096):
        S = X[a : a + 4096] @ X.T
        S[np.arange(len(S)), np.arange(a, a + len(S))] = -9
        NN[a : a + 4096] = np.argpartition(-S, 9, 1)[:, :10]
    made, flat, rows = {}, {}, {a: [] for a in ARMS}

    def screen(arm, sz, **kw):
        out, ms = made[sz].search(Q[tune], arm=arm, **kw)
        rows[arm].append((made[sz].found(out, near, tune), ms, (sz, kw)))

    for sz in SIZES:
        lab = kmeans(X, n // sz, SEED)
        ix = flat[sz] = Timed(X, lab, SEED)
        v = {}
        for h in ("dot", "cosine", "l2"):
            ix.scale(h)
            v[h] = np.mean([ix.found(ix.search(Q[tune], P)[0], near, tune) for P in (2, 8, 32)])
        how = max(v, key=lambda h: v[h])
        ix.scale(how)
        for P in PLAIN_PS:
            if P <= ix.ix.k:  # noqa: SIM300
                out, ms = ix.search(Q[tune], P)
                rows["plain"].append((ix.found(out, near, tune), ms, (sz, dict(P=P))))
        C = np.stack([X[lab == j].mean(0) for j in range(lab.max() + 1)])
        g = made[sz] = Groups(X, Q, lab, directions(X - C[lab], D, "pca", None), NN, how)
        g.check(X, Q[tune])
        c = np.corrcoef([g.pop, g.pagerank, np.log(g.size), g.b.norm])
        print(
            f"{name} size {sz} {how} checks ok; popularity correlates with pagerank {c[0, 1]:+.2f}, log size {c[0, 2]:+.2f}, centre length {c[0, 3]:+.2f}; posture and geometry share {g.same:.0%} of targets",
            flush=True,
        )
        for P in PS:
            for beta in BETAS:
                for eps in EPS:
                    screen("skip", sz, P=P, beta=beta, eps=eps)
                    screen("skip_iso", sz, P=P, beta=beta, eps=eps)
    base = {a: frontier(rows[a]) for a in ("skip", "skip_iso")}
    for m in REFINE:
        for a in base:
            for sz, kw in base[a]:
                screen(a, sz, **{**kw, "eps": kw["eps"] * m})
        for sz, kw in base["skip"]:
            kw = {**kw, "eps": kw["eps"] * m}
            for delta in DELTAS:
                for a in ("pop", "pagerank", "popnull"):
                    screen(a, sz, **kw, delta=delta)
            for P in sorted({kw["P"], max(1, kw["P"] // 4)}):
                for gamma in GAMMAS:
                    for a in ("posture", "geo"):
                        screen(a, sz, **{**kw, "P": P}, gamma=gamma)
                    for delta in (0.1, 0.25, 0.5):
                        screen("both", sz, **{**kw, "P": P}, gamma=gamma, delta=delta)
    picks = [(a, sz, kw) for a in ARMS for sz, kw in frontier(rows[a])]
    ms, rec = np.zeros((7, len(picks))), np.zeros(len(picks))
    for r in range(7):
        for x in np.random.default_rng(r).permutation(len(picks)):
            a, sz, kw = picks[x]
            out, ms[r, x] = flat[sz].search(Q[test], **kw) if a == "plain" else made[sz].search(Q[test], arm=a, **kw)
            if r == 0:
                rec[x] = made[sz].found(out, near, test) if a != "plain" else flat[sz].found(out, near, test)
    res = [
        dict(arm=a, key=sz, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]))
        for x, (a, sz, kw) in enumerate(picks)
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res))
    for a in ARMS:
        print(
            f"{name} {a:9s}"
            + "  ".join(f"{g:.0%}: {read(res, a, g)[0]:.4f} ms" for g in TARGETS)
            + f"  ({sum(r['arm'] == a for r in res)} settings timed)",
            flush=True,
        )
    print(f"{name} done in {time.time() - t0:.0f} s", flush=True)


def show():
    R = {s: json.loads((OUT / f"{s}.json").read_text()) for s in SEARCH if (OUT / f"{s}.json").exists()}
    pairs = [
        ("skip", "plain"),
        ("skip_iso", "plain"),
        ("pop", "skip"),
        ("pop", "popnull"),
        ("pagerank", "pop"),
        ("posture", "skip"),
        ("posture", "geo"),
        ("geo", "skip"),
        ("both", "skip"),
        ("pop", "plain"),
        ("posture", "plain"),
        ("both", "plain"),
    ]
    J = {}
    for g in TARGETS:
        M = {s: {a: read(r, a, g)[0] for a in ARMS} for s, r in R.items()}
        print(f"\n== {g:.0%} recall: ms per query at equal test recall\n{'':13s}" + "".join(f"{a:>10s}" for a in ARMS))
        for s in R:
            print(f"{s:13s}" + "".join(f"{M[s][a]:10.4f}" for a in ARMS))
        F = {p: np.array([M[s][p[1]] / M[s][p[0]] for s in R]) for p in pairs}
        print(f"{'speedup':13s}" + "".join(f"{x + '/' + y:>17s}" for x, y in pairs))
        for i, s in enumerate(R):
            print(f"{s:13s}" + "".join(f"{F[p][i]:17.2f}" for p in pairs))
        print(f"{'median':13s}" + "".join(f"{np.nanmedian(F[p]):17.2f}" for p in pairs))
        if g == 0.95:
            J, best = F, np.array([min(M[s]["pop"], M[s]["posture"]) / M[s]["both"] for s in R])
    print("\nsetting nearest 95%:")
    for s, r in R.items():
        for a in ARMS:
            p = read(r, a, 0.95)[1]
            if p:
                print(f"  {s:13s} {a:9s} size {p['key']} {p['kw']} recall {p['recall']:.3f}")
    fresh = np.array([s not in SEEN for s in R])

    def rule(text, v, bar):
        ok = v >= bar
        print(
            f"RULE {text}: {ok.sum()}/{len(R)} at {bar}x ({ok[fresh].sum()}/{fresh.sum()} on sets not seen before)  {'PASS' if ok.sum() >= 6 else 'FAIL'}"
        )
        return ok.sum() >= 6

    good = ["skip"]
    rule("skipping replicates", J["skip", "plain"], 1.1)
    a, b = (
        rule("popularity over skip", J["pop", "skip"], 1.05),
        rule("popularity over shuffled popularity", J["pop", "popnull"], 1.03),
    )
    good += ["pop"] if a and b else []
    rule("pagerank over popularity", J["pagerank", "pop"], 1.03)
    a, b = (
        rule("posture over skip", J["posture", "skip"], 1.05),
        rule("posture over geometry", J["posture", "geo"], 1.03),
    )
    good += ["posture"] if a else []
    good += ["both"] if rule("both over the better one", best, 1.03) else []
    top = max(good, key=lambda x: np.nanmedian(J[x, "plain"]))
    rule(f"worth building ({top} over plain)", J[top, "plain"], 1.5)


if __name__ == "__main__":
    [run(x) for x in sys.argv[2:]] if sys.argv[1] == "run" else show()

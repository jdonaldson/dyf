"""Does our group skipping beat simple and published ways to decide which k-means groups to open?

Same sets, kernels, tuning and equal-test-recall reading as kmeans_group_skipping_centrality_posture_test_2026_12_27.py, with
k-means seed 2 and that seed's tuning/test split of the same 1,000 queries.

Arms (each reads whole groups; every arm may pick groups of about 512, 256, 128, 64 or 32 points)
  plain      best P groups by centre
  ours       order by centre score + beta * spread (one number per group, scaled on 100 tuning queries); skip a group when
             count * chance of beating the current 10th best / (count + 8) is below eps
  chance     ours without group size: skip when the chance alone is below eps. Reported.
  spann      open every group whose centre distance is at most (1 + t) times the nearest centre's (SPANN's query-time rule;
             centre distance from raw or length-normalised centres)
  optimist   best P groups by centre score + beta * spread, one number per group (simplest form of Optimist)
  optimist_d the same with spread toward the query from a stored variance per dimension (Optimist with a rank-0 sketch)
  quake      adaptive partition scanning: chance per group from the volume of the ball around the query, with radius the
             current 10th best distance, beyond the plane halfway between the nearest centre and the group's centre; open in
             order of chance until the opened groups' chances sum to tau; recomputed when the radius shrinks by over 1%
These are my own implementations from the papers' descriptions, not the authors' code. Published settings differ too: they
use 100 neighbours, millions of points and larger groups. A win here is a win over these rules on these sets only.

RULES (written before any run), at 95% recall, >= 6/8 sets
  Skipping holds: ours at least 1.1x faster than plain.
  The chance estimate earns its keep: ours at least 1.05x faster than spann.
  It is more than spread: ours at least 1.05x faster than the faster of optimist and optimist_d on that set.
  It beats the closest method: ours at least 1.05x faster than quake.
  If ours misses against spann, prefer spann's rule for dyf provided it beats plain by 1.1x on >= 6/8: it is far simpler.

Usage: ... run DATASET... | show
"""

import json
import math
import sys
import time

import numba as nb
import numpy as np
from hash_codes_dyf_groups_and_timing_test_2026_12_27 import Timed, best_groups, dot, kmeans, push, queries
from kmeans_hash_buckets_expansion_and_posture_test_2026_12_27 import EPS, PLAIN_PS, TAIL, TARGETS, frontier, read
from one_bit_centred_default_test_2026_12_27 import HOME, SEARCH
from scipy.special import betainc

OUT = HOME / ".cache/dyf_group_skipping_rivals_2026_12_27"
ARMS = ["plain", "ours", "chance", "spann", "optimist", "optimist_d", "quake"]
SIZES, PS, SEED, BINS = (512, 256, 128, 64, 32), (2, 8, 32, 96), 2, 256
SPANN_T = (0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.4)
TAUS = (0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999)


@nb.njit(fastmath=True)
def rough_order(rank, c, order, bins, H):
    """Largest first, to within 1/256 of the range."""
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


@nb.njit(fastmath=True)
def ours_kernel(Q, V, start, C, mul, add, P, out, sd, beta, eps, sized, tail):
    s, rank = np.empty(C.shape[0], np.float32), np.empty(P, np.float32)
    order, bins, H = np.empty(P, np.int64), np.empty(P, np.int64), np.empty(BINS + 1, np.int64)
    for a in range(Q.shape[0]):
        cells = best_groups(Q[a], C, mul, add, P, s)
        for x in range(len(cells)):
            rank[x] = s[cells[x]] + beta * sd[cells[x]]
        rough_order(rank, len(cells), order, bins, H)
        val = np.full(10, nb.float32(-9))
        for y in range(len(cells)):
            j = cells[order[y]]
            m = start[j + 1] - start[j]
            if val[-1] > -5:
                z = int(((val[-1] - s[j]) / sd[j] + 4) * 100)
                p = tail[min(max(z, 0), 1000)]
                if (m * p < eps * (m + 8)) if sized else (p < eps):
                    continue
            for i in range(start[j], start[j + 1]):
                push(out[a], val, i, dot(Q[a], V[i]))


@nb.njit(fastmath=True)
def spann_kernel(Q, V, start, C, one, two, t, out):
    """Squared centre distance = one - s * two."""
    k = C.shape[0]
    dist = np.empty(k, np.float32)
    for a in range(Q.shape[0]):
        best = nb.float32(1e9)
        for j in range(k):
            dist[j] = max(one[j] - dot(Q[a], C[j]) * two[j], nb.float32(0))
            best = min(best, dist[j])
        cut = best * (1 + t) ** 2 + nb.float32(1e-7)
        val = np.full(10, nb.float32(-9))
        for j in range(k):
            if dist[j] <= cut:
                for i in range(start[j], start[j + 1]):
                    push(out[a], val, i, dot(Q[a], V[i]))


@nb.njit(fastmath=True)
def diag_kernel(Q, V, start, C, var, beta, P, out):
    k = C.shape[0]
    r, q2 = np.empty(k, np.float32), np.empty(Q.shape[1], np.float32)
    for a in range(Q.shape[0]):
        for e in range(len(q2)):
            q2[e] = Q[a, e] * Q[a, e]
        for j in range(k):
            r[j] = -(dot(Q[a], C[j]) + beta * math.sqrt(dot(q2, var[j])))
        cells = np.arange(k) if P >= k else np.flatnonzero(r <= np.partition(r, P - 1)[P - 1])[:P]  # noqa: SIM300
        val = np.full(10, nb.float32(-9))
        for j in cells:
            for i in range(start[j], start[j + 1]):
                push(out[a], val, i, dot(Q[a], V[i]))


@nb.njit(fastmath=True)
def quake_kernel(Q, V, start, C, n2, CC, P, tau, cap, step, out):
    """n2: squared centre lengths; CC: distances between centres; cap[i]: ball share beyond a plane at i * step radii."""
    k = C.shape[0]
    s, one, neg = np.empty(k, np.float32), np.ones(k, np.float32), -n2 / 2
    h, v = np.empty(P, np.float32), np.empty(P, np.float32)
    order, bins, H = np.empty(P, np.int64), np.empty(P, np.int64), np.empty(BINS + 1, np.int64)
    for a in range(Q.shape[0]):
        cells = best_groups(Q[a], C, one, neg, P, s)
        c, near = len(cells), 0
        for x in range(1, c):
            if s[cells[x]] + neg[cells[x]] > s[cells[near]] + neg[cells[near]]:
                near = x
        j0 = cells[near]
        for x in range(c):  # minus the distance from the query to the halfway plane
            j = cells[x]
            h[x] = 1e6 if x == near else ((s[j] + neg[j]) - (s[j0] + neg[j0])) / max(CC[j0, j], nb.float32(1e-9))
        h[near] = 0
        rough_order(h, c, order, bins, H)
        val = np.full(10, nb.float32(-9))
        for i in range(start[j0], start[j0 + 1]):
            push(out[a], val, i, dot(Q[a], V[i]))
        rho, opened, p0, total = nb.float32(-1), 0, 1.0, 1.0
        done = 0.0
        for y in range(c):
            x = order[y]
            if x == near:
                continue
            if val[-1] > -5:
                now = math.sqrt(max(2 - 2 * val[-1], nb.float32(1e-9)))
                if rho < 0 or now < 0.99 * rho:
                    rho, total = now, 0.0
                    for z in range(c):
                        g = int(-h[z] / rho / step)
                        v[z] = cap[g] if (z != near and g < len(cap)) else 0
                        total += v[z]
                    p0 = 1.0
                    if total > 0:
                        for z in range(c):
                            p0 *= 1 - v[z] / total
                    done = 0.0
                    for z in range(y):
                        done += v[order[z]]
                if total <= 0 or p0 + (1 - p0) * done / total >= tau:
                    break
            j = cells[x]
            for i in range(start[j], start[j + 1]):
                push(out[a], val, i, dot(Q[a], V[i]))
            if rho > 0:
                done += v[x]
            opened += 1


class Rivals:
    def __init__(self, X, Q, lab):
        self.t = T = Timed(X, lab, SEED)
        ix, d = T.ix, X.shape[1]
        self.k, self.d, self.o = ix.k, d, T.o
        flat = np.maximum(1 - ix.norm**2, 0) / d
        S, z = Q @ ix.C.T, []
        for a, row in enumerate(np.argsort(-S / ix.norm, 1)[:, :5]):
            z += [(T.V[T.start[j] : T.start[j + 1]] @ Q[a] - S[a, j]) / np.sqrt(flat[j] + 1e-10) for j in row]
        fix = (np.concatenate(z) ** 2).mean()
        self.sd = np.sqrt(flat * fix + 1e-10).astype(np.float32)
        sq = np.zeros((ix.k, d), np.float32)
        np.add.at(sq, ix.cell, X**2)
        self.var = np.maximum(sq / ix.size[:, None] - ix.C**2, 0).astype(np.float32)
        self.n2 = (ix.norm**2).astype(np.float32)
        self.CC = np.sqrt(np.maximum(self.n2[:, None] + self.n2 - 2 * T.C @ T.C.T, 0)).astype(np.float32)
        top = min(1.0, 9 / math.sqrt(d))
        x = np.linspace(0, top, 2001)
        self.step, self.cap = top / 2000, (betainc((d + 1) / 2, 0.5, 1 - x**2) / 2).astype(np.float32)
        self.how = "dot"

    def search(self, Q, arm, **kw):
        T, f = self.t, nb.float32
        out = np.full((len(Q), 10), -1, np.int64)
        if arm == "optimist":
            mul, add = np.ones(self.k, np.float32), (kw["beta"] * self.sd).astype(np.float32)
        elif arm != "spann":
            T.scale(self.how)
            mul, add = T.mul, T.add
        else:
            raw = kw["raw"]
            one = (1 + self.n2) if raw else np.full(self.k, 2, np.float32)
            two = np.full(self.k, 2, np.float32) if raw else (2 / np.sqrt(np.maximum(self.n2, 1e-9))).astype(np.float32)
        P = min(kw.get("P", 1), self.k)
        t0 = time.perf_counter()
        if arm in ("plain", "optimist"):
            T.mul, T.add = mul, add
            return T.search(Q, P)
        if arm in ("ours", "chance"):
            ours_kernel(
                Q, T.V, T.start, T.C, mul, add, P, out, self.sd, f(kw["beta"]), f(kw["eps"]), arm == "ours", TAIL
            )
        elif arm == "spann":
            spann_kernel(Q, T.V, T.start, T.C, one, two, f(kw["t"]), out)
        elif arm == "optimist_d":
            diag_kernel(Q, T.V, T.start, T.C, self.var, f(kw["beta"]), P, out)
        else:
            quake_kernel(Q, T.V, T.start, T.C, self.n2, self.CC, P, kw["tau"], self.cap, self.step, out)
        return out, 1000 * (time.perf_counter() - t0) / len(Q)

    found = Timed.found

    def check(self, X, Q):
        """With nothing left out every arm must equal brute force; with settings on, spann and quake must match numpy."""
        exact = -np.sort(-(Q @ X.T), 1)[:, :10]
        V, k, T = self.t.V, self.k, self.t
        val = lambda o: np.where(o >= 0, np.einsum("ijk,ik->ij", V[np.maximum(o, 0)], Q), -9)  # noqa: E731
        for arm, kw in (
            ("plain", {}),
            ("ours", dict(beta=1, eps=0)),
            ("chance", dict(beta=1, eps=0)),
            ("spann", dict(t=99, raw=True)),
            ("optimist", dict(beta=1)),
            ("optimist_d", dict(beta=1)),
        ):
            assert np.abs(val(self.search(Q, arm, P=k, **kw)[0]) - exact).max() < 1e-4, arm
        S = Q @ T.C.T
        d2 = np.maximum(1 + self.n2 - 2 * S, 0)
        got_s, got_q = val(self.search(Q, "spann", t=0.08, raw=True)[0]), val(self.search(Q, "quake", P=32, tau=0.8)[0])
        off = 0
        for a in range(len(Q)):
            real = [V[T.start[j] : T.start[j + 1]] @ Q[a] for j in range(k)]
            pad = lambda L: np.concatenate([-np.sort(-np.concatenate(L))[:10], np.full(10, -9)])[:10]  # noqa: E731
            want = pad([real[j] for j in np.flatnonzero(np.sqrt(d2[a]) <= 1.08 * np.sqrt(d2[a].min()) + 1e-6)])
            off += np.abs(got_s[a] - want).max() > 1e-4
            near = np.argsort(d2[a])[: min(32, k)]
            h = (d2[a, near] - d2[a, near[0]]) / (2 * np.maximum(self.CC[near[0], near], 1e-9))
            o = np.argsort(h[1:], kind="stable") + 1
            near, h, seen, rho = near[np.r_[0, o]], h[np.r_[0, o]], [real[near[0]]], None
            for y in range(1, len(near)):
                top = pad(seen)
                if top[-1] > -5:
                    now = math.sqrt(max(2 - 2 * top[-1], 1e-9))
                    if rho is None or now < 0.99 * rho:
                        rho = now
                        v = betainc((self.d + 1) / 2, 0.5, np.maximum(1 - (h[1:] / rho) ** 2, 0)) / 2
                    if v.sum() <= 0:
                        break
                    p0 = np.prod(1 - v / v.sum())
                    if p0 + (1 - p0) * v[: y - 1].sum() / v.sum() >= 0.8:
                        break
                seen.append(real[near[y]])
            off += np.abs(got_q[a] - pad(seen)).max() > 1e-4
        assert off <= 0.04 * 2 * len(Q), f"spann/quake differ from numpy on {off} of {2 * len(Q)}"
        return int(off)


def run(name):
    t0 = time.time()
    X, Q, near = queries(name, SEED)
    Q = np.ascontiguousarray(Q)
    n, tune, test = len(X), np.arange(200), np.arange(400, len(Q))
    made, rows = {}, {a: [] for a in ARMS}
    for sz in SIZES:
        g = made[sz] = Rivals(X, Q[tune[:100]], kmeans(X, n // sz, SEED))
        v = {}
        for g.how in ("dot", "cosine", "l2"):
            v[g.how] = np.mean([g.found(g.search(Q[tune], "plain", P=P)[0], near, tune) for P in (2, 8, 32)])
        g.how = max(v, key=lambda h: v[h])
        print(f"{name} size {sz} {g.how} checks ok ({g.check(X, Q[tune[:100]])} of 200 borderline)", flush=True)
        grid = [("plain", dict(P=P)) for P in PLAIN_PS if P <= g.k]  # noqa: SIM300
        grid += [
            (a, dict(P=P, beta=b, eps=e)) for a in ("ours", "chance") for P in PS for b in (0, 0.5, 1) for e in EPS
        ]
        grid += [("spann", dict(t=t, raw=r)) for t in SPANN_T for r in (True, False)]
        grid += [("optimist", dict(P=P, beta=b)) for P in PLAIN_PS if P <= g.k for b in (0.25, 0.5, 1, 2, 3)]  # noqa: SIM300
        grid += [("optimist_d", dict(P=P, beta=b)) for P in PLAIN_PS if P <= g.k for b in (0.5, 1, 2, 3)]  # noqa: SIM300
        grid += [("quake", dict(P=P, tau=t)) for P in PS for t in TAUS]
        for arm, kw in grid:
            out, ms = g.search(Q[tune], arm, **kw)
            rows[arm].append((g.found(out, near, tune), ms, (sz, kw)))
    for arm in ("ours", "chance", "spann", "quake"):  # one refinement of the knob that decides what to open
        knob, moves = {"spann": ("t", (0.9, 1.1)), "quake": ("tau", (0.95, 1.02))}.get(arm, ("eps", (0.5, 2)))
        for sz, kw in frontier(rows[arm]):
            for m in moves:
                new = {**kw, knob: kw[knob] * m}
                out, ms = made[sz].search(Q[tune], arm, **new)
                rows[arm].append((made[sz].found(out, near, tune), ms, (sz, new)))
    picks = [(a, sz, kw) for a in ARMS for sz, kw in frontier(rows[a])]
    ms, rec = np.zeros((7, len(picks))), np.zeros(len(picks))
    for r in range(7):
        for x in np.random.default_rng(r).permutation(len(picks)):
            a, sz, kw = picks[x]
            out, ms[r, x] = made[sz].search(Q[test], a, **kw)
            if r == 0:
                rec[x] = made[sz].found(out, near, test)
    res = [
        dict(arm=a, key=sz, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]))
        for x, (a, sz, kw) in enumerate(picks)
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res))
    for a in ARMS:
        print(
            f"{name} {a:11s}"
            + "  ".join(f"{g:.0%}: {read(res, a, g)[0]:.4f} ms" for g in TARGETS)
            + f"  ({sum(r['arm'] == a for r in res)} settings timed)",
            flush=True,
        )
    print(f"{name} done in {time.time() - t0:.0f} s", flush=True)


def show():
    R = {s: json.loads((OUT / f"{s}.json").read_text()) for s in SEARCH if (OUT / f"{s}.json").exists()}
    J, O = {}, None
    for g in TARGETS:
        M = {s: {a: read(r, a, g)[0] for a in ARMS} for s, r in R.items()}
        print(f"\n== {g:.0%} recall: ms per query at equal test recall\n{'':13s}" + "".join(f"{a:>11s}" for a in ARMS))
        for s in R:
            print(f"{s:13s}" + "".join(f"{M[s][a]:11.4f}" for a in ARMS))
        print("ours is faster than ... by; spann over plain")
        F = {a: np.array([M[s][a] / M[s]["ours"] for s in R]) for a in ARMS if a != "ours"}
        F["spann/plain"] = np.array([M[s]["plain"] / M[s]["spann"] for s in R])
        print(f"{'':13s}" + "".join(f"{a:>12s}" for a in F))
        for i, s in enumerate(R):
            print(f"{s:13s}" + "".join(f"{v[i]:12.2f}" for v in F.values()))
        print(f"{'median':13s}" + "".join(f"{np.nanmedian(v):12.2f}" for v in F.values()))
        if g == 0.95:
            J, O = F, np.fmin(F["optimist"], F["optimist_d"])
    print("\nsetting nearest 95%:")
    for s, r in R.items():
        for a in ARMS:
            p = read(r, a, 0.95)[1]
            if p:
                print(f"  {s:13s} {a:11s} size {p['key']} {p['kw']} recall {p['recall']:.3f}")

    def rule(text, v, bar):
        print(f"RULE {text}: {(v >= bar).sum()}/{len(R)} at {bar}x  {'PASS' if (v >= bar).sum() >= 6 else 'FAIL'}")

    rule("skipping holds (ours over plain)", J["plain"], 1.1)
    rule("chance estimate earns its keep (over spann)", J["spann"], 1.05)
    rule("more than spread (over the better optimist)", O, 1.05)
    rule("beats the closest method (over quake)", J["quake"], 1.05)
    rule("spann over plain", J["spann/plain"], 1.1)


if __name__ == "__main__":
    [run(x) for x in sys.argv[2:]] if sys.argv[1] == "run" else show()

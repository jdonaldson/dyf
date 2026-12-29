"""Is search faster when bridge points (torn between two groups) are stored in a second group as well?

move_points_or_copy_them_check_2026_12_28.py counted comparisons: one exact k-means pass and then copies needed 12 to 15% fewer than today's groups
at 95% recall. That left out dropping a point that is read twice, and was never timed. This times it.

Arms, all with hierarchical k-means groups of about 64 or 128 points and two-level search with matrix products, reading the best P groups
  now    one repair round (what the earlier timing tests used)
  pass   then every point to its nearest centre, and centres recomputed
  gap    pass, and the 20% of points with the smallest gap between nearest and second-nearest centre also stored in the second-nearest group
  soar   pass, and the same points also stored in the group, of the 16 nearest, where the offset from the centre differs most in direction from the
         offset in their own group, traded against distance (Google's SOAR, weight 1)
Centres are not moved by copies. Copies are full vectors stored in the group, so gap and soar store 20% more. A point already in the result list is not
added again (checked by id, only when it would enter the list); every arm runs the same kernel and pays that check.

Data: arXiv 628,409 x 384, sec10quant filings 229,243 x 768. Seeds 1, 2, 3; each holds out its own 6,000 queries (1,000 choose settings, 3,000 others are
timed) and seeds its own k-means. Settings on the tuning time/recall frontier (at most 10 per arm), timed interleaved, 5 repeats, one thread, one
query at a time. Time at equal test recall is read from a fitted curve and by straight lines between the fastest settings.

A speedup for a dataset is the geometric mean over 3 seeds x 2 readings, with a 95% interval from resampling queries and repeats within each seed.
RULES (before any run), at 95% recall, on BOTH datasets
  The setup pays:    soar over now  at least 1.10x on average, interval above 1, and ahead (mean of the two readings) in all three seeds.
  Copies pay:        soar over pass at least 1.05x on average, interval above 1, and ahead in all three seeds.
Reported: 90% and 98%, pass over now, gap over pass, soar over gap, points read, build seconds, storage.

Usage: ... smoke | run NAME SEED | show          (exact neighbours come from read_more_groups_for_hard_queries_test_2026_12_28.py, `exact NAME SEED`)
"""

import json
import sys
import time

import numba as nb
import numpy as np
import read_more_groups_for_hard_queries_test_2026_12_28 as e
import why_true_neighbours_are_missed_test_2026_12_28 as w

two, h = e.two, e.h
OUT = two.c.HOME / ".cache/dyf_copy_bridge_points_timing_2026_12_28"
ARMS, SIZES, GOALS = ("now", "pass", "gap", "soar"), (64, 128), (0.90, 0.95, 0.98)
TUNE, TEST, REPEATS, SHARE = slice(0, 1000), slice(3000, 6000), 5, 5
PS, OPENS = (6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 192, 256), (8, 16, 32, 64)
PAIRS = {
    "soar over now": ("now", "soar"),
    "soar over pass": ("pass", "soar"),
    "pass over now": ("now", "pass"),
    "gap over pass": ("pass", "gap"),
    "soar over gap": ("gap", "soar"),
}


@nb.njit(fastmath=True)
def kernel(Q, V, ids, start, mul, add, P, out, S, shalf, order, first, opened, CO):
    """out: point ids, each at most once."""
    k = CO.shape[0]
    top, s, r, who = (
        np.empty(S.shape[0], np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.float32),
        np.empty(k, np.int64),
    )
    total = 0
    for a in range(Q.shape[0]):
        c = e.rank_centres(Q[a], S, shalf, order, first, opened, CO, mul, add, top, s, r, who)
        left = min(P, c)
        cut = np.partition(r[:c], left - 1)[left - 1]
        val, got = np.full(10, nb.float32(-9)), out[a]
        for x in range(c):
            if r[x] <= cut and left > 0:
                left -= 1
                for i in range(start[who[x]], start[who[x] + 1]):
                    m = h.dot(Q[a], V[i])
                    if m > val[-1]:
                        new = True
                        for y in range(10):
                            if got[y] == ids[i]:
                                new = False
                        if new:
                            h.push(got, val, ids[i], m)
                total += start[who[x] + 1] - start[who[x]]
    return total


class Store:
    """Groups g, with the points in `extra` also stored in the groups `second`."""

    def __init__(self, X, g, lab, extra=None, second=None):
        self.g, self.z = g, 2 * int(g.k**0.5)
        self.p = g.ranker("two", self.z)
        self.z = len(self.p.S)
        group = lab if extra is None else np.concatenate([lab, second])
        ids = np.arange(len(X)) if extra is None else np.concatenate([np.arange(len(X)), extra])
        o = np.argsort(group, kind="stable")
        self.ids, self.start = ids[o], np.concatenate([[0], np.cumsum(np.bincount(group, minlength=g.k))])
        self.V, self.X = np.ascontiguousarray(X[self.ids]), X

    def tune(self, Q, tenth):
        """The way of scoring centres that finds most, chosen separately for every arm."""
        score = {}
        for how in ("dot", "cosine", "l2"):
            self.g.scale(how)
            self.mul, self.add = self.g.mul, self.g.add
            score[how] = (
                np.mean([self.hits(self.search(Q, P)[0], Q, tenth).mean() for P in (4, 16, 48)]),
                self.mul,
                self.add,
            )
        self.how = max(score, key=lambda x: score[x][0])
        _, self.mul, self.add = score[self.how]
        return self

    def search(self, Q, P, opened=10**6):
        p, out = self.p, np.full((len(Q), 10), -1, np.int64)
        t = time.perf_counter()
        n = kernel(
            Q,
            self.V,
            self.ids,
            self.start,
            self.mul,
            self.add,
            P,
            out,
            p.S,
            p.shalf,
            p.order,
            p.first,
            min(opened, self.z),
            p.CO,
        )
        return out, 1000 * (time.perf_counter() - t) / len(Q), n / len(Q)

    def hits(self, out, Q, tenth):
        """Results per query at least as similar as the true 10th."""
        return (
            ((np.einsum("ijk,ik->ij", self.X[np.maximum(out, 0)], Q) >= tenth[:, None] - 1e-6) & (out >= 0))
            .sum(1)
            .clip(0, 10)
        )


def exact_pass(X, lab):
    C, _ = h.update(X, lab, np.zeros((lab.max() + 1, X.shape[1]), np.float32))
    return np.unique(h.nearest(X, C), return_inverse=True)[1]


def stores(X, size, seed):
    """The four arms, and seconds spent on each step (one thread, storage of the vectors not included)."""
    s, made = {}, {}
    ((_, lab, s["now"]),) = h.rounds(X, lambda: h.split_hier(X, size, seed), {1: "hier1"})
    lab = np.unique(lab, return_inverse=True)[1]
    made["now"] = Store(X, h.Groups(X, lab, seed), lab)
    t = time.perf_counter()
    lab = exact_pass(X, lab)
    s["pass"] = time.perf_counter() - t
    g = h.Groups(X, lab, seed)
    t = time.perf_counter()
    own, gap2, sec, soar = w.second_groups(X, g, lab)
    who = np.argsort(gap2 - own)[: len(X) // SHARE]
    s["choose copies"] = time.perf_counter() - t
    assert (sec[who] != lab[who]).all() and (soar[who] != lab[who]).all()
    made["pass"], made["gap"], made["soar"] = (
        Store(X, g, lab),
        Store(X, g, lab, who, sec[who]),
        Store(X, g, lab, who, soar[who]),
    )
    s["same second group"] = float((sec[who] == soar[who]).mean())
    return made, s


def check(st, Q, val):
    """Everything read equals brute force, and no id appears twice."""
    out, _, n = st.search(Q, st.g.k)
    got = -np.sort(-np.einsum("ijk,ik->ij", st.X[out], Q), 1)
    assert np.abs(got - val).max() < 1e-4 and n == len(st.ids)
    assert all(len(set(row)) == 10 for row in out)


def run(name, seed, sizes=SIZES, repeats=REPEATS, tag="time"):
    began = time.time()
    X, Q = e.load(name, seed)
    val = np.load(e.OUT / f"exact_{name}_seed{seed}.npz")["val"]
    two.c.warm(X)
    made, rows, built = {}, {a: [] for a in ARMS}, {}
    for size in sizes:
        arms, built[size] = stores(X, size, seed)
        for a, st in arms.items():
            made[a, size] = st.tune(Q[TUNE], val[TUNE, 9])
            check(st, Q[TUNE][:100], val[TUNE][:100])
            built[size][f"{a} ranked by"], built[size][f"{a} rows"] = st.how, len(st.ids)
        grid = [(a, dict(P=P, opened=o)) for a in ARMS for P in PS for o in OPENS if o < made[a, size].z]
        for x in np.random.default_rng(seed).permutation(len(grid)):
            a, kw = grid[x]
            out, ms, _ = made[a, size].search(Q[TUNE], **kw)
            rows[a].append((made[a, size].hits(out, Q[TUNE], val[TUNE, 9]).mean() / 10, ms, (size, kw)))
        print(f"{name} s{seed} size {size}: {built[size]} screened at {time.time() - began:.0f} s", flush=True)
    picks = [(a, *p) for a in ARMS for p in two.c.frontier(rows[a], most=10)]
    q, tenth = Q[TEST], val[TEST, 9]
    ms, read, hits = np.zeros((repeats, len(picks))), np.zeros(len(picks)), np.zeros((len(picks), len(q)), np.int8)
    for r in range(repeats):
        for x in np.random.default_rng(r).permutation(len(picks)):
            a, size, kw = picks[x]
            out, ms[r, x], read[x] = made[a, size].search(q, **kw)
            if r == 0:
                hits[x] = made[a, size].hits(out, q, tenth)
    np.savez_compressed(
        OUT / f"{tag}_{name}_seed{seed}.npz",
        ms=ms,
        points=read,
        hits=hits,
        picks=json.dumps(picks),
        built=json.dumps(built),
    )
    print(f"{name} s{seed} done in {time.time() - began:.0f} s", flush=True)


def at_goal(arm, cost, rec, goal):
    """Cost at the goal recall for each arm, by fitted curve and by straight lines."""
    out = {}
    for a in ARMS:
        i = np.flatnonzero(arm == a)
        res = [dict(arm=a, ms=float(cost[x]), recall=float(rec[x])) for x in i]
        out[a] = np.array([two.c.read(res, a, goal)[0], e.lines([(rec[x], cost[x]) for x in i], goal)])
    return out


def show(tag="time", draws=400):
    verdict = {}
    for name in ("arxiv", "filings"):
        R = [np.load(p) for p in sorted(OUT.glob(f"{tag}_{name}_seed*.npz"))]
        R = [
            dict(
                ms=r["ms"],
                points=r["points"],
                hits=r["hits"],
                arm=np.array([p[0] for p in json.loads(str(r["picks"]))]),
                built=json.loads(str(r["built"])),
            )
            for r in R
        ]
        if not R:
            continue
        print(
            f"\n{name}: {len(R)} seeds; build steps for groups of 64 (s): "
            + "; ".join(
                ", ".join(f"{k} {r['built']['64'][k]:.1f}" for k in ("now", "pass", "choose copies")) for r in R
            )
        )
        rng = np.random.default_rng(0)
        for goal in GOALS:
            real = [at_goal(r["arm"], np.median(r["ms"], 0), r["hits"].mean(1) / 10, goal) for r in R]
            pts = [at_goal(r["arm"], r["points"], r["hits"].mean(1) / 10, goal) for r in R]
            boot = []
            for _ in range(draws):
                boot.append([])
                for r in R:
                    i, t = (
                        rng.integers(0, r["hits"].shape[1], r["hits"].shape[1]),
                        rng.integers(0, len(r["ms"]), len(r["ms"])),
                    )
                    boot[-1].append(at_goal(r["arm"], np.median(r["ms"][t], 0), r["hits"][:, i].mean(1) / 10, goal))
            print(
                f"  {goal:.0%} recall, ms: "
                + "  ".join(f"{a} " + "/".join(f"{np.nanmean(v[a]):.4f}" for v in real) for a in ARMS)
            )
            for label, (old, new) in PAIRS.items():
                each = np.array([v[old] / v[new] for v in real])  # seeds x readings
                mean = float(np.exp(np.log(each).mean()))
                b = np.array([np.exp(np.mean([np.log(v[old] / v[new]) for v in draw])) for draw in boot])
                lo, hi = np.nanquantile(b, [0.025, 0.975])
                few = float(np.exp(np.mean([np.log(v[old] / v[new]) for v in pts])))
                seeds = np.exp(np.log(each).mean(1))
                print(
                    f"    {label:15s} {mean:.3f}x [{lo:.3f}, {hi:.3f}]  by seed "
                    + " ".join(f"{x:.2f}" for x in seeds)
                    + f"  readings {each.min():.2f} to {each.max():.2f}  points read {few:.3f}x"
                    + (f"  ({np.isnan(b).mean():.0%} of draws unreadable)" if np.isnan(b).any() else "")
                )
                verdict[name, goal, label] = (mean, lo, seeds.min(), len(R))
    for rule, label, bar in (("the setup pays", "soar over now", 1.10), ("copies pay", "soar over pass", 1.05)):
        v = [verdict.get((n, 0.95, label), (0, 0, 0, 0)) for n in ("arxiv", "filings")]
        print(
            f"RULE {rule}:",
            "PASS" if all(m >= bar and lo > 1 and s > 1 and n == 3 for m, lo, s, n in v) else "FAIL",
            [tuple(round(float(x), 3) for x in y[:3]) for y in v],
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "smoke":
        run("filings", 0, sizes=(64,), repeats=2, tag="smoke")
        show("smoke", 20)
    elif sys.argv[1] == "show":
        show()
    else:
        run(sys.argv[2], int(sys.argv[3]))

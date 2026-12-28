"""Growing sizes: flat k-means, hierarchical k-means with repair, hash-placed k-means and dyf's average-cut tree.

Companion to kmeans_and_hash_alternating_loop_test_2026_12_27.py, which supplies the hash tree and two-level placement.
Data: arXiv titles + abstracts (all-MiniLM-L6-v2, 384 dims) from embed_arxiv_628k_minilm_for_scaling_test_2026_12_27.py. Rows
are in random order: the first 1,000 are queries (200 tuning, 600 test), the next N are the points, so sizes nest. One data
source, so this says how things change with size, not across kinds of data. Two seeds. One thread throughout.

Builds, at about n/64 and n/256 groups
  flat   random starting points, 4 passes comparing every point with every centre (matrix products)
  hier   split into at most 128 parts with 12 k-means passes on 256 sampled points per part, place all points, split again
         until parts are at most 1.5x the target; then repair: each point may move to the nearest of the 128 groups whose
         centres are nearest its own group's (after Elastic 2025; my implementation, not theirs)
  hash   as flat, but the hash tree over the centres proposes candidates in every pass. Leaf size and leaves opened are the
         fastest that send 95% of 2,000 points to their nearest centre; finding them is charged to the build
  two    as hash, with about sqrt(k) super-centres instead of the tree
  hier3  hier with three rounds of repair instead of one
  dyf    dyf's average-cut tree on the points (this benchmark's Python version), no k-means
  dyf1, dyf3   HASH FIRST: dyf's cuts make the starting groups, then one or three rounds of the same repair. Same idea as hier,
         with dyf's cuts in place of the small k-means runs. Added at Justin's request before this script was ever run

Search arms, build/how groups are ranked: flat/flat, hier/flat, hier3/flat, hash/flat, dyf/flat, dyf1/flat, dyf3/flat, flat/two, flat/hash, hier/two, hier/hash.
"two" ranks only the centres under the nearest super-centres; "hash" only those in the tree leaves the query reaches. Each arm
picks its own group size. Settings screened on the tuning queries; those on the time/recall frontier are timed on the test
queries, interleaved, median of 5, and read at equal TEST recall as in the earlier tests.

RULES (written before any run), at the largest size, 95% recall; each must hold on both seeds
  Hierarchical k-means is good enough: hier/flat within 5% of flat/flat's time, and at n/64 groups builds >= 5x faster.
  Hash earns a place in building: hash/flat within 5% of flat/flat's time, and at n/64 builds faster than hier.
  A hierarchy over centres pays: the faster of flat/two and flat/hash is >= 1.2x faster than flat/flat.
  Hash is the better hierarchy: flat/hash >= 1.1x faster than flat/two.
  k-means keeps its lead over dyf's cuts: flat/flat >= 1.1x faster than dyf/flat.
  Hash first works: for the same number of repair rounds (1 or 3) on both seeds, dyf's cuts + repair search within 5% of
    flat/flat's time and build faster at n/64 than hier with that many rounds. The tree is Python, so a narrow loss on build
    time alone would not settle it.
  Reported: each ratio at every size, and whether it rises from the smallest size to the largest.

Usage: ... run SIZE SEED | show          SIZE "all" uses every remaining row
"""

import itertools
import json
import sys
import time

import numba as nb
import numpy as np
from group_stability_under_growth_test_2026_12_27 import SplitTree
from hash_codes_dyf_groups_and_timing_test_2026_12_27 import best_groups, dot, plain_kernel, push
from kmeans_and_hash_alternating_loop_test_2026_12_27 import GOAL, Placer, light, nearest, update
from kmeans_hash_buckets_expansion_and_posture_test_2026_12_27 import PLAIN_PS, TARGETS, frontier, read
from one_bit_centred_default_test_2026_12_27 import HOME

DATA = HOME / ".cache/dyf_arxiv_628k_minilm_2026_12_27/arxiv_all_minilm_l6_v2_shuffled.npy"
OUT = HOME / ".cache/dyf_hierarchical_kmeans_scaling_2026_12_27"
ARMS = [
    "flat/flat",
    "hier/flat",
    "hier3/flat",
    "hash/flat",
    "dyf/flat",
    "dyf1/flat",
    "dyf3/flat",
    "flat/two",
    "flat/hash",
    "hier/two",
    "hier/hash",
]
TARGET_SIZES, PASSES = (64, 256), 4
OPEN = (1, 2, 4, 8, 16, 32, 64, 128, 256)


# ---------------------------------------------------------------- builds


def build_flat(X, k, seed):
    C = X[np.sort(np.random.default_rng(seed).choice(len(X), k, replace=False))].copy()
    for _ in range(PASSES):
        lab = nearest(X, C)
        C, _ = update(X, lab, C)
    return lab


def build_placed(X, k, seed, loop):
    rng = np.random.default_rng(seed)
    C = X[np.sort(rng.choice(len(X), k, replace=False))].copy()
    w, some = np.ones(k), X[np.sort(rng.choice(len(X), min(len(X), 2000), replace=False))]
    half = (C**2).sum(1) / 2
    score = lambda lab: (some * C[lab]).sum(1) - half[lab]  # noqa: E731
    true, pick, best = score(nearest(some, C)), None, np.inf
    for size in (4, 8, 16, 32) if loop == "suggest" else [max(2, int(k**0.5 * f)) for f in (0.5, 1, 2, 4)]:
        q = Placer(C, w, loop, size, 1, seed)
        for q.opened in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
            if (score(q.place(some)) >= true - 1e-6).mean() >= GOAL:
                q.place(some)
                if q.seconds < best:
                    best, pick = q.seconds, (size, q.opened)
                break
    pick = pick or (size, 128)
    for _ in range(PASSES):
        lab = Placer(C, w, loop, *pick, seed).place(X)
        C, w = update(X, lab, C)
    return lab


def split_hier(X, target, seed):
    rng, lab, made = np.random.default_rng(seed), np.empty(len(X), np.int64), 0
    todo = [np.arange(len(X))]
    while todo:
        idx = todo.pop()
        parts = min(128, int(np.ceil(len(idx) / target)))
        if len(idx) <= 1.5 * target or parts < 2:
            lab[idx], made = made, made + 1
            continue
        A = X[idx]
        S = A if len(A) <= 256 * parts else A[rng.choice(len(A), 256 * parts, replace=False)]
        C = S[rng.choice(len(S), parts, replace=False)].copy()
        for _ in range(12):
            C, _ = update(S, nearest(S, C), C)
        got = nearest(A, C)
        pieces = [idx[got == j] for j in range(parts)]
        pieces = [p for p in pieces if len(p)]
        if len(pieces) == 1:  # identical points: cannot be split
            lab[idx], made = made, made + 1
        else:
            todo.extend(pieces)
    return lab


def rounds(X, start, names):
    """Yield (name, labels, seconds so far) after the starting split and after each repair round that has a name."""
    t = time.perf_counter()
    lab, spent = start(), 0.0
    for r in range(max(names) + 1):
        if r:
            lab = np.unique(lab, return_inverse=True)[1]
            C, size = update(X, lab, np.zeros((lab.max() + 1, X.shape[1]), np.float32))
            lab = repair(X, lab, C, size)
        spent += time.perf_counter() - t
        if r in names:
            yield names[r], lab, spent
        t = time.perf_counter()


def repair(X, lab, C, size, m=128):
    m, half, out = min(m, len(C)), (C**2).sum(1) / 2, lab.copy()
    o = np.argsort(lab, kind="stable")
    start = np.concatenate([[0], np.cumsum(size)])
    for a in range(0, len(C), 1024):
        close = np.argpartition(-(C[a : a + 1024] @ C.T - half), m - 1, 1)[:, :m]
        for i, near in enumerate(close, a):
            near[0] = i if i not in near else near[0]  # its own group is always allowed
            p = o[start[i] : start[i + 1]]
            out[p] = near[(X[p] @ C[near].T - half[near]).argmax(1)]
    return out


# ---------------------------------------------------------------- search


@nb.njit(fastmath=True)
def scan(q, V, start, C, mul, add, P, cand, c, r, out):
    """Rank the c candidate centres, read the best P groups."""
    for x in range(c):
        j = cand[x]
        r[x] = -(dot(q, C[j]) * mul[j] + add[j])
    val = np.full(10, -np.inf, np.float32)
    cut = np.partition(r[:c], P - 1)[P - 1] if P < c else nb.float32(np.inf)  # noqa: SIM300
    left = P
    for x in range(c):
        if r[x] <= cut and left > 0:
            left -= 1
            for i in range(start[cand[x]], start[cand[x] + 1]):
                push(out, val, i, dot(q, V[i]))


@nb.njit(fastmath=True)
def two_kernel(Q, V, start, C, mul, add, P, out, S, shalf, order, first, opened):
    s, one, r = np.empty(S.shape[0], np.float32), np.ones(S.shape[0], np.float32), np.empty(C.shape[0], np.float32)
    cand = np.empty(C.shape[0], np.int64)
    for a in range(Q.shape[0]):
        c = 0
        for j in best_groups(Q[a], S, one, -shalf, opened, s):
            for i in range(first[j], first[j + 1]):
                cand[c] = order[i]
                c += 1
        scan(Q[a], V, start, C, mul, add, P, cand, c, r, out[a])


@nb.njit(fastmath=True)
def tree_kernel(Q, V, start, C, mul, add, P, out, W, cut, child, order, first, opened):
    todo, cost, r = np.empty(65536, np.int64), np.empty(65536, np.float32), np.empty(C.shape[0], np.float32)
    cand = np.empty(C.shape[0], np.int64)
    for a in range(Q.shape[0]):
        q, c, held = Q[a], 0, 1
        todo[0], cost[0] = 0, 0
        for _ in range(opened):
            if held == 0:
                break
            y = 0
            for z in range(1, held):
                if cost[z] < cost[y]:
                    y = z
            node, base = todo[y], cost[y]
            held -= 1
            todo[y], cost[y] = todo[held], cost[held]
            while node >= 0:
                m = dot(q, W[node]) - cut[node]
                side = 1 if m > 0 else 0
                todo[held], cost[held] = child[node, 1 - side], max(base, abs(m))
                held += 1
                node = child[node, side]
            for i in range(first[-node - 1], first[-node]):
                cand[c] = order[i]
                c += 1
        scan(q, V, start, C, mul, add, P, cand, c, r, out[a])


class Groups:
    def __init__(self, X, lab, seed):
        ix = light(X, lab)
        self.k, self.C, self.size, self.norm = ix.k, np.ascontiguousarray(ix.C), ix.size, ix.norm
        self.V = np.ascontiguousarray(X[np.argsort(ix.cell, kind="stable")])
        self.start = np.concatenate([[0], np.cumsum(ix.size)])
        self.scale("dot")
        self.over = {}
        self.seed = seed

    def scale(self, how):
        self.mul = (1 / self.norm if how == "cosine" else np.ones(self.k)).astype(np.float32)
        self.add = (-(self.norm**2) / 2 if how == "l2" else np.zeros(self.k)).astype(np.float32)

    def ranker(self, rank, size):
        if (rank, size) not in self.over:
            self.over[rank, size] = Placer(
                self.C, self.size, "twolevel" if rank == "two" else "suggest", size, 1, self.seed
            )
        return self.over[rank, size]

    def search(self, Q, P, rank="flat", size=0, opened=0):
        out, P = np.full((len(Q), 10), -1, np.int64), min(P, self.k)
        common = (Q, self.V, self.start, self.C, self.mul, self.add, P, out)
        if rank == "flat":
            t = time.perf_counter()
            plain_kernel(*common)
        else:
            p = self.ranker(rank, size)
            t = time.perf_counter()
            if rank == "two":
                two_kernel(*common, p.S, p.shalf, p.order, p.first, min(opened, len(p.S)))
            else:
                tree_kernel(*common, p.W, p.cut, p.child, p.order, p.first, opened)
        return out, 1000 * (time.perf_counter() - t) / len(Q)

    def values(self, out, Q):
        return np.where(out >= 0, np.einsum("ijk,ik->ij", self.V[np.maximum(out, 0)], Q), -9)

    def found(self, out, Q, tenth):
        return float((self.values(out, Q) >= tenth[:, None] - 1e-6).sum(1).clip(0, 10).mean() / 10)

    def check(self, Q, exact):
        """Everything open must equal brute force; every centre ranked must equal the flat ranking."""
        assert np.abs(self.values(self.search(Q, self.k)[0], Q) - exact).max() < 1e-4
        want = self.values(self.search(Q, 8)[0], Q)
        for rank, size in (("two", max(2, int(self.k**0.5))), ("hash", 8)):
            got = self.values(self.search(Q, 8, rank, size, 10**6)[0], Q)
            assert (np.abs(got - want).max(1) > 1e-4).sum() <= 0.02 * len(Q), rank  # ties at the cutoff may differ


def run(size, seed):
    began = time.time()
    data = np.load(DATA, mmap_mode="r")
    n = len(data) - 1000 if size == "all" else int(size)
    assert 1000 + n <= len(data)
    Q, X = np.array(data[:1000]), np.array(data[1000 : 1000 + n])
    exact = np.concatenate(
        [-np.sort(np.partition(-(Q[a : a + 100] @ X.T), 9, 1)[:, :10], 1) for a in range(0, 1000, 100)]
    )
    tune, test = slice(0, 200), slice(400, 1000)
    build_placed(X[:4000], 64, 0, "suggest"), build_placed(X[:4000], 64, 0, "twolevel")  # compile before timing
    made, built, rows = {}, {}, {a: [] for a in ARMS}
    for target in TARGET_SIZES:
        k = n // target
        for b, lab, s in itertools.chain(
            rounds(X, lambda: build_flat(X, k, seed), {0: "flat"}),  # noqa: B023
            rounds(X, lambda: split_hier(X, target, seed), {1: "hier", 3: "hier3"}),  # noqa: B023
            rounds(X, lambda: build_placed(X, k, seed, "suggest"), {0: "hash"}),  # noqa: B023
            rounds(X, lambda: build_placed(X, k, seed, "twolevel"), {0: "two"}),  # noqa: B023
            rounds(X, lambda: SplitTree("dyf_avg").step(X, k), {0: "dyf", 1: "dyf1", 3: "dyf3"}),  # noqa: B023
        ):
            g = Groups(X, lab, seed)
            fit = float((X * g.C[np.unique(lab, return_inverse=True)[1]]).sum(1).mean())
            built[f"{b}/{target}"] = dict(seconds=s, k=g.k, biggest=int(g.size.max()), fit=fit)
            print(
                f"{n} s{seed} built {b}/{target}: {s:.1f} s, {g.k} groups, largest {g.size.max()}, mean product with centre {fit:.4f}",
                flush=True,
            )
            if b == "two":  # a build rival only
                continue
            made[b, target] = g
            g.check(Q[:100], exact[:100])
            score = {}
            for how in ("dot", "cosine", "l2"):
                g.scale(how)
                score[how] = np.mean([g.found(g.search(Q[tune], P)[0], Q[tune], exact[tune, 9]) for P in (2, 8, 32)])
            g.scale(max(score, key=lambda h: score[h]))
    for arm in ARMS:
        b, rank = arm.split("/")
        for target in TARGET_SIZES:
            g = made[b, target]
            grid = [dict(P=P) for P in PLAIN_PS if P <= g.k]  # noqa: SIM300
            if rank != "flat":
                sizes = (8, 32) if rank == "hash" else [max(2, int(g.k**0.5 * f)) for f in (1, 2)]
                each = {z: z / 2 if rank == "hash" else g.k / z for z in sizes}
                grid = [
                    dict(kw, rank=rank, size=z, opened=o)
                    for kw in grid
                    for z in sizes
                    for o in OPEN
                    if kw["P"] <= o * each[z] and o * each[z] <= 2 * g.k
                ]
            for kw in grid:
                out, ms = g.search(Q[tune], **kw)
                rows[arm].append((g.found(out, Q[tune], exact[tune, 9]), ms, (target, kw)))
    picks = [(a, *p) for a in ARMS for p in frontier(rows[a], most=9)]
    ms, rec = np.zeros((5, len(picks))), np.zeros(len(picks))
    for r in range(5):
        for x in np.random.default_rng(r).permutation(len(picks)):
            a, target, kw = picks[x]
            g = made[a.split("/")[0], target]
            out, ms[r, x] = g.search(Q[test], **kw)
            if r == 0:
                rec[x] = g.found(out, Q[test], exact[test, 9])
    res = [
        dict(arm=a, key=t, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]))
        for x, (a, t, kw) in enumerate(picks)
    ]
    for a in ARMS:
        print(
            f"{n} s{seed} {a:10s}"
            + "  ".join(f"{g:.0%}: {read(res, a, g)[0]:.4f} ms" for g in TARGETS)
            + f"  near 95%: {read(res, a, 0.95)[1]}",
            flush=True,
        )
    OUT.mkdir(exist_ok=True)
    (OUT / f"arxiv_{n}_seed{seed}.json").write_text(json.dumps(dict(n=n, seed=seed, built=built, res=res)))
    print(f"{n} s{seed} done in {time.time() - began:.0f} s", flush=True)


def show():
    runs = sorted(
        (json.loads(p.read_text()) for p in OUT.glob("arxiv_*_seed*.json")), key=lambda r: (r["n"], r["seed"])
    )
    table = {}
    for r in runs:
        t = {a: read(r["res"], a, 0.95)[0] for a in ARMS}
        s = {b: v["seconds"] for b, v in r["built"].items()}
        table[r["n"], r["seed"]] = v = {
            "hier/flat time over flat/flat": t["hier/flat"] / t["flat/flat"],
            "flat build over hier build": s["flat/64"] / s["hier/64"],
            "hash/flat time over flat/flat": t["hash/flat"] / t["flat/flat"],
            "hier build over hash build": s["hier/64"] / s["hash/64"],
            "two build over hash build": s["two/64"] / s["hash/64"],
            "flat/flat over best hierarchy": t["flat/flat"] / np.nanmin([t["flat/two"], t["flat/hash"]]),
            "flat/two over flat/hash": t["flat/two"] / t["flat/hash"],
            "dyf/flat over flat/flat": t["dyf/flat"] / t["flat/flat"],
            "hier3/flat over flat/flat": t["hier3/flat"] / t["flat/flat"],
            "dyf1/flat over flat/flat": t["dyf1/flat"] / t["flat/flat"],
            "dyf3/flat over flat/flat": t["dyf3/flat"] / t["flat/flat"],
            "hier build over dyf1 build": s["hier/64"] / s["dyf1/64"],
            "hier3 build over dyf3 build": s["hier3/64"] / s["dyf3/64"],
        }
        print(f"{r['n']:7d} s{r['seed']} ms at 95%: " + "  ".join(f"{a} {t[a]:.4f}" for a in ARMS))
        print(f"{'':10s} build s at n/64: " + "  ".join(f"{b[:-3]} {s[b]:.1f}" for b in s if b.endswith("/64")))
        print(f"{'':10s} " + "; ".join(f"{a} {x:.2f}" for a, x in v.items()))
    top = max(n for n, _ in table)
    V = [v for (n, _), v in table.items() if n == top]
    print(f"\nlargest size {top}, {len(V)} seeds (rules need 2)")
    for name, ok in {
        "hierarchical k-means is good enough": lambda v: (
            v["hier/flat time over flat/flat"] <= 1.05 and v["flat build over hier build"] >= 5
        ),
        "hash earns a place in building": lambda v: (
            v["hash/flat time over flat/flat"] <= 1.05 and v["hier build over hash build"] > 1
        ),
        "a hierarchy over centres pays": lambda v: v["flat/flat over best hierarchy"] >= 1.2,
        "hash is the better hierarchy": lambda v: v["flat/two over flat/hash"] >= 1.1,
        "k-means keeps its lead over dyf's cuts": lambda v: v["dyf/flat over flat/flat"] >= 1.1,
    }.items():
        print(f"RULE {name}: {'PASS' if len(V) >= 2 and all(ok(v) for v in V) else 'FAIL'}")
    won = [
        r
        for r, h in ((1, "hier"), (3, "hier3"))
        if all(v[f"dyf{r}/flat over flat/flat"] <= 1.05 and v[f"{h} build over dyf{r} build"] > 1 for v in V)
    ]
    print(f"RULE hash first works: {'PASS' if len(V) >= 2 and won else 'FAIL'}  rounds that pass: {won}")
    low = min(n for n, _ in table)
    for a in V[0]:
        first, last = (np.mean([v[a] for (n, _), v in table.items() if n == m]) for m in (low, top))
        print(f"  {a:32s} {first:.2f} at {low}, {last:.2f} at {top}")


if __name__ == "__main__":
    run(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "run" else show()

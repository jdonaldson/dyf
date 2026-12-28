"""Can hash first build faster than hierarchical k-means once its cuts are compiled and sampled?

Follows hierarchical_kmeans_and_hash_scaling_test_2026_12_27.py, where dyf's cuts + 3 repair rounds searched like flat
k-means but built slower. A profile (627,409 points) found 8.0 of 11.9 s inside dyf-core's Rust fit, which forms the full
covariance of every node, so compiling alone is not the fix.

fast cuts   same policy as dyf_avg (largest group splits next, one cut at the group's average) but the direction comes from
            SAMPLE random points of the group by power iteration, and the points are split in place by a compiled (numba)
            kernel. Rows are assumed to be unit length, as they are here; dyf-core normalises them itself.
fast update compiled group averages, given to EVERY arm, k-means included.
Arms: flat, hier1, hier3, old0/1/3 (dyf-core's cuts), fast0/1/3; the number is repair rounds. 256 points per group, the size
every arm chose before. Search ranks all centres. One thread, Rust's rayon included. Same queries, frontier and reading as before.

RULES (written after the profile and before any run of this script), 627,409 points, 95% recall, both seeds
  Sampling costs nothing: fast3 searches within 5% of old3.
  Hash first pays: for r = 1 or 3 (same r on both seeds), fast_r searches within 5% of flat AND within 5% of hier_r, and
  its median build is faster than hier_r's.
SAMPLE and ITERS are chosen with `dev` on 100,000 points before the rules are read; dev never touches the test queries.

Usage: ... dev | run SIZE SEED | show
"""

import heapq
import json
import sys
import time

import hierarchical_kmeans_and_hash_scaling_test_2026_12_27 as h
import numba as nb
import numpy as np
from group_stability_under_growth_test_2026_12_27 import SplitTree
from hash_codes_dyf_groups_and_timing_test_2026_12_27 import dot
from kmeans_hash_buckets_expansion_and_posture_test_2026_12_27 import PLAIN_PS, frontier, read
from one_bit_centred_default_test_2026_12_27 import HOME

OUT = HOME / ".cache/dyf_compiled_sampled_cuts_2026_12_28"
SAMPLE, ITERS, REPEATS = 1024, 8, 3
ARMS = ["flat", "hier1", "hier3", "old0", "old1", "old3", "fast0", "fast1", "fast3"]


@nb.njit(fastmath=True)
def add_up(X, lab, S):
    for i in range(len(X)):
        s, x = S[lab[i]], X[i]
        for j in range(x.shape[0]):
            s[j] += x[j]


def fast_update(X, lab, C):
    size, S = np.bincount(lab, minlength=len(C)), np.zeros_like(C)
    add_up(X, lab, S)
    C = C.copy()
    C[size > 0] = S[size > 0] / size[size > 0, None].astype(np.float32)
    return C, size


@nb.njit(fastmath=True)
def split(X, order, a, b, sample, iters, spare, proj, seed):
    """Split order[a:b] in place at the average along a sampled main direction; returns the boundary."""
    np.random.seed(seed)
    n, d = b - a, X.shape[1]
    m = min(n, sample)
    R, mean = np.empty((m, d), np.float32), np.zeros(d, np.float32)
    for i in range(m):
        x = X[order[a + (i if m == n else np.random.randint(n))]]
        for j in range(d):
            R[i, j] = x[j]
            mean[j] += x[j] / m
    w = np.empty(d, np.float32)
    for j in range(d):
        w[j] = np.random.standard_normal()
    for i in range(m):
        for j in range(d):
            R[i, j] -= mean[j]
    for _ in range(iters):
        new = np.zeros(d, np.float32)
        for i in range(m):
            p = dot(R[i], w)
            for j in range(d):
                new[j] += p * R[i, j]
        w = new / max(np.sqrt(dot(new, new)), nb.float32(1e-20))
    total = 0.0
    for i in range(a, b):
        proj[i] = dot(X[order[i]], w)
        total += proj[i]
    cut, lo, hi = total / n, a, 0
    for i in range(a, b):
        if proj[i] > cut:
            spare[hi] = order[i]
            hi += 1
        else:
            order[lo] = order[i]
            lo += 1
    order[lo:b] = spare[:hi]
    return lo


def fast_cuts(X, k, seed, sample=None, iters=None):
    n = len(X)
    order, spare, proj = np.arange(n), np.empty(n, np.int64), np.empty(n, np.float32)
    heap, done = [(-n, 0, n)], []
    while heap and len(heap) + len(done) < k:
        _, a, b = heapq.heappop(heap)
        c = split(X, order, a, b, sample or SAMPLE, iters or ITERS, spare, proj, seed * 1_000_003 + a + b)
        if c in (a, b):
            done.append((0, a, b))
            continue
        heapq.heappush(heap, (a - c, a, c))
        heapq.heappush(heap, (c - b, c, b))
    lab = np.empty(n, np.int64)
    for j, (_, a, b) in enumerate(heap + done):
        lab[order[a:b]] = j
    return lab


def load(size):
    data = np.load(h.DATA, mmap_mode="r")
    n = len(data) - 1000 if size == "all" else int(size)
    Q, X = np.array(data[:1000]), np.array(data[1000 : 1000 + n])
    exact = np.concatenate(
        [-np.sort(np.partition(-(Q[a : a + 100] @ X.T), 9, 1)[:, :10], 1) for a in range(0, 1000, 100)]
    )
    return Q, X, exact


def warm(X):
    """Compile, and check the fast average against the old one."""
    lab = fast_cuts(X[:5000], 20, 0)
    assert len(np.unique(lab)) == 20
    zero = np.zeros((20, X.shape[1]), np.float32)
    (A, s), (B, t) = OLD_UPDATE(X[:5000], lab, zero), fast_update(X[:5000], lab, zero)
    assert (s == t).all() and np.abs(A - B).max() < 1e-5
    h.update = fast_update


OLD_UPDATE = h.update


def dev():
    Q, X, exact = load(100_000)
    warm(X)
    k, tune = len(X) // 256, slice(0, 200)

    def line(name, lab, s):
        g = h.Groups(X, lab, 0)
        rec = [g.found(g.search(Q[tune], P)[0], Q[tune], exact[tune, 9]) for P in (4, 8, 16, 32)]
        print(
            f"{name:22s} {s:6.2f} s  largest {g.size.max():4d}  recall at 4/8/16/32 groups "
            + " ".join(f"{r:.3f}" for r in rec),
            flush=True,
        )

    for r, lab, s in h.rounds(X, lambda: SplitTree("dyf_avg").step(X, k), {0: 0, 3: 3}):
        line(f"old, {r} repairs", lab, s)
    for sample, iters in ((64, 8), (256, 4), (256, 8), (1024, 8), (1024, 16)):
        for r, lab, s in h.rounds(X, lambda: fast_cuts(X, k, 5, sample, iters), {0: 0, 3: 3}):  # noqa: B023
            line(f"fast {sample}x{iters}, {r} repairs", lab, s)
    for r, lab, s in h.rounds(X, lambda: h.split_hier(X, 256, 5), {1: 1, 3: 3}):
        line(f"hier, {r} repairs", lab, s)


def run(size, seed):
    began = time.time()
    Q, X, exact = load(size)
    warm(X)
    n, k = len(X), len(X) // 256
    tune, test = slice(0, 200), slice(400, 1000)
    starts = {
        "flat": (lambda: h.build_flat(X, k, seed), {0: "flat"}),
        "hier": (lambda: h.split_hier(X, 256, seed), {1: "hier1", 3: "hier3"}),
        "fast": (lambda: fast_cuts(X, k, seed), {0: "fast0", 1: "fast1", 3: "fast3"}),
        "old": (lambda: SplitTree("dyf_avg").step(X, k), {0: "old0", 1: "old1", 3: "old3"}),
    }
    secs, made = {a: [] for a in ARMS}, {}
    for r in range(REPEATS):
        for name, (start, names) in starts.items():
            if name == "old" and r:  # reference only; one build
                continue
            for arm, lab, s in h.rounds(X, start, names):
                secs[arm].append(s)
                made[arm] = lab
    picks, G = [], {}
    for arm in ARMS:
        g = G[arm] = h.Groups(X, made.pop(arm), seed)
        g.check(Q[:50], exact[:50])
        score = {}
        for how in ("dot", "cosine", "l2"):
            g.scale(how)
            score[how] = np.mean([g.found(g.search(Q[tune], P)[0], Q[tune], exact[tune, 9]) for P in (2, 8, 32)])
        g.scale(max(score, key=lambda w: score[w]))
        rows = []
        for P in PLAIN_PS:
            if P <= g.k:  # noqa: SIM300
                out, ms = g.search(Q[tune], P)
                rows.append((g.found(out, Q[tune], exact[tune, 9]), ms, (256, dict(P=P))))
        picks += [(arm, *p) for p in frontier(rows, most=9)]
    ms, rec = np.zeros((5, len(picks))), np.zeros(len(picks))
    for r in range(5):
        for x in np.random.default_rng(r).permutation(len(picks)):
            arm, _, kw = picks[x]
            out, ms[r, x] = G[arm].search(Q[test], **kw)
            if r == 0:
                rec[x] = G[arm].found(out, Q[test], exact[test, 9])
    res = [
        dict(arm=a, key=t, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]))
        for x, (a, t, kw) in enumerate(picks)
    ]
    built = {a: dict(seconds=secs[a], k=G[a].k, biggest=int(G[a].size.max())) for a in ARMS}
    OUT.mkdir(exist_ok=True)
    (OUT / f"arxiv_{n}_seed{seed}.json").write_text(
        json.dumps(dict(n=n, seed=seed, sample=SAMPLE, iters=ITERS, built=built, res=res))
    )
    print(f"{n} s{seed} done in {time.time() - began:.0f} s", flush=True)


def show():
    big = {}
    for p in sorted(OUT.glob("arxiv_*_seed*.json")):
        r = json.loads(p.read_text())
        t = {a: read(r["res"], a, 0.95)[0] for a in ARMS}
        b = {a: float(np.median(r["built"][a]["seconds"])) for a in ARMS}
        big.setdefault(r["n"], []).append((t, b))
        print(f"\n{r['n']} seed {r['seed']}  sample {r['sample']}, {r['iters']} iterations")
        for a in ARMS:
            v = r["built"][a]
            other = "  ".join(
                f"{g:.0%}: {read(r['res'], a, g)[0] / read(r['res'], 'flat', g)[0]:.2f}" for g in (0.90, 0.95, 0.98)
            )
            print(
                f"  {a:6s} build {b[a]:6.2f} s ({min(v['seconds']):.2f}-{max(v['seconds']):.2f})  {v['k']} groups, largest {v['biggest']}  search over flat at {other}"
            )
    V = big[max(big)]
    same = all(t["fast3"] <= 1.05 * t["old3"] for t, _ in V)
    pays = [
        r
        for r in "13"
        if all(t["fast" + r] <= 1.05 * min(t["flat"], t["hier" + r]) and b["fast" + r] < b["hier" + r] for t, b in V)
    ]
    print(
        f"\n{max(big)} points, {len(V)} seeds\nRULE sampling costs nothing: {'PASS' if len(V) > 1 and same else 'FAIL'}"
    )
    print(f"RULE hash first pays: {'PASS' if len(V) > 1 and pays else 'FAIL'}  rounds that pass: {pays}")


if __name__ == "__main__":
    dict(dev=dev, show=show, run=lambda: run(sys.argv[2], int(sys.argv[3])))[sys.argv[1]]()

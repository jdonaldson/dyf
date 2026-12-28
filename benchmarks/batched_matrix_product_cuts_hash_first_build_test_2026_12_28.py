"""Does hash first beat hierarchical k-means on build time when its top cuts share one matrix product?

Follows compiled_sampled_cuts_hash_first_build_test_2026_12_28.py, whose compiled cuts lost to hierarchical k-means. Its cold
reader found that the kernel projects points one row at a time, once per level, and that a batched version built faster. This is
my own version, tested on k-means and sampling seeds that neither of us has used (2 and 3). Same points and queries as before.

batch cuts  the top LEVELS of cuts are planned on 32,768 random points; all points are projected on all those directions in one
            matrix product and routed down, cutting at the true average of all points in each node. Inside each part, copied
            to be contiguous, the earlier compiled cuts run with a share of the groups in proportion to its size.
Settings, fixed here without a sweep: 1,024 points x 16 iterations per direction in the top levels, 256 x 8 below, and LEVELS so
that a part holds at least 16 groups (7 at the full size).

RULE (written after the reader's results, before any run of this script), 627,409 points, 256 per group, 95% recall, both seeds
  Hash first pays: for r = 1 or 3 (same r on both seeds), batch_r searches within 5% of flat AND of hier_r, and its median
  build is faster than hier_r's.
  Reported, not judged: batch3 against hier1, the cheaper way to buy similar search; recalls of 90% and 98%.
Builds: median of 3, flat once. One thread, Rust's rayon included.

Usage: ... check | run SIZE SEED | show
"""

import json
import os
import sys
import time

import compiled_sampled_cuts_hash_first_build_test_2026_12_28 as c
import numpy as np

h, OUT = c.h, c.HOME / ".cache/dyf_batched_cuts_2026_12_28"
ARMS = ["flat", "hier1", "hier3", "fast3", "batch0", "batch1", "batch3"]


def main_direction(A, rng, sample=1024, iters=16):
    R = A if len(A) <= sample else A[rng.integers(0, len(A), sample)]
    R = R - R.mean(0)
    w = rng.standard_normal(A.shape[1]).astype(np.float32)
    for _ in range(iters):
        w = (R @ w) @ R
        w /= max(float(np.linalg.norm(w)), 1e-20)
    return w


def batch_cuts(X, k, seed):
    rng, n = np.random.default_rng(seed), len(X)
    levels = max(0, int(np.log2(k / 16)))
    S = X[np.sort(rng.choice(n, min(n, 32768), replace=False))]
    W, parts = np.zeros((2**levels - 1, X.shape[1]), np.float32), [np.arange(len(S))]
    for node in range(len(W)):  # breadth first: children of node are 2 node + 1 and 2 node + 2
        i = parts[node]
        if len(i) > 1:
            A = S[i]
            W[node] = main_direction(A, rng)
            p = A @ W[node]
            up = p > p.mean()
            parts += [i[~up], i[up]]
        else:
            parts += [i, i[:0]]
    P, at = X @ W.T, np.zeros(n, np.int64)
    for _ in range(levels):
        p = P[np.arange(n), at]
        mean = np.bincount(at, p, len(W)) / np.maximum(np.bincount(at, minlength=len(W)), 1)
        at = 2 * at + 1 + (p > mean[at])
    order, size = np.argsort(at, kind="stable"), np.bincount(at - len(W), minlength=2**levels)
    share = k * size / n
    give = np.maximum(np.floor(share).astype(int), size > 0)
    for j in np.argsort(give - share)[: max(0, k - give.sum())]:
        give[j] += 1
    lab, made, a = np.empty(n, np.int64), 0, 0
    for j, s in enumerate(size):
        if s:
            i = order[a : a + s]
            got = c.fast_cuts(X[i], give[j], seed * 1000 + j, 256, 8)
            lab[i] = got + made
            made += got.max() + 1
            a += s
    return lab


def check():
    """The code keeps every point once, meets the count, and balances like the unbatched cuts. No search numbers."""
    X = np.array(np.load(h.DATA, mmap_mode="r")[1000:101000])
    c.warm(X)
    for name, f in (("fast", c.fast_cuts), ("batch", batch_cuts)):
        lab = f(X, 390, 9)
        size = np.bincount(lab)
        print(name, "groups", len(size), "smallest", size.min(), "largest", size.max(), "total", size.sum())


def run(size, seed):
    began = time.time()
    Q, X, exact = c.load(size)
    c.warm(X)
    batch_cuts(X[:20000], 78, 0)
    n, k = len(X), len(X) // 256
    tune, test = slice(0, 200), slice(400, 1000)
    starts = {
        "flat": (lambda: h.build_flat(X, k, seed), {0: "flat"}),
        "hier": (lambda: h.split_hier(X, 256, seed), {1: "hier1", 3: "hier3"}),
        "batch": (lambda: batch_cuts(X, k, seed), {0: "batch0", 1: "batch1", 3: "batch3"}),
        "fast": (lambda: c.fast_cuts(X, k, seed), {3: "fast3"}),
    }
    secs, made = {a: [] for a in ARMS}, {}
    for r in range(3):
        for name in np.random.default_rng(r).permutation(list(starts)):
            if name == "flat" and r:
                continue
            for arm, lab, s in h.rounds(X, *starts[name]):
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
        for P in c.PLAIN_PS:
            if P <= g.k:  # noqa: SIM300
                out, ms = g.search(Q[tune], P)
                rows.append((g.found(out, Q[tune], exact[tune, 9]), ms, (256, dict(P=P))))
        picks += [(arm, *p) for p in c.frontier(rows, most=9)]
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
    threads = {v: os.environ.get(v) for v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")}
    (OUT / f"arxiv_{n}_seed{seed}.json").write_text(
        json.dumps(dict(n=n, seed=seed, threads=threads, built=built, res=res))
    )
    print(f"{n} s{seed} done in {time.time() - began:.0f} s", flush=True)


def show():
    V = []
    for p in sorted(OUT.glob("arxiv_627409_seed*.json")):
        r = json.loads(p.read_text())
        t = {g: {a: c.read(r["res"], a, g)[0] for a in ARMS} for g in (0.90, 0.95, 0.98)}
        b = {a: float(np.median(r["built"][a]["seconds"])) for a in ARMS}
        V.append((t[0.95], b))
        print(f"\nseed {r['seed']}  threads {r['threads']}")
        for a in ARMS:
            v = r["built"][a]
            print(
                f"  {a:6s} build {b[a]:5.2f} s ({min(v['seconds']):.2f}-{max(v['seconds']):.2f})  {v['k']} groups, largest {v['biggest']}"
                "  search over flat " + "  ".join(f"{g:.0%}: {t[g][a] / t[g]['flat']:.3f}" for g in t)
            )
        for x, y in (("batch1", "hier1"), ("batch3", "hier3"), ("batch3", "hier1")):
            print(
                f"  {x} over {y}: build {b[x] / b[y]:.2f}  search "
                + "  ".join(f"{g:.0%}: {t[g][x] / t[g][y]:.3f}" for g in t)
            )
    pays = [
        r
        for r in "13"
        if all(t["batch" + r] <= 1.05 * min(t["flat"], t["hier" + r]) and b["batch" + r] < b["hier" + r] for t, b in V)
    ]
    print(f"\nRULE hash first pays: {'PASS' if len(V) > 1 and pays else 'FAIL'}  rounds that pass: {pays}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    dict(check=check, show=show, run=lambda: run(sys.argv[2], int(sys.argv[3])))[sys.argv[1]]()

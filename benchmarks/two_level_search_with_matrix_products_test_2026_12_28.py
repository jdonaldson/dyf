"""Does two-level search still pay when both arms use BLAS matrix products instead of hand-written loops?

two_level_search_over_hierarchical_groups_test_2026_12_28.py passed its rule (1.32x to 1.52x at 95% recall), but a cold reader pointed out that
its baseline compares the query with the centres one at a time in a numba loop. One matrix-vector product does that 2 to 4 times faster here,
and dyf's own search_ivf works that way. So that pass may only show that the baseline was slow.

Same data, groups, setting grids, seeds, recall reading and checks as that test. Only the arithmetic changes, in both arms: the query against
all centres (plain), or against the super-centres and then each opened super-centre's own centres, stored side by side (two), is a single-thread
BLAS product (Accelerate's cblas_sgemv). Points inside groups are still read by the loop in both arms: in a trial run (`kernels`) BLAS there was slower
at groups of 64 and about level at 256, for both arms.
RULE (before any judged run; the same bar as before): two is at least 1.2x faster than plain at 95% recall on arXiv and filings, seeds 6 and 7.

Usage: ... kernels | run arxiv|filings|wiki SEED | show
"""

import ctypes
import sys
import time

import numba as nb
import numpy as np
import two_level_search_over_hierarchical_groups_test_2026_12_28 as two

h = two.h
two.OUT = two.c.HOME / ".cache/dyf_two_level_matrix_products_2026_12_28"
gemv = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate").cblas_sgemv
i32, f32, ptr = ctypes.c_int, ctypes.c_float, ctypes.c_void_p
gemv.argtypes, gemv.restype = [i32, i32, i32, i32, f32, ptr, i32, ptr, i32, f32, ptr, i32], None


@nb.njit(fastmath=True)
def times(A, q, out):
    """out = A @ q, for rows stored side by side."""
    n, d = A.shape
    if n:
        gemv(101, 111, n, d, 1.0, A.ctypes, d, q.ctypes, 1, 0.0, out.ctypes, 1)


@nb.njit(fastmath=True)
def read_groups(q, V, start, r, who, c, P, s, out, blas):
    """Read the P groups with the smallest r among the first c; who names them."""
    val = np.full(10, -np.inf, np.float32)
    cut = np.partition(r[:c], P - 1)[P - 1] if P < c else nb.float32(np.inf)  # noqa: SIM300
    left = P
    for x in range(c):
        if r[x] <= cut and left > 0:
            left -= 1
            a, b = start[who[x]], start[who[x] + 1]
            if blas:
                times(V[a:b], q, s)
            else:
                for i in range(b - a):
                    s[i] = h.dot(q, V[a + i])
            for i in range(b - a):
                if s[i] > val[-1]:
                    h.push(out, val, a + i, s[i])


@nb.njit(fastmath=True)
def plain_matrix(Q, V, start, C, mul, add, P, out, blas):
    k = C.shape[0]
    r, who, s = np.empty(k, np.float32), np.arange(k), np.empty(np.diff(start).max(), np.float32)
    for a in range(Q.shape[0]):
        times(C, Q[a], r)
        for j in range(k):
            r[j] = -(r[j] * mul[j] + add[j])
        read_groups(Q[a], V, start, r, who, k, P, s, out[a], blas)


@nb.njit(fastmath=True)
def two_matrix(Q, V, start, mul, add, P, out, S, shalf, order, first, opened, CO, blas):
    k, k1 = CO.shape[0], S.shape[0]
    r, who, s = np.empty(k, np.float32), np.empty(k, np.int64), np.empty(np.diff(start).max(), np.float32)
    top = np.empty(k1, np.float32)
    for a in range(Q.shape[0]):
        times(S, Q[a], top)
        for j in range(k1):
            top[j] = shalf[j] - top[j]
        cut = np.partition(top, opened - 1)[opened - 1]
        c, left = 0, opened
        for j in range(k1):
            if top[j] <= cut and left > 0:
                left -= 1
                x, y = first[j], first[j + 1]
                times(CO[x:y], Q[a], r[c : c + y - x])
                for i in range(x, y):
                    g = order[i]
                    r[c], who[c] = -(r[c] * mul[g] + add[g]), g
                    c += 1
        if c:
            read_groups(Q[a], V, start, r, who, c, min(P, c), s, out[a], blas)


LOOPS = h.Groups.search


def search(self, Q, P, rank="flat", size=0, opened=0, blas=False):
    if rank == "hash":
        return LOOPS(self, Q, P, rank, size, opened)
    out, P = np.full((len(Q), 10), -1, np.int64), min(P, self.k)
    if rank == "flat":
        t = time.perf_counter()
        plain_matrix(Q, self.V, self.start, self.C, self.mul, self.add, P, out, blas)
    else:
        p = self.ranker(rank, size)
        t = time.perf_counter()
        two_matrix(
            Q,
            self.V,
            self.start,
            self.mul,
            self.add,
            P,
            out,
            p.S,
            p.shalf,
            p.order,
            p.first,
            min(opened, len(p.S)),
            p.CO,
            blas,
        )
    return out, 1000 * (time.perf_counter() - t) / len(Q)


def kernels():
    """Loops against matrix products on the same settings (filings, groups of 64 and 256): same answers, how much time?"""
    Q, X, exact = two.load("filings")
    two.c.warm(X)
    Q = np.ascontiguousarray(Q)
    for size in (64, 256):
        ((_, lab, _),) = h.rounds(X, lambda: h.split_hier(X, size, 0), {1: "hier1"})  # noqa: B023
        g = h.Groups(X, lab, 0)
        g.scale("l2")
        z = int(2 * g.k**0.5)
        for kw in (dict(P=20), dict(P=20, rank="two", size=z, opened=12)):
            best = {}
            for name, f in (
                ("loops", LOOPS),
                ("matrix centres", search),
                ("matrix both", lambda *a, **k: search(*a, **k, blas=True)),
            ):
                f(g, Q[:5], **kw)
                tries = [f(g, Q[200:], **kw) for _ in range(5)]
                best[name] = (np.median([t for _, t in tries]), g.found(tries[0][0], Q[200:], exact[200:, 9]))
            print(size, kw, {n: (round(float(t), 4), round(r, 4)) for n, (t, r) in best.items()}, flush=True)


if __name__ == "__main__":
    two.OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "kernels":
        kernels()
    elif sys.argv[1] == "show":
        two.show()
    else:
        h.Groups.search = search
        two.run(sys.argv[2], int(sys.argv[3]))

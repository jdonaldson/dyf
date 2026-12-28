"""Follow-up to search_bucket_from_the_query_end_probe_2026_12_28.py, designed after seeing it. EXPLORATORY: points counted, not time.

There, cutting every group at the same fraction lost to simply using groups half the size. Here every point gets a cheap estimate of its score,
made of its group's centre score plus its place along the group's own axes, and one cutoff per query applies across all groups. Near groups
are then read deeply and far ones only at the end facing the query, or not at all. For a true neighbour the cost is its rank by estimate.
  whole    estimate is the group's score alone (ordinary group search; points in a group tie, ranked by position in it)
  end      + t (q.w) on the main axis. Groups stored sorted by t: a run from one end
  best end the same on whichever of the top 3 axes has the largest |q.w| x spread. Needs 3 stored orders
  window   as end, but by distance to the point's shadow on the axis, so the best stretch may be inside the group. Still one run
  sum of 3 distance to the point's shadow on all 3 axes. Not a run: needs 3 small multiplications for every point considered
Groups of about 64 and 128. 1,000 held-out queries, every centre compared. Usage: ... arxiv|filings
"""

import sys

import numpy as np
import search_bucket_from_the_query_end_probe_2026_12_28 as e

w, N = e.w, 1000


def main(name):
    X, Q = w.load(name)
    Q = Q[:N]
    w.two.c.warm(X)
    near = np.concatenate([np.argpartition(-(Q[a : a + 200] @ X.T), 10, 1)[:, :10] for a in range(0, N, 200)])
    table = {}
    for target in (64, 128):
        g, lab = e.groups(X, target)
        rows = np.argsort(lab, kind="stable")
        place = np.empty(len(X), np.int64)
        place[rows] = np.arange(len(X))
        near_s, lab_s = place[near], lab[rows]  # everything below is in stored order
        W, T, sd = (
            np.zeros((g.k, 3, X.shape[1]), np.float32),
            np.zeros((len(X), 3), np.float32),
            np.zeros((g.k, 3), np.float32),
        )
        for j in range(g.k):
            a, b = g.start[j], g.start[j + 1]
            if b - a < 8:
                continue
            R = X[rows[a:b]] - g.C[j]
            val, U = np.linalg.eigh(R @ R.T)
            val, U = val[::-1][:3], U[:, ::-1][:, :3]
            w3 = (R.T @ U) / np.sqrt(np.maximum(val, 1e-12))
            W[j], T[a:b], sd[j] = w3.T, R @ w3, np.sqrt(np.maximum(val, 0) / (b - a))
        CW = np.einsum("kd,kad->ka", g.C, W)
        bend = T * CW[lab_s] + T**2 / 2  # what moving along the axis adds to half the squared length
        base = (Q @ g.C.T + g.add).astype(np.float32)
        tiny = -1e-9 * np.arange(len(X))
        cost = {a: np.empty((N, 10)) for a in ("whole", "end", "best end", "window", "sum of 3")}
        for n in range(N):
            q3 = np.einsum("kad,d->ka", W, Q[n], optimize=True)
            b = base[n][lab_s]
            best = (np.abs(q3) * sd).argmax(1)[lab_s]
            along = T * q3[lab_s]
            est = {
                "whole": b,
                "end": b + along[:, 0],
                "best end": b + np.take_along_axis(along, best[:, None], 1)[:, 0],
                "window": b + along[:, 0] - bend[:, 0],
                "sum of 3": b + (along - bend).sum(1),
            }
            for a, s in est.items():
                s = s.astype(np.float64) + tiny
                cost[a][n] = len(s) - np.searchsorted(np.sort(s), s[near_s[n]], side="right")
        for a, c in cost.items():
            table[a, target] = [np.quantile(c, x) + 1 for x in (0.90, 0.95, 0.98)]
    ref = table["whole", 64]
    print(f"{name}: points read per query at 90 / 95 / 98% recall, and against whole groups of ~64")
    for (a, t), v in table.items():
        print(
            f"  groups ~{t:3d} {a:9s} {v[0]:7.0f} {v[1]:7.0f} {v[2]:7.0f}   "
            + "  ".join(f"{x / y:.2f}x" for x, y in zip(v, ref)),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])

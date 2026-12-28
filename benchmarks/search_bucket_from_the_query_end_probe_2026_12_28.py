"""Can a bucket be searched from the end nearest the query, and stopped early? (Justin's question). EXPLORATORY: no rule, points counted, not time.

Hierarchical k-means groups (one repair round) of about 128 points. Inside a group, a point's score is q.x = q.centre + q.(x - centre).
Along one of the group's own principal axes w, the expected part of the second term rises with (q.w)(x.w), so the sign of q.w says which end
to start from and |q.w| x spread says how much the end matters. Every arm reads groups in the same order (nearest centre first):
  whole      all of each group                     random     a random part
  axis       the part at the query's end of the group's main axis
  best of 3  as axis, on whichever of the top 3 axes has the largest |q.w| x spread for this query
  sum of 3   order by the sum over the 3 axes of (q.w)(x.w): the group's own 3-number sketch of each point
  adaptive   as best of 3, but only the groups where the end matters most (top half for this query) are cut short; the rest are read whole
Control: whole groups of about 64 points, which is the obvious other way to read half as much per group.

Prints (1) of the true 10 nearest inside the groups read, the share sitting in the part read; (2) points read per query at 95% recall.
2,000 held-out queries. Centre comparisons are listed separately: the 64-point control needs about twice as many.
Usage: ... arxiv|filings
"""

import sys

import numpy as np
import why_true_neighbours_are_missed_test_2026_12_28 as w

h, N = w.h, 2000


def points_at(goal, curve):
    """Points read at the goal recall, by straight line between the settings either side."""
    c = sorted(curve)
    for (p0, r0), (p1, r1) in zip(c, c[1:]):
        if r0 < goal <= r1:
            return p0 + (goal - r0) / (r1 - r0) * (p1 - p0)
    return float("nan")


def groups(X, target):
    ((_, lab, _),) = h.rounds(X, lambda: h.split_hier(X, target, 0), {1: "hier1"})
    lab = np.unique(lab, return_inverse=True)[1]
    g = h.Groups(X, lab, 0)
    g.scale("l2")
    return g, lab


def main(name):
    X, Q = w.load(name)
    Q = Q[:N]
    w.two.c.warm(X)
    near = np.concatenate([np.argpartition(-(Q[a : a + 200] @ X.T), 10, 1)[:, :10] for a in range(0, N, 200)])
    r = np.arange(N)[:, None]
    Ps = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
    curves, k = {}, {}
    for target in (64, 128):
        g, lab = groups(X, target)
        k[target] = g.k
        order = np.argsort(-(Q @ g.C.T + g.add), 1)
        rank = np.empty_like(order)
        rank[r, order] = np.arange(g.k)
        there = rank[r, lab[near]]
        cum = np.cumsum(g.size[order].astype(float), 1)
        curves[f"whole {target}"] = [(cum[:, P - 1].mean(), (there < P).mean()) for P in Ps if P <= g.k]  # noqa: SIM300
    # g is now the 128-point grouping
    rows = np.argsort(lab, kind="stable")
    W, T, sd = (
        np.zeros((g.k, 3, X.shape[1]), np.float32),
        np.zeros((len(X), 3), np.float32),
        np.zeros((g.k, 3), np.float32),
    )
    share = np.zeros(g.k)
    for j in range(g.k):
        i = rows[g.start[j] : g.start[j + 1]]
        if len(i) < 8:
            continue
        R = X[i] - X[i].mean(0)
        val, U = np.linalg.eigh(R @ R.T)
        val, U = val[::-1][:3], U[:, ::-1][:, :3]
        w3 = (R.T @ U) / np.sqrt(np.maximum(val, 1e-12))
        W[j], T[i], sd[j], share[j] = (
            w3.T,
            R @ w3,
            np.sqrt(np.maximum(val, 0) / len(i)),
            val[0] / max((R**2).sum(), 1e-12),
        )
    print(
        f"{name}: {k[64]} groups of ~64, {k[128]} of ~128; main axis holds {np.median(share):.1%} of a 128-group's spread (median)",
        flush=True,
    )

    QW = np.einsum("nd,kad->nka", Q, W, optimize=True)  # query along each group's axes
    pull = np.abs(QW) * sd
    home = lab[near]
    rng = np.random.default_rng(0)
    rand = rng.random(len(X))
    # place of each true neighbour in its group, 0 = first read, for each way of ordering the group
    place = {a: np.empty((N, 10)) for a in ("random", "axis", "best of 3", "sum of 3")}
    for n in range(N):
        for t in range(10):
            j, x = home[n, t], near[n, t]
            i = rows[g.start[j] : g.start[j + 1]]
            q3, b = QW[n, j], pull[n, j].argmax()
            for a, s, mine in (
                ("random", rand[i], rand[x]),
                ("axis", T[i, 0] * q3[0], T[x, 0] * q3[0]),
                ("best of 3", T[i, b] * q3[b], T[x, b] * q3[b]),
                ("sum of 3", T[i] @ q3, T[x] @ q3),
            ):
                place[a][n, t] = ((s > mine).sum() + 0.5 * ((s == mine).sum() - 1)) / len(i)
    there = rank[r, home]
    base = there < next(P for P in Ps if (there < P).mean() >= 0.95)
    print("  of the true neighbours inside the groups read, share found in the first 25% / 50% / 75% of the group:")
    for a, p in place.items():
        print(f"    {a:10s} " + " / ".join(f"{(p[base] < f).mean():.3f}" for f in (0.25, 0.5, 0.75)))
    strength = pull.max(2)
    for a, p in place.items():
        for f in (0.25, 0.5, 0.75):
            curves[f"{a}, first {f:.0%}"] = [
                (f * cum[:, P - 1].mean(), ((there < P) & (p < f)).mean())
                for P in Ps
                if P <= g.k  # noqa: SIM300
            ]
    curve = []
    for P in Ps:
        if P > g.k:  # noqa: SIM300
            continue
        s = np.take_along_axis(strength, order[:, :P], 1)
        cut = np.median(s, 1)[:, None]
        half = s > cut
        pts = (g.size[order[:, :P]] * np.where(half, 0.5, 1)).sum(1).mean()
        short = np.take_along_axis(strength, home, 1) > cut
        curve.append((pts, ((there < P) & (~short | (place["best of 3"] < 0.5))).mean()))
    curves["adaptive, half"] = curve
    ref = points_at(0.95, curves["whole 64"])
    print("  points read per query at 90% / 95% recall (and against whole groups of 64 at 95%):")
    for a, c in curves.items():
        p90, p95 = points_at(0.90, c), points_at(0.95, c)
        print(f"    {a:22s} {p90:8.0f} / {p95:8.0f}   {p95 / ref:.2f}x", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

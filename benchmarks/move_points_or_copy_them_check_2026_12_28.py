"""Does copying edge points still help once every point has been moved to its nearest group? Check of a cold reader's claim.

why_true_neighbours_are_missed_test_2026_12_28.py copied points on groups that had one repair round, where some points are nearer to another
centre than to their own. The cheaper rival is to move those points: one or more exact k-means passes, no extra memory.
Groups of about 64, two-level lookup. Passes 0 (as in that test), 1 and 3; on each: no copies, 20% smallest gap, and the same points with
the second group chosen as in SOAR. Cost is points scanned + centres compared, read at equal recall along each arm's best settings (super-centres
opened x groups read), on 3,000 held-out queries. Settings are chosen on the same queries, equally for every arm. Counts, not time.
A bootstrap over queries gives a 95% interval for each arm against no copies at the same number of passes. Usage: ... arxiv|filings
"""

import sys

import numpy as np
import why_true_neighbours_are_missed_test_2026_12_28 as w

h, N, OPENED = w.h, 3000, (8, 16, 24, 32, 48)
PS = sorted({int(round(2 ** (x / 4))) for x in range(12, 33)})  # 8 to 256
GOALS = (0.95, 0.97)


def cost_at(rec, cost, goal):
    """Cheapest cost at the goal recall, by straight line in P for each number of super-centres opened."""
    best = np.inf
    for r, c in zip(rec, cost):
        for a in range(len(PS) - 1):
            if r[a] < goal <= r[a + 1]:
                best = min(best, c[a] + (goal - r[a]) / (r[a + 1] - r[a]) * (c[a + 1] - c[a]))
    return best


def exact_pass(X, lab):
    lab = np.unique(lab, return_inverse=True)[1]
    C, _ = h.update(X, lab, np.zeros((lab.max() + 1, X.shape[1]), np.float32))
    new = h.nearest(X, C)
    return np.unique(new, return_inverse=True)[1], float((new != lab).mean())


def main(name):
    X, Q = w.load(name)
    Q = Q[:N]
    w.two.c.warm(X)
    near = np.concatenate([np.argpartition(-(Q[a : a + 200] @ X.T), 10, 1)[:, :10] for a in range(0, N, 200)])
    ((_, lab, _),) = h.rounds(X, lambda: h.split_hier(X, 64, 0), {1: "hier1"})
    lab = np.unique(lab, return_inverse=True)[1]
    arms, first = {}, None
    for passes in (0, 1, 2, 3):
        if passes:
            lab, moved = exact_pass(X, lab)
            print(f"{name}: pass {passes} moved {moved:.1%} of points, {lab.max() + 1} groups", flush=True)
        if passes == 2:
            continue
        g = h.Groups(X, lab, 0)
        g.scale("l2")
        z = int(2 * g.k**0.5)
        p = g.ranker("two", z)
        gs = np.empty(g.k, np.int64)
        gs[p.order] = np.repeat(np.arange(len(p.S)), np.diff(p.first))
        own, gap2, sec, soar = w.second_groups(X, g, lab)
        n20 = len(X) // 5
        who = np.zeros(len(X), bool)
        who[np.argsort(gap2 - own)[:n20]] = True
        score = (Q @ g.C.T + g.add).astype(np.float32)
        supers = np.argsort(np.argsort(-(Q @ p.S.T - p.shalf), 1), 1)
        kinds = {"none": None, "gap copy": sec, "spread copy": soar}
        hits = {a: np.empty((len(OPENED), len(PS), N), np.float32) for a in kinds}
        cost = {a: np.empty((len(OPENED), len(PS), N), np.float32) for a in kinds}
        sizes = {a: g.size + (0 if s is None else np.bincount(s[who], minlength=g.k)) for a, s in kinds.items()}
        for o, opened in enumerate(OPENED):
            seen = supers[:, gs] < opened
            order = np.argsort(-np.where(seen, score, -np.inf), 1, kind="stable")
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.arange(g.k)[None], 1)
            for a, s in kinds.items():
                r = np.take_along_axis(rank, lab[near], 1)
                if s is not None:
                    r = np.minimum(r, np.where(who[near], np.take_along_axis(rank, s[near], 1), g.k))
                cum = np.cumsum(sizes[a][order[:, : PS[-1]]], 1)
                for x, P in enumerate(PS):
                    hits[a][o, x] = (r < P).mean(1)
                    cost[a][o, x] = cum[:, P - 1] + seen.sum(1) + z
        for a in kinds:
            arms[passes, a] = hits[a], cost[a]
        rng = np.random.default_rng(0)
        for goal in GOALS:
            full = {a: cost_at(hits[a].mean(2), cost[a].mean(2), goal) for a in kinds}
            first = first or {}
            first.setdefault(goal, full["none"])
            draws = {a: [] for a in kinds}
            for _ in range(200):
                i = rng.integers(0, N, N)
                for a in kinds:
                    draws[a].append(cost_at(hits[a][:, :, i].mean(2), cost[a][:, :, i].mean(2), goal))
            text = "  ".join(
                f"{a} {full[a]:.0f} ({full[a] / first[goal]:.3f} of start; {full[a] / full['none']:.3f} [{np.quantile(np.divide(draws[a], draws['none']), 0.025):.3f}, {np.quantile(np.divide(draws[a], draws['none']), 0.975):.3f}])"
                for a in kinds
            )
            print(
                f"  passes {passes}, {goal:.0%} recall, points already outside their nearest group {float((gap2 < own).mean()):.1%}: {text}",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])

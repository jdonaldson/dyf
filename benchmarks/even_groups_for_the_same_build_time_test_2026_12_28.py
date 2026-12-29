"""For the same build time, what makes hierarchical k-means groups cheaper to search: cut-based starts, a few cuts, a crowding penalty, or just more cleanup?

kmeans_starting_centres_test_2026_12_28.py: starts from dyf-style cuts cut search work 2% (arXiv) and 6% (filings) but took 1.5x to 1.7x the build time. Its cold reader found
that more repair rounds on random starts did about as well for the time, that the gain came mainly from more even groups, and that the cuts were 3x slower than needed.

Arms, all with 12 k-means rounds per split, on the same data and seeds
  random   randomly picked starting points
  cuts     starts are the means of regions made by quick dyf-style cuts (64 sampled points, 4 iterations per cut), one region per part
  strata   the same cuts stop at 8 regions; starting points are then picked at random inside each region, in proportion to its size
  even     random starts and a crowding penalty: a group's squared distance grows by L * (mean distance to own centre) * (size / mean size - 1), in every round, when all points
           are placed, and in repair. Near-ties (bridge points) go to the smaller group
  both     cuts and the penalty
Repair rounds 1 and 2 for every arm; also 3 for random. All arms are set to about the same number of groups as random at a target size of 64 (data seed 0). L is the best of
four on data seed 0, one value for both datasets.

Data: arXiv 622,409 x 384, filings 223,243 x 768. Data seeds 7, 8, 9 (fresh queries, 6,000 each), two k-means seeds: 6 builds. Build seconds on one thread. Search WORK at 95% recall is
counted as in the test above, not timed. EQUAL-TIME RATIO: an arm's work over what random gives for the same build time, on the straight lines through random with 1, 2 and 3
repair rounds (its own work and mean time per dataset; held flat outside).

RULES (before any judged run), with 2 repair rounds, on BOTH datasets
  Worth its build time:  an arm's equal-time ratio is at most 0.97 on average and below 1 in at least 5 of 6 builds. Judged for each of the four arms.
  Evenness is enough:    even's equal-time ratio is at most 0.01 above that of cuts.
Reported: the same with 1 repair round, 90% and 98% recall, spread of group sizes, and intervals over the 3 data seeds.
Also counted, no rule: when all of the data is cut into buckets of about 4, 8 and 16 points, how often does a whole bucket sit in one group (random, 3 repair rounds)?

Usage: ... tune NAME | build NAME (alone) | score NAME SEED | buckets NAME | show
"""

import json
import sys
import time

import kmeans_starting_centres_test_2026_12_28 as ks
import numpy as np

h, c, e = ks.h, ks.c, ks.e
OUT = c.HOME / ".cache/dyf_even_groups_same_build_time_2026_12_28"
STARTS, SEEDS, ROUNDS = ("random", "cuts", "strata", "even", "both"), [(d, k) for d in (7, 8, 9) for k in (0, 1)], 12
ARMS = [(s, r) for s in STARTS for r in (1, 2)] + [("random", 3)]


def quick_cuts(S, k, rng):
    return np.unique(c.fast_cuts(S, k, int(rng.integers(1 << 30)), 64, 4), return_inverse=True)[1]


def begin(S, parts, how, rng):
    if how in ("random", "even"):
        return S[rng.choice(len(S), parts, replace=False)].copy()
    if how in ("cuts", "both"):
        lab = quick_cuts(S, parts, rng)
        return h.update(S, lab, np.zeros((lab.max() + 1, S.shape[1]), np.float32))[0]
    order = rng.permutation(len(S))
    order = order[
        np.argsort(quick_cuts(S, min(8, parts), rng)[order], kind="stable")
    ]  # regions side by side, random inside
    edges = np.linspace(0, len(S), parts + 1).astype(int)
    return S[order[(edges[:-1] + rng.random(parts) * np.diff(edges)).astype(int)]].copy()  # one from each equal stretch


def place(X, C, extra):
    """Nearest centre, with extra added to each group's squared distance; also the mean squared distance to it (unit rows)."""
    half, lab, far = (C**2).sum(1) / 2 + extra / 2, np.empty(len(X), np.int64), 0.0
    for a in range(0, len(X), 4096):
        s = X[a : a + 4096] @ C.T - half
        j = lab[a : a + 4096] = s.argmax(1)
        far += float((1 - 2 * (s[np.arange(len(s)), j] + extra[j] / 2)).sum())
    return lab, far / len(X)


def crowd(size, far, L):
    return (L * far * (size / max(size.mean(), 1e-9) - 1)).astype(np.float32)


def split(X, target, seed, how, L):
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
        C = begin(S, parts, how, rng)
        extra = np.zeros(len(C), np.float32)
        for _ in range(ROUNDS):
            if L:
                near, far = place(S, C, extra)
                C, size = h.update(S, near, C)
                extra = crowd(size, far, L)
            else:
                C, _ = h.update(S, h.nearest(S, C), C)
        got = place(A, C, extra)[0] if L else h.nearest(A, C)
        pieces = [p for p in (idx[got == j] for j in range(len(C))) if len(p)]
        if len(pieces) == 1:
            lab[idx], made = made, made + 1
        else:
            todo.extend(pieces)
    return lab


def repair(X, lab, L, m=128):
    """h.repair, with the crowding penalty when L is set."""
    lab = np.unique(lab, return_inverse=True)[1]
    C, size = h.update(X, lab, np.zeros((lab.max() + 1, X.shape[1]), np.float32))
    if not L:
        return h.repair(X, lab, C, size)
    plain = (C**2).sum(1) / 2
    far = float(1 - (2 * plain * size).sum() / len(X))  # unit rows: mean squared distance to the own centre
    half, out, o = plain + crowd(size, far, L) / 2, lab.copy(), np.argsort(lab, kind="stable")
    start, m = np.concatenate([[0], np.cumsum(size)]), min(m, len(C))
    for a in range(0, len(C), 1024):
        close = np.argpartition(-(C[a : a + 1024] @ C.T - plain), m - 1, 1)[:, :m]
        for i, near in enumerate(close, a):
            near[0] = i if i not in near else near[0]
            p = o[start[i] : start[i + 1]]
            out[p] = near[(X[p] @ C[near].T - half[near]).argmax(1)]
    return out


def make(X, how, seed, target, L, rounds):
    """(labels, seconds so far) after each repair round."""
    L = L if how in ("even", "both") else 0
    t = time.perf_counter()
    lab, out = split(X, target, seed, how, L), []
    for _ in range(rounds):
        lab = repair(X, lab, L)
        out.append((lab, time.perf_counter() - t))
    return [(np.unique(lab, return_inverse=True)[1].astype(np.int32), s) for lab, s in out]


def warm(X):
    c.warm(X)
    for how in STARTS:
        make(X[:6000], how, 0, 64, 0.1, 1)
    want = h.split_hier(X[:50000], 64, 1)
    assert (split(X[:50000], 64, 1, "random", 0) == want).all()
    # with a penalty of almost nothing, placing and repair must give what the plain versions give, but for ties
    a, b = repair(X[:50000], want, 0), repair(X[:50000], want, 1e-9)
    assert (a == b).mean() > 0.999, (a == b).mean()


def fitted_target(X, how, L, want):
    size = 64.0
    for _ in range(4):
        lab = make(X, how, 9, size, L, 1)[0][0]
        got = int(lab.max()) + 1
        if abs(got / want - 1) < 0.01:
            break
        size *= got / want
    return size, lab, got


def tune(name):
    """Data seed 0 only: target sizes that give equal numbers of groups, and search work for four strengths of the penalty."""
    X, Q = e.load(name, 0)
    warm(X)
    ids = np.load(e.OUT / f"exact_{name}_seed0.npz")["ids"]
    lab = make(X, "random", 9, 64, 0, 1)[0][0]
    want, base = int(lab.max()) + 1, ks.work(X, Q, ids, lab, 9)["work 95%"]
    res = {"random": {"0": (64.0, 1.0)}}
    for how in STARTS[1:]:
        res[how] = {}
        for L in (0.05, 0.1, 0.2, 0.4) if how in ("even", "both") else (0,):
            size, lab, got = fitted_target(X, how, L, want)
            res[how][str(L)] = size, ks.work(X, Q, ids, lab, 9)["work 95%"] / base
            print(
                f"{name} {how} L={L}: target {size:.1f}, {got} groups (want {want}), sizes sd/mean {np.bincount(lab).std() / np.bincount(lab).mean():.2f}, work {res[how][str(L)][1]:.3f}",
                flush=True,
            )
    (OUT / f"tune_{name}.json").write_text(json.dumps(res))


def settings():
    """One L for both datasets: lowest mean work over the two datasets and the two arms that use it."""
    T = {n: json.loads((OUT / f"tune_{n}.json").read_text()) for n in ("arxiv", "filings")}
    L = min(T["arxiv"]["even"], key=lambda x: np.mean([T[n][a][x][1] for n in T for a in ("even", "both")]))
    return float(L), {n: {a: T[n][a][L if a in ("even", "both") else "0"][0] for a in STARTS} for n in T}


def build(name):
    L, target = settings()
    print(f"L = {L}, targets {target[name]}", flush=True)
    labels, seconds = {}, {}
    for d in sorted({d for d, _ in SEEDS}):
        X, _ = e.load(name, d)
        warm(X)
        for k in (0, 1):
            for a in np.random.default_rng(10 * d + k).permutation(len(STARTS)):
                how = STARTS[a]
                for r, (lab, s) in enumerate(make(X, how, k, target[name][how], L, 3 if how == "random" else 2), 1):
                    labels[f"{how} {r} | {d} {k}"], seconds[f"{how} {r} | {d} {k}"] = lab, s
                print(f"{name} {how} | {d} {k}: {s:.2f} s, {lab.max() + 1} groups", flush=True)
    np.savez(OUT / f"labels_{name}.npz", **labels)
    (OUT / f"seconds_{name}.json").write_text(json.dumps(seconds))


def score(name, d):
    X, Q = e.load(name, d)
    ids, labels, rows = np.load(e.OUT / f"exact_{name}_seed{d}.npz")["ids"], np.load(OUT / f"labels_{name}.npz"), {}
    for key in labels.files:
        if int(key.split("| ")[1].split()[0]) == d:
            lab, k = labels[key], int(key[-1])
            size = np.bincount(lab)
            rows[key] = ks.work(X, Q, ids, lab, k) | dict(
                spread=float(size.std() / size.mean()), read=float((size**2).sum() / size.sum())
            )
            print(name, key, {a: round(b, 4) for a, b in rows[key].items()}, flush=True)
    (OUT / f"score_{name}_{d}.json").write_text(json.dumps(rows))


def buckets(name):
    X, _ = e.load(name, 7)
    c.warm(X)
    lab = np.load(OUT / f"labels_{name}.npz")["random 3 | 7 0"]
    for b in (4, 8, 16):
        t = time.perf_counter()
        cut = np.unique(c.fast_cuts(X, len(X) // b, 0, 64, 4), return_inverse=True)[1]
        t = time.perf_counter() - t
        pair, n = np.unique(cut.astype(np.int64) * (lab.max() + 1) + lab, return_counts=True)
        top = np.zeros(cut.max() + 1, np.int64)
        np.maximum.at(top, pair // (lab.max() + 1), n)
        size = np.bincount(cut)
        print(
            f"{name}: buckets of about {b}: {(top == size).mean():.1%} sit wholly in one group; {top.sum() / size.sum():.1%} of points are with their bucket's main group; cutting took {t:.1f} s",
            flush=True,
        )


def show():
    L, _ = settings()
    print("penalty strength", L)
    ratio = {}
    for name in ("arxiv", "filings"):
        rows = {}
        for d in (7, 8, 9):
            rows |= json.loads((OUT / f"score_{name}_{d}.json").read_text())
        sec = json.loads((OUT / f"seconds_{name}.json").read_text())
        get = lambda a, what: np.array(  # noqa: E731
            [
                sec[f"{a[0]} {a[1]} | {d} {k}"] if what == "seconds" else rows[f"{a[0]} {a[1]} | {d} {k}"][what]  # noqa: B023
                for d, k in SEEDS
            ]
        )  # noqa: B023, E731
        clock = [get(("random", r), "seconds").mean() for r in (1, 2, 3)]
        print(f"\n{name}: random takes " + ", ".join(f"{x:.2f}" for x in clock) + " s with 1, 2, 3 repair rounds")
        for arm in ARMS:
            t, line = get(arm, "seconds").mean(), ""
            for goal in ("90%", "95%", "98%"):
                R = np.stack([get(("random", r), f"work {goal}") for r in (1, 2, 3)])
                v = get(arm, f"work {goal}") / np.array([np.interp(t, clock, R[:, i]) for i in range(len(SEEDS))])
                s = np.log(v).reshape(3, 2).mean(1)
                half = 4.303 * s.std(ddof=1) / 3**0.5
                line += f"  {goal}: {np.exp(s.mean()):.3f} [{np.exp(s.mean() - half):.2f}, {np.exp(s.mean() + half):.2f}] {(v < 1).sum()}/6"
                if goal == "95%":
                    ratio[name, arm] = v
            raw = (get(arm, "work 95%") / get(("random", 1), "work 95%")).mean()
            print(
                f"  {arm[0]:6s} repair {arm[1]}  {t:5.2f} s  work {raw:.3f} of today  equal-time ratio at{line}  spread {get(arm, 'spread').mean():.2f}  groups {get(arm, 'groups').mean():.0f}  misplaced {get(arm, 'misplaced').mean():.1%}"
            )
    for how in STARTS[1:]:
        v = [ratio[n, (how, 2)] for n in ("arxiv", "filings")]
        print(
            f"RULE {how} is worth its build time:",
            "PASS" if all(x.mean() <= 0.97 and (x < 1).sum() >= 5 for x in v) else "FAIL",
            [round(float(x.mean()), 3) for x in v],
            [int((x < 1).sum()) for x in v],
        )
    gap = [float(ratio[n, ("even", 2)].mean() - ratio[n, ("cuts", 2)].mean()) for n in ("arxiv", "filings")]
    print("RULE evenness is enough:", "PASS" if max(gap) <= 0.01 else "FAIL", np.round(gap, 3))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    began, what = time.time(), sys.argv[1]
    if what == "show":
        show()
    elif what == "score":
        score(sys.argv[2], int(sys.argv[3]))
    else:
        {"tune": tune, "build": build, "buckets": buckets}[what](sys.argv[2])
    print(f"{what}: {time.time() - began:.0f} s", flush=True)

"""Do better starting centres help hierarchical k-means: k-means++, or the middles of regions made by dyf-style cuts?

Every split in the recipe so far starts from randomly picked points of its sample (at most 256 per part) and runs 12 k-means rounds, once.
Starts, used at every split
  random  points picked at random
  kpp     k-means++: each next centre is a point picked with chance proportional to its squared distance from the nearest centre so far
  cuts    the sample is cut into as many regions as parts wanted (always the largest region, at the average along its main direction, the compiled version of
          compiled_sampled_cuts_hash_first_build_test_2026_12_28.py); the regions' means are the starting centres
Each with 12 and with 3 k-means rounds, then every point is placed, and one repair round follows as usual. Groups of about 64.

Data: arXiv 622,409 x 384 and sec10quant filings 223,243 x 768 indexed; 6,000 held-out queries per data seed (4, 5, 6), two k-means seeds each: 6 builds per arm.
Measured: build seconds (one thread, split + repair, arms in shuffled order); mean squared distance to the own centre; share of points nearer another centre; and search
WORK at 95% recall with two-level search: points read + centres and super-centres compared, at the best of 6 numbers of super-centres opened, straight lines between
numbers of groups read. Work is counted, not timed; settings are chosen on the same queries, alike for every arm.

Changed after a smoke test (filings, data seed 0, not judged) and before any judged run: cuts gave 21% fewer groups than random at the same target size, because its
pieces are more even, and group size alone changes search work. Each arm's target size is now set on data seed 0 (`calibrate`) so that all make about as many groups as random
with 12 rounds. "Misplaced" now asks whether the nearest centre is another group's, as earlier checks did; the first version tripped over rounding. Rules unchanged.
RULES (before any judged run), on BOTH datasets, average over the 6 builds, against random with 12 rounds
  A better start pays:  kpp or cuts with 12 rounds needs at least 3% less work, and less in at least 5 of 6 builds.
  A quicker build:      kpp or cuts with 3 rounds needs at most 1% more work and at most 85% of the build time, and random with 3 rounds does not do the same.

Usage: ... smoke | calibrate NAME | build NAME (alone) | score NAME | show
"""

import json
import sys
import time

import compiled_sampled_cuts_hash_first_build_test_2026_12_28 as c
import numpy as np
import read_more_groups_for_hard_queries_test_2026_12_28 as e

h, OUT = c.h, c.HOME / ".cache/dyf_kmeans_starting_centres_2026_12_28"
ARMS = [(s, r) for r in (12, 3) for s in ("random", "kpp", "cuts")]
OPENS, PS = (4, 8, 12, 16, 24, 32), np.array([8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 128, 192, 256])
SEEDS = [(d, k) for d in (4, 5, 6) for k in (0, 1)]


def begin(S, parts, how, rng):
    if how == "random":
        return S[rng.choice(len(S), parts, replace=False)].copy()
    if how == "cuts":
        lab = np.unique(c.fast_cuts(S, parts, int(rng.integers(1 << 30))), return_inverse=True)[1]
        return h.update(S, lab, np.zeros((lab.max() + 1, S.shape[1]), np.float32))[0]
    size, picked = (S * S).sum(1), [int(rng.integers(len(S)))]
    far = np.full(len(S), np.inf, np.float32)
    while len(picked) < parts:
        far = np.minimum(far, np.maximum(size + size[picked[-1]] - 2 * (S @ S[picked[-1]]), 0))
        total = np.cumsum(far, dtype=np.float64)
        picked.append(
            int(min(np.searchsorted(total, rng.random() * total[-1], side="right"), len(S) - 1))
            if total[-1] > 0
            else int(rng.integers(len(S)))
        )
    return S[picked].copy()


def split(X, target, seed, how, iters):
    """h.split_hier with a choice of start and number of rounds; ("random", 12) is the same build."""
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
        for _ in range(iters):
            C, _ = h.update(S, h.nearest(S, C), C)
        got = h.nearest(A, C)
        pieces = [p for p in (idx[got == j] for j in range(len(C))) if len(p)]
        if len(pieces) == 1:
            lab[idx], made = made, made + 1
        else:
            todo.extend(pieces)
    return lab


def warm(X):
    c.warm(X)
    for how, _ in ARMS[:3]:
        split(X[:6000], 64, 0, how, 1)


def calibrate(name):
    """Target size per arm that gives the same number of groups as random with 12 rounds at 64 (data seed 0, k-means seed 9)."""
    X, _ = e.load(name, 0)
    warm(X)
    made = lambda how, iters, target: len(np.unique(split(X, target, 9, how, iters)))  # noqa: E731
    want, target = made("random", 12, 64), {"random 12": 64.0}
    for how, iters in ARMS[1:]:
        size = 64.0
        for _ in range(3):
            got = made(how, iters, size)
            print(f"{name} {how} {iters}: target {size:.1f} gives {got} groups, want {want}", flush=True)
            if abs(got / want - 1) < 0.01:
                break
            size *= got / want
        target[f"{how} {iters}"] = size
    (OUT / f"targets_{name}.json").write_text(json.dumps(target))


def build(name, seeds=SEEDS, tag=""):
    labels, seconds, target = {}, {}, json.loads((OUT / f"targets_{name}.json").read_text())
    for d in sorted({d for d, _ in seeds}):
        X, _ = e.load(name, d)
        warm(X)
        assert (split(X[:50000], 64, 1, "random", 12) == h.split_hier(X[:50000], 64, 1)).all()
        for k in [k for dd, k in seeds if dd == d]:
            for a in np.random.default_rng(10 * d + k).permutation(len(ARMS)):
                how, iters = ARMS[a]
                key = f"{how} {iters} | {d} {k}"
                ((_, lab, seconds[key]),) = h.rounds(
                    X,
                    lambda: split(X, target[f"{how} {iters}"], k, how, iters),  # noqa: B023
                    {1: "x"},  # noqa: B023
                )  # noqa: B023
                labels[key] = np.unique(lab, return_inverse=True)[1].astype(np.int32)
                print(f"{name} {key}: {seconds[key]:.2f} s, {labels[key].max() + 1} groups", flush=True)
    np.savez(OUT / f"{tag}labels_{name}.npz", **labels)
    (OUT / f"{tag}seconds_{name}.json").write_text(json.dumps(seconds))


def work(X, Q, ids, lab, seed):
    """Counted work at 95% recall, fit, share of points nearer another centre."""
    g = h.Groups(X, lab, seed)
    own = 1 - 2 * np.einsum("ij,ij->i", X, g.C[lab]) + (g.C[lab] ** 2).sum(1)
    p = g.ranker("two", 2 * int(g.k**0.5))
    above = np.empty(g.k, np.int64)
    above[p.order] = np.repeat(np.arange(len(p.S)), np.diff(p.first))
    hits, cost = np.zeros((len(OPENS), len(PS))), np.zeros((len(OPENS), len(PS)))
    for a in range(0, len(Q), 1000):
        q, true = Q[a : a + 1000], lab[ids[a : a + 1000]]
        score = q @ (g.C / np.maximum(g.norm, 1e-9)[:, None]).T  # by cosine, as every earlier arm chose
        turn = np.argsort(np.argsort(p.shalf - q @ p.S.T, 1), 1)[:, above]
        for o, opened in enumerate(OPENS):
            seen = turn < opened
            s = np.where(seen, score, -np.inf)
            top = np.argpartition(-s, PS[-1] - 1, 1)[:, : PS[-1]]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), 1), 1)
            valid = np.isfinite(np.take_along_axis(s, top, 1))
            read = np.cumsum(g.size[top] * valid, 1)
            place = np.full((len(q), g.k), PS[-1] + 1, np.int32)
            np.put_along_axis(place, top, np.where(valid, np.arange(PS[-1]), PS[-1] + 1).astype(np.int32), 1)
            where = np.take_along_axis(place, true, 1)
            for x, P in enumerate(PS):
                hits[o, x] += (where < P).sum() / ids.size
                cost[o, x] += (read[:, P - 1] + seen.sum(1) + len(p.S)).sum() / len(Q)
    out = {}
    for goal in (0.90, 0.95, 0.98):
        found = [np.interp(goal, hits[o], cost[o]) for o in range(len(OPENS)) if hits[o, 0] <= goal <= hits[o, -1]]
        out[f"work {goal:.0%}"] = float(min(found)) if found else float("nan")
    return out | dict(
        fit=float(own.mean()),
        misplaced=float((h.nearest(X, g.C) != lab).mean()),
        groups=int(g.k),
        largest=int(g.size.max()),
    )


def score(name, tag=""):
    labels, rows, data = np.load(OUT / f"{tag}labels_{name}.npz"), {}, None
    for key in labels.files:
        d, k = map(int, key.split("| ")[1].split())
        if data != d:
            X, Q = e.load(name, d)
            ids, data = np.load(e.OUT / f"exact_{name}_seed{d}.npz")["ids"], d
        rows[key] = work(X, Q, ids, labels[key], k)
        print(name, key, {a: round(b, 4) for a, b in rows[key].items()}, flush=True)
    (OUT / f"{tag}score_{name}.json").write_text(json.dumps(rows))


def show(names=("arxiv", "filings"), seeds=SEEDS, tag=""):
    good = {(rule, s): [] for rule in ("pays", "quick") for s in ("random", "kpp", "cuts")}
    for name in names:
        rows, sec = (
            json.loads((OUT / f"{tag}score_{name}.json").read_text()),
            json.loads((OUT / f"{tag}seconds_{name}.json").read_text()),
        )
        get = lambda arm, what: np.array(  # noqa: E731
            [
                sec[f"{arm[0]} {arm[1]} | {d} {k}"] if what == "seconds" else rows[f"{arm[0]} {arm[1]} | {d} {k}"][what]  # noqa: B023
                for d, k in seeds
            ]
        )  # noqa: B023, E731
        base = ARMS[0]
        print(f"\n{name}: against random starts with 12 rounds, {len(seeds)} builds each")
        for arm in ARMS:
            r = {g: get(arm, f"work {g}") / get(base, f"work {g}") for g in ("90%", "95%", "98%")}
            t = get(arm, "seconds")
            print(
                f"  {arm[0]:6s} {arm[1]:2d} rounds  build {t.mean():5.2f} s ({(t / get(base, 'seconds')).mean():.2f}x)  work at 95% {r['95%'].mean():.3f} [{r['95%'].min():.3f} to {r['95%'].max():.3f}], less in {(r['95%'] < 1).sum()}/{len(seeds)}"
                f"  at 90% {r['90%'].mean():.3f}  98% {r['98%'].mean():.3f}  distance {(get(arm, 'fit') / get(base, 'fit')).mean():.4f}  misplaced {get(arm, 'misplaced').mean():.1%}  groups {get(arm, 'groups').mean():.0f}  largest {get(arm, 'largest').mean():.0f}"
            )
            if arm[1] == 12:
                good["pays", arm[0]].append(r["95%"].mean() <= 0.97 and (r["95%"] < 1).sum() >= 5)
            else:
                good["quick", arm[0]].append(r["95%"].mean() <= 1.01 and (t / get(base, "seconds")).mean() <= 0.85)
    full = len(names) == 2
    print(
        "RULE a better start pays:",
        "PASS" if full and any(all(good["pays", s]) for s in ("kpp", "cuts")) else "FAIL",
        {s: [bool(x) for x in good["pays", s]] for s in ("kpp", "cuts")},
    )
    quick = any(all(good["quick", s]) for s in ("kpp", "cuts")) and not all(good["quick", "random"])
    print(
        "RULE a quicker build:",
        "PASS" if full and quick else "FAIL",
        {s: [bool(x) for x in good["quick", s]] for s in ("random", "kpp", "cuts")},
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    began, what = time.time(), sys.argv[1]
    if what == "smoke":  # filings, data seed 0, not judged
        build("filings", [(0, 0)], "smoke_")
        score("filings", "smoke_")
        show(("filings",), [(0, 0)], "smoke_")
    elif what == "show":
        show()
    else:
        {"calibrate": calibrate, "build": build, "score": score}[what](sys.argv[2])
    print(f"{what}: {time.time() - began:.0f} s", flush=True)

"""Do bridge copies still pay when they are cheap to build and take half the storage, and every arm may use smaller groups?

copy_bridge_points_timing_test_2026_12_28.py passed with an exact k-means pass, 20% copies and a chooser that compares every point with every centre (52 s
on arXiv, against 4 s to build the groups). Its cold reader found, on one filings seed each, that a chooser looking at 128 centres, 10% copies, repair rounds in
place of the exact pass, and groups of about 32 all looked good. This tests them together, on fresh queries and seeds.

Arms: hierarchical k-means groups of about 32, 64 or 128 points, two-level search with matrix products, best P groups read
  before  one repair round
  rep3    three repair rounds, no copies: the rival that costs no storage
  copy10  rep3, and the 10% of points most torn between their own and the next group also stored in a second group (THE JUDGED RECIPE)
  copy20  the same with 20%
The chooser looks only at the 128 centres nearest the centre of the point's own group. The second group is, of the 16 nearest to the point, the one that is best on
distance plus the squared part of the offset that lies along the offset in the own group (SOAR, weight 1). Points read twice are dropped in the search, inside the time.

Data, queries and readings as in that test, with seeds 4, 5, 6 (new queries, new k-means) and sizes 32, 64, 128.
Changed after a smoke test (filings, seed 0, not judged) and before any judged run. There copy10 was .97x of before at 95% but 1.11x at 90% and 1.08x at 98%: each arm
got 10 settings, chosen by one noisy timing from a coarse grid, and copy10's lay badly near 95%. Now settings are chosen by counted work on the 1,000 tuning queries (points read
+ centres and super-centres compared; the last cold reader found centres and points cost the same and this kind of model right to about 2%), from a finer grid of
super-centres opened, and up to 16 per arm are timed, 3 repeats. The rules did not change.
A speedup is the geometric mean over 3 seeds x 2 readings; the interval treats the three seeds as the sample (t, 2 degrees of freedom).
RULES (before any judged run), on BOTH datasets, at 95% recall
  The recipe pays:   copy10 over before at least 1.10x on average, ahead in all three seeds.
  Copies pay:        copy10 over rep3   at least 1.05x on average, ahead in all three seeds.
  Cheap to build:    all build steps of copy10 take at most 3x those of before, at sizes 32 and 64, averaged over seeds (one thread, writing vectors left out).
Reported: 90% and 98%, copy20 over copy10, rep3 over before, intervals, sizes picked.

Usage: ... smoke | choose NAME SEED (may run beside others) | run NAME SEED (alone) | show          (exact neighbours: read_more_groups_for_hard_queries_test_2026_12_28.py `exact NAME SEED`)
"""

import json
import sys
import time

import copy_bridge_points_timing_test_2026_12_28 as cb
import numpy as np

h = cb.h
OUT = cb.two.c.HOME / ".cache/dyf_cheaper_bridge_copies_2026_12_28"
cb.ARMS = ARMS = ("before", "rep3", "copy10", "copy20")
PS, SIZES = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256), (32, 64, 128)
OPENS, REPEATS = (4, 8, 12, 16, 24, 32, 48, 64), 3
PAIRS = {
    "copy10 over before": ("before", "copy10"),
    "copy10 over rep3": ("rep3", "copy10"),
    "rep3 over before": ("before", "rep3"),
    "copy20 over copy10": ("copy10", "copy20"),
}


def choose(X, g, lab, m=128, keep=16):
    """For every point: how torn it is (distance to the next centre minus distance to its own, squared) and the group for its copy."""
    C, m = g.C, min(m, g.k)
    half, o = (C**2).sum(1) / 2, np.argsort(lab, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(lab, minlength=g.k))])
    torn, second = np.empty(len(X), np.float32), np.empty(len(X), np.int64)
    for a in range(0, g.k, 1024):
        S = half - C[a : a + 1024] @ C.T
        S[np.arange(len(S)), np.arange(a, a + len(S))] = np.inf  # never its own group
        for i, near in enumerate(np.argpartition(S, m - 1, 1)[:, : m - 1], a):
            p = o[start[i] : start[i + 1]]
            x, N = X[p], C[near]
            d = 1 - 2 * (x @ N.T - half[near])
            j = np.argpartition(d, keep - 1, 1)[:, :keep]
            r = np.arange(len(p))[:, None]
            f = x - C[i]
            own = (f * f).sum(1)
            f /= np.maximum(np.sqrt(own), 1e-9)[:, None]
            along = (f * x).sum(1)[:, None] - f @ N.T
            torn[p] = d.min(1) - own
            second[p] = near[j[r[:, 0], (d[r, j] + along[r, j] ** 2).argmin(1)]]
    return torn, second


def stores(X, size, seed):
    made, s = {}, {}
    for name, lab, seconds in h.rounds(X, lambda: h.split_hier(X, size, seed), {1: "before", 3: "rep3"}):
        lab = np.unique(lab, return_inverse=True)[1]
        g = h.Groups(X, lab, seed)
        s[name], made[name] = seconds, cb.Store(X, g, lab)
    t = time.perf_counter()
    torn, second = choose(X, g, lab)
    order = np.argsort(torn)
    s["choose copies"] = time.perf_counter() - t
    assert (second != lab).all()
    s["share nearer another centre"] = float((torn < 0).mean())
    for name, part in (("copy10", 10), ("copy20", 5)):
        who = order[: len(X) // part]
        made[name] = cb.Store(X, g, lab, who, second[who])
    return made, s


def load(name, seed):
    X, Q = cb.e.load(name, seed)
    cb.two.c.warm(X)
    return X, Q, np.load(cb.e.OUT / f"exact_{name}_seed{seed}.npz")["val"]


def build(X, Q, val, size, seed):
    made, s = stores(X, size, seed)
    for a, st in made.items():
        st.tune(Q[cb.TUNE], val[cb.TUNE, 9])
        cb.check(st, Q[cb.TUNE][:100], val[cb.TUNE][:100])
        s[f"{a} ranked by"], s[f"{a} rows"] = st.how, len(st.ids)
    return made, s


def choose_settings(name, seed, sizes=SIZES, tag="time"):
    """No timing here: work is counted, so this may run beside other jobs."""
    began = time.time()
    X, Q, val = load(name, seed)
    q, rows = Q[cb.TUNE], {a: [] for a in ARMS}
    for size in sizes:
        for a, st in build(X, Q, val, size, seed)[0].items():
            near = np.argsort(st.p.shalf - q @ st.p.S.T, 1)
            under = np.cumsum(np.diff(st.p.first)[near], 1).mean(0)  # centres compared, by super-centres opened
            for o in OPENS:
                for P in PS:
                    if o < st.z:
                        out, _, points = st.search(q, P, o)
                        rows[a].append(
                            (
                                float(st.hits(out, q, val[cb.TUNE, 9]).mean() / 10),
                                float(points + under[o - 1] + st.z),
                                (size, dict(P=P, opened=o)),
                            )
                        )
        print(f"{name} s{seed} size {size} counted at {time.time() - began:.0f} s", flush=True)
    picks = [(a, *p) for a in ARMS for p in cb.two.c.frontier(rows[a], lo=0.86, hi=0.992, most=16)]
    (OUT / f"settings_{tag}_{name}_seed{seed}.json").write_text(json.dumps(dict(picks=picks, rows=rows)))


def run(name, seed, sizes=SIZES, tag="time"):
    began = time.time()
    X, Q, val = load(name, seed)
    picks = json.loads((OUT / f"settings_{tag}_{name}_seed{seed}.json").read_text())["picks"]
    made, built = {}, {}
    for size in sizes:
        arms, built[size] = build(X, Q, val, size, seed)
        made |= {(a, size): st for a, st in arms.items()}
    q, tenth = Q[cb.TEST], val[cb.TEST, 9]
    ms, read, hits = np.zeros((REPEATS, len(picks))), np.zeros(len(picks)), np.zeros((len(picks), len(q)), np.int8)
    for r in range(REPEATS):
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
    print(f"{name} s{seed}: {len(picks)} settings timed, done in {time.time() - began:.0f} s", flush=True)


def same_as_full_chooser():
    """With every centre allowed, the chooser must match the full comparison used before (filings, seed 0)."""
    X, _ = cb.e.load("filings", 0)
    X = X[:20000]
    cb.two.c.warm(X)
    ((_, lab, _),) = h.rounds(X, lambda: h.split_hier(X, 64, 0), {1: "x"})
    lab = np.unique(lab, return_inverse=True)[1]
    g = h.Groups(X, lab, 0)
    own, gap2, _, soar = cb.w.second_groups(X, g, lab)
    torn, second = choose(X, g, lab, m=g.k)
    print(
        "largest difference in gap",
        float(np.abs(torn - (gap2 - own)).max()),
        "same second group",
        float((second == soar).mean()),
    )
    assert np.abs(torn - (gap2 - own)).max() < 1e-4 and (second == soar).mean() > 0.999
    torn, second = choose(X, g, lab)
    print("with 128 centres: same second group", float((second == soar).mean()))


def show(tag="time"):
    good = {k: [] for k in ("pays", "copies", "build")}
    for name in ("arxiv", "filings"):
        R = [np.load(p) for p in sorted(OUT.glob(f"{tag}_{name}_seed*.npz"))]
        if not R:
            continue
        built = [json.loads(str(r["built"])) for r in R]
        picks = [json.loads(str(r["picks"])) for r in R]
        print(f"\n{name}, {len(R)} seeds")
        for size in built[0]:
            b = {
                k: np.mean([x[size][k] for x in built])
                for k in ("before", "rep3", "choose copies", "share nearer another centre")
            }
            ratio = (b["rep3"] + b["choose copies"]) / b["before"]
            print(
                f"  groups of {size}: before {b['before']:.1f} s, rep3 {b['rep3']:.1f} s, choosing {b['choose copies']:.1f} s, copy10 build {ratio:.2f}x before; {b['share nearer another centre']:.1%} of points nearer another centre"
            )
            if size in ("32", "64"):
                good["build"].append(ratio <= 3)
        for goal in cb.GOALS:
            v = [
                cb.at_goal(np.array([p[0] for p in ps]), np.median(r["ms"], 0), r["hits"].mean(1) / 10, goal)
                for r, ps in zip(R, picks)
            ]
            print(
                f"  {goal:.0%} recall, ms: "
                + "  ".join(f"{a} " + "/".join(f"{x[a].mean():.4f}" for x in v) for a in ARMS)
            )
            for label, (old, new) in PAIRS.items():
                each = np.log([x[old] / x[new] for x in v])
                s = each.mean(1)
                half = 4.303 * s.std(ddof=1) / 3**0.5 if len(s) == 3 else np.nan
                print(
                    f"    {label:19s} {np.exp(s.mean()):.3f}x  seeds as sample [{np.exp(s.mean() - half):.2f}, {np.exp(s.mean() + half):.2f}]  by seed "
                    + " ".join(f"{x:.2f}" for x in np.exp(s))
                    + f"  readings {np.exp(each.min()):.2f} to {np.exp(each.max()):.2f}"
                )
                if goal == 0.95 and new == "copy10":
                    rule, bar = ("pays", 1.10) if old == "before" else ("copies", 1.05)
                    good[rule].append(len(s) == 3 and np.exp(s.mean()) >= bar and s.min() > 0)
        near = [
            (p[0], p[1]) for r, ps in zip(R, picks) for p, hit in zip(ps, r["hits"].mean(1) / 10) if 0.93 <= hit <= 0.97
        ]
        print(
            "  sizes of the settings timed at 93 to 97% recall: "
            + "; ".join(f"{a} " + ", ".join(f"{z}: {near.count((a, z))}" for z in SIZES) for a in ARMS)
        )
    for rule, text, n in (("pays", "the recipe pays", 2), ("copies", "copies pay", 2), ("build", "cheap to build", 4)):
        print(
            f"RULE {text}:",
            "PASS" if len(good[rule]) == n and all(good[rule]) else "FAIL",
            [bool(x) for x in good[rule]],
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "smoke":
        same_as_full_chooser()
        choose_settings("filings", 0, sizes=(64,), tag="smoke")
        run("filings", 0, sizes=(64,), tag="smoke")
        show("smoke")
    elif sys.argv[1] == "show":
        show()
    else:
        {"choose": choose_settings, "run": run}[sys.argv[1]](sys.argv[2], int(sys.argv[3]))

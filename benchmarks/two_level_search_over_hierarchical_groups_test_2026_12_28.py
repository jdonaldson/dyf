"""Does a two-level lookup make search faster over the same hierarchical k-means groups?

A lead from hierarchical_kmeans_and_hash_scaling_test_2026_12_27.py: hierarchical groups with two-level centres searched 1.19x and
1.38x faster than FLAT k-means with every centre ranked, on arXiv, with no rule set. That mixed two changes. Here the groups are the
same for both arms (hierarchical k-means, one repair round) and only the lookup differs.
  plain  compare the query with every group centre, read the best P groups
  two    compare it with about sqrt(k) or 2 sqrt(k) super-centres (k-means over the centres), then only with the centres under the
         nearest few, read the best P groups
Both choose among groups of about 64, 128, 256, 512 and 1,024 points. plain gets a finer grid of P, as two has more settings to try.
Settings are picked on 200 tuning queries (time/recall frontier, at most 9), then timed on 600 others, interleaved, median of 7, and read
at equal test recall. One thread, one query at a time.

Data: arXiv 627,409 x 384 and sec10quant filings 228,243 x 768 are judged; 199,000 Wikipedia passages x 1,024 are reported. Seeds 6 and 7.
RULE (before any run): two is at least 1.2x faster than plain at 95% recall on both judged datasets and both seeds.
Reported: 90% and 98%, the chosen settings, and the time to build the super-centres.

Usage: ... run arxiv|filings|wiki SEED | show
"""

import json
import sys
import time

import compiled_sampled_cuts_hash_first_build_test_2026_12_28 as c
import numpy as np

h, OUT = c.h, c.HOME / ".cache/dyf_two_level_search_2026_12_28"
SIZES, GOALS = (64, 128, 256, 512, 1024), (0.90, 0.95, 0.98)
FINE = sorted({int(round(2 ** (x / 4))) for x in range(33)})  # 1 to 256
COARSE = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]


def load(name):
    if name == "arxiv":
        return c.load("all")
    if name == "filings":
        import small_node_pca_at_real_caller_settings_test_2026_12_28 as t

        X, Q = t.load("filings")
    else:
        X = np.load(c.HOME / "Projects/dyf-core/docs/wiki_embeddings.npy").astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        q = np.zeros(len(X), bool)
        q[np.random.default_rng(1).choice(len(X), 1000, replace=False)] = True
        X, Q = np.ascontiguousarray(X[~q]), X[q]
    return (
        Q,
        X,
        np.concatenate([-np.sort(np.partition(-(Q[a : a + 100] @ X.T), 9, 1)[:, :10], 1) for a in range(0, 1000, 100)]),
    )


def run(name, seed):
    began = time.time()
    Q, X, exact = load(name)
    c.warm(X)
    pick = np.random.default_rng(seed).permutation(1000)
    tune, test = pick[:200], pick[400:]
    G, rows, extra = {}, {"plain": [], "two": []}, {}
    for size in SIZES:
        ((_, lab, s),) = h.rounds(X, lambda: h.split_hier(X, size, seed), {1: "hier1"})  # noqa: B023
        g = G[size] = h.Groups(X, lab, seed)
        g.check(Q[:50], exact[:50])
        score = {}
        for how in ("dot", "cosine", "l2"):
            g.scale(how)
            score[how] = np.mean([g.found(g.search(Q[tune], P)[0], Q[tune], exact[tune, 9]) for P in (2, 8, 32)])
        g.scale(max(score, key=lambda w: score[w]))
        t = time.perf_counter()
        supers = [max(2, int(g.k**0.5 * f)) for f in (1, 2)]
        for z in supers:
            g.ranker("two", z)
        extra[size] = dict(build=s, k=g.k, supers=supers, super_seconds=time.perf_counter() - t)
        grid = [("plain", dict(P=P)) for P in FINE if P <= g.k]  # noqa: SIM300
        grid += [
            ("two", dict(P=P, rank="two", size=z, opened=o))
            for P in COARSE
            if P <= g.k  # noqa: SIM300
            for z in supers
            for o in h.OPEN
            if o <= z and P <= o * g.k / z  # noqa: SIM300
        ]
        for arm, kw in grid:
            out, ms = g.search(Q[tune], **kw)
            rows[arm].append((g.found(out, Q[tune], exact[tune, 9]), ms, (size, kw)))
    picks = [(a, *p) for a in rows for p in c.frontier(rows[a], most=9)]
    ms, rec = np.zeros((7, len(picks))), np.zeros(len(picks))
    for r in range(7):
        for x in np.random.default_rng(r).permutation(len(picks)):
            _, size, kw = picks[x]
            out, ms[r, x] = G[size].search(Q[test], **kw)
            if r == 0:
                rec[x] = G[size].found(out, Q[test], exact[test, 9])
    res = [
        dict(arm=a, key=t, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]))
        for x, (a, t, kw) in enumerate(picks)
    ]
    (OUT / f"{name}_seed{seed}.json").write_text(
        json.dumps(dict(n=len(X), groups=extra, tried={a: len(v) for a, v in rows.items()}, res=res))
    )
    line = "  ".join(
        f"{g:.0%}: {c.read(res, 'plain', g)[0]:.3f} > {c.read(res, 'two', g)[0]:.3f} ms ({c.read(res, 'plain', g)[0] / c.read(res, 'two', g)[0]:.2f}x)"
        for g in GOALS
    )
    print(
        f"{name} s{seed} {line}\n   near 95%: plain {c.read(res, 'plain', 0.95)[1]}  two {c.read(res, 'two', 0.95)[1]}   [{time.time() - began:.0f} s]",
        flush=True,
    )


def show():
    judged = []
    for p in sorted(OUT.glob("*_seed*.json")):
        r = json.loads(p.read_text())
        x = {g: c.read(r["res"], "plain", g)[0] / c.read(r["res"], "two", g)[0] for g in GOALS}
        if not p.stem.startswith("wiki"):
            judged.append(x[0.95])
        print(
            f"{p.stem:15s} two over plain "
            + "  ".join(f"{g:.0%}: {v:.2f}x" for g, v in x.items())
            + "  super-centres "
            + ", ".join(f"{s}: {v['k']} groups {v['super_seconds']:.2f} s" for s, v in r["groups"].items())
        )
    print(
        "RULE two-level search pays:",
        "PASS" if len(judged) == 4 and min(judged) >= 1.2 else "FAIL",
        np.round(judged, 2),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    show() if sys.argv[1] == "show" else run(sys.argv[2], int(sys.argv[3]))

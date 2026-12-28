"""Two questions from Justin: do hashes help split up k-means, and do the shapes k-means finds make a better hash?

Both concern the TOP split: dividing all points into R regions, planned on at most 32,768 sampled points.
  kmeans    hierarchical k-means' own first split: 12 passes on 256 sampled points per region, points go to the nearest centre
  pca       cuts along each node's main direction, at the average of all points in the node (all cuts project in one product)
  random    cuts along random directions (control)
  Informed by k-means: first 1,024 centres (at most a 16th of the sample), 3 passes on the same sample, cost included. Then
  centres   main direction of the centres in the node, weighted by size: the spread between groups, without that inside them
  bisect    centres of the node split in two by 2-means (weighted, 8 passes); cut along the line joining the two means
  whiten    main direction after shrinking directions along which points spread INSIDE groups (within-group covariance plus a
            10% ridge), so cuts prefer directions that separate groups over ones that slice them
All cuts are balanced at the average, whatever chose the direction.

PART 1, better hash (`hash DATASET...`): the 8 search sets, R = the power of two nearest n / 2,048, 3 seeds. For 1,000 held-out
queries: share of the true 10 nearest points that lie in the query's own region. k-means regions are uneven, so the size a query
lands in is reported beside it.
  RULE k-means makes a better hash: an informed cut keeps at least .02 more than pca on at least 6 of 8 sets (seeds averaged) and
  is worse on none by more than .01. The informed cut with the highest mean is carried into part 2, whatever the verdict.

PART 2, splitting k-means (`build arxiv|filings SEED`): arXiv 627,409 x 384 and sec10quant filings 228,243 x 768, R = 128. Each top split is
followed by the same sampled k-means inside every region down to about 256 points per group and one repair round. Arms: hier1 (top =
kmeans), then pca, the carried cut, and random. Search ranks all centres; equal test recall as in the earlier tests. One thread.
  RULE hashing helps split k-means: a hash top builds at least 10% faster than hier1 AND searches within 5% of it at 95% recall, on
  both datasets and both seeds (4 and 5).

Rules written before any run of this file; only the time of hierarchical k-means' first split was to be looked at first (`first`).

Usage: ... first | check | hash DATASET... | build NAME SEED CARRIED | show
"""

import json
import sys
import time

import compiled_sampled_cuts_hash_first_build_test_2026_12_28 as c
import numpy as np
import one_bit_centred_default_test_2026_12_27 as one

h, OUT = c.h, c.HOME / ".cache/dyf_kmeans_informed_cuts_2026_12_28"
CUTS = ["pca", "random", "centres", "bisect", "whiten"]
INFORMED = CUTS[2:]


def top_direction(A, rng, w=None, iters=16):
    """Main direction of the rows of A (weights w) by power iteration."""
    w = np.ones(len(A), np.float32) if w is None else w.astype(np.float32)
    R = (A - (w @ A) / w.sum()) * np.sqrt(w)[:, None]
    v = rng.standard_normal(A.shape[1]).astype(np.float32)
    for _ in range(iters):
        v = (R @ v) @ R
        v /= max(float(np.linalg.norm(v)), 1e-20)
    return v


def two_means(C, w, rng):
    a, b = C[rng.choice(len(C), 2, replace=False, p=w / w.sum())]
    for _ in range(8):
        s = C @ (a - b) > (a @ a - b @ b) / 2
        if s.all() or not s.any():
            return top_direction(C, rng, w)
        a, b = (w[s] @ C[s]) / w[s].sum(), (w[~s] @ C[~s]) / w[~s].sum()
    d = a - b
    return (d / max(float(np.linalg.norm(d)), 1e-20)).astype(np.float32)


def plan(S, kind, levels, rng):
    """Directions of a full binary tree, breadth first, chosen on the sample S."""
    C = w = T = None
    if kind in INFORMED:
        C = S[rng.choice(len(S), min(1024, len(S) // 16), replace=False)].copy()
        for _ in range(3):
            lab = h.nearest(S, C)
            C, w = h.update(S, lab, C)
        C, w = C[w > 0], w[w > 0].astype(np.float32)
        if kind == "whiten":
            lab = h.nearest(S, C)
            D = S - C[lab]
            cov = D.T @ D / len(S)
            cov[np.diag_indices_from(cov)] += 0.1 * np.trace(cov) / len(cov)
            e, U = np.linalg.eigh(cov.astype(np.float64))
            T = (U * e**-0.5 @ U.T).astype(np.float32)
            Z = S @ T
    W, pts, cen = (
        np.zeros((2**levels - 1, S.shape[1]), np.float32),
        [np.arange(len(S))],
        [None if C is None else np.arange(len(C))],
    )
    for node in range(len(W)):
        i, j = pts[node], cen[node]
        if len(i) < 2:
            pts, cen = [*pts, i, i[:0]], [*cen, j, j]
            continue
        few = i if len(i) <= 1024 else rng.choice(i, 1024, replace=False)
        if kind == "random":
            v = rng.standard_normal(S.shape[1]).astype(np.float32)
        elif kind == "whiten":
            v = T @ top_direction(Z[few], rng)
        elif kind == "pca" or len(j) < 3:
            v = top_direction(S[few], rng)
        else:
            v = top_direction(C[j], rng, w[j]) if kind == "centres" else two_means(C[j], w[j], rng)
        W[node] = v / max(float(np.linalg.norm(v)), 1e-20)
        p = S[i] @ W[node]
        t = p.mean()
        pts += [i[p <= t], i[p > t]]
        if j is None:
            cen += [None, None]
        else:
            q = C[j] @ W[node]
            cen += [j[q <= t], j[q > t]]
    return W


def route(X, W, levels, cut=None):
    """Region of every point; cut None places each cut at the average of the points that reach it."""
    P, at, made = X @ W.T, np.zeros(len(X), np.int64), np.zeros(len(W))
    for _ in range(levels):
        p = P[np.arange(len(X)), at]
        if cut is None:
            size = np.bincount(at, minlength=len(W))
            made += np.bincount(at, p, len(W)) / np.maximum(size, 1)
        at = 2 * at + 1 + (p > (made if cut is None else cut)[at])
    return at - len(W), made if cut is None else cut


def split_top(X, kind, R, seed):
    """Labels of all points, and a function that places new ones."""
    rng = np.random.default_rng(seed)
    if kind == "kmeans":
        S = X if len(X) <= 256 * R else X[rng.choice(len(X), 256 * R, replace=False)]
        C = S[rng.choice(len(S), R, replace=False)].copy()
        for _ in range(12):
            C, _ = h.update(S, h.nearest(S, C), C)
        return h.nearest(X, C), lambda Q: h.nearest(Q, C)
    levels = int(np.log2(R))
    S = X[np.sort(rng.choice(len(X), min(len(X), 32768), replace=False))]
    W = plan(S, kind, levels, rng)
    lab, cut = route(X, W, levels)
    return lab, lambda Q: route(Q, W, levels, cut)[0]


def inside(X, kind, seed, R=128):
    """Top split, then sampled k-means inside each region."""
    lab, _ = split_top(X, kind, R, seed)
    order, size, out, made, a = (
        np.argsort(lab, kind="stable"),
        np.bincount(lab, minlength=R),
        np.empty(len(X), np.int64),
        0,
        0,
    )
    for r, s in enumerate(size):
        if s:
            i = order[a : a + s]
            got = h.split_hier(X[i], 256, seed * 1000 + r)
            out[i] = got + made
            made += got.max() + 1
            a += s
    return out


def big(name):
    if name == "arxiv":
        return c.load("all")
    import small_node_pca_at_real_caller_settings_test_2026_12_28 as t

    X, Q = t.load("filings")
    exact = np.concatenate(
        [-np.sort(np.partition(-(Q[a : a + 100] @ X.T), 9, 1)[:, :10], 1) for a in range(0, 1000, 100)]
    )
    return Q, X, exact


def first():
    for name in ("arxiv", "filings"):
        _, X, _ = big(name)
        c.warm(X)
        t = []
        for f in (lambda: split_top(X, "kmeans", 128, 0), lambda: h.split_hier(X, 256, 0)):  # noqa: B023
            s = []
            for _ in range(3):
                a = time.perf_counter()
                f()
                s.append(time.perf_counter() - a)
            t.append(np.median(s))
        print(
            f"{name} {X.shape}: first split {t[0]:.2f} s of {t[1]:.2f} s for the whole split before repair", flush=True
        )


def check():
    """Every point is placed once, cuts are balanced, and placing the points again gives the same regions. No recall."""
    X = one.load("clinc150")[0]
    c.warm(X)
    for kind in ["kmeans", *CUTS]:
        lab, place = split_top(X, kind, 8, 9)
        print(kind, "sizes", np.bincount(lab, minlength=8), "placed again the same", (place(X) == lab).mean())


def hash_test(name):
    X, Q, _ = one.load(name)
    c.warm(X)
    R = 2 ** max(2, round(np.log2(len(X) / 2048)))
    val = np.concatenate([Q[a : a + 100] @ X.T for a in range(0, len(Q), 100)])
    near = np.argpartition(-val, 10, 1)[:, :10]
    res = {"n": len(X), "R": R}
    for kind in ["kmeans", *CUTS]:
        keep, land, sec = [], [], []
        for seed in range(3):
            t = time.perf_counter()
            lab, place = split_top(X, kind, R, seed)
            sec.append(time.perf_counter() - t)
            at = place(Q)
            keep.append(float((lab[near] == at[:, None]).mean()))
            land.append(float(np.bincount(lab, minlength=R)[at].mean() / len(X)))
        res[kind] = dict(keep=keep, land=land, seconds=sec)
        print(
            f"{name:13s} R {R:3d} {kind:8s} kept {np.mean(keep):.3f} {np.round(keep, 3)}  share of data in the query's region {np.mean(land):.4f}  {np.median(sec):.2f} s",
            flush=True,
        )
    (OUT / f"hash_{name}.json").write_text(json.dumps(res))


def build(name, seed, carried):
    Q, X, exact = big(name)
    c.warm(X)
    arms, tune, test = ["hier1", "pca", carried, "random"], slice(0, 200), slice(400, 1000)
    secs, made = {a: [] for a in arms}, {}
    for r in range(3):
        for a in np.random.default_rng(r).permutation(arms):
            start = (lambda: h.split_hier(X, 256, seed)) if a == "hier1" else (lambda: inside(X, a, seed))  # noqa: B023
            for _, lab, s in h.rounds(X, start, {1: a}):
                secs[a].append(s)
                made[a] = lab
    picks, G = [], {}
    for a in arms:
        g = G[a] = h.Groups(X, made.pop(a), seed)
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
        picks += [(a, *p) for p in c.frontier(rows, most=9)]
    ms, rec = np.zeros((5, len(picks))), np.zeros(len(picks))
    for r in range(5):
        for x in np.random.default_rng(r).permutation(len(picks)):
            a, _, kw = picks[x]
            out, ms[r, x] = G[a].search(Q[test], **kw)
            if r == 0:
                rec[x] = G[a].found(out, Q[test], exact[test, 9])
    res = [
        dict(arm=a, key=t, kw=kw, ms=float(np.median(ms[:, x])), recall=float(rec[x]))
        for x, (a, t, kw) in enumerate(picks)
    ]
    built = {a: dict(seconds=secs[a], k=G[a].k, biggest=int(G[a].size.max())) for a in arms}
    (OUT / f"build_{name}_seed{seed}.json").write_text(json.dumps(dict(arms=arms, built=built, res=res)))
    for a in arms:
        t = {g: c.read(res, a, g)[0] / c.read(res, "hier1", g)[0] for g in (0.90, 0.95, 0.98)}
        b = np.median(secs[a])
        print(
            f"{name} s{seed} {a:8s} build {b:.2f} s ({b / np.median(secs['hier1']):.2f})  {G[a].k} groups, largest {G[a].size.max()}  search over hier1 "
            + "  ".join(f"{g:.0%}: {v:.3f}" for g, v in t.items()),
            flush=True,
        )


def show():
    R = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(OUT.glob("hash_*.json"))}
    m = {k: {n: np.mean(r[k]["keep"]) for n, r in R.items()} for k in ["kmeans", *CUTS]}
    print("share of true neighbours in the query's own region")
    for n, r in R.items():
        print(
            f"  {n:13s} R {r['R']:3d}  "
            + "  ".join(f"{k} {m[k][n]:.3f}" for k in m)
            + f"  | k-means region holds {np.mean(r['kmeans']['land']) * r['R']:.2f}x an even share"
        )
    for k in m:
        d = np.array([m[k][n] - m["pca"][n] for n in R])
        ok = (d >= 0.02).sum() >= 6 and d.min() >= -0.01
        print(
            f"  {k:8s} mean {np.mean(list(m[k].values())):.3f}; over pca: mean {d.mean():+.3f}, worst {d.min():+.3f}, at least .02 better on {(d >= 0.02).sum()}/8"
            + (f"  {'PASS' if ok else 'FAIL'}" if k in INFORMED else "")
        )
    B = {p.stem[6:]: json.loads(p.read_text()) for p in sorted(OUT.glob("build_*.json"))}
    if B:
        ratio = {}
        for n, r in B.items():
            for a in r["arms"][1:]:
                b = np.median(r["built"][a]["seconds"]) / np.median(r["built"]["hier1"]["seconds"])
                s = {g: c.read(r["res"], a, g)[0] / c.read(r["res"], "hier1", g)[0] for g in (0.90, 0.95, 0.98)}
                ratio.setdefault(a, []).append((b, s[0.95]))
                print(
                    f"  {n:15s} {a:8s} build {b:.2f} of hier1's, search "
                    + "  ".join(f"{g:.0%}: {v:.3f}" for g, v in s.items())
                )
        for a, v in ratio.items():
            print(
                f"RULE hashing helps split k-means, {a}: {'PASS' if len(v) == 4 and all(b <= 0.9 and s <= 1.05 for b, s in v) else 'FAIL'}"
            )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "hash":
        for n in a[1:]:
            hash_test(n)
    elif a[0] == "build":
        build(a[1], int(a[2]), a[3])
    else:
        dict(first=first, check=check, show=show)[a[0]]()

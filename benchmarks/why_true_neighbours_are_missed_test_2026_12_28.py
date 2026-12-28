"""What do the true neighbours that group search misses have in common, and is it detectable from what dyf knows? (Justin's question)

6,000 points are held out as queries (arXiv 627,409 x 384; sec10quant filings 228,243 x 768) and hierarchical k-means groups of about 64
points (one repair round) are built on the rest. Two-level search is set, on 1,000 of the queries, to the cheapest setting that finds
95% of the true 10 nearest. Every (query, true neighbour) pair of the other 5,000 is then a hit or a miss.

STEP 1, kinds of miss
  hidden   its group ranks well enough to be read, but sits under a super-centre that was not opened
  edge     otherwise, and the group whose centre is next nearest to the point WAS read: a copy there would have found it
  other    neither

STEP 2, can misses be predicted? Gradient-boosted trees fitted on 2,500 queries, tested on the other 2,500, leaving out test pairs
whose point was seen in fitting. AUC, with a bootstrap over queries. Signals known when the index is built:
  gap      distance to the second-nearest centre against the own centre (the plain "bridge" measure and the baseline)
  group    spread and size of the group
  local    distance to the own centre, mean similarity to the 10 nearest points of the own group (density)
  tree     smallest distance to any cut on the point's path down a dyf tree (3 bits, leaves of about 64), and the depth
Known when the query arrives:
  query    entropy of the softmax over the 64 best centre scores, best score, best minus 10th, and distance of the last group read
  RULE dyf's signals add something: gap + group + local + tree beats gap alone by at least .02 AUC on both sets, bootstrap 95%
  interval above 0.

STEP 3, does copying pay? The riskiest 20% of points get a second copy in another group. The rival spends the same extra scanning on
reading more groups. Share of the original misses recovered on the 2,500 test queries:
  random   random points, second-nearest group             gap     smallest gap, second-nearest group
  model    highest risk from the build-time signals         spread  smallest gap, second group chosen so that its offset points
           above, second-nearest group                              away from the first one's (as Google's SOAR, weight 1)
  RULE copying pays: some copying arm recovers at least 1.25x what reading more groups recovers on both sets. Points scanned are
  counted, not time; a pass earns a timing test, nothing more.

Rules written before any run of this file.
Usage: ... run arxiv|filings | show
"""

import json
import sys
import time

import numpy as np
import two_level_search_over_hierarchical_groups_test_2026_12_28 as two
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import dyf

h, OUT, NQ = two.h, two.c.HOME / ".cache/dyf_recall_misses_2026_12_28", 6000
SETS = {
    "gap": ["gap"],
    "all build-time": ["gap", "group", "local", "tree"],
    "query only": ["query"],
    "everything": ["gap", "group", "local", "tree", "query"],
}
SETS |= {f"gap + {s}": ["gap", s] for s in ("group", "local", "tree", "query")}


def load(name):
    if name == "arxiv":
        X = np.array(np.load(h.DATA, mmap_mode="r"))
    else:
        X = np.load(two.c.HOME / "Projects/sec10quant/data/filing_embeddings.npz")["embeddings"].astype(np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    q = np.zeros(len(X), bool)
    q[np.random.default_rng(77).choice(len(X), NQ, replace=False)] = True
    return np.ascontiguousarray(X[~q]), X[q]


def tree_signals(X):
    near, depth = np.full(len(X), np.inf, np.float32), np.zeros(len(X), np.float32)
    todo = [(dyf.build_dyf_tree(X, 16, 3, 48), 0)]
    while todo:
        t, d = todo.pop()
        i = t["indices"]
        if not t["children"]:
            depth[i] = d
            continue
        near[i] = np.minimum(near[i], np.abs(X[i] @ np.asarray(t["hyperplanes"], np.float32).T).min(1))
        todo += [(c, d + 1) for c in t["children"]]
    return np.stack([near, depth], 1)


def second_groups(X, g, lab):
    """Distances to the own and next-nearest centre, that centre, and SOAR's choice among the 16 nearest."""
    half, n = (g.C**2).sum(1) / 2, len(X)
    own, gap2, sec, soar = (
        np.empty(n, np.float32),
        np.empty(n, np.float32),
        np.empty(n, np.int64),
        np.empty(n, np.int64),
    )
    for a in range(0, n, 4096):
        x, mine = X[a : a + 4096], lab[a : a + 4096]
        r = np.arange(len(x))
        D = 1 - 2 * (x @ g.C.T - half)  # squared distance, rows are unit length
        own[a : a + 4096] = D[r, mine]
        D[r, mine] = np.inf
        near = np.argpartition(D, 16, 1)[:, :16]
        d = np.take_along_axis(D, near, 1)
        sec[a : a + 4096], gap2[a : a + 4096] = near[r, d.argmin(1)], d.min(1)
        first = x - g.C[mine]
        first /= np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-9)
        along = (first * x).sum(1)[:, None] - np.einsum("ij,ikj->ik", first, g.C[near])
        soar[a : a + 4096] = near[r, (d + along**2).argmin(1)]
    return own, gap2, sec, soar


def local_density(X, g, lab):
    out, o = np.empty(len(X), np.float32), np.argsort(lab, kind="stable")
    for j in range(g.k):
        i = o[g.start[j] : g.start[j + 1]]
        S = X[i] @ X[i].T
        m = min(11, len(i))
        out[i] = (np.partition(-S, m - 1, 1)[:, :m].sum(1) * -1 - 1) / max(m - 1, 1)
    return out


def run(name):
    began = time.time()
    X, Q = load(name)
    two.c.warm(X)
    near = np.concatenate([np.argpartition(-(Q[a : a + 200] @ X.T), 10, 1)[:, :10] for a in range(0, NQ, 200)])
    ((_, lab, _),) = h.rounds(X, lambda: h.split_hier(X, 64, 0), {1: "hier1"})
    lab = np.unique(lab, return_inverse=True)[1]
    g = h.Groups(X, lab, 0)
    g.scale("l2")
    z = int(2 * g.k**0.5)
    p = g.ranker("two", z)
    group_super = np.empty(g.k, np.int64)
    group_super[p.order] = np.repeat(np.arange(len(p.S)), np.diff(p.first))

    score = Q @ g.C.T + g.add
    supers = np.argsort(np.argsort(-(Q @ p.S.T - p.shalf), 1), 1)  # rank of each super-centre for each query
    truth = lab[near]
    size = g.size.astype(float)

    def ranks(opened):
        s = np.where(supers[:, group_super] < opened, score, -np.inf)
        return np.argsort(np.argsort(-s, 1, kind="stable"), 1, kind="stable")

    tune, pairs, best = slice(0, 1000), slice(1000, NQ), None
    for opened in (8, 16, 32, 64):
        rk = ranks(opened)
        for P in (16, 24, 32, 40, 48, 56, 64, 80, 96, 128, 160, 192, 256):
            if (np.take_along_axis(rk[tune], truth[tune], 1) < P).mean() >= 0.95:
                cost = float(
                    ((rk[tune] < P) * size).sum(1).mean() + (supers[tune][:, group_super] < opened).sum(1).mean() + z
                )
                best = min(best or (np.inf,), (cost, opened, P))
                break
    _, opened, P = best
    rk = ranks(opened)
    read = rk < P
    hit = np.take_along_axis(read, truth, 1)
    check = (
        np.mean(
            [
                len(set(g_) & set(t))
                for g_, t in zip(
                    np.argsort(np.argsort(lab, kind="stable"), kind="stable")[near[1000:1200]],
                    g.search(Q[1000:1200], P, "two", z, opened)[0],
                )
            ]
        )
        / 10
    )
    print(
        f"{name}: {g.k} groups, {len(p.S)} super-centres, open {opened}, read {P}; recall {hit[pairs].mean():.4f}; first 200 queries: kernel {check:.4f}, here {hit[1000:1200].mean():.4f}",
        flush=True,
    )

    own, gap2, sec, soar = second_groups(X, g, lab)
    dens = local_density(X, g, lab)
    spread = np.bincount(lab, own, g.k) / g.size
    build = {
        "gap": np.stack([gap2 - own, gap2 / np.maximum(own, 1e-6)], 1),
        "group": np.stack([spread[lab], size[lab]], 1),
        "local": np.stack([own, dens], 1),
        "tree": tree_signals(X),
    }
    top = -np.sort(-np.partition(score, -64, 1)[:, -64:], 1)
    soft = np.exp((top - top[:, :1]) / top.std())
    soft /= soft.sum(1, keepdims=True)
    last = np.sort(np.where(read, score, np.inf), 1)[:, 0]
    query = np.stack([-(soft * np.log(soft + 1e-12)).sum(1), top[:, 0], top[:, 0] - top[:, 9], top[:, 0] - last], 1)

    # step 1
    qi, ni = np.repeat(np.arange(NQ), 10), near.ravel()
    miss = ~hit.ravel()
    flat = np.argsort(np.argsort(-score, 1, kind="stable"), 1, kind="stable")
    hidden = miss & (np.take_along_axis(flat, truth, 1).ravel() < P)
    edge = miss & ~hidden & read[qi, sec[ni]]
    inside = qi >= 1000
    kinds = {"hidden": hidden, "edge": edge, "other": miss & ~hidden & ~edge}
    res = dict(
        n=len(X),
        k=g.k,
        opened=opened,
        P=P,
        recall=float(hit[pairs].mean()),
        misses=int(miss[inside].sum()),
        kinds={k: float(v[inside].sum() / miss[inside].sum()) for k, v in kinds.items()},
    )
    per_query = np.sort(miss.reshape(NQ, 10)[pairs].sum(1))[::-1]
    res["share of misses in the worst 10% of queries"] = float(
        per_query[: len(per_query) // 10].sum() / per_query.sum()
    )
    order = np.argsort(build["gap"][ni[inside], 0])
    res["share of misses in the 20% of pairs with the smallest gap"] = float(
        miss[inside][order][: len(order) // 5].sum() / miss[inside].sum()
    )
    print(
        "  misses",
        res["misses"],
        {k: round(v, 3) for k, v in res["kinds"].items()},
        "| worst 10% of queries hold",
        round(res["share of misses in the worst 10% of queries"], 3),
        "| smallest-gap 20% of pairs hold",
        round(res["share of misses in the 20% of pairs with the smallest gap"], 3),
        flush=True,
    )

    # step 2
    fit = (qi >= 1000) & (qi < 3500)
    seen = np.zeros(len(X), bool)
    seen[ni[fit]] = True
    test = (qi >= 3500) & ~seen[ni]
    pred, models = {}, {}
    for key, parts in SETS.items():
        F = lambda m: np.concatenate([query[qi[m]] if s == "query" else build[s][ni[m]] for s in parts], 1)  # noqa: B023, E731
        models[key] = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, random_state=0
        ).fit(F(fit), miss[fit])
        pred[key] = models[key].predict_proba(F(test))[:, 1]
    y, who = miss[test], qi[test]
    res["auc"] = {k: float(roc_auc_score(y, v)) for k, v in pred.items()}
    rng, diffs = np.random.default_rng(0), {k: [] for k in SETS}
    where = [np.flatnonzero(who == q) for q in np.unique(who)]
    for _ in range(300):
        i = np.concatenate([where[j] for j in rng.integers(0, len(where), len(where))])
        base = roc_auc_score(y[i], pred["gap"][i])
        for k in SETS:
            diffs[k].append(roc_auc_score(y[i], pred[k][i]) - base)
    res["gain"] = {k: [float(np.mean(v)), *map(float, np.quantile(v, [0.025, 0.975]))] for k, v in diffs.items()}
    res["test pairs"], res["test misses"] = int(test.sum()), int(y.sum())
    for k in SETS:
        print(
            f"  AUC {k:16s} {res['auc'][k]:.3f}  over gap {res['gain'][k][0]:+.3f} [{res['gain'][k][1]:+.3f}, {res['gain'][k][2]:+.3f}]",
            flush=True,
        )

    # step 3
    risk = np.concatenate(
        [
            models["all build-time"].predict_proba(
                np.concatenate([build[s][a : a + 100_000] for s in SETS["all build-time"]], 1)
            )[:, 1]
            for a in range(0, len(X), 100_000)
        ]
    )
    n20, last_q = len(X) // 5, slice(3500, NQ)
    arms = {
        "random": (np.random.default_rng(1).permutation(len(X))[:n20], sec),
        "gap": (np.argsort(build["gap"][:, 0])[:n20], sec),
        "model": (np.argsort(-risk)[:n20], sec),
        "spread": (np.argsort(build["gap"][:, 0])[:n20], soar),
    }
    lost = ~hit[last_q]
    base = float((read[last_q] * size).sum(1).mean())
    more = [
        (
            float(((rk[last_q] < p2) * size).sum(1).mean()),
            float((np.take_along_axis(rk[last_q], truth[last_q], 1) < p2)[lost].mean()),
        )
        for p2 in range(P, 2 * P + 1)
    ]
    res["copy"] = {}
    for a, (who20, second) in arms.items():
        copied = np.zeros(len(X), bool)
        copied[who20] = True
        bigger = size + np.bincount(second[who20], minlength=g.k)
        scanned = float((read[last_q] * bigger).sum(1).mean())
        got = copied[near[last_q]] & np.take_along_axis(read[last_q], second[near[last_q]], 1)
        rival = float(np.interp(scanned, *zip(*more)))
        res["copy"][a] = dict(recovered=float(got[lost].mean()), scanned=scanned / base, rival=rival)
        print(
            f"  copy {a:7s} recovers {got[lost].mean():.3f} of misses for {scanned / base:.2f}x the points; reading more groups recovers {rival:.3f} for the same",
            flush=True,
        )
    (OUT / f"{name}.json").write_text(json.dumps(res))
    print(f"  done in {time.time() - began:.0f} s", flush=True)


def show():
    R = {n: json.loads((OUT / f"{n}.json").read_text()) for n in ("arxiv", "filings")}
    ok = all(r["gain"]["all build-time"][0] >= 0.02 and r["gain"]["all build-time"][1] > 0 for r in R.values())
    print("RULE dyf's signals add something:", "PASS" if ok else "FAIL")
    pays = [
        a
        for a in R["arxiv"]["copy"]
        if all(r["copy"][a]["recovered"] >= 1.25 * r["copy"][a]["rival"] for r in R.values())
    ]
    print("RULE copying pays:", "PASS" if pays else "FAIL", pays)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    show() if sys.argv[1] == "show" else run(sys.argv[2])

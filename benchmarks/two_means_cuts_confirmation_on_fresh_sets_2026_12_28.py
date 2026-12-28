"""Do cuts chosen by k-means make a better hash after all? Confirmation of a cold reader's finding, on fresh data.

kmeans_informed_cuts_and_hash_split_kmeans_test_2026_12_28.py FAILED its rule with 2-means run from one random start. Its cold reader
got passes on the same eight sets with several starts. One of those variants is frozen here, before any run of this file:
  twomeans  at each node, 2-means on at most 4,096 of the node's sampled points, best of 4 starts, 8 passes; cut along the line
            joining the two means, at the average of all points in the node (so regions stay balanced like pca's)
Same plan sample (32,768), tree and scoring as before. No separate k-means over the whole sample is needed.

Seven sets that comparison did not use: MNIST, Fashion-MNIST, AG News, CIFAR-100, DailyDialog, sec10quant filings, and arXiv (MiniLM,
627,409; the earlier arXiv set was another model and sample). R = the power of two nearest n / 2,048, at most 128. Seeds 20-22.
  RULE  twomeans keeps at least .02 more of the true 10 neighbours in the query's region than pca on at least 5 of 7 sets, and is
        worse on none by more than .01.
  Reported: k-means' own regions, k-means given R x 1.25 regions, the size of the region a query lands in, and planning time.

Usage: ... run DATASET... | show
"""

import json
import sys
import time

import kmeans_informed_cuts_and_hash_split_kmeans_test_2026_12_28 as k
import numpy as np
import small_node_pca_at_real_caller_settings_test_2026_12_28 as t

SETS = ["mnist", "fashion_mnist", "ag_news", "cifar100", "dailydialog", "filings", "arxiv_minilm"]
ARMS = ["pca", "twomeans", "kmeans", "kmeans_more"]


def two_means(A, rng):
    best, out = np.inf, None
    for _ in range(4):
        C = A[rng.choice(len(A), 2, replace=False)].copy()
        for _ in range(8):
            s = A @ (C[0] - C[1]) > (C[0] @ C[0] - C[1] @ C[1]) / 2
            if s.all() or not s.any():
                break
            C = np.stack([A[s].mean(0), A[~s].mean(0)])
        n = s.sum()
        cost = -(n * float(C[0] @ C[0]) + (len(A) - n) * float(C[1] @ C[1]))
        d = C[0] - C[1]
        if 0 < n < len(A) and cost < best and np.linalg.norm(d) > 1e-9:
            best, out = cost, d / np.linalg.norm(d)
    return k.top_direction(A, rng) if out is None else out.astype(np.float32)


def plan(S, levels, rng):
    W, pts = np.zeros((2**levels - 1, S.shape[1]), np.float32), [np.arange(len(S))]
    for node in range(len(W)):
        i = pts[node]
        if len(i) < 2:
            pts += [i, i[:0]]
            continue
        W[node] = two_means(S[i if len(i) <= 4096 else rng.choice(i, 4096, replace=False)], rng)
        p = S[i] @ W[node]
        pts += [i[p <= p.mean()], i[p > p.mean()]]
    return W


def split(X, arm, R, seed):
    if arm != "twomeans":
        return k.split_top(
            X, "kmeans" if arm == "kmeans_more" else arm, int(R * 1.25) if arm == "kmeans_more" else R, seed
        )
    rng, levels = np.random.default_rng(seed), int(np.log2(R))
    W = plan(X[np.sort(rng.choice(len(X), min(len(X), 32768), replace=False))], levels, rng)
    lab, cut = k.route(X, W, levels)
    return lab, lambda Q: k.route(Q, W, levels, cut)[0]


def run(name):
    if name == "arxiv_minilm":
        data = np.load(k.h.DATA, mmap_mode="r")
        Q, X = np.array(data[:1000]), np.array(data[1000:])
    else:
        X, Q = t.load(name)
    k.c.warm(X)
    R = 2 ** min(7, max(2, round(np.log2(len(X) / 2048))))
    near = np.concatenate([np.argpartition(-(Q[a : a + 100] @ X.T), 10, 1)[:, :10] for a in range(0, len(Q), 100)])
    res = {"n": len(X), "R": R}
    for arm in ARMS:
        keep, land, sec = [], [], []
        for seed in (20, 21, 22):
            a = time.perf_counter()
            lab, place = split(X, arm, R, seed)
            sec.append(time.perf_counter() - a)
            at = place(Q)
            keep.append(float((lab[near] == at[:, None]).mean()))
            land.append(float(np.bincount(lab)[at].mean() / len(X) * R))
        res[arm] = dict(keep=keep, land=land, seconds=sec)
        print(
            f"{name:13s} R {R:3d} {arm:11s} kept {np.mean(keep):.3f} {np.round(keep, 3)}  region size over an even share {np.mean(land):.2f}  {np.median(sec):.2f} s",
            flush=True,
        )
    (k.OUT / f"confirm_{name}.json").write_text(json.dumps(res))


def show():
    R = {n: json.loads((k.OUT / f"confirm_{n}.json").read_text()) for n in SETS}
    m = {a: np.array([np.mean(R[n][a]["keep"]) for n in SETS]) for a in ARMS}
    for a in ARMS:
        d = m[a] - m["pca"]
        print(
            f"{a:11s} mean {m[a].mean():.3f}  over pca {np.round(d, 3)} mean {d.mean():+.3f} worst {d.min():+.3f}  region size {np.mean([np.mean(R[n][a]['land']) for n in SETS]):.2f}  time over k-means {np.median([np.median(R[n][a]['seconds']) / np.median(R[n]['kmeans']['seconds']) for n in SETS]):.1f}x"
        )
    d = m["twomeans"] - m["pca"]
    print(
        "RULE cuts chosen by 2-means make a better hash:",
        "PASS" if (d >= 0.02).sum() >= 5 and d.min() >= -0.01 else "FAIL",
        f"({(d >= 0.02).sum()}/7)",
    )


if __name__ == "__main__":
    show() if sys.argv[1] == "show" else [run(n) for n in sys.argv[2:]]

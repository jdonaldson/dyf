"""Does de-biasing the DensityClassifier's PCA step recover more structure?

The shipped fit (dyf-core density_classifier.rs fit_internal_flat, Python
classifier._pca_hash) estimates hyperplanes as PCA over the centroids of the
random-hash buckets with >= 2 members, each centroid unit-normalised and weighted
equally. That is a biased estimate of the point PCA: singletons drop out, every
cell counts once regardless of mass, and the cell geometry of the random cut
leaks into the centroids. fit_iterative_flat repeats it with an index-wise sign
alignment and a 50/50 blend.

Arms (14 bits, rows L2-normalised as the shipped fit does):
  random      random hyperplanes (null)
  cpca        shipped: unweighted, unit-norm centroid PCA, buckets >= 2
  iter        shipped fit_iterative_flat: damped, index-aligned, <=10 iters
  iter_pure   iterate centroid PCA with no blend (the "second pass" taken literally)
  wcpca       size-weighted raw centroid PCA, singletons kept (between-cell cov.)
  ppca        PCA on the points themselves
  cpca_c      shipped hyperplanes, threshold at the point mean instead of 0
  ppca_c      point PCA, centred threshold
  itq_c       ppca_c rotated by ITQ (50 iters) to minimise quantisation loss

Outcomes, fixed before running:
  ami@K       AMI of the K-bit prefix bucket id with the labels (K = 4, 6, 8; 20k subsample)
  knn@K       fraction of each query's true 10 cosine-NN in the same K-bit bucket
              (K = 8, 14; 2000 queries) -- what a density/isolation score relies on
  lift@K      knn@K / random-pair collision rate (added after the Banking77 smoke run:
              knn@K alone rewards lopsided buckets; verdict uses lift@14, not knn@14)
  ent14       occupancy entropy / log2(#occupied buckets) at 14 bits
  var         fraction of point variance in the arm's 14-dim subspace
  cos2        mean cos^2 of principal angles to the ppca subspace (diagnostic only)

Verdict rule: an arm "recovers more structure" than cpca when it beats cpca on
mean ami (over K) AND lift@14 by more than cpca's seed range, on >= 5 of 8 datasets.

Predictions: iter and iter_pure <= cpca (self-reinforcing fixed point); wcpca and
ppca >= cpca; centring matters on MiniLM text (anisotropic cone), little on
PCA-50 sets whose mean is already near the origin before normalisation.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import adjusted_mutual_info_score

BITS = 14
SEEDS = (0, 1, 2)
BENCH = Path("/Volumes/Models/dyf_bench_2026-09-27")
INTENT = Path.home() / ".cache/dyf_intent_bench"
OUT = Path(__file__).with_name("density_classifier_pca_debias_probe_2026_12_13_results.json")


def log(*a):
    print(*a, flush=True)


def load(name):
    if name in ("banking77", "clinc150"):
        X = np.load(INTENT / f"{name}_X.npy").astype(np.float32)
        m = pl.read_parquet(INTENT / f"{name}_meta.parquet")
        keep = ~m["is_oos"].to_numpy()
        return X[keep], m["intent"].to_numpy()[keep]
    return np.load(BENCH / f"{name}_X.npy").astype(np.float32), np.load(BENCH / f"{name}_y.npy")


def norm_rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


def codes(X, W, thr=None):
    proj = X @ W.T
    if thr is not None:
        proj = proj - thr
    s = (proj >= 0).astype(np.uint64)
    return (s * (np.uint64(1) << np.arange(W.shape[0], dtype=np.uint64))).sum(1)


def prefix(c, k):
    return c & np.uint64((1 << k) - 1)


def pca_rows(M, k, w=None):
    """Top-k principal directions (rows), weighted covariance if w given."""
    if w is None:
        w = np.ones(len(M))
    w = w / w.sum()
    mu = w @ M
    C = (M - mu).T @ ((M - mu) * w[:, None])
    ev, evec = np.linalg.eigh(C)
    order = np.argsort(ev)[::-1][:k]
    return evec[:, order].T.astype(np.float32)


def bucket_stats(X, c):
    uniq, inv, cnt = np.unique(c, return_inverse=True, return_counts=True)
    sums = np.zeros((len(uniq), X.shape[1]), dtype=np.float64)
    np.add.at(sums, inv, X)
    return sums / cnt[:, None], cnt


def random_hp(rng, d):
    W = rng.standard_normal((BITS, d)).astype(np.float32)
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def shipped_centroid_pca(X, c):
    cents, cnt = bucket_stats(X, c)
    cents = cents[cnt >= 2]
    cents = norm_rows(cents)
    if len(cents) <= BITS:
        return None
    return pca_rows(cents, BITS)


def arm_iter(X, rng, blend):
    W = random_hp(rng, X.shape[1])
    c = codes(X, W)
    n = len(X)
    its = 0
    for _ in range(10):
        P = shipped_centroid_pca(X, c)
        if P is None:
            break
        if blend:
            sign = np.sign((P * W).sum(1))
            sign[sign == 0] = 1
            Wn = 0.5 * sign[:, None] * P + 0.5 * W
            Wn /= np.linalg.norm(Wn, axis=1, keepdims=True)
        else:
            Wn = P
        cn = codes(X, Wn)
        changed = int((cn != c).sum())
        W, c = Wn, cn
        its += 1
        if changed < n // 100:
            break
    return W, its


def itq(X, W, mu, rng, iters=50):
    V = (X - mu) @ W.T
    R, _ = np.linalg.qr(rng.standard_normal((BITS, BITS)))
    for _ in range(iters):
        B = np.sign(V @ R)
        B[B == 0] = 1
        U, _, Vt = np.linalg.svd(V.T @ B)
        R = U @ Vt
    W2 = (W.T @ R).T
    var = ((X - mu) @ W2.T).var(0)
    return W2[np.argsort(var)[::-1]]


def subspace_cos2(Wa, Wp):
    Qa, _ = np.linalg.qr(Wa.T)
    Qp, _ = np.linalg.qr(Wp.T)
    return float((Qa.T @ Qp).__pow__(2).sum() / BITS)


def var_captured(Xc_cov_trace, X, mu, W):
    Q, _ = np.linalg.qr(W.T)
    P = (X - mu) @ Q
    return float((P**2).sum() / len(X) / Xc_cov_trace)


def evaluate(X, y, W, thr, ctx):
    c = codes(X, W, thr)
    res = {}
    sub = ctx["ami_idx"]
    for k in (4, 6, 8):
        res[f"ami@{k}"] = float(adjusted_mutual_info_score(y[sub], prefix(c[sub], k)))
    q, nn = ctx["q"], ctx["nn"]
    for k in (8, 14):
        pc = prefix(c, k)
        res[f"knn@{k}"] = float((pc[nn] == pc[q][:, None]).mean())
        # chance that a random pair shares a bucket: knn alone rewards lopsided cuts
        _, ck = np.unique(pc, return_counts=True)
        coll = float(((ck / ck.sum()) ** 2).sum())
        res[f"coll@{k}"] = coll
        res[f"lift@{k}"] = res[f"knn@{k}"] / coll
    _, cnt = np.unique(c, return_counts=True)
    p = cnt / cnt.sum()
    res["ent14"] = float(-(p * np.log2(p)).sum() / max(np.log2(len(cnt)), 1e-9))
    res["occupied"] = int(len(cnt))
    res["var"] = var_captured(ctx["tr"], X, ctx["mu"], W)
    res["cos2"] = subspace_cos2(W, ctx["Wp"])
    G = W @ W.T
    res["orth_defect"] = float(np.abs(G - np.diag(np.diag(G))).max())
    return res


def run_dataset(name):
    t0 = time.time()
    X, y = load(name)
    X = norm_rows(X)
    n, d = X.shape
    rng = np.random.default_rng(1234)
    mu = X.mean(0)
    tr = float(((X - mu) ** 2).sum() / n)
    Wp = pca_rows(X, BITS)
    q = rng.choice(n, size=min(2000, n), replace=False)
    sims = X[q] @ X.T
    sims[np.arange(len(q)), q] = -np.inf
    nn = np.argpartition(-sims, 10, axis=1)[:, :10]
    del sims
    ctx = dict(mu=mu, tr=tr, Wp=Wp, q=q, nn=nn, ami_idx=rng.choice(n, size=min(20000, n), replace=False))
    log(f"\n=== {name}  n={n:,} d={d} labels={len(np.unique(y))}  |mu|={np.linalg.norm(mu):.3f}")

    out = defaultdict(list)

    def record(arm, W, thr, extra=""):
        r = evaluate(X, y, W, thr, ctx)
        out[arm].append(r)
        log(
            f"  {arm:10s} ami@4/6/8={r['ami@4']:.3f}/{r['ami@6']:.3f}/{r['ami@8']:.3f} "
            f"knn@8/14={r['knn@8']:.3f}/{r['knn@14']:.3f} "
            f"lift@8/14={r['lift@8']:.0f}/{r['lift@14']:.0f} ent={r['ent14']:.3f} "
            f"var={r['var']:.3f} cos2={r['cos2']:.3f} orth={r['orth_defect']:.2f} {extra}"
        )

    thr_mu = lambda W: mu @ W.T  # noqa: E731
    record("ppca", Wp, None)
    record("ppca_c", Wp, thr_mu(Wp))
    for s in SEEDS:
        r = np.random.default_rng(s)
        Wr = random_hp(r, d)
        record("random", Wr, None, f"seed={s}")
        c0 = codes(X, Wr)
        Wc = shipped_centroid_pca(X, c0)
        record("cpca", Wc, None, f"seed={s}")
        record("cpca_c", Wc, thr_mu(Wc), f"seed={s}")
        cents, cnt = bucket_stats(X, c0)
        record("wcpca", pca_rows(cents, BITS, cnt.astype(np.float64)), None, f"seed={s}")
        Wi, its = arm_iter(X, np.random.default_rng(s), blend=True)
        record("iter", Wi, None, f"seed={s} its={its}")
        Wi2, its2 = arm_iter(X, np.random.default_rng(s), blend=False)
        record("iter_pure", Wi2, None, f"seed={s} its={its2}")
        Wq = itq(X, Wp, mu, np.random.default_rng(s))
        record("itq_c", Wq, thr_mu(Wq), f"seed={s}")
    log(f"  ({time.time() - t0:.0f}s)")
    return {"n": n, "d": d, "mu_norm": float(np.linalg.norm(mu)), "arms": out}


def main():
    names = sys.argv[1:] or [
        "ag_news",
        "banking77",
        "clinc150",
        "mnist",
        "fashion_mnist",
        "cmu_mocap",
        "tms_facs",
        "tms_droplet",
    ]
    results = {}
    if OUT.exists():
        results = json.loads(OUT.read_text())
    for nm in names:
        results[nm] = run_dataset(nm)
        OUT.write_text(json.dumps(results, indent=1))
    log(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

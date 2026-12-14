"""Point PCA for the DensityClassifier: what does exactness cost, and what does a sample lose?

1. Cost: one streaming pass accumulating sum(x) and X^T X in chunks (mergeable, d^2 memory)
   vs the hashing pass the fit already does (X @ W^T, 14 bits), on synthetic 1M x 384.
2. Sample: uniform samples of m rows (5 draws each) vs the exact full-data PCA:
   subspace cos^2 (14-dim) and lift@14 with centred thresholds, on four bench sets.
   A non-uniform "first m rows" sample is the biased-sample control.
"""

import time

import density_classifier_pca_debias_probe_2026_12_13 as P
import numpy as np

BITS = P.BITS


def streaming_cov(X, chunk=65536):
    d = X.shape[1]
    s = np.zeros(d, np.float64)
    S = np.zeros((d, d), np.float64)
    for i in range(0, len(X), chunk):
        c = X[i : i + chunk]
        s += c.sum(0)
        S += (c.T @ c).astype(np.float64)
    n = len(X)
    mu = s / n
    return S / n - np.outer(mu, mu), mu


def top_k(C, k=BITS):
    ev, evec = np.linalg.eigh(C)
    return evec[:, np.argsort(ev)[::-1][:k]].T.astype(np.float32), np.sort(ev)[::-1]


def cost():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((1_000_000, 384)).astype(np.float32)
    W = rng.standard_normal((BITS, 384)).astype(np.float32)
    t = time.time()
    _ = (X @ W.T) >= 0
    th = time.time() - t
    t = time.time()
    C, mu = streaming_cov(X)
    tc = time.time() - t
    t = time.time()
    top_k(C)
    te = time.time() - t
    print(f"1M x 384: hash pass {th:.2f}s | streaming cov pass {tc:.2f}s | eigh {te:.3f}s", flush=True)


def lift14(X, W, mu, ctx):
    c = P.codes(X, W, mu @ W.T)
    q, nn = ctx
    hit = (c[nn] == c[q][:, None]).mean()
    _, ck = np.unique(c, return_counts=True)
    return hit / ((ck / ck.sum()) ** 2).sum()


def sample_curve(name):
    X, _ = P.load(name)
    X = P.norm_rows(X)
    n = len(X)
    rng = np.random.default_rng(1234)
    q = rng.choice(n, 2000, replace=False)
    sims = X[q] @ X.T
    sims[np.arange(len(q)), q] = -np.inf
    ctx = (q, np.argpartition(-sims, 10, axis=1)[:, :10])
    del sims
    C, mu = streaming_cov(X)
    Wf, ev = top_k(C)
    gaps = ev[:BITS] - ev[1 : BITS + 1]
    print(
        f"\n=== {name} n={n:,}  full lift14={lift14(X, Wf, mu, ctx):.0f}  "
        f"min eigengap in top-14 / lambda_14 = {gaps.min() / ev[BITS - 1]:.3f}",
        flush=True,
    )
    for m in (500, 2000, 10000, 50000):
        if m >= n:
            continue
        cs, ls = [], []
        for s in range(5):
            idx = np.random.default_rng(s).choice(n, m, replace=False)
            Cs, mus = streaming_cov(X[idx])
            Ws, _ = top_k(Cs)
            cs.append(P.subspace_cos2(Ws, Wf))
            ls.append(lift14(X, Ws, mus, ctx))
        Ch, muh = streaming_cov(X[:m])
        Wh, _ = top_k(Ch)
        print(
            f"  m={m:6d} uniform cos2={np.mean(cs):.3f}±{np.std(cs):.3f} lift14={np.mean(ls):.0f}±{np.std(ls):.0f}"
            f" | first-m rows cos2={P.subspace_cos2(Wh, Wf):.3f} lift14={lift14(X, Wh, muh, ctx):.0f}",
            flush=True,
        )


if __name__ == "__main__":
    cost()
    for nm in ("banking77", "ag_news", "cmu_mocap", "tms_droplet"):
        sample_curve(nm)

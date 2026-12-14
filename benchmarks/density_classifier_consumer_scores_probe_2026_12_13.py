"""Do de-biased hyperplanes change the DensityClassifier scores sec10quant consumes?

Consumer: sec10quant/scripts/extract_lifecycle_features.py -- Rust DensityClassifier,
num_bits=10, seed=31, fit(); reads centroid similarity (hub_frac, section_consistency),
bridge_persistence(relative_threshold=0.8) (bridge_frac, mean_bridge_ratio) and
multi_resolution_analysis(dense_threshold=10).recovery_depth. Isolation is NOT a function
of the hyperplanes (top-k vs median similarity to a random sample; rs:898), so it is
out of scope here.

Label-free mode only (this file). sec10quant's embeddings no longer align with its
paragraph table (229,243 vs 234,527 rows; re-embedded spot checks match nowhere at cos
~1.0), so ticker/quarter/section/returns joins are invalid until it is re-embedded.

Arms, all through the real Rust class:
  random   fit_with_hyperplanes(random)              null
  shipped  fit()                                     current consumer path
  wcpca    fit_with_hyperplanes(size-weighted centroid PCA, singletons kept)
  rawpca   fit_raw_pca()                             point PCA, threshold at 0
  rawpca_c fit_with_hyperplanes on [x, c] with the bias row -> threshold at the mean
  itq      fit_itq()

Outcomes, fixed before running (pool = 60k random rows; 3 fits on 80% subsamples,
subsample s uses seed s for every seeded arm):
  stab_*      dependability: Spearman of each score between subsample fits, on shared rows
  boiler_auc  hub score = centroid similarity vs ground truth "has a near-duplicate
              (cos >= 0.95) elsewhere in the pool" -- what hub_frac claims to find
  niche_rho   recovery_depth vs exact mean cos to 10 NN in the pool (claim: deeper = more
              niche, so expect negative; report -rho so higher is better)
  bridge_frac fraction with bridge_persistence > 0 (descriptive; no ground truth)
  t_fit, t_bridge  seconds
Verdict: an arm is better for this consumer if it is >= shipped on all three stab_* and
beats shipped on boiler_auc or niche_rho by more than shipped's subsample range,
without losing the other by more than that range.

Follow-up arms (added 2026-12-13 after the first 30k run, rule fixed before running them):
  shipped_fixed  fit() with seed 31 on every subsample -- stab_* then measures sample
                 variance only, separating it from the seed variance in "shipped"
  cpca_c         shipped centroid-PCA hyperplanes (seed s) + the mean split
  cpca_c_fixed   same with seed 31 throughout
"Centroid PCA + mean split is close enough" if cpca_c_fixed is within shipped's subsample
range (0.027) of rawpca_c on boiler_auc AND niche_rho, and within 0.05 on every stab_*.
If so, the shippable change is the threshold alone, not the streaming point-PCA pass.

Solver confound (found 2026-12-13 while porting the fit to dyf-rs): rawpca_c used numpy's
exact eigh, but cpca_c / cpca_c_fixed used dyf-rs's 20-step power iteration, whose
components 6-10 are seed-dependent and off the exact eigenvectors (|cos| 0.03-0.96). So the
point-vs-centroid gap above may be the solver. One more arm, rule fixed before running:
  cpca_exact_c_fixed  shipped centroid procedure, seed 31, exact eigh, mean split
"Point PCA earns its place" only if rawpca_c beats cpca_exact_c_fixed by more than 0.05 on
at least two stab_* or by more than 0.027 on boiler_auc or niche_rho; otherwise the gain was
the solver plus the mean split, and centroid PCA with an exact solver is enough.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import dyf

BITS = 10
POOL = int(__import__("os").environ.get("PROBE_POOL", 60_000))
FRAC = 0.8
SUBS = (0, 1, 2)
EMB = Path("/Users/jdonaldson/Projects/sec10quant/data/filing_embeddings.npz")
OUT = Path(__file__).with_name("density_classifier_consumer_scores_probe_2026_12_13_results.json")
C_AUG = 1e-3


def log(*a):
    print(*a, flush=True)


def norm_rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return (X / n).astype(np.float32)


def top_pca(M, k, w=None):
    w = np.ones(len(M)) if w is None else w
    w = w / w.sum()
    mu = w @ M
    C = (M - mu).T @ ((M - mu) * w[:, None])
    ev, V = np.linalg.eigh(C)
    return V[:, np.argsort(ev)[::-1][:k]].T.astype(np.float32)


def np_codes(X, W, thr=None):
    p = X @ W.T
    if thr is not None:
        p = p - thr
    s = (p >= 0).astype(np.uint64)
    return (s << np.arange(W.shape[0], dtype=np.uint64)).sum(1)


def new_clf(d, seed):
    return dyf.DensityClassifier(embedding_dim=d, num_bits=BITS, seed=seed)


def centred_fit(X, W, seed):
    """Hash sign(w.(x - mu)) through the Rust class: append a constant column c and a
    bias -(w.mu)/c to each hyperplane. Asserts the buckets match the numpy centred hash."""
    d = X.shape[1]
    mu = X.mean(0)
    data = np.hstack([X, np.full((len(X), 1), C_AUG, np.float32)])
    Waug = np.hstack([W, -(W @ mu)[:, None] / C_AUG]).astype(np.float32)
    clf = new_clf(d + 1, seed)
    clf.fit_with_hyperplanes(data, Waug)
    got = np.asarray(clf.get_bucket_ids(), dtype=np.uint64)
    agree = float((got == np_codes(X, W, W @ mu)).mean())
    assert agree > 0.999, f"augmented centring does not reproduce the centred hash: {agree:.4f}"
    return clf, data


def fit_arm(arm, X, seed):
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    data = X
    if arm == "random":
        W = rng.standard_normal((BITS, d)).astype(np.float32)
        clf = new_clf(d, seed)
        clf.fit_with_hyperplanes(X, W / np.linalg.norm(W, axis=1, keepdims=True))
    elif arm == "shipped":
        clf = new_clf(d, seed)
        clf.fit(X)
    elif arm == "wcpca":
        W0 = rng.standard_normal((BITS, d)).astype(np.float32)
        _, inv, cnt = np.unique(np_codes(X, W0), return_inverse=True, return_counts=True)
        sums = np.zeros((len(cnt), d))
        np.add.at(sums, inv, X)
        clf = new_clf(d, seed)
        clf.fit_with_hyperplanes(X, top_pca(sums / cnt[:, None], BITS, cnt.astype(float)))
    elif arm == "rawpca":
        clf = new_clf(d, seed)
        clf.fit_raw_pca(X)
    elif arm == "shipped_fixed":
        clf = new_clf(d, 31)  # the consumer's seed, same for every subsample
        clf.fit(X)
    elif arm in ("rawpca_c", "cpca_c", "cpca_c_fixed", "cpca_exact_c_fixed"):
        if arm == "rawpca_c":
            W = top_pca(X, BITS)
        elif arm == "cpca_exact_c_fixed":
            # the shipped centroid procedure (random hash, buckets >= 2, unit-norm centroids),
            # decomposed exactly instead of by dyf-rs's 20-step power iteration
            W0 = np.random.default_rng(31).standard_normal((BITS, d)).astype(np.float32)
            _, inv, cnt = np.unique(np_codes(X, W0), return_inverse=True, return_counts=True)
            sums = np.zeros((len(cnt), d))
            np.add.at(sums, inv, X)
            cents = norm_rows((sums / cnt[:, None])[cnt >= 2])
            W = top_pca(cents, BITS)
        else:
            ship = new_clf(d, 31 if arm == "cpca_c_fixed" else seed)
            ship.fit(X)
            W = np.asarray(ship.get_hyperplanes(), dtype=np.float32).reshape(BITS, d)
            same = float((np_codes(X, W) == np.asarray(ship.get_bucket_ids(), dtype=np.uint64)).mean())
            assert same > 0.999, f"get_hyperplanes row order does not reproduce shipped buckets: {same:.4f}"
        clf, data = centred_fit(X, W, seed)
    elif arm == "itq":
        clf = new_clf(d, seed)
        clf.fit_itq(X)
    else:
        raise ValueError(arm)
    return clf, data


def scores(clf, data):
    t = time.time()
    bp = clf.bridge_persistence(data, relative_threshold=0.8)
    tb = time.time() - t
    mra = clf.multi_resolution_analysis(dense_threshold=10)
    return {
        "centroid": np.asarray(clf.get_centroid_similarities(), dtype=np.float64),
        "bridge_ratio": np.asarray(bp.bridge_ratio, dtype=np.float64),
        "bridge_pers": np.asarray(bp.bridge_persistence, dtype=np.float64),
        "recovery": np.asarray(mra.recovery_depth, dtype=np.float64),
        "occupied": int(len(np.unique(np.asarray(clf.get_bucket_ids())))),
    }, tb


def ground_truth(X):
    n = len(X)
    nn_mean = np.empty(n)
    dup = np.zeros(n, bool)
    for i in range(0, n, 4096):
        S = X[i : i + 4096] @ X.T
        S[np.arange(len(S)), np.arange(i, i + len(S))] = -1
        top = -np.partition(-S, 10, axis=1)[:, :10]
        nn_mean[i : i + len(S)] = top.mean(1)
        dup[i : i + len(S)] = top.max(1) >= 0.95
    return nn_mean, dup


def main():
    X = norm_rows(np.load(EMB)["embeddings"])
    rng = np.random.default_rng(1234)
    X = X[np.sort(rng.choice(len(X), POOL, replace=False))]
    t = time.time()
    nn_mean, dup = ground_truth(X)
    log(
        f"pool {POOL:,} x {X.shape[1]}  ground truth {time.time() - t:.0f}s  "
        f"near-dup rate {dup.mean():.3f}  mean 10-NN cos {nn_mean.mean():.3f}"
    )
    subs = [np.sort(np.random.default_rng(100 + s).choice(POOL, int(FRAC * POOL), replace=False)) for s in SUBS]

    import os

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    default = "random,shipped,wcpca,rawpca,rawpca_c,itq"
    for arm in os.environ.get("PROBE_ARMS", default).split(","):
        per = []
        for s, idx in zip(SUBS, subs):
            t = time.time()
            clf, data = fit_arm(arm, X[idx], seed=s)
            tf = time.time() - t
            sc, tb = scores(clf, data)
            auc = roc_auc_score(dup[idx], sc["centroid"]) if dup[idx].any() else float("nan")
            rho = -float(spearmanr(sc["recovery"], nn_mean[idx])[0])
            per.append(
                {
                    "idx": idx,
                    "sc": sc,
                    "boiler_auc": float(auc),
                    "niche_rho": float(rho),
                    "bridge_frac": float((sc["bridge_pers"] > 0).mean()),
                    "t_fit": tf,
                    "t_bridge": tb,
                }
            )
            log(
                f"  {arm:9s} sub={s} occ={sc['occupied']:4d} boiler_auc={auc:.3f} niche_rho={rho:.3f} "
                f"bridge_frac={per[-1]['bridge_frac']:.3f} fit={tf:.1f}s bridge={tb:.1f}s"
            )
        stab = {}
        for key in ("centroid", "bridge_ratio", "recovery"):
            rs = []
            for a in range(len(per)):
                for b in range(a + 1, len(per)):
                    _, ia, ib = np.intersect1d(per[a]["idx"], per[b]["idx"], return_indices=True)
                    rs.append(float(spearmanr(per[a]["sc"][key][ia], per[b]["sc"][key][ib])[0]))
            stab[key] = float(np.mean(rs))
        row = {
            "stab": stab,
            **{k: [p[k] for p in per] for k in ("boiler_auc", "niche_rho", "bridge_frac", "t_fit", "t_bridge")},
        }
        results[arm] = row
        log(
            f"{arm:9s} stab centroid/bridge/recovery = {stab['centroid']:.3f}/{stab['bridge_ratio']:.3f}/"
            f"{stab['recovery']:.3f}  boiler_auc={np.mean(row['boiler_auc']):.3f}"
            f"±{np.ptp(row['boiler_auc']):.3f}  niche_rho={np.mean(row['niche_rho']):.3f}±{np.ptp(row['niche_rho']):.3f}"
        )
        OUT.write_text(json.dumps(results, indent=1))
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()

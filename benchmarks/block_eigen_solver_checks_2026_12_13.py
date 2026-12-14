"""Gate for replacing dyf-rs's fixed-step power iteration with a converged block solver.

Run once per dyf-rs build and compare: the old one (PyPI 0.12.0, in a scratch venv with
PYTHONPATH pointing at this repo's src/) and the new local build (dyf venv).

    python block_eigen_solver_checks_2026_12_13.py <label> [accuracy speed tree]

Rules, fixed before running either build:
  1 Accuracy  fit_raw_pca(num_bits=14) hyperplanes vs numpy eigh of the centred covariance
              of the normalised rows, on 8 bench sets + sec10quant (30k rows). Pass: every
              component whose relative eigengap to both neighbours is >= 1% has
              |cos| >= 0.999, and the 14-dim subspace has mean cos^2 >= 0.999.
  2 Speed     per-node fit_raw_pca (n=600, bits 3 and 14, d 384/768/1536), fit() on
              sec10quant 229k x 768, build_dyf_tree on fashion_mnist and ag_news.
              Pass: new <= 2x old on every timing.
  3 Trees     bench pipeline (sA_dyf_pipeline.py: tree num_bits=2, depth from n, min_leaf
              10 -> leaf centroids -> cosine kNN k=10 -> louvain_communities res 1) on 6
              bench sets (not brain) + banking77 + clinc150, seeds 42/43/44. Scores: ARI of
              the Louvain blocks and of the leaf-majority oracle. Pass: on every set the new
              seed-mean ARI is >= old seed-mean - max(0.02, old seed range), and the mean
              change over sets is >= -0.005, for both scores.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import dyf_rs
import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from dyf import build_dyf_tree
from dyf.dyf_tree import _collect_leaves

BENCH = Path("/Volumes/Models/dyf_bench_2026-09-27")
INTENT = Path.home() / ".cache/dyf_intent_bench"
SEC = Path("/Users/jdonaldson/Projects/sec10quant/data/filing_embeddings.npz")
OUT = Path(__file__).with_name("block_eigen_solver_checks_2026_12_13_results.json")
BENCH_SETS = ["ag_news", "mnist", "fashion_mnist", "cmu_mocap", "tms_facs", "tms_droplet"]


def log(*a):
    print(*a, flush=True)


def norm_rows(X):
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n


def load(name):
    if name == "sec10quant":
        return norm_rows(np.load(SEC)["embeddings"][:30000]), None
    if name in ("banking77", "clinc150"):
        import polars as pl

        X = np.load(INTENT / f"{name}_X.npy").astype(np.float32)
        m = pl.read_parquet(INTENT / f"{name}_meta.parquet")
        keep = ~m["is_oos"].to_numpy()
        return X[keep], m["intent"].to_numpy()[keep]
    return np.load(BENCH / f"{name}_X.npy").astype(np.float32), np.load(BENCH / f"{name}_y.npy")


def clf(d, bits, seed=31):
    return dyf_rs.DensityClassifier(embedding_dim=d, num_bits=bits, seed=seed)


def accuracy():
    out = {}
    for name in BENCH_SETS + ["banking77", "clinc150", "sec10quant"]:
        X, _ = load(name)
        X = norm_rows(X)
        mu = X.mean(0)
        C = ((X - mu).T @ (X - mu)).astype(np.float64)
        ev, V = np.linalg.eigh(C)
        o = np.argsort(ev)[::-1]
        ev, V = ev[o], V[:, o]
        c = clf(X.shape[1], 14)
        c.fit_raw_pca(X)
        W = np.asarray(c.get_hyperplanes(), dtype=np.float64)
        cos = np.abs((W * V[:, :14].T).sum(1))
        gap_prev = np.r_[np.inf, (ev[:13] - ev[1:14]) / ev[:13]]
        gap_next = (ev[:14] - ev[1:15]) / ev[:14]
        separated = (gap_prev >= 0.01) & (gap_next >= 0.01)
        Q, _ = np.linalg.qr(W.T)
        sub = float(((Q.T @ V[:, :14]) ** 2).sum() / 14)
        ok = bool((cos[separated] >= 0.999).all() and sub >= 0.999)
        out[name] = {"cos": cos.round(4).tolist(), "separated": separated.tolist(), "subspace": sub, "pass": ok}
        log(
            f"  acc {name:13s} subspace={sub:.4f} worst separated |cos|="
            f"{cos[separated].min() if separated.any() else float('nan'):.4f} "
            f"min |cos|={cos.min():.4f} pass={ok}"
        )
    return out


def tmin(f, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


def tree_params(n):
    depth = int(math.ceil(math.log(max(n // 20, 4)) / math.log(4)))
    return dict(num_bits=2, max_depth=max(3, min(depth, 12)), min_leaf_size=10)


def speed():
    out = {}
    rng = np.random.default_rng(0)
    for d in (384, 768, 1536):
        X = rng.standard_normal((600, d)).astype(np.float32)
        for bits in (3, 14):
            t = tmin(lambda d=d, bits=bits, X=X: clf(d, bits).fit_raw_pca(X))
            out[f"node_raw_pca_d{d}_b{bits}_ms"] = t * 1000
            log(f"  speed node fit_raw_pca d={d} bits={bits}: {t * 1000:.1f} ms")
    S = norm_rows(np.load(SEC)["embeddings"])
    t = tmin(lambda: clf(S.shape[1], 10).fit(S))
    out["fit_sec10quant_229k_s"] = t
    log(f"  speed fit() sec10quant 229k x 768: {t:.2f} s")
    for name in ("fashion_mnist", "ag_news"):
        X, _ = load(name)
        X = np.ascontiguousarray(X)
        t = tmin(lambda X=X: build_dyf_tree(X, seed=42, **tree_params(len(X))), reps=1)
        out[f"tree_{name}_s"] = t
        log(f"  speed build_dyf_tree {name}: {t:.1f} s")
    return out


def trees():
    out = {}
    for name in BENCH_SETS + ["banking77", "clinc150"]:
        X, y = load(name)
        X = np.ascontiguousarray(X, dtype=np.float32)
        _, y = np.unique(y, return_inverse=True)
        n = len(X)
        res = []
        for seed in (42, 43, 44):
            t = time.perf_counter()
            tree = build_dyf_tree(X, seed=seed, **tree_params(n))
            leaves = _collect_leaves(tree)
            leaf_of = np.empty(n, dtype=np.int64)
            for i, lf in enumerate(leaves):
                leaf_of[np.asarray(lf["indices"])] = i
            L = len(leaves)
            sizes = np.bincount(leaf_of, minlength=L)
            Cm = np.zeros((L, X.shape[1]))
            np.add.at(Cm, leaf_of, X)
            Cn = norm_rows(Cm / sizes[:, None])
            M = np.zeros((L, y.max() + 1), dtype=np.int64)
            np.add.at(M, (leaf_of, y), 1)
            oracle = adjusted_rand_score(y, M.argmax(1)[leaf_of])
            dist, j = NearestNeighbors(n_neighbors=11).fit(Cn).kneighbors(Cn)
            sim = np.clip(1.0 - 0.5 * dist[:, 1:] ** 2, 1e-6, None)
            src = np.repeat(np.arange(L), 10)
            edges = list(zip(src.tolist(), j[:, 1:].ravel().tolist(), sim.ravel().astype(float).tolist()))
            lab, _ = dyf_rs.louvain_communities(L, edges, resolution=1.0)
            louv = adjusted_rand_score(y, np.asarray(lab)[leaf_of])
            res.append(
                {"seed": seed, "leaves": L, "oracle_ari": oracle, "louvain_ari": louv, "t": time.perf_counter() - t}
            )
            log(
                f"  tree {name:13s} seed={seed} leaves={L:5d} oracle={oracle:.4f} louvain={louv:.4f} "
                f"({time.perf_counter() - t:.1f}s)"
            )
        out[name] = res
    return out


def main():
    label = sys.argv[1]
    parts = sys.argv[2:] or ["accuracy", "speed", "tree"]
    log(f"build={label} dyf_rs file={dyf_rs.__file__}")
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    mine = allres.setdefault(label, {})
    for part in parts:
        log(f"\n== {part}")
        mine[part] = {"accuracy": accuracy, "speed": speed, "tree": trees}[part]()
        OUT.write_text(json.dumps(allres, indent=1))
    log(f"wrote {OUT}")


if __name__ == "__main__":
    main()

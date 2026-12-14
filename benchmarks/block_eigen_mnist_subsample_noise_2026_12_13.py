"""Is MNIST's Louvain drop under the block eigensolver systematic, or subsample noise?

The gate (block_eigen_solver_checks_2026_12_13.py) failed one cell: MNIST Louvain ARI
0.581 -> 0.534 with the new solver, while MNIST's leaf-majority ARI rose (+0.009). The
new trees do not vary with the seed, so the gate's seed range cannot say how large a
difference noise makes. This builds both solvers' trees on the same subsamples.

    python block_eigen_mnist_subsample_noise_2026_12_13.py <label>     # once per build
    python block_eigen_mnist_subsample_noise_2026_12_13.py --compare

Rule, fixed before running either build:
  5 fixed random 95% subsamples of MNIST (rng 20261213), build_dyf_tree seed 42, the
  gate's bench pipeline (tree params from n, leaf centroids, cosine kNN k=10, Louvain
  res 1). The drop is SYSTEMATIC iff new mean Louvain ARI < old mean - 2 * SE of the
  difference (Welch, unpaired). Otherwise it is within subsample noise. This interprets
  the gate's tree rule; it does not replace it. Oracle ARI reported alongside.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from block_eigen_solver_checks_2026_12_13 import load, log, norm_rows, tree_params  # noqa: E402

OUT = Path(__file__).with_name("block_eigen_mnist_subsample_noise_2026_12_13_results.json")
N_SUB, FRAC, RNG_SEED, TREE_SEED = 5, 0.95, 20261213, 42


def res_hash(idx):
    return hashlib.sha256(idx.tobytes()).hexdigest()[:16]


def score(X, y):
    import dyf_rs
    from sklearn.metrics import adjusted_rand_score
    from sklearn.neighbors import NearestNeighbors

    from dyf import build_dyf_tree
    from dyf.dyf_tree import _collect_leaves

    n = len(X)
    tree = build_dyf_tree(X, seed=TREE_SEED, **tree_params(n))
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
    return L, oracle, adjusted_rand_score(y, np.asarray(lab)[leaf_of])


def run(label):
    X, y = load("mnist")
    X = np.ascontiguousarray(X, dtype=np.float32)
    _, y = np.unique(y, return_inverse=True)
    rng = np.random.default_rng(RNG_SEED)
    m = int(FRAC * len(X))
    res = []
    for s in range(N_SUB):
        idx = np.sort(rng.choice(len(X), size=m, replace=False))
        t = time.perf_counter()
        L, oracle, louv = score(X[idx], y[idx])
        res.append(
            {
                "sub": s,
                "idx_hash": hashlib.sha256(idx.tobytes()).hexdigest()[:16],
                "leaves": L,
                "oracle_ari": oracle,
                "louvain_ari": louv,
            }
        )
        log(
            f"  {label} sub={s} idx={res_hash(idx)} leaves={L} oracle={oracle:.4f} louvain={louv:.4f} "
            f"({time.perf_counter() - t:.1f}s)"
        )
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    allres[label] = res
    OUT.write_text(json.dumps(allres, indent=1))


def compare():
    allres = json.loads(OUT.read_text())
    old, new = allres["old_power_iteration_0.12.0"], allres["new_block_solver"]
    assert [r["idx_hash"] for r in old] == [r["idx_hash"] for r in new], "subsamples differ"
    for key in ("louvain_ari", "oracle_ari"):
        a = np.array([r[key] for r in old])
        b = np.array([r[key] for r in new])
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        diff = b.mean() - a.mean()
        print(
            f"{key:12s} old {a.mean():.4f} (sd {a.std(ddof=1):.4f}) new {b.mean():.4f} "
            f"(sd {b.std(ddof=1):.4f}) diff {diff:+.4f} SE {se:.4f} z {diff / se if se else float('nan'):+.2f}"
        )
        print(f"             per subsample old {np.round(a, 4).tolist()} new {np.round(b, 4).tolist()}")
        if key == "louvain_ari":
            verdict = "SYSTEMATIC" if diff < -2 * se else "within subsample noise"
            print(f"  -> verdict (rule): {verdict}")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare()
    else:
        run(sys.argv[1])

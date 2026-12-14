"""Do bridge candidates earn their place in get_kmeans_init?

⚠ Historical: ran 2026-12-14 against dyf 3a6bdd3. The result removed `get_kmeans_init`, so this
no longer imports against later dyf; check out 3a6bdd3 to rerun. Results in the sibling JSON.

`get_kmeans_init` returns k-means/IVF starting centroids: farthest-point sampling restricted to
"stable" LSH bridge points (bridges in >= 3 of 5 seeded fits). The same bridge restriction lost
BridgeIndex recall on all three corpora (super_connector_seed_value_2026_12_14.py). Its
docstring claims "+1% recall improvement over standard k-means++" and "17-24% fewer bucket
probes needed for same recall"; neither has a source in the repo.

Outcome: IVF recall@10 after sklearn KMeans(n_clusters=nlist, init=<arm>, n_init=1) to
convergence. 500 held-out queries, exact rerank inside the probed lists, true neighbours by
cosine over the base set. nlist=100 on ~9.5k base points; nprobe in {1, 4, 10}. Three seeds
(seed drives the held-out split, the init and the k-means). Also: final inertia, init time.

Arms:
  shipped   get_kmeans_init(X, nlist) as released (stable bridge candidates)
  fps_all   farthest-point over all points: select_orthogonal_anchors(X, nlist)
  kmeanspp  sklearn's default k-means++
  random    nlist uniformly random points

Pre-registered (written before the first run):
  * Bridge candidates earn their place iff shipped - fps_all >= +0.01 recall@10 at nprobe=4 on
    >= 2 of the 3 sets. Otherwise get_kmeans_init drops the bridge restriction.
  * The "+1% over k-means++" claim is read as shipped - kmeanspp at nprobe=4 (>= +0.01 on
    >= 2 of 3 to stand). If k-means++ also matches or beats fps_all (within 0.01 on all three),
    get_kmeans_init adds nothing over sklearn's default and is a removal candidate.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import KMeans

from dyf import get_kmeans_init, select_orthogonal_anchors

INTENT = Path.home() / ".cache/dyf_intent_bench"
SEC = Path("/Users/jdonaldson/Projects/sec10quant/data/filing_embeddings.npz")
OUT = Path(__file__).with_name("kmeans_init_bridge_candidates_2026_12_14_results.json")
N, NQ, NLIST, NPROBES, SEEDS, K = 10_000, 500, 100, (1, 4, 10), (42, 0, 7), 10


def norm_rows(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def load(name):
    X = np.load(SEC)["embeddings"] if name == "sec10quant" else np.load(INTENT / f"{name}_X.npy")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(X), N, replace=False)) if len(X) > N else np.arange(len(X))
    return norm_rows(X[idx])


def ivf_recall(base, queries, centers, labels, truth, nprobe):
    lists = [np.where(labels == c)[0] for c in range(len(centers))]
    d2 = ((queries[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    probe = np.argsort(d2, axis=1)[:, :nprobe]
    hits, cands = 0, 0
    for q in range(len(queries)):
        cand = np.concatenate([lists[c] for c in probe[q]])
        cands += len(cand)
        hits += len(np.intersect1d(cand, truth[q]))
    return hits / (K * len(queries)), cands / len(queries)


def run(name):
    X = load(name)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        queries, base = X[perm[:NQ]], X[perm[NQ:]]
        truth = np.argsort(-(queries @ base.T), axis=1)[:, :K]
        inits = {}
        t = time.perf_counter()
        inits["shipped"] = get_kmeans_init(base, nlist=NLIST, seed=seed)
        t_ship = time.perf_counter() - t
        t = time.perf_counter()
        inits["fps_all"] = base[select_orthogonal_anchors(base, NLIST, seed=seed).indices]
        t_fps = time.perf_counter() - t
        inits["kmeanspp"] = "k-means++"
        inits["random"] = base[rng.choice(len(base), NLIST, replace=False)]
        for arm, init in inits.items():
            km = KMeans(n_clusters=NLIST, init=init, n_init=1, random_state=seed).fit(base)
            row = {
                "set": name,
                "seed": seed,
                "arm": arm,
                "inertia": float(km.inertia_),
                "iters": int(km.n_iter_),
                "init_s": t_ship if arm == "shipped" else (t_fps if arm == "fps_all" else 0.0),
            }
            for p in NPROBES:
                r, c = ivf_recall(base, queries, km.cluster_centers_, km.labels_, truth, p)
                row[f"recall_np{p}"] = r
                row[f"cands_np{p}"] = c
            print(json.dumps(row), flush=True)
            rows.append(row)
    return rows


if __name__ == "__main__":
    sets = sys.argv[1:] or ["banking77", "ag_news", "sec10quant"]
    allrows = []
    for s in sets:
        allrows += run(s)
    OUT.write_text(json.dumps(allrows, indent=1))
    df = pl.DataFrame(allrows)
    cols = ["recall_np1", "recall_np4", "recall_np10", "cands_np4", "inertia", "iters", "init_s"]
    with pl.Config(tbl_rows=20, tbl_cols=12, float_precision=4):
        print(df.group_by("set", "arm").agg(pl.col(cols).mean()).sort("set", "arm"))

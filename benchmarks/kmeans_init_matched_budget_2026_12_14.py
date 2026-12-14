"""Follow-up to kmeans_init_bridge_candidates_2026_12_14.py: recall at MATCHED candidate budget.

⚠ Historical: ran 2026-12-14 against dyf 3a6bdd3. The result removed `get_kmeans_init`, so this
no longer imports against later dyf; check out 3a6bdd3 to rerun. Results in the sibling JSON.

The first probe compared IVF recall at a fixed nprobe, and the farthest-point inits (shipped and
fps_all) scanned ~520-600 candidates per query at nprobe=4 against ~430 for k-means++: their
lists are less balanced (centroids on outliers, big central lists), so each probe reads more.
Fixed-nprobe recall therefore partly measures the extra scanning.

Here each arm's recall-vs-candidates curve is traced over nprobe = 1..20 and linearly
interpolated at fixed candidate budgets (300 / 500 / 1000 points scanned per query). Same
data, splits, seeds and arms as the first probe.

Pre-registered (written before the first run):
  * "+1% over k-means++" stands iff shipped - kmeanspp >= +0.01 at the 500 budget on >= 2 of 3.
  * Bridge candidates earn their place iff shipped - fps_all >= +0.01 at 500 on >= 2 of 3.
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).parent))
from kmeans_init_bridge_candidates_2026_12_14 import NLIST, NQ, SEEDS, K, ivf_recall, load  # noqa: E402

from dyf import get_kmeans_init, select_orthogonal_anchors  # noqa: E402

OUT = Path(__file__).with_name("kmeans_init_matched_budget_2026_12_14_results.json")
BUDGETS = (300, 500, 1000)


def run(name):
    X = load(name)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        queries, base = X[perm[:NQ]], X[perm[NQ:]]
        truth = np.argsort(-(queries @ base.T), axis=1)[:, :K]
        inits = {
            "shipped": get_kmeans_init(base, nlist=NLIST, seed=seed),
            "fps_all": base[select_orthogonal_anchors(base, NLIST, seed=seed).indices],
            "kmeanspp": "k-means++",
            "random": base[rng.choice(len(base), NLIST, replace=False)],
        }
        for arm, init in inits.items():
            km = KMeans(n_clusters=NLIST, init=init, n_init=1, random_state=seed).fit(base)
            curve = [ivf_recall(base, queries, km.cluster_centers_, km.labels_, truth, p) for p in range(1, 21)]
            rec = np.array([r for r, _ in curve])
            cands = np.array([c for _, c in curve])
            sizes = np.bincount(km.labels_, minlength=NLIST)
            row = {"set": name, "seed": seed, "arm": arm, "list_size_cv": float(sizes.std() / sizes.mean())}
            for b in BUDGETS:
                row[f"recall_at_{b}"] = float(np.interp(b, cands, rec))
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
    cols = [f"recall_at_{b}" for b in BUDGETS] + ["list_size_cv"]
    with pl.Config(tbl_rows=20, tbl_cols=12, float_precision=4):
        print(df.group_by("set", "arm").agg(pl.col(cols).mean()).sort("set", "arm"))

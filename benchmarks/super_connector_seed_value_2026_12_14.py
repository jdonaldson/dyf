"""Do super connectors earn their place as BridgeIndex anchor seeds?

⚠ Historical: ran 2026-12-14 against dyf 0dc4f6c (dyf-rs 0.13.0). The result removed
`find_super_connectors` and `BridgeIndex.get_super_connectors`, so this no longer imports
against later dyf; check out 0dc4f6c to rerun. Results in the sibling `_results.json`, which
used the evaluator that capped recall at 0.9; `_uncapped_results.json` is the same run on
0dc4f6c with the evaluate_recall fix patched in (uncapped means 0.956 / 0.860 / 0.834 shipped,
0.979 / 0.918 / 0.945 fps_all). Verdicts unchanged.

Result: seeding failed the rule (banking77 +0.007 vs no seeds and +0.001 vs random seeds;
sec10quant -0.065; ag_news found none). fps_all beat shipped on all three sets
(0.891 / 0.861 / 0.877 vs 0.875 / 0.815 / 0.788), so BridgeIndex now uses it.

`find_super_connectors` has one consumer: `BridgeIndex.fit` passes its indices as the seeds of
farthest-point anchor selection. Its docstring claims "10x better coverage efficiency than
random anchors". On a planted-bridge fixture it recovers no planted bridges on either dyf-rs
0.12.0 or 0.13.0 (scratchpad trace 2026-12-14), so before repairing the detector, measure
whether the seeding moves the consumer's outcome at all.

Outcome: BridgeIndex.evaluate_recall@10 (in-corpus queries, brute-force ground truth), with
n_anchors=200, n_query_anchors=10, expansion_k=200, over 3 seeds, on 10k-point samples.

Arms (all hold expansion and probe counts fixed; only the anchor set differs):
  shipped      BridgeIndex.fit as released (super-connector seeds, bridge candidates)
  no_seed      farthest-point over the same bridge candidates, no seeds
  rand_seed    same, seeded with random bridge points, as many as there were super connectors
  fps_all      farthest-point over all points, no seeds
  random       200 uniformly random anchors

Pre-registered (written before the first run):
  * Seeding earns its place iff shipped - no_seed >= +0.01 recall on >= 2 of the 3 real sets
    AND shipped - rand_seed >= +0.01 on those same sets (else it is the seed count, not the
    super connectors). Otherwise the fix is to drop the seeding, not repair the detector.
  * The "10x coverage vs random anchors" claim is read as shipped vs random recall.
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from dyf import DensityClassifier
from dyf.rag import BridgeIndex, _precompute_neighborhoods, _relative_bridge_threshold, select_orthogonal_anchors

INTENT = Path.home() / ".cache/dyf_intent_bench"
SEC = Path("/Users/jdonaldson/Projects/sec10quant/data/filing_embeddings.npz")
OUT = Path(__file__).with_name("super_connector_seed_value_2026_12_14_results.json")
N, A, SEEDS = 10_000, 200, (42, 0, 7)


def norm_rows(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def load(name):
    rng = np.random.default_rng(0)
    if name == "sec10quant":
        X = np.load(SEC)["embeddings"]
    else:
        X = np.load(INTENT / f"{name}_X.npy")
    idx = rng.choice(len(X), min(N, len(X)), replace=False) if len(X) > N else np.arange(len(X))
    return norm_rows(X[np.sort(idx)])


def recall_for(index, X, anchors, seed):
    index._anchor_indices = np.asarray(anchors, dtype=np.int64)
    index._anchor_embeddings = X[index._anchor_indices]
    index._neighborhoods = _precompute_neighborhoods(index._anchor_indices, X, index.expansion_k)
    return index.evaluate_recall(n_queries=300, k=10, seed=seed)["recall"]


def run(name):
    X = load(name)
    n, d = X.shape
    rows = []
    for seed in SEEDS:
        idx = BridgeIndex(n_anchors=A, n_query_anchors=10, expansion_k=200, seed=seed)
        idx.fit(X, verbose=False)
        r_ship = idx.evaluate_recall(n_queries=300, k=10, seed=seed)["recall"]
        sc = idx.get_super_connectors().indices
        clf = DensityClassifier(embedding_dim=d, num_bits=idx.global_num_bits, seed=seed)
        clf.fit(X)
        bridges = np.asarray(clf.analyze_bridges(X, bridge_threshold=_relative_bridge_threshold(clf)).bridge_indices)
        empty = np.array([], dtype=np.int64)
        no_seed = select_orthogonal_anchors(X, A, seed_indices=empty, candidate_indices=bridges, seed=seed).indices
        rs = (
            np.random.default_rng(seed).choice(bridges, min(len(sc), len(bridges)), replace=False) if len(sc) else empty
        )
        rand_seed = select_orthogonal_anchors(X, A, seed_indices=rs, candidate_indices=bridges, seed=seed).indices
        fps_all = select_orthogonal_anchors(X, A, seed_indices=empty, candidate_indices=np.arange(n), seed=seed).indices
        rand = np.random.default_rng(seed).choice(n, A, replace=False)
        row = {
            "set": name,
            "seed": seed,
            "n_super": int(len(sc)),
            "shipped": r_ship,
            "no_seed": recall_for(idx, X, no_seed, seed),
            "rand_seed": recall_for(idx, X, rand_seed, seed),
            "fps_all": recall_for(idx, X, fps_all, seed),
            "random": recall_for(idx, X, rand, seed),
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    sets = sys.argv[1:] or ["ag_news", "banking77", "sec10quant"]
    allrows = []
    for s in sets:
        allrows += run(s)
    OUT.write_text(json.dumps(allrows, indent=1))
    df = pl.DataFrame(allrows)
    print(df.group_by("set").agg(pl.col("n_super", "shipped", "no_seed", "rand_seed", "fps_all", "random").mean()))

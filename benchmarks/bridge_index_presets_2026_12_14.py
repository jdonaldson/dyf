"""Re-measure the BridgeIndex tuning presets quoted in the dyf.rag module docstring.

The docstring quoted "~87% / ~97% / ~98.6% recall" for three presets with no corpus, size or
source, measured (if ever) with the bridge-candidate anchors removed on 2026-12-14. This
measures the current farthest-point anchors on 30k-point samples (all of banking77, which has
fewer), recall@10 over 300 in-corpus queries via BridgeIndex.evaluate_recall, one seed.
"""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from dyf import BridgeIndex

INTENT = Path.home() / ".cache/dyf_intent_bench"
SEC = Path("/Users/jdonaldson/Projects/sec10quant/data/filing_embeddings.npz")
OUT = Path(__file__).with_name("bridge_index_presets_2026_12_14_results.json")
N = 30_000
PRESETS = {
    "speed": dict(n_anchors=1000, n_query_anchors=10, expansion_k=200),
    "balanced": dict(n_anchors=1500, n_query_anchors=20, expansion_k=400),
    "quality": dict(n_anchors=1500, n_query_anchors=30, expansion_k=500),
}


def load(name):
    X = np.load(SEC)["embeddings"] if name == "sec10quant" else np.load(INTENT / f"{name}_X.npy")
    idx = np.sort(np.random.default_rng(0).choice(len(X), N, replace=False)) if len(X) > N else np.arange(len(X))
    X = np.asarray(X[idx], dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


rows = []
for name in ("banking77", "ag_news", "sec10quant"):
    X = load(name)
    for preset, kw in PRESETS.items():
        t = time.perf_counter()
        idx = BridgeIndex(seed=42, **kw).fit(X, verbose=False)
        fit_s = time.perf_counter() - t
        m = idx.evaluate_recall(n_queries=300, k=10, seed=42)
        row = {"set": name, "n": len(X), "preset": preset, **m, "fit_s": fit_s}
        print(json.dumps(row), flush=True)
        rows.append(row)
OUT.write_text(json.dumps(rows, indent=1))
with pl.Config(tbl_rows=20, float_precision=3):
    print(pl.DataFrame(rows).select("set", "n", "preset", "recall", "avg_candidates", "fit_s"))

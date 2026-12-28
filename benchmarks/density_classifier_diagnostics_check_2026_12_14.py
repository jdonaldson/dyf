"""Re-check four DensityClassifier diagnostics on dyf-rs 0.13.0 before filing them as issues.

Fit as sec10quant's lifecycle script does (Rust classifier, 10 bits), on 20k sec10quant
paragraph embeddings, and report:
  1. get_isolation_scores() length after a default fit (skip_isolation defaults to true)
  2. stage1_variance_explained (code divides the top-k eigenvalue sum by itself + 0.001)
  3. fraction of points with bridge_persistence > 0 at relative_threshold=0.8 (the script's
     `is_bridge`; its `bridge_frac` read 1.000 on every fit in the 2026-12-13 probe)
  4. recovery_depth distribution from multi_resolution_analysis(dense_threshold=10)
Plus, for 2, the true explained fraction (top-10 eigenvalues / trace) from numpy.
"""

import numpy as np
from dyf_rs import DensityClassifier

SEC = "/Users/jdonaldson/Projects/sec10quant/data/filing_embeddings.npz"
X = np.load(SEC)["embeddings"]
X = X[np.sort(np.random.default_rng(0).choice(len(X), 20_000, replace=False))].astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)

clf = DensityClassifier(embedding_dim=X.shape[1], num_bits=10, seed=0)
clf.fit(X)
try:  # dyf-rs <= 0.13.0 returned an empty array here; 0.14.0 raises instead
    got = f"len {len(clf.get_isolation_scores())} of {len(X)}"
except ValueError as e:
    got = f"raises ValueError: {e}"
print(f"1. isolation scores after fit(): {got}; has_isolation_scores={clf.has_isolation_scores()}")

stats = clf.report()
s1 = stats.stage1_variance_explained
Xc = X - X.mean(0)
ev = np.linalg.eigvalsh(Xc.T @ Xc)[::-1]
print(f"2. stage1_variance_explained {s1}; true top-10 / trace = {ev[:10].sum() / ev.sum():.3f}")

bp = clf.bridge_persistence(X, relative_threshold=0.8)
p = np.asarray(bp.bridge_persistence)
print(f"3. bridge_persistence > 0: {(p > 0).mean():.4f}; values {np.unique(p, return_counts=True)}")

mra = clf.multi_resolution_analysis(dense_threshold=10)
r = np.asarray(mra.recovery_depth)
print(f"4. recovery_depth values {dict(zip(*np.unique(r, return_counts=True)))}")

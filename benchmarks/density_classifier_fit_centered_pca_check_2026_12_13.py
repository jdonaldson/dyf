"""Check dyf-rs DensityClassifier.fit_centered_pca against the arm that was validated.

The validated arm ("rawpca_c" in density_classifier_consumer_scores_probe_2026_12_13.py)
was numpy: exact eigh of the centred covariance of the normalised rows, bits split at
w . mean. This checks that the Rust fit reproduces it, does not depend on the seed, and
how long it takes at sec10quant's full size, against fit() and fit_raw_pca().
"""

import time

import numpy as np

import dyf

EMB = "/Users/jdonaldson/Projects/sec10quant/data/filing_embeddings.npz"
BITS = 10

X = np.load(EMB)["embeddings"].astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
n, d = X.shape

# numpy reference on 30k rows (as in the probe)
S = X[:30000]
mu = S.mean(0)
ev, V = np.linalg.eigh(((S - mu).T @ (S - mu)).astype(np.float64))
E = V[:, np.argsort(ev)[::-1][:BITS]].T.astype(np.float32)

clf = dyf.DensityClassifier(embedding_dim=d, num_bits=BITS, seed=31)
clf.fit_centered_pca(S)
W = np.asarray(clf.get_hyperplanes())
off = np.asarray(clf.get_offsets())
cos = np.abs((W * E).sum(1))
print("|cos| Rust rows vs numpy exact eigh:", np.round(cos, 4))
assert cos.min() > 0.999, "Rust centred fit does not reproduce the exact eigenvectors"
assert np.allclose(off, W @ mu, atol=1e-5), "offsets are not w . mean"
ref = ((off < (S @ W.T)).astype(np.uint64) << np.arange(BITS, dtype=np.uint64)).sum(1)
got = np.asarray(clf.get_bucket_ids(), dtype=np.uint64)
print(f"bucket ids equal to numpy mean split of the returned hyperplanes: {(ref == got).mean():.5f}")
assert (ref == got).mean() > 0.9999

other = dyf.DensityClassifier(embedding_dim=d, num_bits=BITS, seed=7)
other.fit_centered_pca(S)
same = (np.asarray(other.get_bucket_ids()) == got).mean()
print(f"seed 31 vs seed 7 identical buckets: {same:.5f}")
assert same > 0.9999

for name, f in [
    ("fit()", lambda c: c.fit(X)),
    ("fit_raw_pca()", lambda c: c.fit_raw_pca(X)),
    ("fit_centered_pca()", lambda c: c.fit_centered_pca(X)),
]:
    ts = []
    for _ in range(3):
        c = dyf.DensityClassifier(embedding_dim=d, num_bits=BITS, seed=31)
        t = time.perf_counter()
        f(c)
        ts.append(time.perf_counter() - t)
    occ = len(np.unique(np.asarray(c.get_bucket_ids())))
    print(f"{name:20s} n={n:,} d={d}: {min(ts):.2f}-{max(ts):.2f}s  occupied buckets={occ}")

"""Diagnosis after small_node_pca_same_tree_and_speed_test_2026_12_28.py failed: which nodes differ, why, and who is right?

Every internal node of the OLD build's tree is fitted by both wheels on the same rows. Where the groups differ, both are compared with
a double-precision SVD of the node: the gap between neighbouring eigenvalues, how far each set of directions is from exact, and how
close the moved points sit to the cut. Also counts nodes of at most d/2 points with (nearly) missing directions: those are declined
by the shortcut and computed twice.

Usage: ... DATASET...      (fit mode is internal)
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

OUT = Path.home() / ".cache/dyf_small_node_pca_2026_12_28"


def fit(name, m):
    import dyf_rs
    import one_bit_centred_default_test_2026_12_27 as one

    import dyf

    X, which = one.load(name)[0], Path(dyf_rs.__file__).parents[1].name
    nodes = OUT / f"diag_{name}_{m}_nodes.npz"
    if which == "old":
        rows, todo = [], [dyf.build_dyf_tree(X, one.DEPTH, 3, int(m))]
        while todo:
            t = todo.pop()
            if t["children"]:
                rows.append(t["indices"])
                todo.extend(t["children"])
        np.savez(nodes, idx=np.concatenate(rows), cut=np.cumsum([len(r) for r in rows]))
    z = np.load(nodes)
    ids, W, ev = [], [], []
    for i in np.split(z["idx"], z["cut"][:-1]):
        c = dyf_rs.DensityClassifier(embedding_dim=X.shape[1], num_bits=3, seed=42, skip_isolation=True)
        c.fit_raw_pca(X[i])
        ids.append(np.asarray(c.get_bucket_ids()))
        W.append(np.asarray(c.get_hyperplanes(), np.float32))
        ev.append(np.asarray(c.get_eigenvalues()))
    np.savez(OUT / f"diag_{name}_{m}_{which}.npz", ids=np.concatenate(ids), W=np.stack(W), ev=np.stack(ev))


def report(name, m):
    import one_bit_centred_default_test_2026_12_27 as one

    X = one.load(name)[0]
    d = X.shape[1]
    z, a, b = (np.load(OUT / f"diag_{name}_{m}_{w}.npz") for w in ("nodes", "old", "new"))
    A, B, ea, eb, ia, ib = (  # noqa: F841
        a["W"],
        b["W"],
        a["ev"],
        b["ev"],
        np.split(a["ids"], z["cut"][:-1]),
        np.split(b["ids"], z["cut"][:-1]),
    )
    size = np.diff(np.concatenate([[0], z["cut"]]))
    small = size <= d // 2
    declined = small & (ea.min(1) <= 1e-4 * ea[:, 0])
    bad = [j for j in range(len(size)) if (ia[j] != ib[j]).any()]
    print(
        f"\n{name} min_leaf {m}: {len(size)} split nodes, {small.sum()} small, {declined.sum()} declined (holding {size[declined].sum() / max(1, size[small].sum()):.1%} of small-node rows); {len(bad)} differ, {sum(size[j] > d // 2 for j in bad)} of them large"
    )
    idx = np.split(z["idx"], z["cut"][:-1])
    for j in bad[:12]:
        R = X[idx[j]].astype(np.float64)
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        _, s, V = np.linalg.svd(R - R.mean(0), full_matrices=False)
        e = s**2
        gap = [(e[c] - e[c + 1]) / e[0] if c + 1 < len(e) else 0 for c in range(3)]
        truth = (R @ V[:3].T > 0) * 1
        err = [[1 - abs(float(M[j][c] @ V[c]) / max(np.linalg.norm(M[j][c]), 1e-30)) for c in range(3)] for M in (A, B)]
        wrong = [
            [int(min((((i >> c) & 1) != truth[:, c]).sum(), (((i >> c) & 1) == truth[:, c]).sum())) for c in range(3)]
            for i in (ia[j], ib[j])
        ]
        flips = [int((((ia[j] ^ ib[j]) >> c) & 1).sum()) for c in range(3)]
        moved = ia[j] != ib[j]
        print(
            f"  n {size[j]:4d}  eigen/top {np.round(e[:4] / e[0], 5)}  gaps {np.array2string(np.array(gap), precision=1)}  bits differing {flips}"
            f"\n         1-|cos| to exact, old {np.array2string(np.array(err[0]), precision=1)} new {np.array2string(np.array(err[1]), precision=1)}; points off the exact side, old {wrong[0]} new {wrong[1]}; closest |projection| of a moved point {np.abs(R[moved] @ V[:3].T).min():.1e}",
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3])
    else:
        for n in sys.argv[1:]:
            name, m = n.split(":")
            for w in ("old", "new"):
                subprocess.run(
                    [sys.executable, __file__, "fit", name, m],
                    env=dict(os.environ, PYTHONPATH=str(OUT / w)),
                    check=True,
                )
            report(name, m)

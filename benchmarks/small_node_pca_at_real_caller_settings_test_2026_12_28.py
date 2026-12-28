"""Is dyf-core's small-node shortcut (branch perf/small-node-pca) worth having at the settings callers actually use?

Replaces the exact-match criteria of small_node_pca_same_tree_and_speed_test_2026_12_28.py, which the same build FAILED and which
stay on record. Justin has since said nothing depends on getting the same tree. New criteria, written after that failure and before
any run of this script, judged on data the Rust change has not been run on. Same two wheels, unmodified dyf Python builder.

Settings (levels, bits, minimum leaf)     ingest 4/3/5 (dyf's indexing defaults), dense 16/3/12 (DenseSearch defaults): MNIST,
Fashion-MNIST, AG News, CIFAR-100, DailyDialog, at most 100,000 points each.   filings 4/4/10: sec10quant's own 229,243 x 768.

CRITERIA
  RIGHT CUTS   up to 300 random nodes per tree with n <= d / 2, against a double-precision SVD, skipping directions whose eigenvalue
               is within 1% (of the largest) of a neighbour, where the choice is arbitrary: no point on the wrong side of a cut
               unless its exact distance from the cut is under 1e-5.
  RECALL       recall@32 at 1% and 3% scanned, new minus old: no worse than -.005 for any set and setting.
  WORTH IT     median speedup of the 11 set-and-setting pairs at least 1.3x, and filings at least 1.1x.
  NO HARM      no pair where new is slower than old by more than 3% AND by more than old differs from itself.
Time: best over 3 rounds of alternating processes (old, old again, new); default threads.

Usage: ... all | show       (worker mode is internal)
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path.home() / ".cache/dyf_small_node_pca_2026_12_28"
PAIRS = [
    (s, c) for c in ("ingest", "dense") for s in ("mnist", "fashion_mnist", "ag_news", "cifar100", "dailydialog")
] + [("filings", "filings")]
CONFIG = {"ingest": (4, 3, 5), "dense": (16, 3, 12), "filings": (4, 4, 10)}


def load(name):
    import centred_cut_default_gate_2026_12_27 as gate

    if name != "filings":
        return gate.load(name)
    X = np.load(gate.PROJ / "sec10quant/data/filing_embeddings.npz")["embeddings"].astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    q = np.zeros(len(X), bool)
    q[np.random.default_rng(1).choice(len(X), 1000, replace=False)] = True
    return np.ascontiguousarray(X[~q]), X[q]


def cuts(X, nodes, bits):
    """Points on the wrong side of an exact cut, and the largest exact distance from the cut among them."""
    import dyf_rs

    d, wrong, far, points = X.shape[1], 0, 0.0, 0
    small = [i for i in nodes if bits < len(i) <= d // 2]
    pick = np.random.default_rng(0).permutation(len(small))[:300]
    for j in pick:
        c = dyf_rs.DensityClassifier(embedding_dim=d, num_bits=bits, seed=42, skip_isolation=True)
        c.fit_raw_pca(X[small[j]])
        R = X[small[j]].astype(np.float64)
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        _, s, V = np.linalg.svd(R - R.mean(0), full_matrices=False)
        e, W = s**2 / s[0] ** 2, np.asarray(c.get_hyperplanes(), np.float64)
        for b in range(min(bits, len(W))):
            if e[b] < 1e-3 or (b and e[b - 1] - e[b] < 0.01) or (b + 1 < len(e) and e[b] - e[b + 1] < 0.01):
                continue
            p = R @ (V[b] * np.sign(V[b] @ W[b]))
            off = (p > 0) != ((np.asarray(c.get_bucket_ids()) >> b) & 1).astype(bool)
            wrong, points = wrong + int(off.sum()), points + len(p)
            far = max(far, float(np.abs(p[off]).max(initial=0)))
    return dict(nodes=len(pick), small=len(small), checked=points, wrong=wrong, farthest=far)


def worker(name, config, full):
    import centred_cut_default_gate_2026_12_27 as gate
    import dyf_rs

    import dyf

    X, Q = load(name)
    depth, bits, m = CONFIG[config]
    t = time.perf_counter()
    tree = dyf.build_dyf_tree(X, depth, bits, m)
    res = dict(module=dyf_rs.__file__, seconds=time.perf_counter() - t)
    if full:
        leaves, nodes, todo = [], [], [tree]
        while todo:
            v = todo.pop()
            (nodes if v["children"] else leaves).append(v["indices"])
            todo.extend(v["children"])
        cen = np.stack([X[v].mean(0) for v in leaves])
        cen /= np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-9)
        nn = np.argpartition(-(Q @ X.T), 32, 1)[:, :32]
        res.update(
            leaves=len(leaves),
            n=len(X),
            recall=float(gate.recall(np.argsort(-(Q @ cen.T), 1, kind="stable"), leaves, nn, len(X)).mean()),
            cuts=cuts(X, nodes, bits),
        )
    print("RESULT" + json.dumps(res))


def run():
    for name, config in PAIRS:
        got = {"old A": [], "old B": [], "new": []}
        for r in range(3):
            for arm in np.random.default_rng(r).permutation(list(got)):
                which = arm.split()[0]
                p = subprocess.run(
                    [sys.executable, __file__, "worker", name, config, str(int(r == 0 and arm != "old B"))],
                    env=dict(os.environ, PYTHONPATH=str(OUT / which)),
                    capture_output=True,
                    text=True,
                )
                assert p.returncode == 0, p.stderr
                v = json.loads(p.stdout.split("RESULT")[1])
                assert Path(v["module"]).parents[1] == OUT / which
                got[arm].append(v)
        s = {a: min(v["seconds"] for v in g) for a, g in got.items()}
        full = {a: next(v for v in got[a] if "recall" in v) for a in ("old A", "new")}
        old = min(s["old A"], s["old B"])
        print(
            f"{name:13s} {config:7s} {old:.2f} > {s['new']:.2f} s ({old / s['new']:.2f}x; old vs itself {max(s['old A'], s['old B']) / old:.3f})  recall {full['old A']['recall']:.4f} > {full['new']['recall']:.4f}  leaves {full['old A']['leaves']} > {full['new']['leaves']}  wrong side: old {full['old A']['cuts']} new {full['new']['cuts']}",
            flush=True,
        )
        (OUT / f"caller_{name}_{config}.json").write_text(
            json.dumps(
                dict(seconds={a: [v["seconds"] for v in g] for a, g in got.items()}, old=full["old A"], new=full["new"])
            )
        )


def show():
    x, d, right, harm = {}, {}, True, []
    for k in PAIRS:
        r = json.loads((OUT / f"caller_{k[0]}_{k[1]}.json").read_text())
        s = {a: min(v) for a, v in r["seconds"].items()}
        old = min(s["old A"], s["old B"])
        x[k], d[k] = old / s["new"], r["new"]["recall"] - r["old"]["recall"]
        right &= r["new"]["cuts"]["farthest"] < 1e-5
        if s["new"] / old > max(1.03, max(s["old A"], s["old B"]) / old):
            harm.append(k)
    for c in CONFIG:
        v = [x[k] for k in PAIRS if k[1] == c]
        print(f"{c:8s} median {np.median(v):.2f}x, range {min(v):.2f}x to {max(v):.2f}x")
    word = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    print(
        f"right cuts {word(right)}; recall {word(min(d.values()) >= -0.005)} (worst {min(d.values()):+.4f}, best {max(d.values()):+.4f}); "
        f"worth it {word(np.median(list(x.values())) >= 1.3 and x['filings', 'filings'] >= 1.1)} (median {np.median(list(x.values())):.2f}x, filings {x['filings', 'filings']:.2f}x); no harm {word(not harm)} {harm}"
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    worker(a[1], a[2], a[3] == "1") if a[0] == "worker" else run() if a[0] == "all" else show()

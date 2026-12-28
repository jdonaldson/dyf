"""At dyf's defaults (3 bits per split, cut at 0), can sampled directions replace dyf-core's exact fit without losing quality?

Follows batched_matrix_product_cuts_hash_first_build_test_2026_12_28.py, which only tested one average cut per split.
dyf's own code is unmodified: a stand-in for dyf_rs.DensityClassifier is swapped in, normalising rows, choosing directions,
hashing and computing centroid similarities as the original does.

Fits   exact    dyf-core's fit_raw_pca
       fast     3 directions from at most 1,024 random points of the node: subspace iteration with 8 vectors, 4 rounds
       all      the same quick solver on every point (separates the solver from the sampling)
       random   3 random directions (control: a test that random directions pass cannot judge directions)
fast and random use seeds 0, 1, 2 and are averaged. Settings were fixed here without a sweep. All fits use the minimum leaf
size matched for `exact` in one_bit_centred_default_test_2026_12_27.py, whose data, recall and clustering scores are reused.

RULES (written before any run), fast against exact; all three needed
  SEARCH      8 sets: no set's recall worse than -.01, mean no worse than -.005.
  CLUSTERING  9 labelled sets, 3 leaf sizes: mean ARI change at least -.01, no set worse than -.05 (the earlier gate's limits).
  SPEED       the real build_dyf_tree on the 8 search sets, median of 3: median speedup >= 2x on one thread AND >= 1.5x with
              default threads, no set slower than exact in either. 627,409 arXiv points reported, not judged.
  VALID       random must fail SEARCH; if it passes CLUSTERING, clustering cannot tell directions apart and is only reported.

Usage: ... check | run DATASET... | time LABEL | show
"""

import json
import os
import sys
import time

import centred_cut_default_gate_2026_12_27 as gate
import dyf_rs
import numpy as np
import one_bit_centred_default_test_2026_12_27 as one

OUT, OLD = one.HOME / ".cache/dyf_fast_directions_three_bits_2026_12_28", one.OUT
EXACT = dyf_rs.DensityClassifier
RUNS = [("exact", 0), ("all", 0), *((f, s) for f in ("fast", "random") for s in (0, 1, 2))]
MODE = {"fit": "exact", "rng": None}


class Quick:
    def __init__(self, embedding_dim, num_bits=3, seed=42, skip_isolation=True):
        self.bits = num_bits

    def fit_raw_pca(self, X):
        n, d = X.shape
        rng, k = MODE["rng"], min(self.bits, d, n - 1)
        nrm = np.sqrt(np.einsum("ij,ij->i", X, X))
        Z = X / np.where(nrm > 0, nrm, 1)[:, None]
        if MODE["fit"] == "random":
            W = np.linalg.qr(rng.standard_normal((d, k)).astype(np.float32))[0]
            self.ev = np.zeros(k, np.float32)
        else:
            R = Z if n <= 1024 or MODE["fit"] == "all" else Z[rng.integers(0, n, 1024)]
            R = R - R.mean(0)
            V = rng.standard_normal((d, min(8, d))).astype(np.float32)
            for _ in range(4):
                V = np.linalg.qr(R.T @ (R @ V))[0]
            B = R @ V
            e, U = np.linalg.eigh(B.T @ B)
            W, self.ev = V @ U[:, ::-1][:, :k], e[::-1][:k]
        self.W = W.T
        self.ids = ((Z @ W > 0) << np.arange(k)).sum(1)
        self.sims = np.zeros(n, np.float32)
        for b in np.unique(self.ids):
            i = np.flatnonzero(self.ids == b)
            c = Z[i].mean(0)
            self.sims[i] = Z[i] @ (c / max(float(np.linalg.norm(c)), 1e-12))

    def get_bucket_ids(self):
        return self.ids

    def get_centroid_similarities(self):
        return self.sims

    def get_hyperplanes(self):
        return self.W

    def get_eigenvalues(self):
        return self.ev


def use(fit, seed=0):
    MODE.update(fit=fit, rng=np.random.default_rng(seed))
    dyf_rs.DensityClassifier = gate.DensityClassifier = EXACT if fit == "exact" else Quick


def leaves(t):
    return [t["indices"]] if not t["children"] else [v for c in t["children"] for v in leaves(c)]


def saved(name):
    return json.loads((OLD / f"{name}.json").read_text())["3bit_origin"]


def check():
    """The stand-in agrees with dyf-core where it should. No recall or clustering is read."""
    import dyf

    X, _, _ = one.load("clinc150")
    a = EXACT(embedding_dim=X.shape[1], num_bits=3, seed=42, skip_isolation=True)
    a.fit_raw_pca(X)
    use("all")
    b = Quick(X.shape[1])
    b.fit_raw_pca(X)
    A = np.asarray(a.get_hyperplanes())
    print("cosine of each direction with dyf-core's:", np.abs((A * b.W).sum(1) / np.linalg.norm(A, axis=1)).round(4))
    b.W = A
    Z = (X @ A.T > 0) @ (1 << np.arange(3))
    assert (Z == np.asarray(a.get_bucket_ids())).mean() > 0.999  # noqa: SIM300
    b.ids = np.asarray(a.get_bucket_ids())
    use("random")
    for fit in ("exact", "fast"):
        use(fit)
        L = leaves(dyf.build_dyf_tree(X, one.DEPTH, 3, saved("clinc150")["min_leaf"]))
        use(fit)
        M = one.tree(X, 3, saved("clinc150")["min_leaf"], False)
        assert sorted(map(len, L)) == sorted(map(len, M)) and sum(map(len, L)) == len(X)
        print(fit, "leaves", len(L), "saved exact count", saved("clinc150")["leaves"])


def run(name):
    X, Q, y = one.load(name)
    n, m, res, t0 = len(X), saved(name)["min_leaf"], {}, time.time()
    nn = np.argpartition(-(Q @ X.T), one.NN, 1)[:, : one.NN]
    for fit, seed in RUNS:
        o = res[f"{fit}/{seed}"] = {}
        for j, size in enumerate((m, max(2, round(m * 0.67)), round(m * 1.5))):
            if j and name not in one.CLUSTER:
                continue
            use(fit, 10 * seed + j)
            L = one.tree(X, 3, size, False)
            if j == 0:
                o.update(leaves=len(L), largest=max(map(len, L)))
                if name in one.SEARCH:
                    o["recall"] = float(
                        gate.recall(np.argsort(-(Q @ one.centres(X, L).T), 1, kind="stable"), L, nn, n).mean()
                    )
            if name in one.CLUSTER:
                o.setdefault("ari", []).append(one.cluster_ari(X, L, y)[0])
        print(f"[{time.time() - t0:4.0f}s] {name} {fit}/{seed} {o}", flush=True)
        for key in ("leaves", "recall"):
            if fit == "exact" and key in o:
                assert abs(o[key] - saved(name)[key]) < 1e-6, f"exact {key} differs from the saved run"
    (OUT / f"{name}.json").write_text(json.dumps(res))


def timing(label):
    import dyf

    res = {
        "threads": {v: os.environ.get(v) for v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")},
        "sets": {},
    }
    for name in [*one.SEARCH, "arxiv_627409"]:
        if name == "arxiv_627409":
            X, m = (
                np.array(
                    np.load(
                        one.HOME / ".cache/dyf_arxiv_628k_minilm_2026_12_27/arxiv_all_minilm_l6_v2_shuffled.npy",
                        mmap_mode="r",
                    )[1000:]
                ),
                saved("arxiv")["min_leaf"],
            )
        else:
            X, m = one.load(name)[0], saved(name)["min_leaf"]
        ts = {"exact": [], "fast": []}
        for r in range(3):
            for fit in ("exact", "fast") if r % 2 == 0 else ("fast", "exact"):
                use(fit, r)
                t = time.perf_counter()
                tree = dyf.build_dyf_tree(X, one.DEPTH, 3, m)
                ts[fit].append(time.perf_counter() - t)
                del tree
        res["sets"][name] = ts
        a, b = (float(np.median(ts[f])) for f in ("exact", "fast"))
        print(f"{label} {name}: exact {a:.2f} s, fast {b:.2f} s, {a / b:.2f}x", flush=True)
    (OUT / f"timing_{label}.json").write_text(json.dumps(res))


def show():
    R = {k: json.loads((OUT / f"{k}.json").read_text()) for k in dict.fromkeys(one.SEARCH + one.CLUSTER)}
    mean = lambda k, f, key: np.mean([np.mean(v[key]) for a, v in R[k].items() if a.startswith(f + "/")])  # noqa: E731
    D = {}
    for key, sets in (("recall", one.SEARCH), ("ari", one.CLUSTER)):
        print(f"\n{key}: exact, then change with all / fast / random; fast by seed; leaves exact > fast")
        for k in sets:
            e = mean(k, "exact", key)
            d = {f: mean(k, f, key) - e for f in ("all", "fast", "random")}
            for f in d:
                D.setdefault((key, f), []).append(d[f])
            by = [float(np.mean(R[k][f"fast/{s}"][key]) - e) for s in (0, 1, 2)]
            print(
                f"  {k:13s} {e:.3f}  "
                + "  ".join(f"{f} {x:+.3f}" for f, x in d.items())
                + f"  seeds {np.round(by, 3)}  leaves {R[k]['exact/0']['leaves']} > {R[k]['fast/0']['leaves']}, largest {R[k]['exact/0']['largest']} > {R[k]['fast/0']['largest']}"
            )
        for f in ("all", "fast", "random"):
            print(f"    {f}: mean {np.mean(D[key, f]):+.4f}, worst {min(D[key, f]):+.4f}")
    ok = {
        f: (
            min(D["recall", f]) >= -0.01 and np.mean(D["recall", f]) >= -0.005,
            np.mean(D["ari", f]) >= -0.01 and min(D["ari", f]) >= -0.05,
        )
        for f in ("all", "fast", "random")
    }
    speed = []
    for label, need in (("one_thread", 2), ("default_threads", 1.5)):
        t = json.loads((OUT / f"timing_{label}.json").read_text())["sets"]
        x = {k: np.median(v["exact"]) / np.median(v["fast"]) for k, v in t.items()}
        s = [x[k] for k in one.SEARCH]
        speed.append(np.median(s) >= need and min(s) >= 1)
        print(
            f"\n{label}: median {np.median(s):.2f}x, worst {min(s):.2f}x | "
            + ", ".join(f"{k} {v:.2f}x" for k, v in x.items())
        )
    word = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    print(
        f"\nRULE search {word(ok['fast'][0])}, clustering {word(ok['fast'][1])}, speed {word(all(speed))} (one thread {word(speed[0])}, default {word(speed[1])})"
    )
    print(
        f"control: random directions search {word(ok['random'][0])}, clustering {word(ok['random'][1])}; quick solver on all points search {word(ok['all'][0])}, clustering {word(ok['all'][1])}"
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    a = sys.argv[1]
    [run(k) for k in sys.argv[2:]] if a == "run" else timing(sys.argv[2]) if a == "time" else {
        "check": check,
        "show": show,
    }[a]()

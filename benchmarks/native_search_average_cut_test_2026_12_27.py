"""Does the average cut help dyf's own search code (LazyIndex.search, Rust backend; and search_ivf)?

The file format has no cut offset. Appending a constant 1 to every vector makes w.x > b the same test as
[w, -b].[x, 1] > 0, scales every margin by the same factor and keeps cosine order (rows are unit length), so the
released search code runs average-cut trees unmodified. search_ivf ignores planes, so it uses unlifted files.

Checks per dataset: (a) lifting the origin tree must not change search results; (b) LazyIndex.route on the lifted
average tree must return build points to their own leaves.
Rule fixed before running: recall@10 at equal vectors scored (mean of 1% and 3% of the index, interpolated over nprobe),
1 bit + average minus 3 bits at 0: none of the eight datasets below -0.01, at least four at +0.03 or more.
Recall counts a hit when the returned vector is at least as close as the true 10th (ties, duplicates).

Usage: native_search_average_cut_test_2026_12_27.py run DATASET... | time | summary
"""

import json
import sys
import time

import numpy as np
from dyf_rs import DensityClassifier
from one_bit_centred_default_test_2026_12_27 import ARMS, DEPTH, HOME, SEARCH, load
from one_bit_centred_default_test_2026_12_27 import OUT as PREV

from dyf.lazy_index import LazyIndex, write_lazy_index

OUT = HOME / ".cache/dyf_native_search_test_2026_12_27"
PROBES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
OLD, NEW = "3bit_origin", "1bit_average"
K = 10


def grow(X, idx, depth, bits, m, centred):
    """dyf's recursion as a tree dict; each node also keeps its cut offsets."""
    node = dict(
        children=[],
        indices=idx,
        depth=depth,
        point_margin_map=None,
        hyperplanes=None,
        bucket_id_to_child=None,
        eigenvalues=None,
    )
    if depth == 0 or len(idx) < 2 * m:
        return node
    c = DensityClassifier(embedding_dim=X.shape[1], num_bits=bits, seed=42, skip_isolation=True)
    (c.fit_centered_pca if centred else c.fit_raw_pca)(X[idx])
    b = np.asarray(c.get_bucket_ids()).astype(np.int64)
    u = np.unique(b)
    if len(u) <= 1:
        return node
    node["hyperplanes"] = np.asarray(c.get_hyperplanes(), np.float32)
    node["offsets"] = (
        np.asarray(c.get_offsets(), np.float32) if centred else np.zeros(len(node["hyperplanes"]), np.float32)
    )
    node["bucket_id_to_child"] = {int(v): i for i, v in enumerate(u)}
    node["children"] = [grow(X, idx[b == v], depth - 1, bits, m, centred) for v in u]
    return node


def lifted(t):
    out = dict(t, children=[lifted(c) for c in t["children"]])
    if t["hyperplanes"] is not None:
        out["hyperplanes"] = np.column_stack([t["hyperplanes"], -t["offsets"]]).astype(np.float32)
    return out


def leaves(t):
    return [t["indices"]] if not t["children"] else [v for c in t["children"] for v in leaves(c)]


def lift(A):
    return np.column_stack([A, np.ones(len(A), np.float32)]).astype(np.float32)


def curve(ix, Q, X, kth, ivf=False, size=None):
    pts = []
    for p in PROBES:
        hit = scored = 0
        for q, t, base in zip(Q, kth, X[1]):
            r = ix.search_ivf(q, k=K, nprobe=p) if ivf else ix.search(q, k=K, nprobe=p, return_routing=True)
            hit += (X[0][r.indices] @ base >= t - 1e-4).sum()
            if not ivf:
                scored += r.routing["candidates_scored"]
        pts.append([scored / len(Q), hit / len(Q) / K])
    if ivf:  # search_ivf does not report its cost; same leaves as its own ranking
        cen, bat = ix._build_centroid_index()
        sz = np.array([ix.get_leaf(int(b)).num_rows for b in bat])
        o = np.argsort(-(Q / np.linalg.norm(Q, axis=1, keepdims=True) @ cen.T), 1)
        for i, p in enumerate(PROBES):
            pts[i][0] = float(sz[o[:, :p]].sum(1).mean())
    return pts


def at(pts, share, n):
    x, y = np.array(pts, float).T
    return float(np.interp(np.log(share * n), np.log(x), y))


def run(name):
    X, Q, _ = load(name)
    Q, n, t0 = Q[:300], len(X), time.time()
    S = Q @ X.T
    kth = -np.partition(-S, K - 1, 1)[:, K - 1]
    prev, res = json.loads((PREV / f"{name}.json").read_text()), {"n": n}
    for arm, (bits, cen) in ARMS.items():
        t = grow(X, np.arange(n), DEPTH, bits, prev[arm]["min_leaf"], cen)
        plain, lift_f = OUT / f"{name}_{arm}_plain.dyf", OUT / f"{name}_{arm}_lifted.dyf"
        write_lazy_index(t, X, str(plain))
        write_lazy_index(lifted(t), lift(X), str(lift_f))
        with LazyIndex(str(plain)) as a, LazyIndex(str(lift_f)) as b:
            assert a._rust_eligible() and b._rust_eligible()
            o = res[arm] = {
                "leaves": len(leaves(t)),
                "tree": curve(b, lift(Q), (X, Q), kth),
                "ivf": curve(a, Q, (X, Q), kth, ivf=True),
            }
            if not cen:
                pc = curve(a, Q, (X, Q), kth)
                o["lift_max_gap"] = float(np.abs(np.array(pc) - np.array(o["tree"]))[:, 1].max())
                o["lift_scored_gap"] = float(np.abs(np.array(pc) - np.array(o["tree"]))[:, 0].max())
            got = b.route(lift(X)).leaf
            pure = [np.bincount(got[v]).max() for v in leaves(t)]
            o["route_own_leaf"] = float(np.sum(pure) / n)
        plain.unlink()
        print(
            f"[{time.time() - t0:4.0f}s] {name} {arm}",
            {k: v for k, v in o.items() if k not in ("tree", "ivf")},
            "1%/3%",
            [round(at(o["tree"], s, n), 3) for s in (0.01, 0.03)],
            flush=True,
        )
    (OUT / f"{name}.json").write_text(json.dumps(res))


def timing():
    """Wall time per query of the released search at the smallest nprobe (interpolated) reaching 90% recall."""
    res = {}
    for name in SEARCH:
        r = json.loads((OUT / f"{name}.json").read_text())
        _, Q, _ = load(name)
        Ql, res[name] = lift(Q[:300]), {}
        for arm in (OLD, NEW):
            x = np.array(r[arm]["tree"])
            ok = x[:, 1] >= 0.9
            p = (
                PROBES[-1]
                if not ok.any()
                else int(np.ceil(np.exp(np.interp(0.9, np.maximum.accumulate(x[:, 1]), np.log(PROBES)))))
            )
            with LazyIndex(str(OUT / f"{name}_{arm}_lifted.dyf")) as ix:
                for q in Ql:
                    ix.search(q, k=K, nprobe=p)
                ts = []
                for _ in range(5):
                    t = time.perf_counter()
                    for q in Ql:
                        ix.search(q, k=K, nprobe=p)
                    ts.append(time.perf_counter() - t)
            res[name][arm] = {
                "nprobe": p,
                "ms": 1000 * float(np.median(ts)) / len(Ql),
                "reached": bool(ok.any()),
                "scored": float(np.exp(np.interp(0.9, np.maximum.accumulate(x[:, 1]), np.log(x[:, 0])))),
            }
        print(name, res[name], flush=True)
    (OUT / "timing.json").write_text(json.dumps(res))


def summary():
    R = {k: json.loads((OUT / f"{k}.json").read_text()) for k in SEARCH}
    print(
        "checks: worst change from lifting, recall",
        max(r[OLD]["lift_max_gap"] for r in R.values()),
        "vectors scored",
        max(r[OLD]["lift_scored_gap"] for r in R.values()),
        "| lowest share routed to own leaf",
        min(r[a]["route_own_leaf"] for r in R.values() for a in ARMS),
    )
    for kind in ("tree", "ivf"):
        ds = []
        print(
            f"\n{'search()' if kind == 'tree' else 'search_ivf()'}: recall@10 at 1% / 3% scored, 3bit@0 > 1bit@avg | mean difference | 3bit@avg difference"
        )
        for k, r in R.items():
            v = {a: [at(r[a][kind], s, r["n"]) for s in (0.01, 0.03)] for a in ARMS}
            d = {a: np.mean(v[a]) - np.mean(v[OLD]) for a in ARMS}
            ds.append(d[NEW])
            print(
                f"  {k:13s} {v[OLD][0]:.3f} / {v[OLD][1]:.3f} > {v[NEW][0]:.3f} / {v[NEW][1]:.3f} | {d[NEW]:+.3f} | {d['3bit_average']:+.3f}"
            )
        ok = min(ds) >= -0.01 and sum(x >= 0.03 for x in ds) >= 4
        print(
            f"  worst {min(ds):+.3f}, {sum(x >= 0.03 for x in ds)}/8 at +0.03"
            + (f" -> {'PASS' if ok else 'FAIL'}" if kind == "tree" else "")
        )
    print("\nreaching 90% recall with search(): vectors scored, nprobe, ms per query")
    for k, t in json.loads((OUT / "timing.json").read_text()).items():
        o, w = t[OLD], t[NEW]
        print(
            f"  {k:13s} {o['scored']:7.0f} > {w['scored']:6.0f} | {o['nprobe']} > {w['nprobe']} | {o['ms']:.3f} > {w['ms']:.3f} (x{o['ms'] / w['ms']:.2f} faster)"
            + ("" if o["reached"] and w["reached"] else "  90% not reached by nprobe 256 in one arm")
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"summary": summary, "time": timing}[sys.argv[1]]() if len(sys.argv) == 2 else [run(k) for k in sys.argv[2:]]

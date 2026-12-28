"""k-means beside dyf's trees in native_search_average_cut_test_2026_12_27.py: same data, queries, truth and format.

k-means cells (as many as the 1-bit average tree has leaves) are written as a flat .dyf file and searched with dyf's
search_ivf, which ranks leaves by centre similarity. Lloyd from random starting points, 5 and 25 iterations, one
seed. Builds are timed alone; dyf build times come from the earlier uncontended timing run.
Total work = vectors scored + one product per centre for search_ivf. For search() the plane products of the tree walk
are not reported by dyf, so only an upper bound is added: every plane in the tree.

Usage: native_search_kmeans_comparison_2026_12_27.py run | summary
"""

import json  # noqa: I001
import sys
import time

import numpy as np
from native_search_average_cut_test_2026_12_27 import K, NEW, OLD, OUT, PREV, at, curve
from one_bit_centred_default_test_2026_12_27 import SEARCH, load
from sklearn.cluster import KMeans

from dyf.lazy_index import LazyIndex, write_lazy_index

FILE = OUT / "kmeans.json"


def leaf(idx):
    return dict(
        children=[],
        indices=idx,
        depth=0,
        point_margin_map=None,
        hyperplanes=None,
        bucket_id_to_child=None,
        eigenvalues=None,
    )


def run():
    res = {}
    for name in SEARCH:
        X, Q, _ = load(name)
        Q, n = Q[:300], len(X)
        kth = -np.partition(-(Q @ X.T), K - 1, 1)[:, K - 1]
        cells = json.loads((OUT / f"{name}.json").read_text())[NEW]["leaves"]
        res[name] = {}
        for it in (5, 25):
            t0 = time.perf_counter()
            lab = KMeans(cells, init="random", n_init=1, max_iter=it, random_state=0).fit(X).labels_
            secs = time.perf_counter() - t0
            L = [v for v in (np.flatnonzero(lab == j) for j in range(cells)) if len(v)]
            path = OUT / f"{name}_kmeans.dyf"
            write_lazy_index(dict(leaf(np.arange(n)), depth=1, children=[leaf(v) for v in L]), X, str(path))
            with LazyIndex(str(path)) as ix:
                c = curve(ix, Q, (X, Q), kth, ivf=True)
            path.unlink()
            res[name][f"kmeans{it}"] = {"build_s": secs, "leaves": len(L), "largest": max(map(len, L)), "ivf": c}
            print(
                name,
                it,
                f"build {secs:.1f}s leaves {len(L)} largest {max(map(len, L))}",
                [round(at(c, s, n), 3) for s in (0.01, 0.03)],
                flush=True,
            )
        FILE.write_text(json.dumps(res))


def need(pts, target=0.9):
    x, y = np.array(pts, float).T
    y = np.maximum.accumulate(y)
    return float(np.exp(np.interp(target, y, np.log(x)))) if y[-1] >= target else float("nan")


def summary():
    km, tm = json.loads(FILE.read_text()), json.loads((PREV / "timing.json").read_text())
    print("recall@10, mean of 1% and 3% scored")
    print(
        f"{'':13s} today search | 1bit@avg search | 1bit@avg ivf | k-means(5) ivf | k-means(25) ivf | k-means25 - 1bit ivf, - 1bit search"
    )
    a, b = [], []
    for k in SEARCH:
        r = json.loads((OUT / f"{k}.json").read_text())
        f = lambda c, n=r["n"]: np.mean([at(c, s, n) for s in (0.01, 0.03)])  # noqa: E731
        v = [
            f(r[OLD]["tree"]),
            f(r[NEW]["tree"]),
            f(r[NEW]["ivf"]),
            f(km[k]["kmeans5"]["ivf"]),
            f(km[k]["kmeans25"]["ivf"]),
        ]
        a.append(v[4] - v[2])
        b.append(v[4] - v[1])
        print(f"{k:13s} " + "  ".join(f"{x:.3f}" for x in v) + f"   {a[-1]:+.3f} {b[-1]:+.3f}")
    print(
        f"mean k-means(25) minus 1bit@avg: same search {np.mean(a):+.3f} (k-means ahead on {sum(x > 0 for x in a)}/8); against search() {np.mean(b):+.3f} ({sum(x > 0 for x in b)}/8)"
    )
    print(
        "\nproducts per query to reach 90%: today search | 1bit search (upper bound with planes) | 1bit ivf | k-means25 ivf (scored + centres)"
    )
    for k in SEARCH:
        r = json.loads((OUT / f"{k}.json").read_text())
        m, s = km[k]["kmeans25"], need(r[NEW]["tree"])
        print(
            f"{k:13s} {need(r[OLD]['tree']):7.0f} | {s:6.0f} ({s + r[NEW]['leaves']:6.0f}) | {need(r[NEW]['ivf']) + r[NEW]['leaves']:6.0f} | {need(m['ivf']):6.0f} + {m['leaves']} = {need(m['ivf']) + m['leaves']:6.0f}"
        )
    print("\nbuild seconds: today | 1bit@avg | k-means 5 | k-means 25; largest cell 1bit > k-means25")
    for k in SEARCH:
        p = json.loads((PREV / f"{k}.json").read_text())
        print(
            f"{k:13s} {tm[k][OLD]['build_s']:6.2f} {tm[k][NEW]['build_s']:6.2f} {km[k]['kmeans5']['build_s']:6.2f} {km[k]['kmeans25']['build_s']:6.2f} | {p[NEW]['largest']} > {km[k]['kmeans25']['largest']}"
        )


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()

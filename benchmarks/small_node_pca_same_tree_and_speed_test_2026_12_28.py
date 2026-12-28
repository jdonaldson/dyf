"""dyf-core branch perf/small-node-pca against its parent commit: same trees, and how much faster?

The branch takes a node's directions from the n x n matrix of products between its points when n <= d / 2, instead of from the d x d
covariance. Both wheels were built from the same worktree, compiler and settings, before and after the change, and installed in
~/.cache/dyf_small_node_pca_2026_12_28/{old,new}; dyf's own Python builder is unmodified.

Old and new run in separate processes that alternate, 3 rounds, 3 builds per round; time is the fastest of the 9 (sets take from
.02 s, so medians would mostly measure the machine). Trees are compared as each point's leaf number in depth-first order plus
every node's list of bucket numbers, so the same groups in a different order do not count as the same.

RULES (written before any run of this script), 8 search sets
  SAME TREE     at least 99.9% of points in an identical leaf on every set at min_leaf_size 4 and at the matched size (118-152),
                with leaves in the same order.
  FASTER        median speedup >= 2x at min_leaf_size 4, default threads.
  NEVER SLOWER  no set more than 3% slower at the matched size, default threads.
  Reported: one thread, and 627,409 arXiv points (1 round, 2 builds).

Usage: ... all THREADS_LABEL | big | show        (worker mode is internal)
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path.home() / ".cache/dyf_small_node_pca_2026_12_28"
SETS = ["clinc150", "newsgroups20", "banking77", "swda", "wiki_1024d", "arxiv", "oasst1", "caltech101"]


def shape(tree, n):
    """Leaf number of each point (depth first), number of leaves, and the bucket numbers of every node."""
    lab, count, codes, todo = np.empty(n, np.int64), 0, [], [tree]
    while todo:
        t = todo.pop()
        if t["children"]:
            codes.append(tuple(t["bucket_id_to_child"]))
            todo.extend(reversed(t["children"]))
        else:
            lab[t["indices"]] = count
            count += 1
    return lab, count, codes


def worker(name, repeats):
    import dyf_rs
    import one_bit_centred_default_test_2026_12_27 as one

    import dyf

    big = name == "arxiv_627409"
    if big:
        X = np.array(
            np.load(
                Path.home() / ".cache/dyf_arxiv_628k_minilm_2026_12_27/arxiv_all_minilm_l6_v2_shuffled.npy",
                mmap_mode="r",
            )[1000:]
        )
    else:
        X = one.load(name)[0]
    matched = json.loads((one.OUT / f"{'arxiv' if big else name}.json").read_text())["3bit_origin"]["min_leaf"]
    res = {"module": dyf_rs.__file__}
    for m in (4, matched):
        ts = []
        for _ in range(repeats):
            t = time.perf_counter()
            tree = dyf.build_dyf_tree(X, one.DEPTH, 3, m)
            ts.append(time.perf_counter() - t)
            lab, count, codes = shape(tree, len(X))
            del tree
        key = "4" if m == 4 else "matched"
        res[key] = dict(seconds=ts, leaves=count)
        np.save(OUT / f"trees/{name}_{key}_{Path(dyf_rs.__file__).parents[1].name}.npy", lab)
        res[key]["codes"] = [list(map(int, c)) for c in codes]
    print("RESULT" + json.dumps(res))


def spawn(name, which, repeats):
    env = dict(os.environ, PYTHONPATH=str(OUT / which))
    p = subprocess.run(
        [sys.executable, __file__, "worker", name, str(repeats)], env=env, capture_output=True, text=True
    )
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout.split("RESULT")[1])
    assert Path(r["module"]).parents[1] == OUT / which, r["module"]
    return r


def pair(name, label, rounds, repeats):
    got = {"old": [], "new": []}
    for i in range(rounds):
        for which in ("old", "new") if i % 2 == 0 else ("new", "old"):
            got[which].append(spawn(name, which, repeats))
    res = {}
    for key in ("4", "matched"):
        a, b = (np.load(OUT / f"trees/{name}_{key}_{w}.npy") for w in ("old", "new"))
        groups = lambda v: {g.tobytes() for g in np.split(np.argsort(v, kind="stable"), np.cumsum(np.bincount(v))[:-1])}  # noqa: E731
        ga, gb = groups(a), groups(b)
        inside = sum(len(np.frombuffer(g, np.int64)) for g in ga & gb) / len(a)
        s = {w: min(t for r in got[w] for t in r[key]["seconds"]) for w in got}
        res[key] = dict(
            old=s["old"],
            new=s["new"],
            all_seconds={w: [r[key]["seconds"] for r in got[w]] for w in got},
            identical=inside,
            same_order=bool((a == b).all()),
            same_codes=got["old"][0][key]["codes"] == got["new"][0][key]["codes"],
            leaves=[got[w][0][key]["leaves"] for w in ("old", "new")],
        )
        v = res[key]
        print(
            f"{label:8s} {name:13s} min_leaf {key:7s} {v['old']:.3f} > {v['new']:.3f} s ({v['old'] / v['new']:.2f}x)  identical leaf {inside:.3%}, same order {v['same_order']}, same buckets {v['same_codes']}, leaves {v['leaves']}",
            flush=True,
        )
    (OUT / f"result_{label}_{name}.json").write_text(json.dumps(res))


def show():
    word = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    for label in ("default", "one"):
        R = {k: json.loads((OUT / f"result_{label}_{k}.json").read_text()) for k in SETS}
        x = {key: {k: R[k][key]["old"] / R[k][key]["new"] for k in SETS} for key in ("4", "matched")}
        for key in x:
            v = list(x[key].values())
            print(f"{label} threads, min_leaf {key}: median {np.median(v):.2f}x, range {min(v):.2f}x to {max(v):.2f}x")
        same = all(r[key]["identical"] >= 0.999 and r[key]["same_order"] for r in R.values() for key in x)
        if label == "default":
            print(
                f"RULE same tree {word(same)}; faster {word(np.median(list(x['4'].values())) >= 2)}; never slower {word(min(x['matched'].values()) >= 1 / 1.03)}"
            )
        else:
            print(f"  same trees on one thread: {same}")


if __name__ == "__main__":
    (OUT / "trees").mkdir(exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "worker":
        worker(a[1], int(a[2]))
    elif a[0] == "all":
        for k in SETS:
            pair(k, a[1], 3, 3)
    elif a[0] == "big":
        pair("arxiv_627409", "default", 1, 2)
    else:
        show()

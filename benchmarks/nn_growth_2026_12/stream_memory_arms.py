"""Stream cached hidden states through each memory arm; save per-token (cell frequency, cell count).

  stream_memory_arms.py fit                 starting tree, fixed tree, fixed k-means (warm-up only)
  stream_memory_arms.py run  STREAM ARM...  STREAM is tune or e.g. SXPS-0
Mixing weights are applied later in the analysis script, except inside the error split rule, which
needs a running loss and uses PROV.
"""

import pickle
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

import dyf
from dyf import DensityClassifier

C = Path.home() / ".cache/dyf_nn_growth_2026_12"
W, K0, K1, KEEP, MIN_SIDE = 512, 256, 1024, 64, 4
PROV = (0.2, 8.0)  # lam, tau used only by the error split rule
SPLITS_PER_WINDOW = (K1 - K0) / (4 * 196)
GLOBAL_WINDOWS = [2048, 8192, 32768, 131072]


def load(piece, mean=None):
    z = np.load(C / f"{piece}.npz")
    k = z["keys"].astype(np.float32)
    mean = k.mean(0) if mean is None else mean
    k -= mean
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    return k, z["tgt"], z["lp"].astype(np.float64), mean


def pieces(stream):
    if stream == "tune":
        return ["wiki_tune"]
    order, s = stream.split("-")
    s = 2 * int(s)
    return [f"{d}{s + (i == 3)}" for i, d in enumerate(order)]


def tree_leaves(t):
    return [t] if not t["children"] else [x for c in t["children"] for x in tree_leaves(c)]


def fit():
    from sklearn.cluster import KMeans

    X, *_ = load("news_fit")
    out = {}
    for name, target in (("tree0", K0), ("tree1", K1)):  # bisect min_leaf_size to hit the leaf count
        lo, hi, best = 8, 1024, None
        for _ in range(9):
            m = (lo + hi) // 2
            t = dyf.build_dyf_tree(X, max_depth=20, num_bits=1, min_leaf_size=m)
            n = len(tree_leaves(t))
            if best is None or abs(n - target) < abs(best[0] - target):
                best = (n, m, t)
            lo, hi = (m, hi) if n > target else (lo, m)
        sizes = sorted((len(x["indices"]) for x in tree_leaves(best[2])), reverse=True)
        print(name, "leaves", best[0], "min_leaf", best[1], "largest", sizes[:4], flush=True)
        out[name] = best[2]
    for name, k in (("km0", K0), ("km1", K1)):
        out[name] = KMeans(k, n_init=1, max_iter=40, random_state=0).fit(X).cluster_centers_
        print(name, "done", flush=True)
    pickle.dump(out, open(C / "fits.pkl", "wb"))


class Tree:
    """Binary dyf-style tree. rule: None (frozen), error, size, random. centred: mean-offset split."""

    def __init__(self, t, X, y, rule=None, centred=False, seed=0):
        self.w, self.b, self.kid = [], [], []
        self.rule, self.centred, self.rng = rule, centred, np.random.default_rng(seed)
        self.cells, self.dead, self.failed = {}, set(), 0

        def add(node):
            i = len(self.w)
            self.w.append(None), self.b.append(0.0), self.kid.append(None)
            if node["children"]:
                self.w[i] = np.asarray(node["hyperplanes"], np.float32)[0]
                kids = [add(c) for c in node["children"]]
                m = node["bucket_id_to_child"]
                self.kid[i] = (kids[m[0]], kids[m[1]])
            return i

        add(t)
        self.nroot = len(self.w)
        self.start(X, y)

    def start(self, X, y):
        c = self.route(X)
        for i in range(len(self.w)):
            if self.kid[i] is None:
                self.new_cell(i)
        self.update(X, y, c, np.zeros(len(y)))
        for cell in self.cells.values():
            cell["err"] = cell["since"] = 0.0

    def new_cell(self, i):
        self.cells[i] = {"cnt": Counter(), "n": 0.0, "keep": deque(maxlen=KEEP), "err": 0.0, "since": 0.0}

    def route(self, X):
        leaf = np.empty(len(X), np.int64)
        stack = [(0, np.arange(len(X)))]
        while stack:
            i, r = stack.pop()
            if self.kid[i] is None:
                leaf[r] = i
                continue
            up = X[r] @ self.w[i] > self.b[i]
            for side in (0, 1):
                q = r[up == side]
                if len(q):
                    stack.append((self.kid[i][side], q))
        return leaf

    def read(self, c, y):
        cs = [self.cells[i] for i in c]
        n = np.array([s["n"] for s in cs])
        f = np.array([s["cnt"].get(t, 0.0) for s, t in zip(cs, y)]) / np.maximum(n, 1e-9)
        return f, n

    def update(self, X, y, c, loss):
        for j, (i, t) in enumerate(zip(c, y)):
            s = self.cells[i]
            s["cnt"][t] += 1.0
            s["n"] += 1.0
            s["since"] += 1.0
            s["err"] += loss[j]
            s["keep"].append(X[j])

    def divide(self, K):
        """Return (weight, threshold, side) for a split of the kept states, or None."""
        if self.centred:
            mu = K.mean(0)
            w = np.linalg.svd(K - mu, full_matrices=False)[2][0].astype(np.float32)
            b = float(mu @ w)
        else:  # dyf's own split
            clf = DensityClassifier(embedding_dim=K.shape[1], num_bits=1, seed=42, skip_isolation=True)
            clf.fit_raw_pca(K)
            w, b = np.asarray(clf.get_hyperplanes(), np.float32)[0], 0.0
        return w, b, K @ w > b

    def attach(self, i, d, kids):
        self.w[i], self.b[i], self.kid[i] = d[0], d[1], kids

    def grow(self, k):
        live = [i for i, s in self.cells.items() if len(s["keep"]) == KEEP and i not in self.dead]
        score = {
            "error": lambda i: self.cells[i]["err"],
            "size": lambda i: self.cells[i]["since"],
            "random": lambda i: self.rng.random(),
        }[self.rule]
        for i in sorted(live, key=score, reverse=True):
            if not k:
                return
            d = self.divide(np.stack(self.cells[i]["keep"]))
            side = d[2]
            if min(side.sum(), (~side).sum()) < MIN_SIDE:
                self.dead.add(i)
                self.failed += 1
                continue
            old, kids = self.cells.pop(i), []
            for s in (False, True):
                j = len(self.w)
                self.w.append(None), self.b.append(0.0), self.kid.append(None)
                self.new_cell(j)
                share = float((side == s).mean())
                self.cells[j]["cnt"] = Counter({t: v * share for t, v in old["cnt"].items()})
                self.cells[j]["n"] = old["n"] * share
                self.cells[j]["keep"].extend(x for x, q in zip(old["keep"], side) if q == s)
                kids.append(j)
            self.attach(i, d, tuple(kids))
            k -= 1


class Flat(Tree):
    """Nearest-centroid cells with the same counts, schedule and split rules."""

    def __init__(self, centres, X, y, rule=None):
        self.rule, self.rng, self.failed = rule, np.random.default_rng(0), 0
        self.cells, self.dead = {}, set()
        self.M = np.zeros((K1 + 4 * K0, X.shape[1]), np.float32)
        self.M[: len(centres)] = centres / np.linalg.norm(centres, axis=1, keepdims=True)
        self.id = list(range(len(centres)))  # row -> cell id
        self.w, self.b, self.kid = ([None] * len(centres) for _ in range(3))
        self.start(X, y)

    def route(self, X):
        ids = np.array(self.id)
        return np.concatenate([ids[(X[i : i + 8192] @ self.M[: len(ids)].T).argmax(1)] for i in range(0, len(X), 8192)])

    def divide(self, K):
        a = K[np.argmin(K @ K.mean(0))]
        c = np.stack([a, K[np.argmin(K @ a)]])
        for _ in range(8):
            side = (K @ c.T).argmax(1) == 1
            if side.all() or not side.any():
                break
            c = np.stack([K[~side].mean(0), K[side].mean(0)])
            c /= np.linalg.norm(c, axis=1, keepdims=True)
        return c, 0.0, side

    def attach(self, i, d, kids):
        r = self.id.index(i)
        self.M[r], self.M[len(self.id)] = d[0]
        self.id[r] = kids[0]
        self.id.append(kids[1])


def leaf_centres(t, X):
    """Post hoc: dyf leaf centroids, so dyf regions can be routed by nearest centroid instead of hyperplanes."""
    return np.stack([X[x["indices"]].mean(0) for x in tree_leaves(t)])


def js(p, q):
    m = (p + q) / 2
    h = lambda v: -(v[v > 0] * np.log2(v[v > 0])).sum()  # noqa: E731
    return h(m) - (h(p) + h(q)) / 2


def run(stream, arms):
    X0, y0, _, mean = load("news_fit")
    parts = [load(p, mean) for p in pieces(stream)]
    X, y, lp = (np.concatenate([p[i] for p in parts]) for i in range(3))
    y0, y = y0.tolist(), y.tolist()
    fits, nw, plm = pickle.load(open(C / "fits.pkl", "rb")), len(y) // W, np.exp(lp)
    for arm in arms:
        t0, F, N, extra = time.time(), np.empty(len(y)), np.empty(len(y)), {}  # noqa: F841
        if arm == "global":
            hist, at = np.array(y0 + y), len(y0)
            Fs = np.empty((len(GLOBAL_WINDOWS) + 1, len(y)))
            Ns = np.empty_like(Fs)
            for w in range(nw):
                a, b = w * W, (w + 1) * W
                for g, size in enumerate(GLOBAL_WINDOWS + [10**9]):
                    past = hist[max(0, at + a - size) : at + a]
                    Fs[g, a:b] = np.bincount(past, minlength=49152)[hist[at + a : at + b]] / len(past)
                    Ns[g, a:b] = len(past)
            np.savez(C / f"arm_{stream}_global.npz", F=Fs, N=Ns)
            print(stream, arm, f"{time.time() - t0:.0f}s", flush=True)
            continue
        if arm == "drift":  # occupancy of the frozen starting tree
            m = Tree(fits["tree0"], X0, y0)
            c0, c = m.route(X0), m.route(X)
            ids = {i: j for j, i in enumerate(m.cells)}
            cen = np.zeros((len(ids), X.shape[1]), np.float32)
            np.add.at(cen, [ids[i] for i in c0], X0)
            cen /= np.linalg.norm(cen, axis=1, keepdims=True)
            L = np.array([ids[i] for i in c])
            tail = [np.bincount([ids[i] for i in c0[-W * (8 - j) :][:W]], minlength=len(ids)) for j in range(8)]
            occ = np.array(tail + [np.bincount(L[w * W : (w + 1) * W], minlength=len(ids)) for w in range(nw)], float)
            J = [js(occ[w + 8] / W, occ[w : w + 8].sum(0) / (8 * W)) for w in range(nw)]
            cos = (X * cen[L]).sum(1).reshape(nw, W).mean(1)
            np.savez(C / f"arm_{stream}_drift.npz", js=J, cos=cos)
            print(stream, arm, f"{time.time() - t0:.0f}s", flush=True)
            continue
        if arm == "kmeans_hindsight":
            from sklearn.cluster import MiniBatchKMeans

            r = np.random.default_rng(0).choice(len(X), min(100_000, len(X)), replace=False)
            m = Flat(MiniBatchKMeans(K1, n_init=1, batch_size=8192, random_state=0).fit(X[r]).cluster_centers_, X0, y0)
        else:
            m = {
                "kmeans_fixed": lambda: Flat(fits["km1"], X0, y0),
                "dyf_fixed": lambda: Tree(fits["tree1"], X0, y0),
                "flat_grow_error": lambda: Flat(fits["km0"], X0, y0, "error"),
                "dyfleaf_nearest_fixed": lambda: Flat(leaf_centres(fits["tree1"], X0), X0, y0),
                "dyfleaf_nearest_grow": lambda: Flat(leaf_centres(fits["tree0"], X0), X0, y0, "error"),
                "dyf_grow_error": lambda: Tree(fits["tree0"], X0, y0, "error"),
                "dyf_grow_size": lambda: Tree(fits["tree0"], X0, y0, "size"),
                "dyf_grow_random": lambda: Tree(fits["tree0"], X0, y0, "random"),
                "centred_grow_error": lambda: Tree(fits["tree0"], X0, y0, "error", centred=True),
            }[arm]()
        start, made, big = len(m.cells), 0, []
        for w in range(nw):
            s = slice(w * W, (w + 1) * W)
            c = m.route(X[s])
            f, n = m.read(c, y[s])
            F[s], N[s] = f, n
            a = PROV[0] * n / (n + PROV[1])
            m.update(X[s], y[s], c, -np.log((1 - a) * plm[s] + a * f))
            big.append(np.bincount(np.unique(c, return_inverse=True)[1]).max() / W)
            if m.rule:
                due = int((w + 1) * SPLITS_PER_WINDOW) - made
                m.grow(due)
                made += due
        entries = sum(len(q["cnt"]) for q in m.cells.values())
        np.savez(C / f"arm_{stream}_{arm}.npz", F=F, N=N, cells=len(m.cells), entries=entries, failed=m.failed)
        print(
            f"{stream} {arm} cells {start}->{len(m.cells)} entries {entries} failed splits {m.failed} "
            f"mean share of window in biggest cell {np.mean(big):.2f} {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    fit() if sys.argv[1] == "fit" else run(sys.argv[2], sys.argv[3:])

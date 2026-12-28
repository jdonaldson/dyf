"""Do bridges (as a sort key), density (as a list ranking) and entropy (as a stopping rule) improve group-based search?

Data: the eight search sets of one_bit_centred_default_test_2026_12_27.py (up to 100k points). 1,000 held-out queries:
500 tune every setting, the other 500 give the verdict. Groups: k-means (15 iterations) and dyf 1 bit + average cut
(largest leaf split first), each at k = n/256, n/128, n/64, n/32; every method picks its own k on the tuning queries.

Work, in full vector products: every centre + vectors scored + key work (3/d per candidate for bridges, 8/d for pca8,
plus 8 for pca8's query). Recall@10 is read at total work = 3% and 6% of n and averaged.

  plain     groups ranked by centre; ranking score is the best of dot, cosine, L2 on tuning queries.
  density   rank by s + beta * r or by (s_best + delta - s) / r, r = spread of the group = sqrt(1 - |centre|^2).
  bridge    each point keeps its nearest OTHER centre B and its position t along the line from its own centre A to B.
            Its score is guessed as s_A + t (s_B - s_A), from products already paid for. The first F * b points in
            plain order are candidates; the best b guesses are scored. F in 2, 4, 8.
  shuffled  bridge with (B, t) permuted inside each group (null).
  pca8      same procedure with an ordinary key: 8 principal components of the point's offset from its centre.
  entropy   budget per query proportional to exp(a z), z = standardised entropy of softmax(s / T). Mean work is matched
            exactly within each query half.
  gap       the same with z = -(best centre score - second best).
  all       density ranking + bridge key + entropy budget, settings as picked separately, k and F re-picked.

RULE (written before any run; per kind of group, two seeds averaged)
  bridge  PASS: >= +.01 over plain on >= 6/8, none below -.01, and >= +.01 over shuffled on >= 6/8.
          "Bridges are special" needs also: mean recall >= pca8 - .005.
  density PASS: >= +.01 over plain on >= 6/8.
  entropy PASS: >= +.01 over plain on >= 6/8 and above gap on >= 6/8.
  dyf's structure PASS: `all` on dyf groups >= `all` on k-means groups on >= 6/8.

Prior art, from memory: Baranchuk et al. 2018 guess sub-centroids on lines to neighbour centroids ("grouping and
pruning"); learned early stopping, Li et al. 2020. A pass is a useful feature, not a new idea.

Usage: ... run DATASET SEED | summary
"""

import json
import sys

import numpy as np
from group_stability_under_growth_test_2026_12_27 import SplitTree
from one_bit_centred_default_test_2026_12_27 import HOME, SEARCH, load
from sklearn.cluster import KMeans

OUT = HOME / ".cache/dyf_bridge_density_entropy_2026_12_27"
SIZES, WORK, FS = (256, 128, 64, 32), (0.03, 0.06), (2, 4, 8)
PLAIN = ["dot", "cosine", "l2"]
DENS = [("lin", b) for b in (-0.4, -0.2, -0.1, 0.1, 0.2, 0.4)] + [("z", d) for d in (0.0, 0.05, 0.1, 0.2, 0.4)]
TS, AS = (0.005, 0.01, 0.02, 0.05), (0.25, 0.5, 1.0)
ARMS = ["plain", "density", "bridge", "shuffled", "pca8", "entropy", "gap", "all"]


class Index:
    def __init__(self, X, lab, rng):
        u, self.cell = np.unique(lab, return_inverse=True)
        self.n, self.d, self.k = *X.shape, len(u)
        self.size = np.bincount(self.cell)
        C = np.zeros((self.k, self.d), np.float32)
        np.add.at(C, self.cell, X)
        self.C = C / self.size[:, None]
        self.norm = np.maximum(np.linalg.norm(self.C, axis=1), 1e-6)
        self.r = np.sqrt(np.maximum(1 - self.norm**2, 1e-6))
        perm = rng.permutation(self.n)
        o = perm[np.argsort(self.cell[perm], kind="stable")]
        start = np.cumsum(self.size) - self.size
        self.pos = np.empty(self.n, int)
        self.pos[o] = np.arange(self.n) - start[self.cell[o]]
        self.B, self.t = np.empty(self.n, int), np.empty(self.n, np.float32)
        for a in range(0, self.n, 8192):
            i = slice(a, a + 8192)
            c = self.cell[i]
            D = X[i] @ self.C.T - self.norm**2 / 2
            D[np.arange(len(c)), c] = -np.inf
            self.B[i] = b = D.argmax(1)
            v = self.C[b] - self.C[c]
            self.t[i] = ((X[i] - self.C[c]) * v).sum(1) / np.maximum((v**2).sum(1), 1e-9)
        j = np.empty(self.n, int)
        j[np.argsort(self.cell, kind="stable")] = o
        self.Bs, self.ts = self.B[j], self.t[j]
        R = X - self.C[self.cell]
        self.P = np.linalg.eigh(R.T @ R)[1][:, -8:].astype(np.float32)
        self.Z = R @ self.P

    def order(self, S, how):
        """Points read before each group, per query."""
        if how == "cosine":
            S = S / self.norm
        elif how == "l2":
            S = S - self.norm**2 / 2
        elif how[0] == "lin":
            S = S + how[1] * self.r
        elif how[0] == "z":
            S = -(S.max(1, keepdims=True) + how[1] - S) / self.r
        o = np.argsort(-S, 1)
        before = np.empty(S.shape, int)
        np.put_along_axis(before, o, np.cumsum(self.size[o], 1) - self.size[o], 1)
        return before

    def scan(self, before, nn, b):
        """Recall when query i scores its first b[i] points."""
        return float((np.take_along_axis(before, self.cell[nn], 1) + self.pos[nn] < np.asarray(b)[:, None]).mean())

    def keyed(self, S, QP, before, nn, b, F, key):
        hit = 0
        for i in range(len(S)):
            m = int(b[i])
            if m < 1:
                continue
            pool = np.flatnonzero(before[i][self.cell] + self.pos < F * m)
            s = S[i]

            def guess(p):
                a = s[self.cell[p]]  # noqa: B023
                if key == "pca8":
                    return a + self.Z[p] @ QP[i]  # noqa: B023
                B, t = (self.B, self.t) if key == "bridge" else (self.Bs, self.ts)
                return a + t[p] * (s[B[p]] - a)  # noqa: B023

            g = guess(pool)
            m = min(m, len(pool))
            hit += (np.isin(nn[i], pool) & (guess(nn[i]) >= np.partition(g, len(g) - m)[len(g) - m])).sum()
        return hit / nn.size


def spread(S, kind, T):
    if kind == "gap":
        top = -np.partition(-S, 1, 1)[:, :2]
        z = -(top[:, 0] - top[:, 1])
    else:
        L = S / T
        L = L - L.max(1, keepdims=True)
        p = np.exp(L)
        p /= p.sum(1, keepdims=True)
        z = -(p * np.log(p + 1e-30)).sum(1)
    return (z - z.mean()) / (z.std() + 1e-9)


def budget(ix, w, arm, F=1, z=None, a=0.0):
    """Vectors each query may score so that mean total work is w * n."""
    left = w * ix.n - ix.k - (8 if arm == "pca8" else 0)
    b = max(left, 0) / (1 + F * {"bridge": 3, "shuffled": 3, "pca8": 8}.get(arm, 0) / ix.d)
    e = np.ones(500) if z is None else np.exp(a * z)
    return b * e / e.mean()


def run(name, seed):
    X, Q, _ = load(name)
    n = len(X)
    Q = Q[np.random.default_rng(50 + seed).permutation(len(Q))[:1000]]
    nn = np.argpartition(-(Q @ X.T), 10, 1)[:, :10]
    half = (slice(0, 500), slice(500, 1000))
    res = {}
    for kind in ("kmeans", "dyf"):
        tree, ixs = SplitTree("dyf_avg"), {}
        for sz in SIZES:
            k = n // sz
            lab = (
                KMeans(k, init="random", n_init=1, max_iter=15, random_state=seed).fit(X).labels_
                if kind == "kmeans"
                else tree.step(X, k)
            )
            ixs[sz] = Index(X, lab, np.random.default_rng(seed))
        S = {sz: Q @ ix.C.T for sz, ix in ixs.items()}
        QP = {sz: Q @ ix.P for sz, ix in ixs.items()}

        def score(arm, cfg, h):
            sz, how, F, zk, T, a = cfg
            ix, s, out = ixs[sz], S[sz][half[h]], []  # noqa: B023
            before = ix.order(s, how)
            z = spread(s, zk, T) if zk else None
            for w in WORK:
                b = budget(ix, w, arm, F, z, a)
                out.append(
                    ix.keyed(s, QP[sz][half[h]], before, nn[half[h]], b, F, arm)  # noqa: B023
                    if F > 1
                    else ix.scan(before, nn[half[h]], b)
                )
            return float(np.mean(out))

        def pick(arm, cfgs):
            v = [score(arm, c, 0) for c in cfgs]
            c = cfgs[int(np.argmax(v))]
            res[f"{kind}/{arm}"] = dict(tune=max(v), recall=score(arm, c, 1), cfg=c)  # noqa: B023
            return c

        base = {}
        for sz in SIZES:
            v = [score("plain", (sz, h, 1, None, 0, 0), 0) for h in PLAIN]
            base[sz] = PLAIN[int(np.argmax(v))]
        pick("plain", [(sz, base[sz], 1, None, 0, 0) for sz in SIZES])
        den = pick("density", [(sz, h, 1, None, 0, 0) for sz in SIZES for h in [base[sz], *DENS]])
        ent = pick("entropy", [(sz, base[sz], 1, "entropy", T, a) for sz in SIZES for T in TS for a in (0.0, *AS)])
        pick("gap", [(sz, base[sz], 1, "gap", 0, a) for sz in SIZES for a in (0.0, *AS)])
        for arm in ("bridge", "shuffled", "pca8"):
            pick(arm, [(sz, base[sz], F, None, 0, 0) for sz in SIZES for F in FS])
        cfgs = [(sz, den[1], F, *ent[3:]) for sz in SIZES for F in FS]
        v = [score("bridge", c, 0) for c in cfgs]
        c = cfgs[int(np.argmax(v))]
        res[f"{kind}/all"] = dict(tune=max(v), recall=score("bridge", c, 1), cfg=c)
        for a in ARMS:
            r = res[f"{kind}/{a}"]
            print(f"{name} s{seed} {kind:6s} {a:8s} tune {r['tune']:.3f} test {r['recall']:.3f} {r['cfg']}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}_{seed}.json").write_text(json.dumps(res))


def summary():
    M = {}
    for kind in ("kmeans", "dyf"):
        print(f"\n== {kind} groups, recall@10 on test queries\n{'':13s}" + "".join(f"{a:>9s}" for a in ARMS))
        for s in SEARCH:
            runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{s}_[0-9].json"))]
            for a in ARMS:
                M[kind, a, s] = np.mean([r[f"{kind}/{a}"]["recall"] for r in runs])
            print(f"{s:13s}" + "".join(f"{M[kind, a, s]:9.3f}" for a in ARMS) + f"   ({len(runs)} seeds)")
        g = lambda a, b: np.array([M[kind, a, s] - M[kind, b, s] for s in SEARCH])  # noqa: E731, B023
        print(f"{'mean':13s}" + "".join(f"{np.mean([M[kind, a, s] for s in SEARCH]):9.3f}" for a in ARMS))
        for a, b in [
            ("density", "plain"),
            ("bridge", "plain"),
            ("bridge", "shuffled"),
            ("bridge", "pca8"),
            ("entropy", "plain"),
            ("entropy", "gap"),
            ("all", "plain"),
            ("all", "bridge"),
        ]:
            d = g(a, b)
            print(
                f"  {a} - {b}: mean {d.mean():+.4f} [{d.min():+.4f}, {d.max():+.4f}]  >=+.01 on {(d >= 0.01).sum()}/8  >0 on {(d > 0).sum()}/8"
            )
        br = (
            (g("bridge", "plain") >= 0.01).sum() >= 6
            and g("bridge", "plain").min() >= -0.01
            and (g("bridge", "shuffled") >= 0.01).sum() >= 6
        )
        print(
            f"  RULE bridge {'PASS' if br else 'FAIL'}; bridges special {'PASS' if br and g('bridge', 'pca8').mean() >= -0.005 else 'FAIL'}; density {'PASS' if (g('density', 'plain') >= 0.01).sum() >= 6 else 'FAIL'}; entropy {'PASS' if (g('entropy', 'plain') >= 0.01).sum() >= 6 and (g('entropy', 'gap') > 0).sum() >= 6 else 'FAIL'}"
        )
    for a in ("plain", "bridge", "all"):
        d = np.array([M["dyf", a, s] - M["kmeans", a, s] for s in SEARCH])
        print(
            f"dyf - kmeans, {a}: mean {d.mean():+.4f} [{d.min():+.4f}, {d.max():+.4f}]  dyf ahead {(d >= 0).sum()}/8"
            + (f"  RULE structure {'PASS' if (d >= 0).sum() >= 6 else 'FAIL'}" if a == "all" else "")
        )


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else run(sys.argv[2], int(sys.argv[3]))

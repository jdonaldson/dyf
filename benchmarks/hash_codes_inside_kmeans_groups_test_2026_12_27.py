"""Hash codes inside k-means groups: which 8 bytes per point best choose what to compare in full?

Data: the eight search sets of one_bit_centred_default_test_2026_12_27.py (up to 100k points), 1,000 held-out queries,
400 tune (group size n/256..n/32, F, plain ranking rule), 600 give the verdict. Groups: k-means, 15 iterations.
Procedure as in the bridge test: groups ranked by centre; the first F * b points are candidates; a cheap guess of each
candidate's score picks exactly b to compare in full. F in 2, 4, 8, 16.

Keys, all 8 bytes per point, describing the point's offset r from its group centre
  rand64   signs of r along 64 random orthogonal directions
  pca64    signs along the 64 leading principal directions of the offsets (dyf's kind of cut)
  rot64    the same 64-dimensional space, randomly rotated before taking signs (spreads variance over the bits)
  pca8     8 leading principal values, one byte each
  pca16    16 leading principal values, half a byte each
  bridge   nearest other centre B (4 bytes) and position t towards it (4 bytes)
  rand40+b, rot40+b   B in 2 bytes, t in 1, and 40 bits for the offset from the point on the A-B line
Guess from bits: s_A + sum_j (w_j . q) * sign_j * mean|w_j . r|.

Work in full vector products: all centres + vectors compared + query projections (one per direction) + per candidate
3/d for bridge, 1/d per stored value, 1/d per 8 bits (table lookup). Recall@10 at total work 3% and 6% of n, averaged. An
item as close as the true tenth neighbour counts as found. `free` repeats the test with query projections uncharged.

RULE (written before any run; two seeds averaged)
  Hash helps: pca64 >= plain + .01 on >= 6/8 sets.
  Fitted beats random: pca64 >= rand64 + .005 on >= 6/8 (rot64 judged the same way, separately).
  Hash beats plain numbers: the better of pca64/rot64 by mean is ahead of pca8 on >= 6/8 and by >= .003 on average.
  Bridge adds to bits: rot40+b >= rot64 + .005 on >= 6/8.

Prior art, from memory: inverted lists with short binary codes and exact re-ranking (e.g. IVF + RaBitQ, 2024), and
rotating PCA space before taking signs (ITQ, 2011).
Usage: ... run DATASET SEED | summary
"""

import json
import sys

import numpy as np
from bridge_sort_density_entropy_search_test_2026_12_27 import PLAIN, SIZES, WORK, Index
from one_bit_centred_default_test_2026_12_27 import HOME, SEARCH, load
from sklearn.cluster import KMeans

OUT = HOME / ".cache/dyf_hash_inside_groups_2026_12_27"
FS, NT = (2, 4, 8, 16), 400
KEYS = ["rand64", "pca64", "rot64", "pca8", "pca16", "bridge", "rand40+b", "rot40+b"]
ARMS = ["plain", *KEYS]


def directions(R, m, kind, rng):
    if kind == "rand":
        return np.linalg.qr(rng.standard_normal((R.shape[1], m)))[0].astype(np.float32)
    W = np.linalg.eigh(R.T @ R)[1][:, ::-1][:, :m].astype(np.float32)
    return W @ np.linalg.qr(rng.standard_normal((m, m)))[0].astype(np.float32) if kind == "rot" else W


def signs(R, W):
    p = R @ W
    return np.where(p > 0, 1, -1).astype(np.float32) * np.abs(p).mean(0)


def rounded(P, levels):
    top = np.quantile(np.abs(P), 0.999, 0) + 1e-9
    return (np.round(np.clip(P / top, -1, 1) * levels) / levels * top).astype(np.float32)


def make_keys(X, ix, rng):
    """key -> (decoded values, directions, per-candidate cost, uses bridge)."""
    A = ix.C[ix.cell]
    R = X - A
    t8 = np.round(np.clip(ix.t, -1, 1) * 127) / 127
    R2 = R - t8[:, None] * (ix.C[ix.B] - A)
    K = {"bridge": (None, None, 3, ix.t)}
    for kind in ("rand", "pca", "rot"):
        W = directions(R, 64, kind, rng)
        K[f"{kind}64"] = (signs(R, W), W, 8, None)
        if kind != "pca":
            W = directions(R2, 40, kind, rng)
            K[f"{kind}40+b"] = (signs(R2, W), W, 3 + 5, t8.astype(np.float32))
    for m, levels in ((8, 127), (16, 7)):
        W = directions(R, m, "pca", rng)
        K[f"pca{m}"] = (rounded(R @ W, levels), W, m, None)
    return K


def run(name, seed):
    X, Q, _ = load(name)
    n, d = X.shape
    Q = Q[np.random.default_rng(50 + seed).permutation(len(Q))[:1000]]
    cos = Q @ X.T
    near = cos >= (-np.partition(-cos, 9, 1)[:, 9] - 1e-6)[:, None]
    del cos
    half = (np.arange(NT), np.arange(NT, len(Q)))
    best = {a: (-1.0,) for a in ARMS}

    def evaluate(ix, S, how, key, val, F, h, free=False):
        """Recall for each F, averaged over the work targets, on query half h."""
        q = half[h]
        before = ix.order(S[q], how)
        G, cost, extra = None, 0.0, 0
        if key != "plain":
            Z, W, c, t = val
            G = (Q[q] @ W) @ Z.T if Z is not None else np.zeros((len(q), n), np.float32)
            cost, extra = c / d, 0 if W is None or free else W.shape[1]
        out = np.zeros(len(F))
        for r, i in enumerate(q):
            rank = before[r][ix.cell] + ix.pos
            g = None
            if G is not None:
                s = S[i]
                g = s[ix.cell] + G[r]
                if t is not None:
                    g += t * (s[ix.B] - s[ix.cell])
            for f, mult in enumerate(F):
                for w in WORK:
                    b = int(max(w * n - ix.k - extra, 0) / (1 + mult * cost))
                    if b < 1:
                        continue
                    pool = np.flatnonzero(rank < (mult * b if g is not None else b))
                    if g is not None and b < len(pool):
                        pool = pool[np.argpartition(-g[pool], b - 1)[:b]]
                    out[f] += min(10, near[i, pool].sum())
        return out / (10 * len(q) * len(WORK))

    for sz in SIZES:
        lab = KMeans(n // sz, init="random", n_init=1, max_iter=15, random_state=seed).fit(X).labels_
        rng = np.random.default_rng(seed)
        ix = Index(X, lab, rng)
        S = Q @ ix.C.T
        v = [evaluate(ix, S, h, "plain", None, (1,), 0)[0] for h in PLAIN]
        how = PLAIN[int(np.argmax(v))]
        if max(v) > best["plain"][0]:
            best["plain"] = (max(v), evaluate(ix, S, how, "plain", None, (1,), 1)[0], None, sz, 1)
        for key, val in make_keys(X, ix, rng).items():
            v = evaluate(ix, S, how, key, val, FS, 0)
            f = int(np.argmax(v))
            if v[f] > best[key][0]:
                best[key] = (
                    v[f],
                    evaluate(ix, S, how, key, val, (FS[f],), 1)[0],
                    evaluate(ix, S, how, key, val, (FS[f],), 1, True)[0],
                    sz,
                    FS[f],
                )
    for a in ARMS:
        print(
            f"{name} s{seed} {a:9s} tune {best[a][0]:.3f} test {best[a][1]:.3f} free {best[a][2] or best[a][1]:.3f} size {best[a][3]} F {best[a][4]}",
            flush=True,
        )
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}_{seed}.json").write_text(json.dumps(best, default=float))


def summary():
    M = {}
    for col, title in ((1, "projections charged (judged)"), (2, "projections free (sensitivity)")):
        print(f"\n== {title}\n{'':13s}" + "".join(f"{a:>10s}" for a in ARMS))
        for s in SEARCH:
            runs = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{s}_[0-9].json"))]
            for a in ARMS:
                M[a, s] = np.mean([r[a][col] if r[a][col] is not None else r[a][1] for r in runs])
            print(f"{s:13s}" + "".join(f"{M[a, s]:10.3f}" for a in ARMS) + f"  ({len(runs)} seeds)")
        mean = {a: np.mean([M[a, s] for s in SEARCH]) for a in ARMS}
        print(f"{'mean':13s}" + "".join(f"{mean[a]:10.3f}" for a in ARMS))

        def d(a, b):
            v = np.array([M[a, s] - M[b, s] for s in SEARCH])
            print(
                f"  {a} - {b}: mean {v.mean():+.4f} [{v.min():+.4f}, {v.max():+.4f}]  >=.01 {(v >= 0.01).sum()}/8  >=.005 {(v >= 0.005).sum()}/8  >0 {(v > 0).sum()}/8"
            )
            return v

        h = max(("pca64", "rot64"), key=mean.get)
        rules = {
            "hash helps": (d("pca64", "plain") >= 0.01).sum() >= 6,
            "fitted beats random (pca64)": (d("pca64", "rand64") >= 0.005).sum() >= 6,
            "fitted beats random (rot64)": (d("rot64", "rand64") >= 0.005).sum() >= 6,
        }
        v = d(h, "pca8")
        rules[f"hash ({h}) beats numbers"] = (v > 0).sum() >= 6 and v.mean() >= 0.003
        rules["bridge adds to bits"] = (d("rot40+b", "rot64") >= 0.005).sum() >= 6
        for a, b in (
            ("rand64", "plain"),
            ("rot64", "plain"),
            ("pca8", "plain"),
            ("bridge", "plain"),
            ("rand40+b", "rand64"),
            ("pca16", "pca8"),
            ("rot64", "pca16"),
            ("rot40+b", "bridge"),
        ):
            d(a, b)
        for k, ok in rules.items():
            print(f"  RULE {k}: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else run(sys.argv[2], int(sys.argv[3]))

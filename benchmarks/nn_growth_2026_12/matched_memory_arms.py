"""Growing cells vs non-growing memories that hold the same number of bytes. See the matched-memory pre-registration.

  matched_memory_arms.py fit SIZE...              k-means centres on warm-up (cached)
  matched_memory_arms.py run KEEP STREAM ARM...   ARM: grow_{nearest,planes}_{2means,sign}, fixed:SIZE, moving:SIZE,
                                                  knn_recent, knn_reservoir (add --device mps for the kNN arms)
STREAM: SXPS-0 (development) or SXPS-f0 .. SXPS-f3 (fresh test text).
Saves F (probability the memory gives the true next token) and N (count behind it; absent for kNN).
"""

import argparse  # noqa: I001
import pickle
import time

import numpy as np
from stream_memory_arms import C, K0, K1, PROV, SPLITS_PER_WINDOW, W, Flat, Tree, leaf_centres, load  # noqa: F401
from stream_memory_arms import pieces as old_pieces

VEC, ENTRY, E_MAX, DIM = 1920, 8, 256_000, 960
TEMPS = (0.01, 0.02, 0.05, 0.1, 0.2)
NEIGHBOURS = 32


def budget(keep):
    return K1 * (1 + keep) * VEC + E_MAX * ENTRY


def pieces(stream):
    order, s = stream.split("-")
    if s[0] != "f":
        return old_pieces(stream)
    return [f"{d}{s[1:]}f{int(i == 3)}" for i, d in enumerate(order)]


class Capped:
    """Count tables that never exceed E_MAX entries after an update: the smallest counts are dropped."""

    dropped = 0.0

    def cap(self):
        total = sum(len(s["cnt"]) for s in self.cells.values())
        if total <= E_MAX:
            return total
        v = np.fromiter((x for s in self.cells.values() for x in s["cnt"].values()), float, total)
        drop = total - int(0.9 * E_MAX)
        cut = np.partition(v, drop)[drop]
        ties = drop - int((v < cut).sum())  # drop only as many entries at the cut as needed
        for s in self.cells.values():
            for t in [t for t, x in s["cnt"].items() if x <= cut]:
                if s["cnt"][t] == cut:
                    if ties <= 0:
                        continue
                    ties -= 1
                self.dropped += s["cnt"].pop(t)
        return total


def sign_split(tree, K):
    w, b, side = Tree.divide(tree, K)
    return w, b, side


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


class Planes(Capped, Tree):
    split = "sign"

    def divide(self, K):
        if self.split == "sign":
            return sign_split(self, K)
        c, _, side = Flat.divide(self, K)
        return c[1] - c[0], 0.0, side


class Nearest(Capped, Flat):
    split, centred = "2means", False

    def divide(self, K):
        if self.split == "2means":
            return Flat.divide(self, K)
        _, _, side = sign_split(self, K)
        if side.all() or not side.any():
            return np.stack([K[0], K[0]]), 0.0, side
        return np.stack([unit(K[~side].mean(0)), unit(K[side].mean(0))]), 0.0, side


class Moving(Capped, Flat):
    """Same cells throughout, but each centroid tracks its members (rate 1/n, never below 1/256)."""

    def update(self, X, y, c, loss):
        super().update(X, y, c, loss)
        u, inv, m = np.unique(c, return_inverse=True, return_counts=True)
        s = np.zeros((len(u), X.shape[1]), np.float32)
        np.add.at(s, inv, X)
        if not hasattr(self, "row"):
            self.row = {cid: r for r, cid in enumerate(self.id)}
        for i, cid in enumerate(u):
            rate = m[i] / (min(self.cells[cid]["n"], 256.0) + m[i])
            r = self.row[cid]
            self.M[r] = unit((1 - rate) * self.M[r] + rate * s[i] / m[i])


class Still(Capped, Flat):
    pass


def set_keep(m_module, keep):
    m_module.KEEP, m_module.MIN_SIDE = keep, max(1, keep // 16)


def flat(cls, centres, X0, y0, rule=None, split=None):
    m = cls.__new__(cls)
    if split:
        m.split = split
    # Flat allocates room for the growing case only; controls may start with more cells than that
    import stream_memory_arms as sma

    saved = sma.K1
    sma.K1 = max(saved, len(centres))
    Flat.__init__(m, centres, X0, y0, rule)
    sma.K1 = saved
    return m


def run_knn(arm, X0, y0, X, y, keep, device):
    import torch

    size = budget(keep) // (VEC + 4)
    A, t = np.concatenate([X0, X]), np.concatenate([y0, y])
    n0, rng = len(X0), np.random.default_rng(0)
    if arm == "knn_recent":
        ids = np.arange(max(0, n0 - size), n0)
    else:  # reservoir over everything seen, warm-up included
        ids = rng.choice(n0, size, replace=False) if n0 > size else np.arange(n0)
    D = torch.from_numpy(A[ids]).to(device)
    yd = t[ids].copy()
    F = np.empty((len(TEMPS), len(y)))
    for a in range(0, len(y), W):
        q = torch.from_numpy(X[a : a + W]).to(device)
        S, I = (q @ D.T).topk(NEIGHBOURS, 1)
        S, I = S.cpu().numpy(), I.cpu().numpy()
        if a == 0:
            ref = np.sort(X[:W] @ A[ids].T, 1)[:, ::-1][:, :NEIGHBOURS]
            assert np.abs(ref - S).max() < 1e-4, "accelerator disagrees with CPU"
        hit = yd[I] == y[a : a + W, None]
        for k, T in enumerate(TEMPS):
            w = np.exp((S - S[:, :1]) / T)
            F[k, a : a + W] = (w * hit).sum(1) / w.sum(1)
        new, at = np.arange(n0 + a, n0 + a + W), n0 + a  # noqa: F841
        if len(yd) < size:  # room left
            grow = new[: size - len(yd)]
            D, yd = torch.cat([D, torch.from_numpy(A[grow]).to(device)]), np.concatenate([yd, t[grow]])
            ids, new = np.concatenate([ids, grow]), new[len(grow) :]
        if len(new):
            if arm == "knn_recent":
                slot = np.argpartition(ids, len(new) - 1)[: len(new)]  # overwrite the oldest
            else:
                j = np.array([rng.integers(0, i + 1) for i in new])
                ok = j < size
                last = {s: i for s, i in zip(j[ok], new[ok])}  # a later arrival wins a shared slot
                slot, new = np.array(list(last), int), np.array(list(last.values()), int)
            if len(new):
                ids[slot], yd[slot] = new, t[new]
                D[torch.from_numpy(slot).to(device)] = torch.from_numpy(A[new]).to(device)
        assert ids.max() < n0 + a + W and len(ids) <= size
    return F, None, dict(vectors=len(ids), bytes=len(ids) * (VEC + 4))


def run_cells(arm, X0, y0, X, y, plm, keep):
    import stream_memory_arms as sma

    set_keep(sma, keep)
    fits = pickle.load(open(C / "fits.pkl", "rb"))
    name, _, size = arm.partition(":")
    y0, y = y0.tolist(), y.tolist()
    if name.startswith("grow"):
        _, routing, split = name.split("_")
        if routing == "nearest":
            m = flat(Nearest, leaf_centres(fits["tree0"], X0), X0, y0, "error", split)
        else:
            m = Planes.__new__(Planes)
            m.split = split
            Tree.__init__(m, fits["tree0"], X0, y0, "error")
    else:
        centres = np.load(C / f"kmeans_warmup_{size}.npy")
        m = flat({"fixed": Still, "moving": Moving}[name], centres, X0, y0)
        for s in m.cells.values():
            s["keep"] = type(s["keep"])(maxlen=0)  # controls store no states
    nw, F, N, made, peak = len(y) // W, np.empty(len(y)), np.empty(len(y)), 0, 0
    for w in range(nw):
        s = slice(w * W, (w + 1) * W)
        c = m.route(X[s])
        f, n = m.read(c, y[s])
        F[s], N[s] = f, n
        a = PROV[0] * n / (n + PROV[1])
        m.update(X[s], y[s], c, -np.log((1 - a) * plm[s] + a * f))
        if m.rule:
            due = int((w + 1) * SPLITS_PER_WINDOW * 784 / nw) - made
            m.grow(due)
            made += due
        m.cap()
        entries = sum(len(q["cnt"]) for q in m.cells.values())
        stored = sum(len(q["keep"]) for q in m.cells.values())
        peak = max(peak, (len(m.cells) + stored) * VEC + entries * ENTRY)
    mass = sum(q["n"] for q in m.cells.values())
    return F, N, dict(cells=len(m.cells), entries=entries, bytes=peak, dropped=m.dropped / mass, failed=m.failed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("rest", nargs="+")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.mode == "fit":
        X0, *_ = load("news_fit")
        for size in map(int, a.rest):  # spherical Lloyd from random points; k-means++ takes minutes at these sizes
            t0, rng = time.time(), np.random.default_rng(0)
            M = X0[rng.choice(len(X0), size, replace=False)].copy()
            for it in range(12):
                lab, sim = np.empty(len(X0), int), np.empty(len(X0))
                for i in range(0, len(X0), 8192):
                    S = X0[i : i + 8192] @ M.T
                    lab[i : i + 8192] = S.argmax(1)
                    sim[i : i + 8192] = S.max(1)
                order = np.argsort(lab, kind="stable")
                u, start = np.unique(lab[order], return_index=True)
                M[u] = np.add.reduceat(X0[order], start)
                empty = np.setdiff1d(np.arange(size), u)
                M[empty] = X0[np.argsort(sim)[: len(empty)]]  # reseed empties at the worst-served points
                M /= np.linalg.norm(M, axis=1, keepdims=True)
            np.save(C / f"kmeans_warmup_{size}.npy", M)
            print("fit", size, f"mean cosine {sim.mean():.4f} empty {len(empty)} {time.time() - t0:.0f}s", flush=True)
        return
    keep, stream, arms = int(a.rest[0]), a.rest[1], a.rest[2:]
    X0, y0, _, mean = load("news_fit")
    parts = [load(q, mean) for q in pieces(stream)]
    X, y, lp = (np.concatenate([q[i] for q in parts]) for i in range(3))
    for arm in arms:
        t0 = time.time()
        if arm.startswith("knn"):
            F, N, info = run_knn(arm, X0, y0, X, y, keep, a.device)
        else:
            F, N, info = run_cells(arm, X0, y0, X, y, np.exp(lp), keep)
        assert info["bytes"] <= budget(keep), f"{arm} is over budget: {info}"
        extra = {} if N is None else {"N": N.astype(np.float32)}
        np.savez(C / f"matched_k{keep}_{stream}_{arm.replace(':', '')}.npz", F=F.astype(np.float32), **extra, **info)
        print(
            stream,
            f"keep {keep}",
            arm,
            {k: round(v, 4) for k, v in info.items()},
            f"budget {budget(keep) / 1e6:.0f}MB {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

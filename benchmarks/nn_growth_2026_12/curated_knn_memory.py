"""kNN memory whose eviction is curated by a partition. See tree-curated-knn-memory-preregistration.md.

  curated_knn_memory.py run KEEP STREAM ARM...  ARM = {dyf,kmeans,random}:K:RHO[:SEED], K in {256,1024}
  curated_knn_memory.py parity STREAM           RHO=1 must reproduce the saved knn_recent run exactly
  curated_knn_memory.py choose | test           settings on development streams, then the hypotheses

Memory holds the same number of vectors as knn_recent at that KEEP. The newest RHO share of slots is plain
recency. The rest is shared out max-min fair over cells: when full, the cell holding the most states loses
its oldest. Reads are identical to knn_recent (top 32 neighbours, softmax over similarity, temperature).
"""

import json  # noqa: F401
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from matched_memory_arms import NEIGHBOURS, TEMPS, VEC, budget, pieces
from stream_memory_arms import C, W, leaf_centres, load

HERE = Path(__file__).parent
RHOS = (0.0, 0.25, 0.5, 0.75)
KS = (256, 1024)
PARTS = ("dyf", "kmeans", "random")


def centres(part, K, X0):
    fits = pickle.load(open(C / "fits.pkl", "rb"))
    M = (
        leaf_centres(fits[{256: "tree0", 1024: "tree1"}[K]], X0)
        if part == "dyf"
        else fits[{256: "km0", 1024: "km1"}[K]]
    )
    return (M / np.linalg.norm(M, axis=1, keepdims=True)).astype(np.float32)


def assign(part, K, X0, A, seed):
    if part == "random":
        n = len(centres("dyf", K, X0))  # same cell count as the dyf arm
        return np.random.default_rng(seed).integers(0, n, len(A))
    M = centres(part, K, X0)
    return np.concatenate([(A[i : i + 8192] @ M.T).argmax(1) for i in range(0, len(A), 8192)])


def keep_mask(ids, cell, size, protect):
    """Exactly `size` of the candidates survive: the newest `protect`, then max-min fair over cells, newest first."""
    keep = np.zeros(len(ids), bool)
    if protect:
        keep[np.argpartition(-ids, protect - 1)[:protect]] = True
    rest = np.flatnonzero(~keep)
    room = size - protect
    if room == 0:
        return keep
    cnt = np.bincount(cell[rest])
    lo, hi = 0, int(cnt.max())
    while lo < hi:  # largest cap c with sum(min(cnt, c)) <= room
        c = (lo + hi + 1) // 2
        lo, hi = (c, hi) if np.minimum(cnt, c).sum() <= room else (lo, c - 1)
    cap = np.minimum(cnt, lo)
    slack = room - int(cap.sum())
    over = np.flatnonzero(cnt > lo)
    if slack:  # one more slot to the over-cap cells whose newest state is newest
        newest = np.zeros(len(cnt), np.int64)
        np.maximum.at(newest, cell[rest], ids[rest])
        cap[over[np.argsort(-newest[over], kind="stable")[:slack]]] += 1
    order = rest[np.lexsort((-ids[rest], cell[rest]))]  # by cell, newest first
    first = np.searchsorted(cell[order], np.arange(len(cnt)))
    rank = np.arange(len(order)) - first[cell[order]]
    keep[order[rank < cap[cell[order]]]] = True
    assert keep.sum() == size
    return keep


def run(arm, X0, y0, X, y, keep, device):
    import torch

    part, K, rho, *seed = arm.split(":")
    K, rho, seed = int(K), float(rho), int(seed[0]) if seed else 0
    size = budget(keep) // (VEC + 4)
    A, t = np.concatenate([X0, X]), np.concatenate([y0, y])
    n0 = len(X0)
    cell = np.zeros(len(A), np.int64) if rho == 1 else assign(part, K, X0, A, seed)
    protect = int(round(rho * size))
    ids = np.arange(max(0, n0 - size), n0)  # same start as knn_recent: the newest warm-up states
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
        new = np.arange(n0 + a, n0 + a + W)
        if len(ids) < size:  # room left
            grow = new[: size - len(ids)]
            D, yd = torch.cat([D, torch.from_numpy(A[grow]).to(device)]), np.concatenate([yd, t[grow]])
            ids, new = np.concatenate([ids, grow]), new[len(grow) :]
        if len(new):
            cand = np.concatenate([ids, new])
            k = keep_mask(cand, cell[cand], size, protect)
            free, enter = np.flatnonzero(~k[: len(ids)]), new[k[len(ids) :]]
            assert len(free) == len(enter)
            if len(enter):
                ids[free], yd[free] = enter, t[enter]
                D[torch.from_numpy(free).to(device)] = torch.from_numpy(A[enter]).to(device)
        assert ids.max() < n0 + a + W and len(ids) <= size and len(np.unique(ids)) == len(ids)
    occ = np.bincount(cell[ids])
    return F, dict(vectors=len(ids), bytes=len(ids) * (VEC + 4), cells_used=int((occ > 0).sum()))


def path(keep, stream, arm):
    return C / f"curated_k{keep}_{stream}_{arm.replace(':', '_')}.npz"


def main_run(keep, stream, arms, device="mps"):
    X0, y0, _, mean = load("news_fit")
    parts = [load(q, mean) for q in pieces(stream)]
    X, y = (np.concatenate([q[i] for q in parts]) for i in range(2))
    for arm in arms:
        if path(keep, stream, arm).exists():
            print("have", stream, arm, flush=True)
            continue
        t0 = time.time()
        F, info = run(arm, X0, y0, X, y, keep, device)
        assert info["bytes"] <= budget(keep)
        np.savez(path(keep, stream, arm), F=F.astype(np.float32), **info)
        print(stream, f"keep {keep}", arm, info, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        main_run(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "parity":
        X0, y0, _, mean = load("news_fit")
        parts = [load(q, mean) for q in pieces(sys.argv[2])]
        X, y = (np.concatenate([q[i] for q in parts]) for i in range(2))
        F, _ = run("dyf:256:1", X0, y0, X, y, 64, "mps")
        old = np.load(C / f"matched_k64_{sys.argv[2]}_knn_recent.npz")["F"]
        print("max |F - knn_recent F|", float(np.abs(F.astype(np.float32) - old).max()))

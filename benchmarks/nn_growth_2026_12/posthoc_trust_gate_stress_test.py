"""POST HOC: does the tree still help the trust gate against a stronger incumbent and a free partition?

Changes from the registered screen: features also get all cross products; learning rates and temperature reach
further; extra partition `token` = the current input token (free, no index); `token+grown` stacks both.
Usage: posthoc_trust_gate_stress_test.py run PARTITION TEMP | report
"""

import json
import sys
from itertools import combinations

import numpy as np
from stream_memory_arms import C, W, pieces  # noqa: F401
from tree_trust_gate import STREAMS, features, nodes_for, stream_loss

PARTS = ["none", "path", "leaf", "kmeans", "grown", "shuffled", "token", "token+grown"]
TEMPS, RATE_W, RATE_B = ("0.0025", "0.005", "0.01"), (0.1, 0.3, 1.0), (0.1, 0.3, 1.0)


def rich(x):
    f = x[:, 1:6]
    return np.concatenate([x, np.stack([f[:, i] * f[:, j] / 4 for i, j in combinations(range(5), 2)], 1)], 1)


def nodes(part, s):
    if part == "none":
        return None
    if part.startswith("token"):
        t = np.concatenate([np.concatenate([[0], np.load(C / f"{q}.npz")["tgt"][:-1]]) for q in pieces(s)])
        t = np.unique(t, return_inverse=True)[1][:, None]
        if part == "token":
            return t
        g = nodes_for("features+grown", s)
        return np.concatenate([np.where(g >= 0, g + t.max() + 1, -1), t], 1)
    return nodes_for("features+" + part, s)


def run(part, T):
    L = {}
    for s in STREAMS:
        p = np.exp(np.concatenate([np.load(C / f"{q}.npz")["lp"] for q in pieces(s)]).astype(np.float64))
        n = nodes(part, s)
        pk, x = features(s, float(T))
        x = rich(x)
        for rw in RATE_W:
            for rb in RATE_B if n is not None else (0.0,):
                L.setdefault((rw, rb), []).append(stream_loss(p, pk, x, n, rw, rb))
    keys = list(L)
    np.savez(C / f"gate_stress_{part}_{T}.npz", loss=np.stack([np.stack(L[k]) for k in keys]), keys=np.array(keys))
    print(part, T, "done", flush=True)


def report():
    best = {}
    for part in PARTS:
        opts = []
        for T in TEMPS:
            z = np.load(C / f"gate_stress_{part}_{T}.npz")
            m = z["loss"].mean((1, 2))
            opts.append((m.min(), T, tuple(z["keys"][m.argmin()]), z["loss"][m.argmin()]))
        best[part] = min(opts, key=lambda o: o[0])
        print(f"{part:12s} loss {best[part][0]:.4f}  T {best[part][1]}  rates {best[part][2]}")
    block = np.array([[f"{q}:{i // 10}" for q in pieces(s) for i in range(196)] for s in STREAMS]).ravel()
    u, inv = np.unique(block, return_inverse=True)
    n, draw = np.bincount(inv), np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
    out = {}
    for a, b in [
        ("path", "none"),
        ("grown", "none"),
        ("kmeans", "none"),
        ("token", "none"),
        ("shuffled", "none"),
        ("path", "leaf"),
        ("path", "kmeans"),
        ("grown", "path"),
        ("grown", "kmeans"),
        ("grown", "token"),
        ("token+grown", "token"),
        ("token+grown", "grown"),
    ]:
        d = best[b][3] - best[a][3]
        lo, hi = np.percentile(np.bincount(inv, d.ravel())[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
        out[f"{a} vs {b}"] = [float(d.mean()), float(lo), float(hi), int((d.mean(1) > 0).sum())]
        print(
            f"{a:12s} vs {b:8s} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] {(d.mean(1) > 0).sum()}/6  "
            f"by segment {np.round(d.reshape(6, 4, 196).mean((0, 2)), 4)}"
        )
    json.dump(out, open(C / "gate_stress_report.json", "w"), indent=1)


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[2], sys.argv[3])

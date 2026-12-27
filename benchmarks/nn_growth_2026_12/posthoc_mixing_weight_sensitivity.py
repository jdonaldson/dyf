"""POST HOC: do the arm rankings survive a different way of setting the mixing weight?

tuned  : registered procedure, but with a grid that reaches lower lam (the registered one stopped at its edge)
online : per-window exponential weights with fixed share over the same grid, using past loss only (deployable)
oracle : best single setting per stream chosen on that stream (ceiling, not deployable)
Usage: posthoc_mixing_weight_sensitivity.py ARM   -> writes one json; `report` prints the table.
"""

import json
import sys

import numpy as np
from stream_memory_arms import C, W, pieces

LAM = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
STREAMS = [f"{o}-{s}" for o in ("SXPS", "XPSX", "PSXP") for s in (0, 1)]
ARMS = [
    "global_window",
    "kmeans_fixed",
    "dyf_fixed",
    "dyf_grow_error",
    "dyf_grow_size",
    "centred_grow_error",
    "flat_grow_error",
    "kmeans_hindsight",
    "dyfleaf_nearest_fixed",
    "dyfleaf_nearest_grow",
    "knn",
]


def grid(stream, arm):
    """Return settings and a (settings, tokens) loss matrix."""
    p = np.exp(np.concatenate([np.load(C / f"{q}.npz")["lp"] for q in pieces(stream)]).astype(np.float64))
    keys, F, A = [], [], []
    if arm == "knn":
        z = np.load(C / f"arm_{stream}_knn.npz")
        for t in (0.02, 0.05, 0.1, 0.2):
            w = np.exp((z["S"] - z["S"][:, :1]) / t)
            keys.append(t), F.append((w * z["M"]).sum(1) / w.sum(1)), A.append(1.0)
    elif arm == "global_window":
        z = np.load(C / f"arm_{stream}_global.npz")
        for g in range(5):
            keys.append(g), F.append(z["F"][g]), A.append(1.0)
    else:
        z = np.load(C / f"arm_{stream}_{arm}.npz")
        for t in (0, 4, 16, 64, 256, 1024):
            keys.append(t), F.append(z["F"]), A.append(z["N"] / np.maximum(z["N"] + t, 1e-9))
    out = [((l, k), -np.log((1 - l * a) * p + l * a * f)) for l in LAM for k, f, a in zip(keys, F, A)]
    return [k for k, _ in out], np.stack([v for _, v in out]).astype(np.float32)


def one(arm):
    k, L = grid("tune", arm)
    pick = int(L.mean(1).argmin())
    res = {"tuned_setting": k[pick], "tuned": [], "online": [], "oracle": [], "oracle_setting": [], "lm": []}
    for s in STREAMS:
        k, L = grid(s, arm)
        res["lm"].append(float(L[0].mean()))  # lam 0
        res["tuned"].append(float(L[pick].mean()))
        o = int(L.mean(1).argmin())
        res["oracle"].append(float(L[o].mean()))
        res["oracle_setting"].append(k[o])
        # mix the experts' probabilities; weights move only after a window has been scored
        w, tot = np.full(len(k), 1 / len(k)), 0.0
        for i in range(0, L.shape[1], W):
            B = L[:, i : i + W].astype(np.float64)
            tot -= np.log(w @ np.exp(-B)).sum()
            g = np.log(w) - B.sum(1)
            w = np.exp(g - g.max())
            w = 0.98 * w / w.sum() + 0.02 / len(k)
        res["online"].append(float(tot / L.shape[1]))
    json.dump(res, open(C / f"posthoc_{arm}.json", "w"))


def report():
    R = {a: json.load(open(C / f"posthoc_{a}.json")) for a in ARMS if (C / f"posthoc_{a}.json").exists()}
    print("gain over the model alone (nats)")
    for a, r in R.items():
        g = {m: np.mean(r["lm"]) - np.mean(r[m]) for m in ("tuned", "online", "oracle")}
        print(
            f"{a:20s} tuned {g['tuned']:+.4f} {str(r['tuned_setting']):14s} online {g['online']:+.4f}  "
            f"oracle {g['oracle']:+.4f} {r['oracle_setting'][:3]}"
        )
    for a, b in [
        ("dyf_grow_error", "kmeans_fixed"),
        ("dyf_grow_error", "flat_grow_error"),
        ("dyf_grow_error", "dyf_grow_size"),
        ("flat_grow_error", "kmeans_fixed"),
        ("dyf_grow_error", "global_window"),
        ("centred_grow_error", "dyf_grow_error"),
        ("dyfleaf_nearest_fixed", "dyf_fixed"),
        ("dyfleaf_nearest_fixed", "kmeans_fixed"),
        ("dyfleaf_nearest_grow", "dyf_grow_error"),
        ("dyfleaf_nearest_grow", "flat_grow_error"),
        ("dyfleaf_nearest_grow", "kmeans_fixed"),
        ("dyfleaf_nearest_grow", "dyfleaf_nearest_fixed"),
    ]:
        print(
            f"{a} minus-loss vs {b}: "
            + "  ".join(
                f"{m} {np.mean(d := np.array(R[b][m]) - R[a][m]):+.4f} wins {(d > 0).sum()}/6"
                for m in ("tuned", "online", "oracle")
            )
        )


report() if sys.argv[1] == "report" else one(sys.argv[1])

"""Settings on development streams, then C1-C3 and the null contrast N on fresh text.
See tree-curated-knn-memory-preregistration.md.

  score_curated_knn_memory.py choose KEEP   write curated-knn-frozen-settings-keep{KEEP}.json (refuses to overwrite)
  score_curated_knn_memory.py test KEEP     hypotheses on the 12 fresh streams, frozen settings only
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from curated_knn_memory import KS, RHOS
from curated_knn_memory import path as cpath
from matched_memory_arms import TEMPS, pieces
from stream_memory_arms import C, W

HERE = Path(__file__).parent
ORDERS = ("SXPS", "XPSX", "PSXP")
DEV = [f"{o}-{s}" for o in ORDERS for s in (0, 1)]
TEST = [f"{o}-f{s}" for o in ORDERS for s in range(4)]
LAM = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
SEG = 196  # windows per segment
RETURN = slice(3 * SEG, 3 * SEG + 40)  # first 20,480 tokens of the returning segment


def frozen(keep):
    return HERE / f"curated-knn-frozen-settings-keep{keep}.json"


def lm(stream):
    return np.concatenate([np.load(C / f"{p}.npz")["lp"] for p in pieces(stream)]).astype(np.float64)


def fpath(keep, stream, run):
    if run in ("knn_recent", "knn_reservoir"):
        return C / f"matched_k{keep}_{stream}_{run}.npz"
    return cpath(keep, stream, run)


def token_loss(F, p, lam, k):
    return -np.log((1 - lam) * p + lam * F[k])


def grid(keep, stream, run):
    F = np.load(fpath(keep, stream, run))["F"].astype(np.float64)
    p = np.exp(lm(stream))
    base = -np.log(p)
    return {(l, k): float((base - token_loss(F, p, l, k)).mean()) for l in LAM for k in range(len(TEMPS))}


def best(keep, run):
    with ThreadPoolExecutor(3) as ex:
        G = list(ex.map(lambda s: grid(keep, s, run), DEV))
    mean = {k: np.mean([g[k] for g in G]) for k in G[0]}
    k = max(mean, key=mean.get)
    return mean[k], k


def choose(keep):
    if frozen(keep).exists():
        sys.exit(f"{frozen(keep).name} already exists; settings are frozen")
    inc = json.loads((HERE / f"matched-memory-frozen-settings-keep{keep}.json").read_text())["arms"]
    out = {
        "keep": keep,
        "arms": {a: {**inc[a], "dev_gain": inc[a]["dev_gain"]} for a in ("knn_recent", "knn_reservoir")},
    }
    big = json.loads(frozen(64).read_text())["arms"] if keep != 64 else None
    for part in ("dyf", "kmeans"):
        if big:  # 20 MB keeps the 130 MB choice of K and RHO
            K, rho = big[part]["K"], big[part]["rho"]
            opts = [(K, rho)]
        else:
            opts = [(K, rho) for K in KS for rho in RHOS]
        res = []
        for K, rho in opts:
            g, k = best(keep, f"{part}:{K}:{rho}")
            print(f"  {part}:{K}:{rho} development gain {g:.4f} at lam {k[0]} T {TEMPS[k[1]]}", flush=True)
            res.append((g, K, rho, k))
        g, K, rho, k = max(res)
        out["arms"][part] = {"run": f"{part}:{K}:{rho}", "K": K, "rho": rho, "lam": k[0], "k": k[1], "dev_gain": g}
    K, rho = out["arms"]["dyf"]["K"], out["arms"]["dyf"]["rho"]
    g, k = best(keep, f"random:{K}:{rho}:0")
    out["arms"]["random"] = {"run": f"random:{K}:{rho}:0", "K": K, "rho": rho, "lam": k[0], "k": k[1], "dev_gain": g}
    out["arms"]["random_seed1"] = {**out["arms"]["random"], "run": f"random:{K}:{rho}:1"}
    for a, v in out["arms"].items():
        print(a, v)
        if v["lam"] == LAM[-1]:
            print("  WARNING: lam at the edge of the grid")
    frozen(keep).write_text(json.dumps(out, indent=1))


def test(keep):
    arms = json.loads(frozen(keep).read_text())["arms"]
    names = ["lm"] + list(arms)
    block, T, online = [], {a: [] for a in names}, {a: [] for a in names}
    for s in TEST:
        lp = lm(s)
        p, nb = np.exp(lp), 10 * W
        # blocks keyed by text, as in the rerun: the same text in two rotations is resampled together
        block.append(np.concatenate([[f"{q}:{i // nb}" for i in range(0, SEG * W, W)] for q in pieces(s)]))
        for a in names:
            if a == "lm":
                l = on = -lp
            else:
                F = np.load(fpath(keep, s, arms[a]["run"]))["F"].astype(np.float64)
                l = token_loss(F, p, arms[a]["lam"], arms[a]["k"])
                L = np.stack([token_loss(F, p, lam, k).reshape(-1, W) for lam in LAM[::2] for k in range(len(TEMPS))])
                w, on = np.full(len(L), 1 / len(L)), np.empty(L.shape[1])
                for i in range(L.shape[1]):
                    on[i] = -np.log(w @ np.exp(-L[:, i])).sum() / W
                    g = np.log(w) - L[:, i].sum(1)
                    w = np.exp(g - g.max())
                    w = 0.98 * w / w.sum() + 0.02 / len(w)
            T[a].append(l.reshape(-1, W).mean(1))
            online[a].append(on if len(on) == len(l) // W else on.reshape(-1, W).mean(1))
        print("scored", s, flush=True)
    block = np.concatenate(block)
    sample = np.repeat([int(s[-1]) for s in TEST], 4 * SEG)
    ret = np.tile(np.isin(np.arange(4 * SEG), np.arange(4 * SEG)[RETURN]), len(TEST))
    rng = np.random.default_rng(0)

    def diff(d, mask=None):
        m = np.ones(len(d), bool) if mask is None else mask
        u, inv = np.unique(block[m], return_inverse=True)
        n = np.bincount(inv)
        draw = rng.integers(0, len(u), (4000, len(u)))
        t = np.bincount(inv, d[m])[draw].sum(1) / n[draw].sum(1)
        return dict(
            mean=float(d[m].mean()),
            lo=float(np.percentile(t, 2.5)),
            hi=float(np.percentile(t, 97.5)),
            samples=[float(d[m & (sample == k)].mean()) for k in range(4)],
        )

    def show(tag, g, verdict=""):
        print(
            f"{tag:34s} {g['mean']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] samples {np.round(g['samples'], 4)} {verdict}"
        )

    out = {}
    for label, src in (("frozen settings (registered)", T), ("online weights (secondary)", online)):
        V = {a: np.concatenate(src[a]) for a in names}
        print(f"\n== {label}, KEEP {keep}: lm loss {V['lm'].mean():.4f}")
        r = {"gain": {a: diff(V["lm"] - V[a]) for a in names[1:]}}
        for a, g in r["gain"].items():
            show(f"gain {a} ({arms[a]['run']})", g)
        g = r["N random seed0 vs seed1"] = diff(V["random_seed1"] - V["random"])
        n_ok = abs(g["mean"]) < 0.001 and g["lo"] <= 0 <= g["hi"]
        show("N random seed 0 vs seed 1", g, "gate OK" if n_ok else "GATE FAILED: C1-C3 void")
        g = r["C1 dyf vs knn_recent"] = diff(V["knn_recent"] - V["dyf"])
        c1 = g["mean"] >= 0.003 and g["lo"] > 0 and min(g["samples"]) > 0
        show("C1 dyf vs knn_recent", g, "PASS" if c1 else "FAIL")
        g = r["C2 dyf vs kmeans"] = diff(V["kmeans"] - V["dyf"])
        c2 = g["mean"] >= 0.001 and g["lo"] > 0 and min(g["samples"]) > 0
        show("C2 dyf vs kmeans", g, "PASS" if c2 else "FAIL")
        show("   dyf vs random", diff(V["random"] - V["dyf"]))
        for b in ("kmeans", "random", "knn_reservoir"):
            show(f"   {b} vs knn_recent", diff(V["knn_recent"] - V[b]))
        d = V["knn_recent"] - V["dyf"]
        g1, g2 = r["C3 returning segment, first 40 windows"], r["C3 rest of stream"] = diff(d, ret), diff(d, ~ret)
        show("C3 dyf vs recent, returning start", g1)
        show("C3 dyf vs recent, rest of stream", g2)
        r["verdicts"] = {"N_gate_ok": n_ok, "C1": c1, "C2": c2}
        out[label] = r
    out["peak_MB"] = {a: max(float(np.load(fpath(keep, s, arms[a]["run"]))["bytes"]) / 1e6 for s in TEST) for a in arms}
    print("\npeak MB:", {a: round(v, 1) for a, v in out["peak_MB"].items()})
    (HERE / f"curated-knn-scores-keep{keep}-2026-12-27.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"choose": choose, "test": test}[sys.argv[1]](int(sys.argv[2]))

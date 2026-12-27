"""Choose settings on development streams, then score R1-R3 on fresh text. See the matched-memory pre-registration.

score_matched_memory_rerun.py keep          candidate's development gain at each KEEP
score_matched_memory_rerun.py choose KEEP   pick lam/tau/temperature and control sizes, write the frozen file
score_matched_memory_rerun.py test KEEP          R1-R3 on fresh streams, using the frozen file only
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matched_memory_arms import TEMPS, pieces
from stream_memory_arms import C, W

HERE = Path(__file__).parent
frozen = lambda keep: HERE / f"matched-memory-frozen-settings-keep{keep}.json"  # noqa: E731
ORDERS = ("SXPS", "XPSX", "PSXP")
DEV = [f"{o}-{s}" for o in ORDERS for s in (0, 1)]
TEST = [f"{o}-f{s}" for o in ORDERS for s in range(4)]
GROW = ["grow_nearest_2means", "grow_nearest_sign", "grow_planes_2means", "grow_planes_sign"]
SIZES = [1024, 2048, 4096, 9216, 17408, 34816]
LAM = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
TAU = [0, 4, 16, 64, 256, 1024]


def lm(stream):
    return np.concatenate([np.load(C / f"{p}.npz")["lp"] for p in pieces(stream)]).astype(np.float64)


def path(keep, stream, arm):
    return C / f"matched_k{keep}_{stream}_{arm.replace(':', '')}.npz"


def token_loss(z, p, lam, k):
    if "N" in z:
        a = lam * z["N"] / np.maximum(z["N"] + k, 1e-9)
        return -np.log((1 - a) * p + a * z["F"])
    return -np.log((1 - lam) * p + lam * z["F"][k])


def grid(keep, stream, arm):
    z = dict(np.load(path(keep, stream, arm)))
    p = np.exp(lm(stream))
    ks = TAU if "N" in z else range(len(TEMPS))
    base = -np.log(p)
    return {(l, k): float((base - token_loss(z, p, l, k)).mean()) for l in LAM for k in ks}


def best(keep, arm):
    with ThreadPoolExecutor(3) as ex:
        G = list(ex.map(lambda s: grid(keep, s, arm), DEV))
    mean = {k: np.mean([g[k] for g in G]) for k in G[0]}
    k = max(mean, key=mean.get)
    return mean[k], k


def show_keep():
    for keep in (8, 16, 64):
        print("KEEP", keep, "candidate development gain %.4f at %s" % best(keep, GROW[0]), flush=True)  # noqa: UP031


def choose(keep):
    if frozen(keep).exists():
        sys.exit(f"{frozen(keep).name} already exists; settings are frozen")
    out = {"keep": keep, "arms": {}}
    for name in GROW + ["knn_recent", "knn_reservoir"]:
        g, k = best(keep, name)
        out["arms"][name] = {"run": name, "lam": k[0], "k": k[1], "dev_gain": g}
    for name in ("fixed", "moving"):
        opts = []
        for size in SIZES:
            if path(keep, DEV[0], f"{name}:{size}").exists():
                g, k = best(keep, f"{name}:{size}")
                print(f"  {name}:{size} development gain {g:.4f} at {k}", flush=True)
                opts.append((g, size, k))
        g, size, k = max(opts)
        out["arms"][name] = {"run": f"{name}:{size}", "lam": k[0], "k": k[1], "dev_gain": g}
    for a, v in out["arms"].items():
        print(a, v)
        if v["lam"] == LAM[-1]:
            print("  WARNING: lam at the edge of the grid")
    frozen(keep).write_text(json.dumps(out, indent=1))


def test(keep):
    fz = json.loads(frozen(keep).read_text())
    arms = fz["arms"]
    rng = np.random.default_rng(0)
    # per stream and 10-window block: summed loss of each arm
    names = ["lm"] + list(arms)
    block, T, online = [], {a: [] for a in names}, {a: [] for a in names}
    for s in TEST:
        lp = lm(s)
        p, nb = np.exp(lp), 10 * W
        ids = np.concatenate([[f"{q}:{i // nb}" for i in range(0, 196 * W, W)] for q in pieces(s)])
        block.append(ids)
        for a in names:
            if a == "lm":
                l = -lp
                on = l
            else:
                z = dict(np.load(path(keep, s, arms[a]["run"])))
                l = token_loss(z, p, arms[a]["lam"], arms[a]["k"])
                ks = TAU if "N" in z else range(len(TEMPS))
                L = np.stack([token_loss(z, p, lam, k).reshape(-1, W) for lam in LAM[::2] for k in ks])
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
    sample = np.repeat([int(s[-1]) for s in TEST], 784)
    u, inv = np.unique(block, return_inverse=True)
    n = np.bincount(inv)
    draw = rng.integers(0, len(u), (4000, len(u)))

    def diff(d):
        t = np.bincount(inv, d)[draw].sum(1) / n[draw].sum(1)
        return dict(
            mean=float(d.mean()),
            lo=float(np.percentile(t, 2.5)),
            hi=float(np.percentile(t, 97.5)),
            samples=[float(d[sample == k].mean()) for k in range(4)],
        )

    out = {}
    for label, src in (("frozen settings (registered)", T), ("online weights (secondary)", online)):
        V = {a: np.concatenate(src[a]) for a in names}
        print(f"\n== {label}: lm loss {V['lm'].mean():.4f}")
        r = {"gain": {a: diff(V["lm"] - V[a]) for a in names[1:]}}
        for a, g in r["gain"].items():
            print(f"{a:22s} gain {g['mean']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]  {arms[a]['run']}")
        for tag, rivals in (("R1", ("fixed", "moving")), ("R2", ("knn_recent", "knn_reservoir"))):
            ok = []
            for b in rivals:
                g = r[f"{tag} {b}"] = diff(V[b] - V[GROW[0]])
                ok.append(g["mean"] >= 0.005 and g["lo"] > 0 and min(g["samples"]) > 0)
                print(
                    f"{tag} candidate vs {b:14s} {g['mean']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] "
                    f"samples {np.round(g['samples'], 4)}"
                )
            print(f"   {tag}", "PASS" if all(ok) else "FAIL")
        n2, ns, p2, ps = (V[g] for g in GROW)
        for tag, d in (
            ("R3 nearest over planes", (p2 + ps - n2 - ns) / 2),
            ("R3 2-means over sign", (ns + ps - n2 - p2) / 2),
            ("R3 interaction", (ns - n2) - (ps - p2)),
        ):
            g = r[tag] = diff(d)
            same = abs(sum(np.sign(g["samples"]))) == 4
            print(
                f"{tag:24s} {g['mean']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] samples {np.round(g['samples'], 4)}",
                "counts" if abs(g["mean"]) >= 0.003 and same else "does not count",
            )
        out[label] = r
    mem = {a: [float(np.load(path(keep, s, arms[a]["run"]))["bytes"]) / 1e6 for s in TEST] for a in arms}
    print("\npeak MB:", {a: round(max(v), 1) for a, v in mem.items()})
    out["peak_MB"] = {a: max(v) for a, v in mem.items()}
    (HERE / f"matched-memory-rerun-scores-keep{keep}-2026-12-26.json").write_text(json.dumps(out, indent=1))


if sys.argv[1] == "keep":
    show_keep()
elif sys.argv[1] == "choose":
    choose(int(sys.argv[2]))
else:
    test(int(sys.argv[2]))

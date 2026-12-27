"""Tune mixing weights on Wikipedia, score every arm on the six streams, print the H1-H7 decisions."""

import json
from pathlib import Path

import numpy as np
from stream_memory_arms import C, W, pieces

STREAMS = [f"{o}-{s}" for o in ("SXPS", "XPSX", "PSXP") for s in (0, 1)]
CELL = [
    "kmeans_fixed",
    "dyf_fixed",
    "dyf_grow_error",
    "dyf_grow_size",
    "dyf_grow_random",
    "flat_grow_error",
    "centred_grow_error",
    "kmeans_hindsight",
]
LAM = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TAU = [0, 1, 4, 16, 64, 256, 1024]
TEMP = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
rng = np.random.default_rng(0)


def lm(stream):
    return np.concatenate([np.load(C / f"{p}.npz")["lp"] for p in pieces(stream)]).astype(np.float64)


def candidates(stream, arm):
    """Yield (setting, per-token loss)."""
    p = np.exp(lm(stream))
    if arm == "knn":
        z = np.load(C / f"arm_{stream}_knn.npz")
        for t in TEMP:
            w = np.exp((z["S"] - z["S"][:, :1]) / t)
            f = (w * z["M"]).sum(1) / w.sum(1)
            for l in LAM:
                yield (l, t), -np.log((1 - l) * p + l * f)
        return
    if arm in ("global", "global_window"):
        z = np.load(C / f"arm_{stream}_global.npz")
        rows = [4] if arm == "global" else range(4)
        for g in rows:
            for l in LAM:
                yield (l, 0, g), -np.log((1 - l) * p + l * z["F"][g])
        return
    z = np.load(C / f"arm_{stream}_{arm}.npz")
    for l in LAM:
        for t in TAU:
            a = l * z["N"] / np.maximum(z["N"] + t, 1e-9)
            yield (l, t), -np.log((1 - a) * p + a * z["F"])


arms = ["global", "global_window"] + CELL + (["knn"] if (C / "arm_PSXP-1_knn.npz").exists() else [])
base = {s: -lm(s) for s in STREAMS}
loss, picked = {"lm": base}, {}
print(f"tune: lm {-lm('tune').mean():.4f}")
for a in arms:
    best = min(((l.mean(), k) for k, l in candidates("tune", a)), key=lambda q: q[0])
    picked[a] = best[1]
    allc = {s: {k: l for k, l in candidates(s, a) if k == best[1]} for s in STREAMS}
    loss[a] = {s: allc[s][best[1]] for s in STREAMS}
    print(f"tune: {a:20s} {best[0]:.4f} setting {best[1]}")

block = {s: np.array([f"{p}:{i // (10 * W)}" for p in pieces(s) for i in range(196 * W)]) for s in STREAMS}


def compare(a, b, mask=lambda s: slice(None)):
    """Loss of b minus loss of a (positive: a is better), per run, with a text-block bootstrap."""
    runs, tot, cnt = [], {}, {}
    for s in STREAMS:
        d = (loss[b][s] - loss[a][s])[mask(s)]
        runs.append(d.mean())
        u, inv = np.unique(block[s][mask(s)], return_inverse=True)
        for k, v, n in zip(u, np.bincount(inv, d), np.bincount(inv)):
            tot[k], cnt[k] = tot.get(k, 0) + v, cnt.get(k, 0) + n
    t, n = np.array(list(tot.values())), np.array(list(cnt.values()))
    i = rng.integers(0, len(t), (4000, len(t)))
    lo, hi = np.percentile(t[i].sum(1) / n[i].sum(1), [2.5, 97.5])
    return t.sum() / n.sum(), lo, hi, sum(r > 0 for r in runs), runs


seg = 196 * W
first20 = slice(3 * seg, 3 * seg + 20_000)
print("\nmean loss over stream; gain over lm; by segment 1..4; cells, count entries")
for a in ["lm"] + arms:
    m = np.mean([loss[a][s].mean() for s in STREAMS])
    g = [np.mean([(base[s] - loss[a][s])[i * seg : (i + 1) * seg].mean() for s in STREAMS]) for i in range(4)]
    mem = ""
    if a in CELL:
        z = [np.load(C / f"arm_{s}_{a}.npz") for s in STREAMS]
        mem = f"{int(np.mean([q['cells'] for q in z]))} cells {np.mean([q['entries'] for q in z]) / 1e3:.0f}k entries"
    print(f"{a:20s} {m:.4f}  {np.mean([base[s].mean() for s in STREAMS]) - m:+.4f}  {np.round(g, 4)}  {mem}")

out = {}


def show(tag, a, b, mask=lambda s: slice(None)):
    d, lo, hi, k, runs = compare(a, b, mask)
    out[tag] = dict(a=a, b=b, gain=d, lo=lo, hi=hi, wins=k, runs=runs)
    print(f"{tag:10s} {a} better than {b} by {d:+.4f} [{lo:+.4f}, {hi:+.4f}] wins {k}/6")
    return d, lo, hi, k


print()
E = "dyf_grow_error"
d, lo, hi, k = show("H1", E, "kmeans_fixed")
print("   H1", "PASS" if d >= 0.01 and lo > 0 and k == 6 else "FAIL")
r1, r2 = show("H2 size", E, "dyf_grow_size"), show("H2 random", E, "dyf_grow_random")
print("   H2", "PASS" if r1[0] >= 0.005 and r1[1] > 0 and r2[1] > 0 else "FAIL")
d, lo, hi, k = show("H3", E, "flat_grow_error")
print("   H3", "PASS" if d >= -0.005 else "FAIL")
r = [show("H4 " + g[6:], E, g) for g in ("global", "global_window")]
print("   H4", "PASS" if min(x[0] for x in r) >= 0.01 else "FAIL")
if "knn" in arms:
    gk, ge = show("H5 knn", "knn", "lm")[0], show("H5 grow", E, "lm")[0]
    print(f"   H5 share of kNN gain {ge / gk:.2f}", "PASS" if ge >= 0.5 * gk else "FAIL")
d, *_ = show("H6", E, "global_window", lambda s: first20)
print("   H6", "PASS" if d >= 0.01 else "FAIL")
show("x centred", "centred_grow_error", E)
show("x cen-flat", "centred_grow_error", "flat_grow_error")
show("x hindsight", "kmeans_hindsight", E)
show("x fixed", "dyf_fixed", "kmeans_fixed")

# H7: does drift add to recent loss when predicting the next four windows?
feats = {}
for s in STREAMS:
    L, z = base[s].reshape(-1, W).mean(1), np.load(C / f"arm_{s}_drift.npz")
    t = np.arange(7, len(L) - 4)
    past = np.stack([[L[i - n + 1 : i + 1].mean() for i in t] for n in (1, 2, 4, 8)], 1)
    feats[s] = (past, np.stack([z["js"][t], z["cos"][t]], 1), np.array([L[i + 1 : i + 5].mean() for i in t]))


def r2(folds, drift=None):
    sse = sst = 0
    for f in folds:
        tr = [s for s in STREAMS if s not in f]
        X = lambda ss: np.concatenate(  # noqa: E731
            [np.column_stack([np.ones(len(feats[s][2])), feats[s][0]] + ([drift[s]] if drift else [])) for s in ss]
        )
        y = lambda ss: np.concatenate([feats[s][2] for s in ss])  # noqa: E731
        beta = np.linalg.lstsq(X(tr), y(tr), rcond=None)[0]
        sse += ((y(f) - X(f) @ beta) ** 2).sum()
        sst += ((y(f) - y(tr).mean()) ** 2).sum()
    return 1 - sse / sst


for name, folds in {
    "rotation (registered)": [STREAMS[i : i + 2] for i in (0, 2, 4)],
    "document sample": [STREAMS[0::2], STREAMS[1::2]],
}.items():
    b0, b1 = r2(folds), r2(folds, {s: feats[s][1] for s in STREAMS})
    null = [
        r2(folds, {s: np.roll(feats[s][1], rng.integers(20, len(feats[s][1]) - 20), 0) for s in STREAMS}) - b0
        for _ in range(200)
    ]
    ok = b1 - b0 >= 0.02 and b1 - b0 > np.percentile(null, 95)
    print(
        f"H7 leave-one-{name}-out: loss only R2 {b0:.4f}, +drift {b1 - b0:+.4f}, null p95 {np.percentile(null, 95):+.4f}",
        "PASS" if ok else "FAIL",
    )
    out["H7 " + name] = dict(base=b0, delta=b1 - b0, null95=float(np.percentile(null, 95)))
out["settings"] = {k: list(v) for k, v in picked.items()}
json.dump(
    out, open(Path(__file__).with_name("preregistered-hypothesis-scores-2026-12-26.json"), "w"), indent=1, default=float
)

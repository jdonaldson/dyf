"""Descriptive follow-up to flicker_bridges_descriptive.py (development only, controls chosen AFTER seeing its result).

Does dyf togetherness still predict the per-token kNN gain once domain, the current token and membership of the
largest (unsplittable) dyf leaf are known? Fit on -0 streams, scored on -1 streams. The token feature is a
smoothed mean gain per current token, computed for training rows without their own text piece.
"""

import numpy as np
from stream_memory_arms import C, pieces

z = np.load(C / "flicker_features_dev.npz")
ORDERS = ("SXPS", "XPSX", "PSXP")


def rows(sample):
    out = []
    for o in ORDERS:
        s = f"{o}-{sample}"
        k = np.load(C / f"arm_{s}_knn.npz")
        S, M = k["S"], k["M"]
        for seg, p in enumerate(pieces(s)):
            f = {n.split("/")[1]: z[n] for n in z.files if n.startswith(p + "/")}
            g = seg * 100_352 + f["pos"]
            w = np.exp((S[g].astype(float) - S[g].max(1, keepdims=True)) / 0.02)
            pm = (w * M[g]).sum(1) / w.sum(1)
            f["gain"] = np.log(0.9 * np.exp(-f["loss"]) + 0.1 * pm) + f["loss"]
            n = len(g)
            f["dX"], f["dP"] = np.full(n, float(p[0] == "X")), np.full(n, float(p[0] == "P"))
            f["ent2"] = f["entropy"] ** 2
            f["piece"] = np.full(n, p)
            out.append(f)
    return {k: np.concatenate([f[k] for f in out]) for k in out[0]}


def encode(gain, token, query, m=20):
    n = np.bincount(token, minlength=60000)
    s = np.bincount(token, gain, minlength=60000)
    return ((s + m * gain.mean()) / (n + m))[query]


tr, te = rows(0), rows(1)
te["tokgain"] = encode(tr["gain"], tr["token"], te["token"])
tr["tokgain"] = np.empty(len(tr["gain"]))
for p in np.unique(tr["piece"]):
    r = tr["piece"] == p
    tr["tokgain"][r] = encode(tr["gain"][~r], tr["token"][~r], tr["token"][r])


def predict(keys):
    A, B = (np.column_stack([d[k] for k in keys]) for d in (tr, te))
    mu, sd = A.mean(0), A.std(0) + 1e-12
    A, B = (np.column_stack([np.ones(len(M)), (M - mu) / sd]) for M in (A, B))
    return B @ np.linalg.lstsq(A, tr["gain"], rcond=None)[0]


y = te["gain"]
tss = (y - y.mean()) ** 2
base = ["entropy", "ent2", "top", "density"]
adds = {
    "dyf together": ["dyf_together"],
    "dyf flicker": ["dyf_flicker"],
    "dyf both": ["dyf_together", "dyf_flicker"],
    "dyf biggest leaf": ["dyf_biggest"],
    "kmeans both": ["kmeans_together", "kmeans_flicker"],
}
ladder = {
    "base": base,
    "+domain": base + ["dX", "dP"],
    "+domain+token": base + ["dX", "dP", "tokgain"],
    "+domain+token+biggest": base + ["dX", "dP", "tokgain", "dyf_biggest"],
}
# blocks of 10 windows keyed by text piece, so a text shared by rotations is resampled together
piece = te["piece"].astype(str)
key = np.char.add(np.char.add(piece, "_"), (te["pos"] // 5120).astype(str))
block = np.unique(key, return_inverse=True)[1]
nb = block.max() + 1
wts = np.random.default_rng(0).multinomial(nb, np.ones(nb) / nb, 2000)
den = np.bincount(block, tss)
print("test rows", len(y), "blocks", nb, "| R2 increments x1000 [95% block bootstrap]; then domains S X P")
for lname, keys in ladder.items():
    e0 = (y - predict(keys)) ** 2
    print(f"\n{lname}: R2 {1 - e0.sum() / tss.sum():.5f}")
    for aname, a in adds.items():
        if set(a) <= set(keys):
            continue
        d = e0 - (y - predict(keys + a)) ** 2
        b = 1000 * (wts @ np.bincount(block, d)) / (wts @ den)
        dom = [1000 * d[np.char.startswith(piece, c)].sum() / tss.sum() for c in "SXP"]
        lo, hi = np.quantile(b, [0.025, 0.975])
        print(
            f"  {aname:17s} {1000 * d.sum() / tss.sum():+6.2f} [{lo:+.2f}, {hi:+.2f}]  ",
            " ".join(f"{v:+.2f}" for v in dom),
        )
share = [round(float(te["dyf_biggest"][np.char.startswith(piece, c)].mean()), 3) for c in "SXP"]
print("\nshare of test tokens in dyf's biggest leaf, S X P:", share)

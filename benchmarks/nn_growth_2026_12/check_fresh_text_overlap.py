"""Share of 32-token runs in each fresh block that also occur in the first run's text, or in another fresh sample."""

import numpy as np
from stream_memory_arms import C

N = 32
MIX = np.random.default_rng(0).integers(1, 2**63, N, dtype=np.uint64) | np.uint64(1)


def grams(piece):
    t = np.load(C / f"{piece}.npz")["tgt"].astype(np.uint64)
    w = np.lib.stride_tricks.sliding_window_view(t, N)
    with np.errstate(over="ignore"):
        return (w * MIX).sum(1, dtype=np.uint64)


old = {d: np.concatenate([grams(f"{d}{s}") for s in range(4)]) for d in "SXP"}
new = {(d, s, f): grams(f"{d}{s}f{f}") for d in "SXP" for s in range(4) for f in range(2)}
for d in "SXP":
    vs_old = [np.isin(new[d, s, f], old[d]).mean() for s in range(4) for f in range(2)]
    vs_new = [
        np.isin(new[d, s, f], np.concatenate([new[d, q, g] for q in range(4) for g in range(2) if q != s])).mean()
        for s in range(4)
        for f in range(2)
    ]
    back = [np.isin(new[d, s, 1], new[d, s, 0]).mean() for s in range(4)]
    print(
        d,
        "in first-run text",
        np.round(vs_old, 4),
        "in other samples",
        np.round(vs_new, 4),
        "second block in first block",
        np.round(back, 4),
    )

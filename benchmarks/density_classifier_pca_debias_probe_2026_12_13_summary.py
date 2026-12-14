"""Apply the pre-registered verdict rule to the debias probe results.

An arm beats cpca on a dataset when its mean AMI (over K = 4, 6, 8) and its lift@14
both exceed cpca's seed mean by more than cpca's seed range. "Recovers more
structure" = wins on >= 5 of the datasets run.
"""

import json
from pathlib import Path

import numpy as np

R = json.loads(Path(__file__).with_name("density_classifier_pca_debias_probe_2026_12_13_results.json").read_text())

ARMS = ["random", "cpca", "iter", "iter_pure", "wcpca", "ppca", "cpca_c", "ppca_c", "itq_c"]


def mami(r):
    return np.mean([r["ami@4"], r["ami@6"], r["ami@8"]])


def agg(runs, f):
    v = np.array([f(r) for r in runs])
    return v.mean(), v.max() - v.min()


print(f"{'dataset':14s} {'|mu|':>5s}  " + "  ".join(f"{a:>15s}" for a in ARMS))
print(" " * 22 + "  ".join(f"{'ami  lift14':>15s}" for _ in ARMS))
wins = {a: 0 for a in ARMS}
for ds, v in R.items():
    arms = v["arms"]
    base_a, rng_a = agg(arms["cpca"], mami)
    base_l, rng_l = agg(arms["cpca"], lambda r: r["lift@14"])
    cells = []
    for a in ARMS:
        ma, _ = agg(arms[a], mami)
        ml, _ = agg(arms[a], lambda r: r["lift@14"])
        win = ma > base_a + rng_a and ml > base_l + rng_l
        wins[a] += win
        cells.append(f"{ma:.3f} {ml:6.0f}{'*' if win else ' '}")
    print(f"{ds:14s} {v['mu_norm']:5.2f}  " + "  ".join(f"{c:>15s}" for c in cells))
print("\ncpca seed range (ami / lift14) per dataset:")
for ds, v in R.items():
    print(f"  {ds:14s} {agg(v['arms']['cpca'], mami)[1]:.3f} / {agg(v['arms']['cpca'], lambda r: r['lift@14'])[1]:.0f}")
print("\nwins over cpca (* = both metrics beyond cpca seed range):")
for a in ARMS:
    print(f"  {a:10s} {wins[a]}/{len(R)}")

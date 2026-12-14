"""Apply the pre-registered rules in block_eigen_solver_checks_2026_12_13.py to its results."""

import json
from pathlib import Path

import numpy as np

R = json.loads(Path(__file__).with_name("block_eigen_solver_checks_2026_12_13_results.json").read_text())
old, new = R["old_power_iteration_0.12.0"], R["new_block_solver"]

print("1 ACCURACY (fit_raw_pca, 14 components vs exact eigh)")
acc_ok = True
for name in new["accuracy"]:
    o, n = old["accuracy"][name], new["accuracy"][name]
    sep = np.array(n["separated"])
    wo = min(np.array(o["cos"])[sep]) if sep.any() else float("nan")
    wn = min(np.array(n["cos"])[sep]) if sep.any() else float("nan")
    acc_ok &= n["pass"]
    print(
        f"  {name:13s} subspace old {o['subspace']:.4f} new {n['subspace']:.4f} | worst separated |cos| "
        f"old {wo:.4f} new {wn:.4f} | new pass={n['pass']}"
    )
print(f"  -> accuracy {'PASS' if acc_ok else 'FAIL'}")

print("\n2 SPEED (new <= 2x old)")
sp_ok = True
for key, vo in old["speed"].items():
    vn = new["speed"][key]
    ok = vn <= 2 * vo
    sp_ok &= ok
    print(f"  {key:30s} old {vo:9.3f} new {vn:9.3f}  ratio {vn / vo:5.2f} {'ok' if ok else 'SLOW'}")
print(f"  -> speed {'PASS' if sp_ok else 'FAIL'}")

print("\n3 TREES (seed-mean ARI, 3 seeds)")
tr_ok = True
for score in ("louvain_ari", "oracle_ari"):
    deltas = []
    for name in new["tree"]:
        o = np.array([r[score] for r in old["tree"][name]])
        n = np.array([r[score] for r in new["tree"][name]])
        tol = max(0.02, o.max() - o.min())
        ok = n.mean() >= o.mean() - tol
        tr_ok &= ok
        deltas.append(n.mean() - o.mean())
        print(
            f"  {score:11s} {name:13s} old {o.mean():.4f} (range {o.max() - o.min():.4f}) "
            f"new {n.mean():.4f} (range {n.max() - n.min():.4f}) delta {n.mean() - o.mean():+.4f} "
            f"{'ok' if ok else 'WORSE'}"
        )
    md = float(np.mean(deltas))
    tr_ok &= md >= -0.005
    print(f"  {score}: mean delta over sets {md:+.4f} {'ok' if md >= -0.005 else 'WORSE'}")
print(f"  -> trees {'PASS' if tr_ok else 'FAIL'}")

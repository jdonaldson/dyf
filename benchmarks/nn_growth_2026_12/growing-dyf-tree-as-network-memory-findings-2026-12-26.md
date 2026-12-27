# Growing dyf trees as memory for a frozen language model: findings, 2026-12-26

Question (Justin): can dyf grow its tree over time, track drift, and feed those signals back into a neural network?
Model: SmolLM2-360M base, frozen; key = final normed hidden state. Text: streams that switch between SEC 10-Q,
arXiv and Python source and then return to the first domain. All gains are in nats of next-token loss over the
model alone, mixed in as `p = (1 - a) p_LM + a p_memory`.

Three pre-registered experiments. Each pre-registration's SHA-256 was computed before its results; experiment 1's was
only printed in the session log and saved to a file afterwards. Each file was later extended with a Deviations section;
`check_preregistration_hashes.py` shows every file matches its hash once that section is reset, so nothing else changed.
Code edited after results: post hoc arms added to `stream_memory_arms.py`, and `if __name__` guards added to
`tree_trust_gate.py` and `matched_memory_arms.py` so other scripts could import them. Neither changes a scored number.
At commit, every script was run through `ruff format` and given `noqa` comments for the repo's lint hook; a syntax-tree
comparison against the copies as run shows identical code (two docstrings lost leading spaces).
A cold reader (fresh agent, data without the reasoning) audited a first draft of this file; its corrections are below.

## 1. Cell counts in a growing tree (`growing-tree-as-network-memory-preregistration.md`)

Six runs (2 independent text samples). Model loss 2.2559. Registered tuning.

| arm | gain |
|---|---|
| recent-token table | +.0090 |
| fixed k-means, 1024 cells | +.0147 |
| fixed dyf tree, ~1024 leaves | +.0082 |
| growing dyf tree, split on error | +.0137 |
| growing k-means, split on error | +.0207 |
| k-means fitted on the test stream (hindsight) | +.0317 |
| exact kNN over all past states | +.0780 |

All seven hypotheses failed. H1 (stop rule): growing dyf vs fixed k-means -.0010 [-.0015, -.0004], 2/6 runs.
H5: growing dyf reached 18% of kNN's gain (bar 50%). H7: dyf drift signals added R² +.0022 to recent loss alone
(R² .848; bar .02). Growing arms held 4-6x the count entries of the fixed ones, so memory was not matched.

## 2. Matched memory on fresh text (`matched-memory-growth-rerun-preregistration.md`)

Run because, post hoc in experiment 1, growing cells routed by nearest centroid beat fixed k-means 6/6. Every arm
got the same byte budget. At 130 MB the fixed and moving controls used only 68 MB, because warm-up had too few states
for more than 34,816 cells; growing arms used 112-121 MB and kNN 130 MB. At 20 MB all arms used 19-20 MB. Settings were frozen on the six experiment-1 streams; the verdict uses 12 fresh streams
(4 independent samples). Model loss 2.2943.

| arm | 130 MB (registered) | 20 MB (secondary) |
|---|---|---|
| growing, nearest centroid, 2-means split (candidate) | +.0225 | +.0218 |
| growing, nearest centroid, dyf sign split | +.0240 | +.0223 |
| growing, dyf hyperplanes, 2-means split | +.0133 | +.0136 |
| growing, dyf hyperplanes, dyf sign split | +.0141 | +.0141 |
| fixed k-means (size chosen on development) | +.0236 | +.0214 |
| k-means whose centroids follow their members | +.0348 | +.0298 |
| kNN over the most recent states that fit | +.1127 | +.0877 |
| kNN over a uniform sample of past states | +.0668 | +.0287 |

- **R1 FAIL** (stop rule, half one): candidate vs fixed -.0012 [-.0017, -.0006]; vs moving centroids -.0123.
- **R2 FAIL** (half two): candidate vs recent-state kNN -.0902 [-.0952, -.0854]; vs reservoir kNN -.0444.
- **R3**: routing by nearest centroid beats routing by dyf's hyperplanes by +.0096 [+.0088, +.0103], 4/4 samples.
  dyf's sign split vs 2-means: +.0012 in favour of the sign split, under the .003 bar.

The 20 MB budget and online mixing weights give the same verdicts, but candidate vs fixed changes sign: -.0012 in
the registered cell, +.0004 [-.0001, +.0009] at 20 MB, +.0011 and +.0014 with online weights. Growth ties fixed k-means
that had about half its memory; it does not beat it. Online weights raise every cell arm by .006-.008, consistent with
the registered mixing weight sitting at its grid edge.

## 3. A tree that decides how much to trust kNN (`tree-trust-gate-for-knn-preregistration.md`)

Screen only, on the six experiment-1 streams. The gate learns online how much weight kNN gets per token.

| gate sees | gain |
|---|---|
| one global weight | +.1200 |
| neighbour similarity and model confidence | +.1554 |
| same + offsets along the frozen dyf path (candidate) | +.1664 |
| same + leaf offsets only | +.1646 |
| same + 1024 k-means cells | +.1656 |
| same + growing dyf path | +.1680 |
| same + shuffled leaves (null) | +.1570 |
| dyf path offsets alone, no features | +.1354 |

Registered: G1 PASS (+.0110 over features, 6/6), G2 FAIL (+.0009 over k-means), G3 PASS (+.0016).
Post hoc stress test (cross-product features, wider grids): offsets keyed on the **current input token** beat the
growing tree by .0042 (0/6), and the tree added +.0003 [-.0004, +.0010] on top of them. Not credited to dyf; no fresh
text was spent on it.

## What this says

- Count tables in cells are a weak memory here: the best cell arm in any experiment gained about a third of what plain
  recent-state kNN gained within the same byte budget.
- Where routing mattered, dyf's hyperplanes lost to nearest-centroid routing, and nearest-centroid cells that adapt
  their centroids beat ones that grow.
- dyf's drift signals added almost nothing beyond the model's own recent loss.
- No positive for growth survives. In the gate a growing tree beat the same tree frozen by +.0016 (registered G3), and
  by +.0032 on the returning domain (post hoc stress test). But shuffled leaves gain the same +.0016 over no tree, and
  a leaf created by a split starts with an empty Adagrad accumulator, so it takes larger steps late in the stream. No
  control separates that from growth, so G3 is not evidence that growth helps.

## Limits

One 360M model, one layer (the last), three very different domains with abrupt switches. Count tables, kNN mixing and
a gate are three simple feedback paths; adapters inside the network were not tested. Mixing weights often sat at the
low edge of their grids (lam .02). The Python-source fresh samples share 1-10% of 32-token runs with each other; fresh SEC text shares 0.6-2.4% with the
development text the settings were tuned on. In the gate stress test the token baseline's learning rate sat at the top
of its grid, so it may be understated; that leans against dyf.

## Next

Pre-registered, not run: `growing-adapter-routing-preregistration.md` (per-passage adapters routed by a growing tree,
judged on forgetting when a domain returns).

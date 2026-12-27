# Growing dyf trees as memory for a frozen language model: findings, 2026-12-26

Question (Justin): can dyf grow its tree over time, track drift, and feed those signals back into a neural network?
Model: SmolLM2-360M base, frozen; key = final normed hidden state. Text: streams that switch between SEC 10-Q,
arXiv and Python source and then return to the first domain. All gains are in nats of next-token loss over the
model alone, mixed in as `p = (1 - a) p_LM + a p_memory`.

Four pre-registered experiments (the fourth added 2026-12-27). Each pre-registration's SHA-256 was computed before its results; experiment 1's was
only printed in the session log and saved to a file afterwards. Each file was later extended with a Deviations section
(experiment 4's records its deviations after its results, like the others);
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

## 4. A partition that decides what a kNN memory keeps (`tree-curated-knn-memory-preregistration.md`, 2026-12-27)

Proposed after experiment 2's fresh-text results showed recent-state kNN (+.1127) far ahead of a reservoir sample
of the same size (+.0668); the pre-registration says so. Hash frozen at 12:23 before any candidate run. Same
streams and memory size in vectors as experiment 2 (67,486 at 130 MB, 10,261 at 20 MB); only eviction differs. A
share RHO of slots is plain recency; the rest is max-min fair over cells (the fullest cell loses its oldest
state). Cells: dyf leaves, k-means centres, or random assignment (null). Before registration: with RHO = 1 the code
reproduces the saved `knn_recent` run (max |dF| 6e-8), and the eviction rule matches a slow reference 300/300.
Code edited after registration: the run script gained a `STREAMS` override (after the development runs, before the
fresh-text runs) so it could run the test streams; no scoring code changed. The 20 MB development runs and settings
were done after the 130 MB fresh-text results had been seen (14:14 vs 14:16); the choice was mechanical (K and RHO
carried over, lam and T picked by the script on development streams).

Settings were chosen on the six development streams. For dyf and k-means, development gain rose with RHO at every
cell count, and the chosen RHO .75 sits at the edge of the grid (RHO 1 is `knn_recent` and was not offered). Both
picked 256 cells; mixing weight .1 and temperature .01 (the low edge) for every arm, as for `knn_recent`.
Development gains at 130 MB: knn_recent .1121, random .1122, dyf .1115, k-means .1115.

| arm (fresh text) | 130 MB (registered) | 20 MB (secondary) |
|---|---|---|
| kNN, most recent states | +.1127 | +.0877 |
| kNN, reservoir sample | +.0668 | +.0287 |
| dyf cells, RHO .75 (candidate) | +.1118 | +.0869 |
| k-means cells, RHO .75 | +.1117 | +.0869 |
| random cells, RHO .75, seed 0 | +.1127 | +.0880 |
| random cells, RHO .75, seed 1 | +.1127 | +.0879 |

- **N (null contrast gate), 130 MB: passes as written, but tests almost nothing.** Seed 0 vs seed 1: -.0000
  [-.0000, +.0000]. With random cells every cell holds about the same count, so "fullest cell loses its oldest" is
  close to "oldest overall", and at 130 MB random cells reproduce `knn_recent` to four decimals. The two seeds agree
  almost by construction, so this experiment has no working null contrast at 130 MB. The verdicts below rest on the
  size of the differences against the registered bars, not on a measured noise floor.
- **C1 FAIL** (stop rule): dyf vs knn_recent -.0009 [-.0014, -.0005], negative in 4/4 samples.
- **C2 FAIL**: dyf vs k-means +.0000 [-.0001, +.0002]. dyf vs random -.0009.
- **C3** (mechanism, descriptive): on the first 20,480 tokens of the returning segment dyf beats knn_recent by
  +.0044 [+.0026, +.0064], 4/4 samples; on the rest of the stream it loses -.0012 [-.0017, -.0008]. The returning
  window is 5% of the tokens, so the net is negative. By rotation (post hoc, means only), the returning gain is
  +.0099 when SEC returns, +.0029 for arXiv and +.0003 for Python; at the start of the second segment, where a new
  domain arrives, it is -.0004 to +.0003. So the gain is specific to a domain coming back, and mostly to SEC.
  k-means cells (post hoc, not in the scorer's output): +.0049 on the returning window, -.0013 on the rest; by
  rotation +.0112, +.0030, +.0004. That the memory still holds the old domain's states is inferred from loss; memory
  contents were not saved.
- Online mixing weights: same verdicts (C1 -.0011, C2 +.0001, C3 +.0039 / -.0014).
- **20 MB (secondary, no pass/fail; the null gate is registered for the 130 MB hypotheses only):** dyf vs
  knn_recent -.0008 [-.0014, -.0003] (3/4 samples negative), but -.0000 [-.0004, +.0004] with online weights; dyf vs
  k-means +.0001; dyf vs random -.0011; no gain on the returning segment (-.0002 [-.0011, +.0008]). Random cells are
  the one arm ahead of recency: +.0003 [-.0000, +.0006], and +.0004 [+.0002, +.0006] in 4/4 samples with online
  weights (development: .0931 vs .0929). The seed contrast is +.0001 [+.0000, +.0002], 4/4 positive; the scorer
  prints "GATE FAILED" because its interval excludes 0. Seed noise of that size equals the dyf vs k-means
  difference, so at 20 MB those two cannot be told apart from seed noise.

The verdict: at 130 MB, curating a kNN memory by cell, dyf or k-means, helps when a domain returns (mostly SEC), but
costs more on the other 95% of tokens than it buys; at 20 MB it does not help on return at all. On development text
more recency was better at every step of the grid.

## What this says

- Count tables in cells are a weak memory here: the best cell arm in any experiment gained about a third of what plain
  recent-state kNN gained within the same byte budget.
- Where routing mattered, dyf's hyperplanes lost to nearest-centroid routing, and nearest-centroid cells that adapt
  their centroids beat ones that grow.
- dyf's drift signals added almost nothing beyond the model's own recent loss.
- Used to decide what a kNN memory keeps, dyf cells tie k-means cells and both lose to plain recency (experiment 4).
  Across the four experiments dyf has never beaten k-means, and has sometimes lost to it (experiment 1: fixed dyf
  tree +.0082 vs fixed k-means +.0147).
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

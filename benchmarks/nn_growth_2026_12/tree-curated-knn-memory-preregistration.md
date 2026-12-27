---
title: "Tree-curated kNN memory: pre-registration"
date: 2026-12-27
---

# Question

Can a dyf partition decide what a fixed-size kNN memory of hidden states keeps, so that it beats keeping
the most recent states?

# Why this test, and what was seen first

On the fresh test text (matched-memory rerun, 2026-12-26), kNN over the most recent states gained +.1127
nats/token at 130 MB, and the same memory filled by reservoir sampling gained +.0668. So what a memory
keeps matters a great deal. Recency has one blind spot: when a domain returns, its states have been
evicted. This idea was formed **after** seeing those fresh-text results for the two kNN arms. The candidate
has not been run on any stream. All of its settings are chosen on development streams only, and the
fresh text is used once, for the hypotheses below.

In three earlier tests the dyf tree at best tied k-means, so k-means cells are the control that matters,
and random cells are the null for "any partition at all".

# Setup (unchanged from the matched-memory rerun)

- SmolLM2-360M base, frozen; final normed hidden states, centred on the warm-up mean, unit length.
- Streams: four 100,352-token segments (196 windows of 512 tokens), rotations SXPS, XPSX, PSXP; the fourth
  segment returns to the first segment's domain. Development: 6 streams (`{order}-{0,1}`). Fresh test: 12
  streams (`{order}-f{0..3}`), 4 independent samples.
- Each window is predicted from memory, then its states are added. Read: top 32 neighbours by cosine,
  softmax over similarity at temperature T, mixed as `p = (1-lam) p_LM + lam p_mem`.
- Memory size is fixed in vectors: 67,486 at the 130 MB budget (KEEP 64), 10,261 at 20 MB (KEEP 8). Every
  arm starts from the same memory, the newest warm-up states.

# Arms

All arms hold exactly the same number of vectors and read identically. Only eviction differs.

| arm | eviction |
|---|---|
| `knn_recent` (incumbent) | drop the oldest state |
| `knn_reservoir` (reference) | reservoir sample over everything seen |
| `dyf` (candidate) | the newest share RHO of slots is plain recency; the rest is max-min fair over cells, each state assigned to its nearest dyf leaf centroid; when over, the cell holding the most states loses its oldest |
| `kmeans` (control) | same rule, k-means cells fitted on the warm-up |
| `random` (null) | same rule, each state given a random cell, same cell count as `dyf` |

Cells: dyf trees with 256 and 1031 leaves (`fits.pkl` tree0/tree1); k-means with 256 and 1024 centres
(`fits.pkl` km0/km1). Routing by nearest centroid (it beat hyperplane routing in the rerun, R3).

Code: `curated_knn_memory.py`. Checked before registration: with RHO = 1 the code reproduces the saved
`knn_recent` run on SXPS-0 (max |dF| = 6e-8); the eviction rule matches a slow one-at-a-time reference on
300/300 random cases.

# Settings, chosen on development streams only

- `dyf` and `kmeans`: each picks its own K in {256, 1024}, RHO in {0, .25, .5, .75}, lam in the rerun's grid
  and temperature in {.01, .02, .05, .1, .2}, by mean gain over the 6 development streams. RHO = 1 is not
  offered: it is `knn_recent`.
- `random`: takes the `dyf` arm's K and RHO (so it isolates the partition) and picks its own lam and T.
- `knn_recent`, `knn_reservoir`: settings from the existing frozen file
  `matched-memory-frozen-settings-keep{64,8}.json`; their runs are reused.
- 20 MB: the 130 MB choice of K and RHO is kept; lam and T are chosen again on development streams.
- Written to `curated-knn-frozen-settings-keep{K}.json`; the script refuses to overwrite it.

# Hypotheses (fresh text, 130 MB, frozen settings)

Scoring as in the rerun: mean over tokens, 95% interval from a bootstrap over 10-window blocks, and the
mean in each of the 4 independent samples.

- **C1 (stop rule).** `dyf` beats `knn_recent` by at least .003 nats/token over the whole stream, interval
  above 0, and in 4/4 samples. If C1 fails, tree curation of a kNN memory is closed.
- **C2.** `dyf` beats `kmeans` by at least .001, interval above 0, 4/4 samples. Also reported: `dyf` vs
  `random`. If C1 passes and C2 fails, the gain belongs to curation, not to dyf.
- **C3 (mechanism, descriptive).** Gain of `dyf` over `knn_recent` on the first 20,480 tokens of the
  returning (fourth) segment, against the rest of the stream. Prediction: the gain is concentrated there.
  If C1 passes but the gain is not larger there, the stated mechanism is wrong and is reported as such.
- **N (null contrast, gate).** `random` with seed 0 vs seed 1, same settings. Expected: |difference|
  below .001 with an interval covering 0. If not, the pipeline makes effects of this size from nothing and
  C1-C3 are void.

Secondary, no pass/fail: everything at 20 MB; online mixing weights; peak bytes; cells in use at the end.

# Pre-flight

- Baseline cost: `knn_recent` is the cheapest memory there is; the candidate adds one nearest-centroid
  lookup per state and a sort per window.
- Cheapest ablation: `random` cells under the same rule (curation without structure).
- Known issues carried over: SEC fresh text overlaps development text by 0.6-2.4% of 32-token runs; Python
  fresh samples overlap each other by up to 9.9%.

## Deviations

Recorded 2026-12-27, after the results.

1. `run_curated_knn_development.sh` gained a `STREAMS` override after the development runs and before the fresh-text
   runs, so the same script could run the test streams. No scoring code changed.
2. The 20 MB development runs and settings choice were made after the 130 MB fresh-text results were seen. The
   choice was mechanical: K and RHO carried over as registered, lam and T picked by the script on development streams.
3. The null contrast N tested little at 130 MB: random cells under this rule behave almost exactly like recency, so
   the two seeds agree by construction. At 20 MB (where N is not registered) its interval excluded 0 (+.0001).
4. Post hoc, not registered: returning-window gain by rotation and for k-means, and the new-domain (second segment)
   window, computed from the saved per-run arrays.

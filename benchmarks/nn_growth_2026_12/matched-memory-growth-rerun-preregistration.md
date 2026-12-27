# Does growth still help when every arm gets the same memory?

Pre-registration for the rerun, written 2026-12-26 after the first run was fully scored (H1-H7 all failed) and
before any fresh text was encoded or any matched-memory arm was run.

## Why

Post hoc in the first run, growing cells with nearest-centroid routing beat fixed k-means on 6/6 runs
(+.006 nats). Three things could explain that without growth deserving the credit:

1. growing arms held 4-6x the count entries, plus up to 64 stored states per cell;
2. the split rule (2-means) changed together with the routing (nearest centroid);
3. the comparison was chosen after seeing the results, on two independent text samples.

## What stays the same

Frozen SmolLM2-360M base, final normed state, warm-up news, 512-token windows, predict a whole window and then
update, the mixing formula, the split schedule (about 256 to 1024 cells), splitting on summed loss.

## Text

- **Development**: the six streams of the first run. All settings are chosen there.
- **Test**: fresh documents from the same three sources, taken after the documents the first run used, in 4
  disjoint samples (one per split) x 3 rotations = 12 streams of 4 x 100k tokens. **4 independent samples.**

## Memory rule

Budget in bytes, the same for every arm: a stored vector costs 1920 (960 x fp16), a count entry 8.

- Growing arm: 1024 cells x (1 centroid + KEEP stored states) + E count entries.
- E = 256k entries for every cell arm. Above it, the smallest counts are dropped; the lost probability mass is
  not given back, so the arm pays for it.
- Cell controls may use any number of cells up to the vector budget; kNN controls spend all bytes on
  (state, next token) pairs.
- KEEP is the smallest of 8, 16, 64 whose development gain is within .001 of the best of the three. A small KEEP
  helps the growing arm, because it shrinks what the controls may use.

## Arms

| arm | cells | routing | split |
|---|---|---|---|
| `grow_nearest_2means` (**candidate**) | dyf leaves, growing | nearest centroid | 2-means |
| `grow_nearest_sign` | same | nearest centroid | dyf one-bit PCA sign |
| `grow_planes_2means` | same | hyperplanes | 2-means |
| `grow_planes_sign` | same | hyperplanes | dyf one-bit PCA sign |
| `fixed` | k-means on warm-up, size picked on development | nearest | none |
| `moving` | same start and size choice, centroids follow their members | nearest | none |
| `knn_recent` | most recent states that fit the budget | exact kNN | none |
| `knn_reservoir` | uniform sample of all past states that fits the budget | exact kNN | none |

Under hyperplane routing a 2-means split uses the plane midway between the two centroids.

## Decisions fixed now

`lam`, `tau`, kNN temperature, control sizes and KEEP are chosen on development and frozen in
`matched-memory-frozen-settings.json` before any test stream is scored.

| # | question | passes if |
|---|---|---|
| R1 | does growth beat cells that do not grow, at equal memory? | candidate beats `fixed` **and** `moving` by >= .005 nats, 95% CI above 0, all 4 samples |
| R2 | does growth beat simply storing states, at equal memory? | candidate beats `knn_recent` **and** `knn_reservoir` by >= .005, 95% CI above 0, all 4 samples |
| R3 | routing or split rule? | descriptive 2x2: main effect of each and the interaction, with CIs; an effect counts if >= .003 and the sign holds in 4/4 samples |

**Stop rule**: if R1 or R2 fails, the growing-tree-as-memory idea is closed in this form.

The bar is .005, not the first run's .010, because the effect being checked was .006. That is generous to growth.

**Expectations, stated in advance**: R2 fails, because exact kNN over all states gained 4x what the best growing arm
did. R1 is uncertain. In R3 routing matters more than the split rule.

Intervals: bootstrap over 10-window text blocks, resampled jointly across the rotations that share them.
Secondary, not used for decisions: the same table with online mixing weights.

## Deviations

Logged 2026-12-26 after the KEEP choice on development, before any fresh stream was scored:

- KEEP: development gains were .0216 (8), .0219 (16), .0231 (64), so the rule picks **64** and a 130 MB budget.
- Secondary run at KEEP 8 (20 MB), the budget kindest to growth. It does not enter the stop rule.
- Control sizes offered: 1024, 2048, 4096, 9216, 17408 and 34816 cells (the last two only fit KEEP 64). Larger
  ones are not tried because warm-up has only 70k states.
- The first-run k-means used scikit-learn; control centres here are spherical Lloyd from random points, 12 passes.
- Frozen settings live in one file per KEEP.

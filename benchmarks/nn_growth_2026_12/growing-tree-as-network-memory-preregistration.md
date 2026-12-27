# Can a growing dyf tree feed useful signals back into a frozen network?

Pre-registration, written 2026-12-26 before the model was downloaded or any number was computed.
Status of the idea: exploratory. Nothing here changes dyf's shipped code.

## Setup

- **Network**: `HuggingFaceTB/SmolLM2-360M` (base), frozen, CPU fp32. The tree never trains it, so
  activations move only when the data does.
- **Key**: final normed hidden state at each position, centred on the warm-up mean, L2-normalised.
- **Value**: the next token.
- **Windows**: documents joined by EOS and cut into 512-token windows. Every arm predicts a whole
  window with its state fixed, then updates. No arm sees a token before predicting it.
- **Feedback into the network**: `p = (1 - a) * p_LM + a * p_cell`, `a = lam * n / (n + tau)`, where
  `p_cell` is the next-token frequency in the routed cell and `n` its count.

| role | text | tokens |
|---|---|---|
| warm-up (fits trees, k-means, starting counts) | news | 70k |
| tuning shift (picks `lam`, `tau`, kNN settings) | Wikipedia | 40k |
| test stream | SEC 10-Q (S), arXiv abstracts (X), Python source (P) | 4 segments x 100k |

Test streams are the rotations S-X-P-S, X-P-S-X, P-S-X-P, each with two disjoint document samples:
**6 runs**. The returning segment always uses documents not seen in the first segment.

## Arms

Starting cells K0 (about 256) grow to K1 = 4 x K0 by the end of the stream, on one fixed split
schedule shared by every growing arm.

1. `lm`: model alone
2. `global`: one count table; `global_window`: the same over the last W tokens (W tuned)
3. `kmeans_fixed`: K1 k-means cells fitted on warm-up
4. `dyf_fixed`: about K1 leaves, `build_dyf_tree` on warm-up
5. `dyf_grow_error`: starts at K0; splits the leaf with the largest summed loss since its last split
6. `dyf_grow_size`: same, largest count since last split
7. `dyf_grow_random`: same, random eligible leaf (null for the split rule)
8. `flat_grow_error`: k-means cells split by 2-means under the rule in 5 (is it the tree, or any growth?)
9. `knn`: exact kNN over every past state (unbounded memory incumbent)
10. `kmeans_hindsight`: K1 cells fitted on the whole test stream (ceiling for fixed cells, not deployable)

Growing arms keep at most 64 recent states per leaf for computing a split. Children inherit the
parent's counts, scaled by the share of kept states sent each way.

## Outcome

Mean next-token loss (nats) over the full 400k-token stream. Differences are paired per token; intervals
come from a bootstrap over 10-window blocks.

## Decisions fixed now

| # | question | passes if |
|---|---|---|
| H1 **stop rule** | does growth beat fixed cells? | `dyf_grow_error` beats `kmeans_fixed` by >= 0.010 nats, pooled 95% CI above 0, same sign in 6/6 runs |
| H2 | is "too wrong" a better split rule than "too full"? | `error` beats `size` by >= 0.005, CI above 0, and also beats `random` |
| H3 | is the tree as good as flat growth? | `dyf_grow_error` no worse than `flat_grow_error` by more than 0.005 |
| H4 | are regions needed at all? | `dyf_grow_error` beats the better of the two global tables by >= 0.010 |
| H5 | how close to kNN? | `dyf_grow_error` gets >= 50% of kNN's gain over `lm` |
| H6 | does it remember on return? | over the first 20k tokens of the returning segment, `dyf_grow_error` beats `global_window` by >= 0.010 |
| H7 | does dyf drift say anything the loss does not? | adding drift (occupancy JS against the trailing 8 windows, and cosine to the routed leaf centroid) to recent loss (last 1, 2, 4, 8 windows) raises leave-one-rotation-out R² for the mean LM loss of the next 4 windows by >= 0.02, above the 95th percentile of circularly shifted drift |

If H1 fails, growth does not earn its place in this form, whatever the other rows say.

**Expectations, stated in advance**: kNN wins on raw loss. H7 fails. H3 is close to a tie.

## Known limits

- One small model, one layer, three very different domains with abrupt switches. A pass says nothing
  about slow drift.
- Count tables are the simplest possible feedback. A failure does not rule out per-leaf adapters.
- The growing tree is a Python prototype using dyf's split (PCA direction, sign test on normalised rows)
  one bit at a time. It is not `Tree::insert`, which has no Python binding and needs all past states.
- Warm-up news may overlap the model's training data. So may every other domain; all arms share this.

## Deviations

Logged 2026-12-26 before any memory arm was run (only LM losses per text piece had been seen):

- Added exploratory arm `centred_grow_error`: same as `dyf_grow_error` but splits at the mean of the kept
  states. Reason: dyf's sign test left 6,475 of 70k warm-up points in one leaf it could not split.
- A split needs at least 4 of the 64 kept states on each side, in every growing arm; otherwise that cell is
  marked unsplittable and the next candidate is tried.
- The error rule needs a loss while streaming; it uses fixed `lam` 0.2, `tau` 8 for that purpose only.
- The three rotations of a document sample share text, so there are 2 independent samples, not 6. The
  bootstrap resamples text blocks (piece, 10-window block) jointly across runs.
- H7 occupancy uses the leaves of the frozen starting tree.
- `kmeans_hindsight` is fitted on a 100k sample of its stream.
- **Post hoc, after H1-H4, H6 and H7 were scored**: mixing-weight sensitivity (wider grid, online weights,
  hindsight weights), because the tuned `lam` sat at the edge of the registered grid.
- **Post hoc**: `dyfleaf_nearest_fixed` / `dyfleaf_nearest_grow` route to the nearest dyf leaf centroid instead
  of through the hyperplanes, to separate dyf's regions from its routing.

# Changelog

## 0.20.2 — 2027-01-01

### Changed

**The docs no longer recommend `near_duplicate_clusters` or `dedup_for_index` for text.** Embeddings barely
move when only a number changes, so passages with different prices, doses, codes or dates get merged at
0.99. On 505,162 MS MARCO v2 passages with TREC 2022 judgements, 27 of 80 sampled merges whose wording
differed joined different facts, and search did no better than after matching words with case, punctuation
and spacing ignored. The SEC filings row is gone from the README for the same reason. No code changed.

## 0.20.1 — 2027-01-01

An independent review of 0.20.0 found these. Scores and clusters of ordinary float32 embeddings are unchanged.

### Fixed

**The README's first example failed after every documented install.** It said to install `dyf[io]` for
`.dyf` files, which holds only safetensors. The extra is `dyf[lazy]`, and it was missing scipy, reported as
`No module named 'networkx'`. `lazy` and `full` now carry what the example needs, and CI runs it with
`lazy` alone. Two later README examples raised `KeyError` and `NameError`.

**`dedup_for_index` put the wrong values on rows when a stored field was a pandas Series** whose index was
not 0, 1, 2, ...: it looked values up by label. It now goes by position. A polars Series raised `TypeError`
and now works. Both come back as numpy arrays.

**`dedup_for_index` replaced a stored field named `orig_index` or `dup_members` without a word.** It now
raises `ValueError`.

**One huge float64 row could turn every `loneliness_scores` result into NaN** (an entry above 3.4e38, the
float32 limit).

**`near_duplicate_clusters` missed identical rows of very large or tiny size** (length above about 1e19 or
below 1e-12).

**`DedupResult.members()` and `member_field()` raised `IndexError` on empty input.**

**`demo/gudid_embeddings.py` listed the least isolated devices as the most isolated.**

## 0.20.0 — 2027-01-01

### Added

**`loneliness_scores(embeddings)` ranks outlier candidates**: 1 minus the mean cosine similarity to the 10
nearest of 1,000 sampled rows, higher is lonelier. Newsgroup posts were hidden among 60,000 rows and the
top 1% of each measure checked for them:

| measure | filings | arXiv |
|---|---|---|
| `loneliness_scores` | 98% | 96% |
| smallest buckets (14 bits) | 1% | 12% |
| `isolation_score`, high means isolated | 0% | 0% |

### Fixed

**The docs called methods that do not exist.** `get_dense()`, `get_bridge()` and `get_orphans()` went away in
0.3.0, but the README's quick start and the getting-started page still used them, and listed constructor
arguments that are gone. A test now checks the calls on those pages.

**`isolation_score` was described the wrong way round.** It is low, not high, for a row far from everything.
The scores themselves are unchanged.

**`near_duplicate_clusters` left many near-copies standing in repetitive data.** Two causes: buckets
of over 4,000 rows were skipped without a warning, and a cluster formed in one table could never join
another. In phone talk even identical rows survived. Pairs are now found with sorted 128-bit
fingerprints, clusters keep merging until no near pair is found among them, the largest 2,048 are compared
with all others, and inputs of up to 2,048 different rows are compared exactly. Members are still all above
the threshold to their own representative.

| rows, threshold | left, before | left, now | representatives with a near-copy beside them |
|---|---|---|---|
| 392,254 filing paragraphs, 0.985 | 225,807 | 202,674 | 20.1% → 0.4% |
| 392,254 filing paragraphs, 0.99 | 243,283 | 226,089 | 13.8% → 0.1% |
| 218,057 phone-talk lines, 0.99 | 169,377 | 136,138 | 20.1% → 0.0% |
| 200,000 arXiv abstracts, 0.99 | 199,989 | 199,989 | 0.0% → 0.0% |

On 12 cores the filings take 4.7 s against 2.9 s before, phone talk 1.2 s against 1.6 s and arXiv 0.6 s
against 1.9 s. Sort orders and exact checks run in threads; the result doesn't depend on how many. Extra
memory is about the same, 3 times the input. Well below 0.95 it is slower (6 s against 1.4 s at 0.85 on
phone talk) and still misses some pairs, fewer than before. A warning is logged if merging has to
stop early.

### Changed

**Breaking: arguments of `near_duplicate_clusters`.** `max_bucket` is gone; `window` is new. `n_bits` is
now the fingerprint length (default 128, a multiple of 64; 12 raises `ValueError`) and `n_tables` the
number of sort orders (default 10). Identical rows merge at any threshold, and at 1.0 nothing else does.
Which row represents a cluster can change: the one standing for most rows is preferred.

## 0.19.0 — 2026-12-28

Requires dyf-rs 0.14.0.

### Changed

**Faster tree builds.** For a node with at most half as many points as dimensions, dyf-rs takes the
PCA from the n × n matrix of the node's points instead of the d × d covariance. `build_dyf_tree` on
229,243 × 768 filing embeddings (4 levels, 4 bits, leaf 10) went from 4.6 s to 2.9 s. With
`DenseSearch`'s defaults the median over five datasets was 1.65× (1.01× to 2.27×); with the indexing
commands' defaults, 1.21× (1.00× to 1.60×). Low-dimensional data and trees with few small nodes gain
nothing. Recall moved by at most 0.0001, but trees are not bit-identical to those from dyf-rs 0.13.0:
a point within rounding of a cut can land on the other side
(`benchmarks/small_node_pca_at_real_caller_settings_test_2026_12_28.py`).

**Breaking: `DensityClassifier.get_isolation_scores()` and `get_stability_scores()` raise
`ValueError` when the scores were not computed.** They returned an empty array, which callers took
for a result. Isolation is off by default: call `compute_isolation(embeddings)` first, or check
`has_isolation_scores()`. Stability needs `num_stability_seeds > 1`.

### Fixed

**`stage1_variance_explained` is the share of the total variance.** It divided the kept eigenvalues
by themselves and read about 1.0 for any data (`KNOWN_ISSUES.md` #20). After `fit()` it describes
the bucket centroids, not the points; after `fit_raw_pca` or `fit_centered_pca`, the points.

## 0.18.0 — 2026-12-14

### Removed

**`demo/` cleaned up; the viewer lives in dyfviz.** Removed the five viewer files that
duplicated `dyfviz/src/dyfviz/assets/` (viewer, tree view, overlay, reader, `viz_server.py`),
six scripts importing the long-deleted `dyf.pca_tree` module, the pre-split `dyfviz.py`
monolith with `patch_overlay.py` and the tour-narration JSONs, and the ROG live-control trio
(`rog_mcp.py`, `rog_demo.py`, `rog_preprocess.py`) with its `.mcp.json` entry, which pointed
at a `.dyf` that no longer existed and failed on every session. Eight one-off experiments
that still import moved to `benchmarks/demo_archive_2026/` (README there). `demo/` keeps the
documented demos, the data builders and `puppet/`.

**`find_super_connectors`, `SuperConnectorResult` and `BridgeIndex.get_super_connectors`.**
`BridgeIndex` was their only consumer, using them to seed anchor selection, and the seeding
did not help. Measured as `BridgeIndex` recall@10 (200 anchors, 10k-point samples, three
seeds; `benchmarks/super_connector_seed_value_2026_12_14.py`), super-connector seeds against
no seeds were +0.009 on banking77, −0.082 on sec10quant, and none were found on ag_news; random
seeds of the same count did as well on banking77. On a fixture with 50 planted bridges
between five clusters they recovered none, on any of eight seeds, with either dyf-rs 0.12.0
or 0.13.0. At the derived resolution the LSH buckets merge clusters, so the bridge test (low
similarity to one's own bucket centroid) picks members of merged buckets; local centrality
used an absolute 0.3 cosine and effectively counted facets. The "10x better coverage than
random anchors" in the docstring was never measured: shipped `BridgeIndex` was below
200 random anchors on ag_news (0.860 vs 0.873) and sec10quant (0.834 vs 0.888). `BridgeIndex`
also loses its unused `facet_num_bits` and `dense_percentile` fields.

**`get_kmeans_init`.** It returned farthest-point centroids drawn from "stable" bridge points
as a k-means/IVF start, claiming "+1% recall over k-means++" and "17–24% fewer bucket probes".
Measured as IVF recall@10 after sklearn k-means (100 lists, ~9.5k base points, 500 held-out
queries, three seeds) at a matched budget of 500 points scanned per query, it scored minus
k-means++ −0.003 / +0.010 / −0.007 on banking77 / ag_news / sec10quant, and minus
farthest-point over all points at most +0.005; random starting points did as well as
k-means++ (`benchmarks/kmeans_init_matched_budget_2026_12_14.py`). Compared at equal *probe*
count it does lead k-means++ by up to 0.02
(`benchmarks/kmeans_init_bridge_candidates_2026_12_14.py`), but only because farthest-point
starts leave uneven lists (size CV 0.53–0.67 vs 0.36–0.44), so each probe scans about 25%
more points. It also cost five classifier fits. Use `KMeans(init="k-means++")`.

### Added

**`DensityClassifier.fit_centered_pca` (dyf-rs ≥ 0.13.0).**
Hyperplanes from PCA of all points rather than of random-bucket centroids, each bit split at
the projected data mean rather than at the origin; `get_offsets()` returns the thresholds.
The covariance is accumulated in 8192-row chunks (O(d²) extra memory instead of a centred
n × d copy; the sum does not depend on row order) and decomposed by the converged solver
below, so the fit has no seed dependence: on 229k × 768 its components match numpy's exact
eigenvectors at |cos| 1.0000 and its buckets match numpy's mean split exactly
(`benchmarks/density_classifier_fit_centered_pca_check_2026_12_13.py`). On sec10quant
(30k paragraphs, three 80% subsamples, 10 bits) the scores the lifecycle pipeline reads
reproduced at rank correlation 0.91 / 0.77 / 0.64 (centroid similarity / bridge ratio /
recovery depth) vs 0.73 / 0.41 / 0.10 for `fit()` at a fixed seed, and centroid similarity
found near-duplicates at AUC 0.628 vs 0.549
(`benchmarks/density_classifier_consumer_scores_probe_2026_12_13.py`). The reproducibility
comes from using all points, not from the exact solver: centroid PCA decomposed exactly, with
the same mean split, reproduced at only 0.72 / 0.36 / 0.23. Costs: 0.37 s vs
0.30 s for `fit()` on 229k × 768, and ~1,000 occupied buckets instead of ~230, which makes
`bridge_persistence` several times slower (#15).

### Changed

**`BridgeIndex` anchors are farthest-point sampling over all points.** Bridge-only candidates
and super-connector seeds are gone (see Removed). Recall@10 at 200 anchors on 10k points,
three seeds: banking77 0.956 → 0.979, ag_news 0.860 → 0.918, sec10quant 0.834 → 0.945; the
fit also skips two `DensityClassifier` fits. Both scan about 1,400 points per query, so the
gain is not a larger candidate set. Anchor sets change. `select_orthogonal_anchors`
now defaults to no seeds (previously it computed super connectors) and `use_bridges=False`;
bridge candidates remain opt-in.

**Every `DensityClassifier` PCA now converges (dyf-rs ≥ 0.13.0).** The 20-step power
iteration stopped on a step count, not on convergence: on the nine bench sets its worst
well-separated component of a 14-bit `fit_raw_pca` sat at |cos| 0.05–0.56 to the exact
eigenvector, and on sec10quant components 6–10 changed with the seed. It is replaced by
Chebyshev-filtered block subspace iteration with Rayleigh–Ritz, stopped on a residual test
(≤ 1e-5 · θ₁), from a fixed start block, with eigenvector signs fixed. Its filter degree is
capped per step so no wanted direction is swamped below f32 precision. All nine sets now
match the exact eigenvectors at |cos| 1.0000 (`benchmarks/block_eigen_solver_checks_2026_12_13.py`).
`fit()`, `fit_raw_pca`, the stability seeds and every `build_dyf_tree` node use it, so
**bucket ids and trees change**, and **trees no longer depend on the seed**: on eight bench
sets the 42/43/44 seed range of tree ARI went from 0.0005–0.076 to 0.0000. Tree quality over
those eight sets: Louvain ARI +0.006 mean, leaf-majority ARI −0.0003 mean; MNIST Louvain
fell 0.581 → 0.549, which five shared 95% subsamples put within subsample noise
(−0.013 ± 0.011; `benchmarks/block_eigen_mnist_subsample_noise_2026_12_13.py`). Costs,
against dyf-rs 0.12.0: `build_dyf_tree` 1.4–1.7× slower (fashion_mnist, ag_news; single
builds, varies by run), a 600-row node fit 1.0–2.3× slower (worst: 3 bits at d = 768 on
random data, 2.2 → 5.0 ms, where no eigengap helps), `fit()` on 229k × 768 unchanged
(0.30 s). The pre-registered gate allowed 2× and failed on that one node timing and on the
MNIST Louvain cell; shipped with those costs stated. `ComputeBackend::power_iteration` stays
for the GPU binding only.

**`compute_louvain_hierarchy` reports each community's re-cut inflow.** New key
`community_inflow`: per final community, the share of members whose Louvain label before the
Voronoi re-cut was a different community. Near 0 means the cell is the community it is named
after; near 1 means a small seed's cell swallowed a region — the bench has one 150k-point brain
community and one 19k droplet community at 0.94 (`KNOWN_ISSUES.md` #14). Free: the pre-re-cut
labels were already in hand and are now kept for one comparison.

### Fixed

**`BridgeIndex.evaluate_recall` capped recall at (k−1)/k.** Queries are drawn from the corpus;
the ground truth excluded the query point but the index's answer did not, so the query was
always its own top hit and one of k slots always counted as a miss. Every well-tuned index
read exactly 0.900 at k = 10. The index side now drops the query point too, and a test checks
that an exhaustive index scores 1.0. Comparisons between anchor choices were unaffected (every
arm paid the same slot); the recall figures in this changelog are from the fixed evaluator.
The module's tuning table ("~87% / ~97% / ~98.6%", no corpus given) is replaced by
measurements on three corpora: 0.94–1.00 / 0.998–1.00 / 1.00
(`benchmarks/bridge_index_presets_2026_12_14.py`).

**Two orphan claims in `ontology.py` docstrings.** `mine_dag_chains` said "~100% of extracted
chains follow monotonic diversity gradient"; that holds by construction, since every edge
points from higher to lower diversity, and now says so. `build_unified_ontology` claimed
"~96% coverage vs ~89% for single-threshold approach" with no source; its 0.55 / 0.45
thresholds admit 99–100% of neighbour pairs on SEC text and MoCap
(`benchmarks/audit_absolute_thresholds.py`), so the two tiers it describes are not separated
by them on real corpora. The number is removed and the docstring points to `KNOWN_ISSUES.md`.

**`dense_search` claimed "~100x lower per-query latency"** than the Python multiprobe, next to
its own measurement of ~9 ms vs ~58 ms per query on 8.84M MSMARCO, which is about 6x. The 100x
first appeared in the commit that introduced the module (0.10.0 changelog) with no other
source; the docstring now says ~6x.

**API reference regenerated** (quartodoc). The committed pages had drifted from the code before
this cycle — `select_orthogonal_anchors` still showed `global_num_bits=12` — and the docs CI
publishes them as committed without rebuilding.

### Documented

**dyf.io and the README now describe dyf as a clustering lens, and describe the shipped
pipeline.** The homepage replays one recorded run on CIFAR-100 (resolution scrubber, a
seven-step pipeline replay with a formula per step, the agreement curve for both label layers,
and the results that went against dyf). The How It Works page and the README's "two-stage
PCA-based LSH" summary are gone: they described the older centroid-PCA fit, while the default
since `fit_method="raw_pca"` is the top `num_bits` principal components of each node's own
points. The gallery index no longer calls dyf parameter-free. Generator:
`benchmarks/site_explainer_2026_11/`.

**`compute_louvain_hierarchy` returned four undocumented keys; they now say what they mean.**
`centroid_dist`, `nearest_other_dist`, `community_cohesion` and `community_embedding_centroids`
were in the `LouvainHierarchy` type but not in the docstring. `community_cohesion` is the mean
cosine distance of members to their centroid — the community's angular spread, the per-cell term
of the re-cut's objective. Measured on the seven-dataset bench
(`benchmarks/cut_audit_2026_11/community_shape_probe.py`): ranked within an index it finds the
least label-pure quarter of communities at AUC 0.80 on six of seven sets, nothing richer (branch
shape, kNN conductance) beats it, and it is uninformative on continuum data. The docstring says
to read it as a rank, never against a constant. The per-point distances are documented as
descriptions with no measured confidence signal.

**The leaf-grouping output is a Voronoi partition, and now says so.** `louvain_cluster_leaves`
ends with `_reassign_points`: up to five rounds of spherical k-means over every point, seeded by
the Louvain labels, so each point lands in the community whose centroid it is most similar to.
The docstring described only the Louvain stage. Measured on the seven-dataset bench
(`benchmarks/cut_audit_2026_11/`, `KNOWN_ISSUES.md` #14): the step moves 4–31% of points, makes
communities contiguous, and shifts ARI by −0.13 (MNIST) to +0.11 (1.3M brain) with the sign set by
the data and stable across seeds — net about zero across the bench. Documented in the docstring
and the README "How It Works"; no behaviour change and no flag, since `dyfviz` stores the
post-reassignment label.

**How to pick Louvain's resolution.** Three label-free criteria (map-equation codelength,
edge-dropout stability, Laplacian eigengap) and the map equation as an alternative objective
were measured on the seven-dataset bench and all chose worse than the default; prediction
strength through the frozen tree never clears its classical threshold. About fifty randomly
labelled items pick the resolution within 0.02 ARI of the best in the sweep, closer than
knowing the true number of classes. Written into the README "How It Works"; the probes are in
`benchmarks/cut_audit_2026_11/`.

## 0.17.0 — 2026-11-01

### Added

**`agglomerate_tree_leaves(init_centroids=...)` — group ids that carry over between runs.**
The final step of leaf grouping is spherical k-means, which has many near-equivalent solutions,
so rerunning on slightly different data (an index grown with `extend_lazy_index`, the next time
window) reshuffles the groups and renumbers them arbitrarily. Passing the previous result's
`centroids` as `init_centroids` skips the leaf merge and starts from them: group `i` is the group
that grew from row `i`, and the solution stays near the old one. Relabelling after the fact does
not get this — it only renames whatever new solution the merge found. Measured on 52 quarterly
S&P 500 correlation windows (sec10quant, 29 groups): 71% of groups continue to the next quarter
(best match Jaccard ≥ 0.5) against 36% for a fresh run each quarter, with the same next-quarter
within-group co-movement.

`LeafGroupingResult` gains `centroids` (row `i` = group `i`, pass it to the next run),
`empty_groups` (a warm-started group that got no points keeps its row and id) and `mean_cosine`
(mean cosine of points to their group centroid). Stable ids hide change by design — a group can
keep its id while its members turn over — so `mean_cosine` is the thing to watch: on the same
windows its four lowest values are the four 2020 quarters (0.79–0.83 against a median of 0.87),
a break the ids carried straight through. `init_centroids` raises `ValueError` on a dimension
mismatch, non-finite values, a zero row, or an `n_groups` that disagrees with its length.

### Changed

**`agglomerate_tree_leaves` group ids are now `0..n_groups-1` with no gaps.** Reassignment can
empty a group; ids used to keep the hole. They are relabelled after reassignment so `centroids`
has one row per group. `n_groups` now defaults to `None` (meaning 50, as before) so that a call
with `init_centroids` can tell it was not set.

## 0.16.0 — 2026-11-01

### Added

**`LazyIndex.route` and `extend_lazy_index` — a working write path for a frozen basis.**
`idx.route(vectors)` sends rows through the index's stored hyperplanes without changing it and
returns a `RouteResult` (`leaf`, per-depth `path`, `unseen`). `dyf.extend_lazy_index(path,
vectors, stored_fields)` uses it to add rows to their leaves and rewrite the file, keeping the
hyperplanes exactly, so existing rows keep their addresses and new rows get comparable ones.
Replaces `DyfFile.append_items` for anything that must be searchable: those rows join no leaf
and are never returned, even after `compact()` (KNOWN_ISSUES #13). `LazyIndex` now warns at
open when a file holds rows no leaf points to; `reachable_items` reports how many it does.

**`to_parquet` / `from_parquet` — a Parquet round trip at the dataset boundary.**
`dyf.to_parquet(index, "out.parquet")` exports an index to Parquet that polars and DuckDB read
natively, with embeddings as `FixedSizeList<float32, dim>` (verified: polars 1.39.3 restores
this as `pl.Array`, so no import-side cast is needed). `dyf.from_parquet("features/",
"out.dyf")` builds an index back, carrying non-embedding columns through as stored fields.
Design note and rejected alternatives: `PARQUET_NOTES.md`.

Choices worth knowing about:

- **Rows are written in leaf order with a `leaf_id` column, not Hive-partitioned.** Leaf
  locality is worth preserving — a predicate correlated with semantics then touches fewer row
  groups — but partitioning by leaf is a trap: `gudid_viz.dyf` has 5,938 leaves averaging 8
  rows, so it would emit 5,938 directories. Sorting gets the same pruning from row-group
  statistics in one file. `partition_by_leaf=True` exists and refuses when leaves average
  under 64 rows.
- **Parquet is deliberately *not* the in-file payload encoding.** Measured leaf sizes (p50 of 5
  and 34 rows on two production indexes) sit far below Parquet's unit of benefit, so per-batch
  footers would dominate the payload. `PARQUET_NOTES.md` records the ablation to run if anyone
  wants to revisit it.
- **A PQ index needs `allow_lossy=True` to export**, since stored codes only reconstruct
  approximately; such an export is marked `dyf_embeddings_reconstructed=true`.
- `item_index` cannot survive under its own name — the leaf schema owns it — so it is carried as
  `source_item_index` rather than dropped, preserving the join back to the exporting index.
  `leaf_id` / `node_id` are export-only and never re-imported: a leaf id from the old tree is
  meaningless against a freshly fitted one.
- Columns with no stored-field representation (structs, maps) are **skipped and reported** in
  the return value rather than coerced to their repr.

**`leaf_graph_spectrum` / `LeafGraphSpectrum` — a read-out of the graph Louvain ran on, now
carried on `LeafGroupingResult.spectrum`.** `louvain_cluster_leaves` builds the leaf-centroid
kNN graph once, hands the same edges to Louvain and to the spectrum, and reports the bottom of
the normalised-Laplacian spectrum: `lambda2` (how weak the weakest cut is), `n_components`,
the largest *multiplicative* eigengap and where it sits (`max_ratio`, `k_gap`), and a `regime`
— `"connectivity"` when the graph is disconnected or one weak cut from it, `"blob"` when no cut
is much weaker than another. Milliseconds at a few hundred leaves.

Why it exists: modularity is the wrong objective for the first regime. Measured on the gallery
shapes with a Euclidean-acting tree, moons has `lambda2 = 0.00013` and a 10× jump at the second
eigenvalue; spectral bisection there scores NMI 0.98 where Louvain scores 0.42, and connected
components recover circles exactly where Louvain scores 0.39. Digits and MNIST sit in the other
regime (`lambda2 ≈ 0.01–0.03`, ratios ≤ 2) and there Louvain beats spectral clustering on the
same graph. The read-out says which graph you were handed; it does not switch objective — that
is a mechanism decision left for the bench (`KNOWN_ISSUES.md` #11). It logs a warning in the
connectivity regime. The additive eigengap is deliberately not used: on a manifold the largest
additive gap sits far up the spectrum (it picked k=14 on moons).

One more field from the same eigenvalues, no extra cost. `intrinsic_dim` is a Weyl-law estimate
of the dimension the leaves sample (eigenvalues grow like `k**(2/d)`): synthetic ring 0.9,
path 0.8, the brain's large neuron clusters 3–4 and its cell-cycle cluster ~2 — the same
"mostly 3-D, cell cycle is a 2-D sheet" picture the diagnostic stack reached from covariance
spectra, now read off the graph. A ring detector (eigenvalue pairing) was measured on the same
data and not shipped: it separates a synthetic ring from a path (0.14 vs 0.48) but on the brain
the known cell-cycle cluster paired *less* than a column-shuffle null of itself, so it detects
nothing real. The class docstring records the numbers.

### Changed

**Gallery: library defaults, honest metric names, and wall time per method.** Every page in
`docs/gallery/` now builds its tree with `build_dyf_tree`'s own defaults `(num_bits=3,
max_depth=4, min_leaf_size=20)`. The `auto_tune_tree_params(n)` rule that used to be the
gallery default was re-measured on the seven labelled datasets with the multilevel Louvain and
loses to the defaults (mean ARI 0.436 vs 0.440, 3 of 7 wins); its `max_depth` cap, which made
`target_bucket_size` inert above ~1M points, is gone, and the helper is kept for explicit
experiments only (`KNOWN_ISSUES.md` #9). The metric the gallery had been printing as "NMI" was
sklearn's *adjusted* mutual information all along; it is now named `ami` everywhere
(`KNOWN_ISSUES.md` #12). Each result also carries `seconds` — tree build + index write +
Louvain for DYF, `fit_predict` for k-means and HDBSCAN, the shared UMAP layout excluded — and
`metrics_table` has a `wall (s)` column, so a page says how long each method took as well as
how well it scored.

**Community detection results change: `dyf-rs>=0.12.0` required, whose Louvain is now
multilevel.** The Rust `louvain_communities` behind `louvain_from_centroids` /
`louvain_cluster_leaves` / every gallery page was a *single-level* optimiser (local node moves
only, no aggregation phase). It could not merge two communities once formed, so it over-split at
resolution 1 and `resolution → 0` never collapsed the graph — the knob was close to inert
(`KNOWN_ISSUES.md` #10). On the 1.29M-cell brain benchmark the shipped pipeline goes from ARI
0.264 to 0.603 against scanpy's labels (pynndescent + Leiden: 0.608) with no Python change; on
identical leaf-centroid graphs across seven labelled datasets the new optimiser is within ±0.06
ARI of igraph Leiden, where the old one returned 3–20× too many communities.

Consequences worth knowing about:

- **Fewer communities everywhere.** MNIST gallery: 86 → 12 (true 10), ARI 0.18 → 0.43.
  Any downstream code that keyed on the old community count, or on the "over-partitioning is
  hierarchy" reading, sees different labels.
- **Small graphs can under-split at the default `resolution=1.0`.** `digits` (1,797 points,
  ~170 leaves) went k=9 → 7, NMI 0.68 → 0.63; at `resolution=2.0` the same pipeline reaches
  k=11, NMI 0.74, ARI 0.63 (the Digits gallery page now shows this cell) — better than the old
  code ever did. That is modularity's resolution
  limit on a ~170-node graph, not a regression in the optimiser. The default is unchanged
  because no single value won across the seven datasets (best resolutions ranged 0.5–4); the
  knob now actually does what its docstring says, so tune it.
- Gallery pages were re-rendered against the fixed optimiser; their prose is being brought
  in line with the new numbers.

### Fixed

**`DenseSearchIndex` now says it ranks by cosine, and warns when that discards information.**
The Rust kernel normalises the query and divides each candidate's dot product by the row's
norm, so results were always cosine-ordered — for any input norms — but no docstring or
README line said so. A caller holding Euclidean data (PCA coordinates) who assumed dot-product
ranking measured recall@15 = 0.06 against true neighbours, every slot filled, no error
(`KNOWN_ISSUES.md` #8). The class, `search()` and the README now name the metric, and the
constructor logs one warning when row norms vary by more than 1% (`norm_spread` on the
instance), since varying norms are exactly the case where cosine throws something away. No
new ranking mode was added: that is a separate decision from closing a documentation defect.

**`select_orthogonal_anchors(k)` now returns exactly `k` anchors.** Seeds (super connectors
by default) were prepended and never cut down, so with 60 super connectors `k=12` returned 60.
When seeds exceed `k`, the `k` most spread of them are kept by the same farthest-point rule.
The defect was invisible in tests because the function's own `global_num_bits=12` default
found zero super connectors below ~8k points — issue 6's fixed-resolution bug surviving in
two call sites the 2026-09 sweep missed. `select_orthogonal_anchors` and `get_kmeans_init`
now derive the resolution from `n` (`_derive_num_bits`) exactly as `find_super_connectors`
does; pass `global_num_bits` explicitly to pin it. `test_select_orthogonal_anchors_basic`
asserted `len(result) <= k`, which the floor satisfied; the new tests assert equality for
`k` below and above the seed count.

**`.dyf` recorded this library's *defaults* as though they were the build's parameters.**
`_build_flatbuffer_index` fell back to `num_bits=3, min_leaf_size=4, seed=42` whenever a caller
omitted `build_params=` — which the docstring called "auto-detected from tree", though only
`max_depth` ever was. The consequence was silent: a 50,000-product index built with
`num_bits=2, min_leaf_size=64` reported 3 and 4, so rebuilding from the file's own recorded
parameters produced **19,974 leaves instead of 842** and tripled the file, with nothing raised.

`build_dyf_tree` now returns its arguments in `tree["build_params"]`, and the writer prefers
explicit `build_params=`, then the tree's own record, then a last-resort default. Anything still
falling through to a default is listed in the `build_params_inferred` metadata key, so a reader
can tell a measurement from a guess. `from_parquet` inherits the recorded parameters by default,
which makes the round trip shape-preserving — verified on 50,000 × 384 real embeddings: 839
leaves → 839 leaves, 1.01x size, vectors bit-identical at float16 storage precision.

## 0.15.0 — 2026-09-07

### Changed

**`SearchResult` moved to `dyf.search_result`.** Import it from the package:
`from dyf import SearchResult`. It had lived in `lazy_index.py` since it was introduced,
which made `DenseSearchIndex` and `BridgeIndex` import their return type from the on-disk
index module — a dependency in the wrong direction, and a misleading home for a type that
has nothing to do with files. The old path `from dyf.lazy_index import SearchResult` still
resolves, because `lazy_index` constructs the type and so imports it, but it is not part
of the export contract and a later cleanup may remove it; the test suite pins the current
behaviour so that removal would be deliberate. `dyf.SearchResult` is now importable even
when the FlatBuffers/Arrow stack is not, since the type depends on numpy alone.

### Fixed

Every `dyf index-*` command now stamps provenance on the `.dyf` it writes, as
`_provenance_level_0` — level 0 of the ladder dyfviz continues at 1, 2 and 3. The
record carries the post-dedup item count, a hash over the input files, and every
parameter that shaped the bytes, including the embedding model. Until now nothing in
dyf wrote provenance at all: `provenance.py` exported seven symbols with no in-package
producer, `Pipeline` reported every ingested `.dyf` as `stale (no provenance)`, and
`dyf info` said `none recorded`. `dyf info` now prints `provenance levels 0` rather
than `stages 0`, which read as "zero stages".

`dyf index-source` no longer dies with a `DownloadError` traceback when a grammar cannot
be fetched. `tree-sitter-language-pack` 1.x downloads each grammar on first use into
`~/Library/Caches` (macOS); without network access or with that directory unwritable —
a sandbox, a read-only home — the parser lookup raised and nothing caught it, in either
the real path or `--dry-run`. Both now report `ParserUnavailableError` (exit 3, the
dependency-unavailable code) naming the language, the cache path and the remedy. The
`source` extra is pinned `<2`: the 0.x→1.x change is what introduced the runtime fetch.

Same generator, swept: `index-images` and `index-video` load their vision model with
`from_pretrained`, which reports an offline or unwritable hub cache as a bare `OSError`
several screens deep. Both now raise `ModelUnavailableError` (exit 3) naming the model,
the hub cache path and the remedy. Their `--dry-run` previews, which deliberately never
load the model, now say when the model is not in the local cache and the real run will
need the network — answered from the filesystem via `try_to_load_from_cache`. The three
ingest commands' exit codes have now been audited against the 1/2/3 contract.

### Faster

`write_lazy_index` spent 75% of its time in the FlatBuffers builder, appending every
hyperplane, centroid and eigenvalue float through a separate Python call
(11.4 million `PrependFloat32` calls at 25k points). Each vector is now one
`CreateNumpyVector` memcpy. The batch-descriptor loop also rebuilt the leaf list once
per batch, which was quadratic in the number of leaves. Output is byte-identical.

| | before | after | |
|---|---|---|---|
| write n=2,500 d=768 | 0.40 s | **0.07 s** | 6x |
| write n=25,000 d=768 | 6.67 s | **0.52 s** | 13x |

Writing had been three times slower than building the tree; it is now faster. At
n=250,000 the patched write takes 7.1 s for a 1.1 GB file against a 31 s tree build.

## 0.14.0 — 2026-09-06

Isolation scoring was **97.8% of `fit()`**. It is a pure diagnostic — nothing in the
bucket or tree path reads it — so it is now off by default and, when asked for, computed
through BLAS instead of a Python loop.

Requires `dyf-rs>=0.11.0`.

### Faster

Measured on clustered corpora, this machine:

| | before | after | |
|---|---|---|---|
| `fit` n=60,000 d=384 | 1.644 s | **0.046 s** | 36x |
| `fit` n=200,000 d=768 | 12.702 s | **0.270 s** | 47x |
| isolation itself, n=200k d=768 | 12.422 s | **0.239 s** | 52x |
| `DensityClassifierFull` isolation, n=20k d=384 | 1.92 s | **0.23 s** | 8.5x |

The Python classifier's `_compute_isolation_scores` looped over items and re-evaluated
`self.embeddings[sample_indices]` *inside* the loop — a fancy-index copy of the whole
sample rebuilt once per item — then sorted all 1000 similarities to read two positions.
It is now one matrix product per row chunk plus two partitions.

Scores are unchanged; `tests/test_classifier_isolation.py` pins the new path to a
transcription of the original algorithm across even and odd sample sizes and across the
chunk boundary.

### Absent diagnostics are now absent

Skipping a diagnostic used to fill a placeholder: zeros for isolation, **1.0** for
stability. 1.0 is the maximum stability score, so a computation that never ran was
reported as a perfect result, formatted identically to a measured one.

- `DensityReport.mean_isolation_score` and `.mean_stability_score` are now `float | None`
- `report()` prints `not computed` rather than a number
- `DensityClassifierFull.get_stability_scores()` returns `None` when unmeasured
- the `stability_score` DataFrame column is null rather than a column of 1.0
- new `has_isolation_scores()` / `has_stability_scores()` on the Rust classifier
- new `compute_isolation(embeddings)` for the opt-in path

`skip_isolation` and `num_stability_seeds` are also independent gates now. They used to
be folded together, so asking for 3 stability seeds silently produced nothing when an
unrelated flag was set.

### Breaking (pre-v1)

- `skip_isolation` defaults to `True`; call `compute_isolation(embeddings)` for scores
- the two report means are `Optional[float]` — code formatting them with `:.4f` must
  handle `None`
- `get_stability_scores()` may return `None`

### Known, not fixed

The Rust stability metric compares raw bucket *labels* across independently generated
hyperplane sets, so it reads ~0.0 on data with 40 well-separated clusters. Measured:
label agreement across seeds 0.0000, co-membership agreement 0.4489, same seed twice
1.0000 — the structure is stable and the metric cannot see it. The Python twin perturbs
hyperplanes by 0.01 rather than regenerating them, which keeps labels comparable.

## 0.13.1 — 2026-09-06

Fixes the top-level CLI contract that 0.13.0 shipped broken. 0.13.0's premise was that an
agent can rely on `dyf`'s exit codes; `dyf --help` — the first thing any caller runs —
exited 1.

`main()` routed four different situations into one usage dump with one exit code, because
`_dispatch` returns `None` for anything it does not recognise and the fallthrough could
not tell them apart. They are now distinct:

| invocation | before | after |
|---|---|---|
| `dyf --help`, `-h`, `help` | rc 1, stdout | **rc 0**, stdout |
| `dyf` (no command) | rc 1, stdout | **rc 2**, stderr |
| `dyf <unknown>` | rc 1, stdout, silent about the typo | **rc 2**, stderr, names the word |
| `dyf enrich` / `dyf tour` | rc 4 | rc 4 (unchanged) |

Usage now goes to stderr when it is an *error* and stdout when it is the *answer*, so
`dyf --help > cheatsheet.txt` is no longer empty. The two usage-error codes reuse
`EXIT_BAD_REQUEST` from the existing ingest contract rather than adding a parallel
numbering. `dyf --help` also now points at `dyf <command> --help`.

### Why it shipped

`tests/` had no CLI tests at all, and `benchmarks/audit_cli_surface.py` documents a
deliberate decision not to test `--help`. That decision is correct *for subcommands* —
argparse answers help itself without touching the logger, so a help smoke test cannot
distinguish a working command from a mute one, which was the bug that audit was built for.
It was over-generalised to "do not test `--help`", and the top level has no argparse
behind it.

Both holes are closed: `tests/test_cli_toplevel.py` (20 tests; 10 of them fail against
0.13.0) and `check_top_level_contract()` in the audit, which now fails the run. The audit's
`check_dispatch_matches_help()` also no longer scrapes `print()` calls out of the source —
it renders the real usage text, and reports a problem if it parses no commands at all,
since the scraping version would have silently passed once the text was refactored.

## 0.13.0 — 2026-09-05

Pre-v1, so the breaking changes below land in a minor bump. Two themes: **agents became a
first-class consumer** (a CLI that produced no output at all, exit codes that meant
nothing, no way to discover the API), and **return shapes were reconciled** while that is
still cheap.

The enrichment pipeline and browser tour moved out to
[dyfviz](https://github.com/jdonaldson/dyfviz).

### Removed

- **`build_pca_tree` and the `dyf.pca_tree` module.** It built a binary PC1-bisection
  tree that **nothing in the package consumed** — `write_lazy_index`, `LazyIndex`, the
  Rust kernel and every `index-*` path work on the k-ary DYF tree — while `dyf_tree`
  offered a strict superset of its public functions.

  **This fixes a live footgun.** `dyf.extract_boundary_persistence` and
  `dyf.boundary_persistence_scores` resolved to the *PCA* variants, so the most natural
  call died with a bare `KeyError: 'left'`:

  ```python
  from dyf import build_dyf_tree, extract_boundary_persistence
  extract_boundary_persistence(build_dyf_tree(embeddings, max_depth=3))  # KeyError
  ```

  That is the same failure as `KNOWN_ISSUES` #2, which had been fixed for the `cut_*`
  pair with a dispatcher but never swept across the class. Both names now resolve to the
  DYF variants and work on the tree this package actually produces.

  `cut_tree_to_labels` no longer dispatches — with one tree shape there is nothing to
  route — but keeps a shape check so a wrong dict still gets a named `ValueError`. Its
  `max_depth` argument is now ignored and accepted only for compatibility.

  ⚠ Every boundary-persistence test had been written against the PCA variants, so the
  DYF ones had **no coverage**. Ported to `tests/test_dyf_tree_boundaries.py` (15 tests)
  before the deletion, not after.

- **`dyf enrich` and `dyf tour` moved to the new `dyfviz` package.** dyf is now a library
  about indexing and search; UMAP projection, Louvain clustering, LLM labelling,
  narration, Kokoro TTS and the browser viewer live downstream in
  [dyfviz](https://github.com/jdonaldson/dyfviz). 2,875 lines across 12 modules.

  The dependency runs one way — dyfviz reads and rewrites `.dyf` files, and nothing in
  dyf imports dyfviz — so the move needed **no import rewrites**: every cross-package
  import in `enrich/` was already an absolute `from dyf.X import Y`.

  `dyf enrich ...` and `dyf tour ...` now exit 4 with a message naming the replacement
  command, rather than dumping usage. The `enrich` extra is gone; use `dyfviz[all]`.

  Two couplings survive on purpose, as format conventions rather than code dependencies:
  `LazyIndex.detect_enrichment_level()` still recognises the levels dyfviz writes, and
  `dyf info` still reports them.

### Added

- **`--dry-run` on `index-source`, `index-images` and `index-video`.** Every ingest path is
  cheap-then-expensive — scan, then parse or decode, then embed — and the embedding pass is
  the one you cannot take back. `--dry-run` runs the cheap stages and reports what the
  expensive one would cost: file and chunk counts, embedding batches, and for
  `index-source` whether the Ollama service is reachable and has the model. Add `--json`
  for a `schema_version: 0` payload.

  This encodes the *Sanity Check Before Deep Work* judgement — "don't re-embed 2.7M records
  when a regex gets 95%" — as something the tool affords rather than something a caller has
  to remember.

  Two rules it holds itself to:

  - **A dry run stays cheap.** For `index-video` the *counting itself* is the expensive
    step — scene detection is a full decode — so it reports the scene count as **unknown**
    rather than doing the work the flag exists to help you avoid. A test asserts this by
    previewing a file that is not a valid video at all: it succeeds, proving nothing tried
    to decode it.
  - **No invented time estimates.** Counts are exact and are never multiplied by a
    throughput number, because no measured one exists. A plausible fabricated duration
    would be believed, which makes it worse than an honest count. A test greps the output
    for `eta` / `estimated time` / `minutes` to keep it that way.

  `--dry-run` also works without the optional dependencies the real run needs — visible in
  the CLI audit, where both dry-runs report OK while the real invocations CLEAN-FAIL on
  missing extras.

- **`benchmarks/audit_cli_surface.py` — a fourth standing audit, covering the CLI.** The
  other three inspect the exported Python API, which is why a CLI printing zero bytes
  passed all of them. Runs a real invocation of every subcommand and classifies it
  OK / MUTE / TRACEBACK / CLEAN-FAIL / SKIP; `--selftest` validates the classifier against
  9 hand-labelled cases plus a live mute canary. It deliberately does **not** test
  `--help`: argparse prints help without touching the logger, so all 7 subcommands
  answered `--help` with rc 0 while 3 crashed on real use.

- **`dyf info <file.dyf>` — describe an index without loading it.** Reports item count,
  dimensionality, leaf/node counts, build params, stored field names, domain, enrichment
  level and provenance stages. Backed entirely by existing `LazyIndex` properties, so it
  stays cheap: **0.09 s wall clock on a 479 MB / 229,243-item index**, including
  interpreter startup. Previously the only way to learn what a `.dyf` contained was to
  write Python.

  `--json` emits a `{"schema_version": 0, ...}` envelope. **The schema is unstable before
  v1** — that is what the version stamp is for. Callers get something parseable now while
  the project stays free to change the shape.

### Changed

- **`--dedup` now works on `index-images` and `index-video`, not just `index-source`.**
  The three commands shared a byte-identical tail — normalize, build a tree with the same
  five parameters, write a `.dyf` with the same settings — copy-pasted three times, along
  with three argparse blocks carrying the same flags. `--dedup` lived in one of those
  copies, so **a capability could not spread**: adjacent video keyframes are the textbook
  case for collapsing duplicates (the table above measures 88.3% on that data) and could
  not use it.

  Now in `_ingest_common.finalize_index`. Dedup belongs in the shared tail specifically
  because it must subset embeddings and stored fields **in lockstep** — subsetting one
  without the other silently mislabels every row, which is not something three callers
  should each get right independently. `add_common_index_args` defines the shared flags
  once so the commands cannot drift apart again, which they already had.

- **Named result types for the tuples whose positions could be silently swapped.** An
  audit of all 109 exports found several multi-value returns where a positional mistake
  would type-check clean. Each also hid a conditional the tuple could not express. All
  three still unpack as their original tuples, so no caller changes.

  - **`embed_with_diagnostics` → `AxisDiagnosticsResult`.** Its 4-tuple had two elements
    of the *same type* (`list[AxisDiagnostic]`) differing only by meaning — before vs
    after restructuring. The early-exit path returned the before-diagnostics in **both**
    slots, so a caller could not distinguish "re-embedding ran and changed nothing" from
    "re-embedding never happened". New `.restructured` says which. The existing test had
    been asserting `before is after` — inferring it from *object identity*.
  - **`agglomerate_tree_leaves` / `louvain_cluster_leaves` → `LeafGroupingResult`.** Two
    identical unnamed 5-tuples, documented as "Same tuple as `agglomerate_tree_leaves`" —
    sameness asserted in prose, now enforced by a shared type. Both returned
    `(None, {}, [], None, tree)` for "fewer than two leaves"; `.ok` and `.n_groups`
    replace decoding four sentinels.
  - **`dedup_for_index` → `DedupForIndexResult`.** Was half-typed: element 3 was already
    a `DedupResult` while the first two stayed positional. New `.bookkeeping_added`
    reports whether the `orig_index`/`dup_members` fields were written — they are omitted
    when nothing collapses, and a caller previously had to probe `stored_fields` for the
    key to find out. Composes `DedupResult` rather than extending it, since
    `near_duplicate_clusters` has no embeddings to report.

  `LeafGroupingResult` and `DedupForIndexResult` deliberately define **no `__len__`**: the
  only candidate meanings are the unpacking arity or a count, and `SearchResult` had just
  demonstrated how a hard-coded arity becomes a plausible wrong number.

- **`DenseSearchIndex.search` now returns a `SearchResult`, like `LazyIndex.search`.** It
  previously returned a bare `(indices, scores)` tuple — a shape a caller cannot
  introspect or extend, and which forced you to already know the arity. The two index
  types are now interchangeable at the call site.

  **Not a breaking change**: `SearchResult` implements `__iter__`/`__getitem__`/`__len__`,
  so `indices, scores = idx.search(...)` and `I, S = idx.search(batch, ...)` keep working
  exactly as documented. `fields` is always `{}` here, since a dense index holds raw
  embeddings and has no stored fields to gather.

  `DenseSearchIndex` had **no tests at all** despite being public, exported, and shown in
  the README — one of the 31 callables `audit_public_api.py` cannot exercise without a
  fixture. Added 11, covering the return shape, tuple-unpacking compatibility, and
  behaviour (a vector's nearest neighbour is itself; scores rank descending; batched
  results match single queries; higher `nprobe` does not reduce recall).

### Fixed

- **The CLI produced no output at all.** `__init__.py` installs a `NullHandler` on the
  package logger — correct for a library — but nothing configured logging for CLI use, so
  every subcommand reporting through `logger` was silently swallowed. `dyf concepts list`
  printed **0 bytes on a graph with 100+ nodes**; `dyf concepts check` printed 0 bytes and
  exited 1. Affected `concepts` (19 logger calls), `index-source` (17), `index-images`
  (21), `index-video` (21), and most of `enrich` (102 across submodules, mixed with 25
  surviving `print` calls, so it appeared to work while its progress reporting was gone).

  Fixed with `_configure_cli_logging()` in `cli.py`, scoped to the `dyf` logger. Not
  `basicConfig`, which configures the *root* logger and turned on INFO for every
  dependency — httpx dumped every HuggingFace request during `concepts build`.

- **`Pipeline` could never see provenance on a `.dyf`, so every `.dyf` stage rebuilt.**
  `_read_provenance` looked for a `_provenance` metadata key; the enrichment stages only
  ever write `_provenance_level_1/2/3`. Verified on a real artifact: a file carrying
  `_provenance_level_1` read back as `None` with stage status `stale (no provenance)`;
  it now reads `fresh`. The rebuild-skipping the module exists for had never engaged for
  this artifact type.

  Now reads `_provenance`, falling back to the highest `_provenance_level_N` — the most
  recent stage to touch the file, so its params hash is the right one to compare against.

  The `.dyf` branch had **no test coverage**: every existing pipeline test hand-writes
  `_provenance` into a `.pkl` fixture. Added 5 tests, one end-to-end on a real `.dyf`.

- **Missing optional dependencies now produce an actionable message, not a traceback.**
  `main()` catches `ImportError` around dispatch and reports
  `pip install 'dyf[<extra>]'`, exiting 3. Before: `dyf index-images` died with a bare
  `ModuleNotFoundError: No module named 'PIL'`, and `dyf index-source` raised a perfectly
  good `Install it with: pip install "dyf[source]"` that was buried under a traceback
  because nothing caught it. Modules with their own message keep it.

- **CLI results now go to stdout, problems to stderr.** `logging.StreamHandler` defaults
  to stderr, but for these subcommands `logger.info` carries the answer, not a
  diagnostic — so `dyf info f.dyf > out.txt` would have written an empty file. Handlers
  are now split at `WARNING`.

### Changed

- **`find_super_connectors` and `BridgeIndex` now derive their bucket resolution from the
  corpus size.** `global_num_bits` and `facet_num_bits` default to `None` instead of 12 and
  10; pass integers to pin them. Behaviour on large corpora is unchanged (the derivation caps
  at 12), but see below for why the old fixed defaults were broken on small ones.

### Fixed

- **`find_super_connectors` was inert below ~8,000 points.** Local centrality is only computed
  inside buckets clearing `min_bucket_size`, but `global_num_bits=12` fixes 4,096 buckets
  regardless of `n` — so on smaller corpora no bucket ever qualified, local centrality was all
  zero, no point could be `high_global AND high_local`, and `indices` was always empty.
  Measured with the old defaults: **0 super connectors at n = 500 / 2,000 / 8,000 / 30,000 on
  isotropic data, and at 500 / 2,000 on clustered data.** The previous fix (below) was verified
  on an 8k SEC corpus that is clustered enough to sit just inside the working regime, which is
  why this survived it.

  New `_derive_num_bits(n, min_bucket_size)` targets a mean bucket occupancy of
  `2 * min_bucket_size`, capped at 12 bits. `BridgeIndex` carried the same two hardcoded
  constants and now defers identically, recording the resolved values on the instance so
  `index.global_num_bits` reads back as the value used.

  Generalises the rule from the bridge-threshold fix: **a default that fixes an absolute
  *resolution* fails across corpus size exactly as an absolute *similarity* fails across
  anisotropy.** Any constant implying a partition count must be derived from `n`.

- **`find_super_connectors` returned nothing on text embeddings.** On 8,000 SEC sections it
  produced `indices=[]` with `global_centrality` and `local_centrality` all zero — a
  documented feature yielding no output at all. Three compounding causes, all now fixed:

  1. `analyze_bridges` defines a bridge as `centroid_similarity < bridge_threshold`, and its
     **0.5 default is an absolute cosine**. Unit-norm text embeddings live in a narrow cone:
     measured on 4k SEC sections the *minimum* centroid similarity was 0.730, so **0.0% fell
     below 0.5 and zero bridges were found** — at every `num_bits` from 4 to 12. (An
     isotropic gaussian is the opposite: 92.3% below, flooding 3,693 of 4,000 points.) The
     global pass now derives its threshold from the corpus's own distribution via a new
     `bridge_percentile=10` argument.
  2. `_compute_local_centrality` had the same absolute-threshold call at the facet level.
  3. Quadrant classification tested `centrality > percentile`, but centrality is a small
     integer count and its percentile often lands *on* the modal value — on SEC the 50th
     percentile of nonzero global centrality equalled the maximum (195), so `>` selected
     nothing even after bridges were being found. Now `>=`.

  After the fix the same 8,000 sections yield **200 super connectors**. Regression tests
  assert bridges are *found* on anisotropic data; the 77 pre-existing `test_rag.py` tests all
  passed against the empty result because they check types and lengths only.

  ⚠ `DensityClassifier.analyze_bridges`'s own 0.5 default is unchanged (it lives in dyf-rs),
  so direct callers still need to pass a corpus-relative `bridge_threshold`.

### Added

- **`dyf.dedup` — ingest-time near-duplicate detection.** `near_duplicate_clusters()`
  groups points at cosine > 0.99 using multi-table random-projection LSH, so you can index
  one representative per duplicate cluster instead of every copy. Returns a `DedupResult`
  with `.mask()` (which points to index), `.members()` (representative → the points it
  stands for), and `.member_field()` (a `stored_fields`-ready encoding of the mapping).

  **Measure your corpus before enabling this — the duplicate rate spans 0% to 88%** across
  six corpora (`benchmarks/sequence_arc/sec_dedup_corpora.py`, weighed `.dyf` files):

  | corpus | dup rate | file saving |
  |---|---|---|
  | CMU MoCap 62d (adjacent frames) | 88.3% | 77.1% |
  | SEC 10-Q 768d (legal boilerplate) | 29.4% | 25.6% |
  | news 384d | 1.0% | ~0% |
  | tweets 384d | 0.1% | ~0% |
  | arxiv 384d | 0.0% | ~0% |
  | wikipedia 384d | 0.0% | ~0% |

  Curated document collections have almost no near-duplicates; templated corpora and
  temporally oversampled ones have many. Where duplicates exist, **file saving is reliably
  ~0.87× the duplicate rate** — the shortfall is tree overhead, since every node stores a
  dim-length centroid and leaf count falls more slowly than point count.
  `near_duplicate_clusters` is itself the diagnostic at ~1s per 100k points, so measure
  first rather than enabling by default.

  Retrieval quality *improves* when scored on distinct content: measured against the top-10
  distinct clusters, the deduped index wins at every work budget tested but the largest,
  where it reaches parity. Scored against raw brute-force `recall@10` it appears to lose —
  but that metric puts a mean of 2.97 duplicate slots in every true top-10 (83% of queries
  affected), so it pays for returning redundant copies, which is what dedup exists to
  prevent.

  **No file-format change.** The representative → members mapping travels as an ordinary
  utf8 stored field, so `.dyf` schema, the generated flatbuffers, and the Rust reader are
  all untouched. `search()` already returns stored fields in `result.fields`.

  Clustering is *star*, not transitive: a point joins a representative only if it is within
  threshold of *that representative*. Transitive union-find was measured to chain a
  541-member "duplicate" cluster containing genuinely dissimilar documents, and cost 5pp of
  recall where star clustering gained 2.6pp.

  ```python
  from dyf import near_duplicate_clusters, build_dyf_tree, write_lazy_index

  result = near_duplicate_clusters(embeddings)          # cosine > 0.99
  reps = embeddings[result.mask()]
  tree = build_dyf_tree(reps, max_depth=4, num_bits=4)
  write_lazy_index(tree, reps, "index.dyf",
                   stored_fields={"dup_members": result.member_field()})
  ```

### Testing

- **Behavioural assertions added to every test that could pass on a degenerate result.**
  `benchmarks/audit_test_assertions.py` now reports **28 of 596 shape-only (5%), and zero
  in each of the other weak categories**; its ranked list of detector/selector tests is
  empty. 35 tests were strengthened in total.

  The scanner itself grew three checks it previously lacked — vacuous comparisons
  (`assert n >= 0`, `assert len(x) <= k`), fully-guarded tests (`if result.x:` wrapping
  every assertion, so an empty result skips rather than fails), and empty-only tests — and
  lost a false-positive class of its own, in which equality against a non-literal and bare
  truthiness checks read as shape. ⚠ **Percentages reported before that correction were
  inflated**: measured over the same tree, the old classifier flagged 50 and the new one
  flags 53, with only 34 in common.

  Two tests turned out to be **dead rather than weak** — their assertions had never
  executed. `test_rog_layers_decrease_threshold` guarded its only assertion behind
  `if len(result.layers) > 1:` while `build_rog_ontology` returns exactly one layer on that
  fixture; `test_alternatives_from_different_parents` ended in `pass  # no crash` inside two
  nested conditionals, the only test in the suite asserting nothing at all.

  Two of the sixteen were hiding real defects rather than merely under-asserting — the
  `BridgeIndex` super-connector bug above, and `CatalogSpace._detect_gap` never firing
  (`KNOWN_ISSUES` #7, open). Also fixed three weak-assertion classes the scanner does not
  detect: vacuous comparisons (`assert n_components >= 0`), `if result.x:` guards that let a
  degenerate result skip rather than fail, and one test whose correct answer *is* an empty
  result but which never said so.

## 0.12.1

### Fixed

- **Bare `pip install dyf` was unusable** — `import dyf` raised
  `ModuleNotFoundError: No module named 'sklearn'` because three modules
  imported sklearn/scipy at module top while core dependencies list only
  numpy + dyf-rs. Those imports are now function-local (they load on first
  use of the agglomerative cut, `DensityClassifierFull` hashing, and PCA-tree
  paths). The core path — `build_dyf_tree` → `write_lazy_index` → rust-backed
  `LazyIndex.search` — now runs with no sklearn installed at all.

## 0.12.0

### DYF3 is the default file format

`write_lazy_index` now writes **DYF3** by default (was DYF1). DYF3 is the same
header-based layout with a chunk-capable header — readable by python, the
browser viewer, and the rust kernel — so default-written indexes get rust-speed
search AND stay web-deployable. DYF2 remains the explicit choice for
append-heavy workloads (rust read-write); DYF1 files remain fully readable.

- Requires **dyf-rs >= 0.10.0**, which adds read-only DYF1/DYF3 support to the
  rust kernel (mutations on header-based formats raise: their front-loaded
  index can't grow in place — convert to DYF2 first).

### Fixed

- **`LazyIndex.search` crashed on DYF1/DYF3 files** with `OSError: Invalid magic`
  when using the default `backend="rust"` (dyf-rs only reads DYF2). Since
  `write_lazy_index` defaults to `format_version=1`, any default-written index hit
  this on its first search. Non-DYF2 files now fall back to the python path, as
  PQ/overflow indexes already did. Regression introduced in 0.11.0.

### Changed

- `LazyIndex` now **capability-probes** the installed dyf-rs rather than
  hard-coding "rust = DYF2 only": with dyf-rs >= 0.10.0 (which adds DYF1/DYF3
  read support), default-format indexes are served by the rust kernel too;
  older dyf-rs (or compressed/chunked files it rejects) falls back to python
  transparently.

### CI

- Lint (`ruff check` + `ruff format --check`) actually passes again — CI had been
  red on lint since March, so tests never ran (which is how the crash above shipped).
  `ruff` is now pinned to a minor version in dev extras so formatter drift can't
  silently break CI.

## 0.11.0

### Rust is the default search backend

`LazyIndex.search` now defaults to `backend="rust"`. The Rust kernel covers the full
load-bearing query path — **fixed and adaptive `nprobe`** (`"auto"` /
`AdaptiveProbeConfig`) and **`return_routing`** — all faithful to the Python reference
(top-k overlap 1.000; `adaptive_nprobe` identical). Only PQ-compressed and overflow
indexes fall back to Python; `backend="python"` remains as an explicit override.

- Requires **dyf-rs >= 0.9.0** (extended `search_batch`: adaptive resolution + routing).
- Note: on the rust path, `routing["leaves_probed"]` is a count (the python path returns
  a list of probed batch indices) — diagnostic only.

## 0.10.0

### Dense Rust-backed multiprobe search

New `DenseSearchIndex` — a dense in-memory nearest-neighbor search over a dyf tree,
backed by the Rust kernel `dyf_rs.dense_search_batch` (requires **dyf-rs >= 0.8.0**).

- **`DenseSearchIndex(embeddings).search(queries, k=10, nprobe=256)`** routes queries
  through a `build_dyf_tree` partition via a batched, rayon-parallel Rust kernel. Top-k
  is identical to the Python multiprobe at ~100x lower per-query latency; on 8.84M
  MSMARCO it reproduces dyf-mp recall at ~9ms/query (vs ~58ms in pure Python). Accepts
  a 1D query (`(dim,)` → `(k,)`) or a batch (`(nq, dim)` → `(nq, k)`).
- **`flatten_tree`** exposed for callers who want the CSR arrays the kernel consumes.
- Dependency floor raised to `dyf-rs>=0.8.0`.

### On-disk `LazyIndex.search(backend="rust")`

`LazyIndex.search` gains a `backend=` argument. `backend="rust"` routes the on-disk
search through a preloaded Rust kernel (`dyf_rs.DyfSearcher`) — same `SearchResult`
shape, stored fields included. On the immich index (n≈35k, dim=512, f16) it is ~15×
faster with stored fields and ~100×+ on pure-retrieval indexes, warm.

- Default `backend="python"` — behavior unchanged.
- Falls back to the python path for: PQ-compressed indexes, overflow batches,
  adaptive `nprobe` (`"auto"`/`AdaptiveProbeConfig`), and `return_routing=True`.
- Uses the Rust searcher's lazy mode (instant open, bounded memory — only touched
  leaves are decoded; per-leaf contiguous scoring). Cold leaves pay a one-time
  decode on first use.
- Recall-validated, not bit-exact: top-k matches the python path on MSMARCO
  (overlap 1.000) and is within ~0.92 on some indexes; recall@10 vs exact
  brute-force is identical across backends.

## 0.9.0

### Substrate API for downstream consumers

The CatalogSpace subsystem is now a first-class public substrate API.
Downstream consumers (notably shortorder) previously had to reach into
underscore-prefixed names to use it; those reach-ins are now eliminated.

- **`CatalogSpace`, `CatalogConfig`, `CatalogMatch`, `CrossMapping`,
  `FittedCatalog`, `JointMatchResult`, `compute_similarity_entropy`**
  are now exported from the top-level `dyf` namespace.
  Previously `from dyf import CatalogSpace` raised `ImportError` despite
  the comment in `__init__.py` describing it as "available via dyf.catalog";
  it's now genuinely available from both paths.
- **`_FittedCatalog` → `FittedCatalog`** (the public class name).
  `_FittedCatalog` is retained as a backcompat alias.
- **`compute_similarity_entropy`** added as the public alias for the
  internal `_compute_entropy` (legacy name retained).
- **`CatalogSpace.get_fitted(catalog_name) -> FittedCatalog`** — public
  accessor replacing direct `._fitted[name]` reach-ins.
- **`CatalogSpace.get_lca_depth(catalog_name, a, b) -> int`** — convenience
  wrapper around `CategoryGraph.lca_depth`.
- **`CatalogSpace.get_cross_domain_affinity(catalog_name, query_emb, n=5)`**
  — public version of the prior private `_get_cross_domain_affinity`,
  consistent with the other public accessors (takes `catalog_name`).

### Dependency bump

- `dyf-rs >= 0.7.2` (was `>= 0.7.0`) — pulls in the new `.pyi` type stubs
  for `BridgeAnalysis`, `BridgePersistence`, and `MultiResolutionAnalysis`.
  Stubs document field semantics (e.g. `recovery_depth` encoding,
  `bridge_ratio` interpretation) that previously lived only in the Rust
  source.

## 0.8.1

### API Changes

- **Unified `cut_tree_to_labels` dispatcher** — replaces the two previously
  divergent cut functions (`pca_tree.cut_tree_to_labels` and
  `dyf_tree.cut_dyf_tree_to_labels`). The new top-level
  `dyf.cut_tree_to_labels(tree, n_points, n_clusters, *, max_depth=None, embeddings=None)`
  detects tree shape from its keys (`'children'` → DYF, `'left'` → PCA) and
  routes to the correct impl, raising a clear `ValueError` if the required
  kwarg for the detected shape is missing. The old per-module functions are
  now private (`_cut_pca_tree_to_labels`, `_cut_dyf_tree_to_labels`) — import
  from `dyf` or `dyf.cut` instead.

### Fixed

- **Defensive `np.asarray` on `get_bucket_ids()` returns in `dyf_tree.py`**
  — three sites (`_build_dyf_tree`, `_try_resplit`, `_resplit_ejected`) now
  wrap the Rust binding's return, so dyf-py works against any
  `dyf-rs >= 0.5.0` instead of hard-requiring the 0.6.0 numpy-return bindings.
  Prevents stale-editable-install failures that surface as
  `AttributeError: 'list' object has no attribute 'tolist'`.

## 0.8.0

DYF3 chunked format, adaptive search, embedding-optional indexes, and zero-copy numpy returns from Rust bindings.

### Added

- **DYF3 chunked format** — new file format version with 32-byte header supporting chunked transport for CDN/GitHub Pages hosting. `split_dyf3()` splits large `.dyf` files into <95MB chunks that reassemble transparently on load. JS reader (`dyf_reader.mjs`) and viz server updated for DYF3.
- **Embedding-optional indexes** — `write_lazy_index(embeddings=None)` creates viz-only `.dyf` files without embedding vectors, preserving tree centroids for structure while dropping bulk data. `rewrite_lazy_index(drop_embeddings=True)` strips embeddings from existing files.
- **Adaptive probing** — `LazyIndex.search(nprobe="auto")` dynamically adjusts probe count based on routing margin. Confident queries (large margins) probe fewer leaves; uncertain queries (small margins) probe more. Achieves ~90% recall at ~70% of uniform 3-probe cost. Configurable via `AdaptiveProbeConfig(margin_lo, margin_hi, min_probes, max_probes)`.
- **Enrich scaffold CLI** — `dyf enrich scaffold` pre-computes LLM scaffold data (cluster structure, keyword extraction) without requiring an LLM call.
- **Routing diagnostics** — `search(return_routing=True)` now includes `min_margin` (minimum projection margin on primary path). Adaptive mode adds `adaptive_nprobe` and `nprobe_mode`.

### API Changes

- **`dyf-rs` returns numpy arrays** — `get_bucket_ids()`, `get_bucket_sizes()`, `get_centroid_similarities()`, `get_isolation_scores()`, `get_stability_scores()`, `get_eigenvalues()` now return `numpy.ndarray` instead of Python lists. `get_hyperplanes()` returns a 2D numpy array. `louvain_from_centroids()` and `louvain_communities()` return numpy arrays for labels. Eliminates redundant `np.array()` wrappers at all call sites.
- Requires `dyf-rs>=0.7.0`
- `search()` `nprobe` parameter accepts `int`, `"auto"`, or `AdaptiveProbeConfig`
- `write_lazy_index()` gains `format_version` (1/2/3) and `embedding_dim` parameters
- `rewrite_lazy_index()` gains `drop_embeddings` and `format_version` parameters
- `AdaptiveProbeConfig`, `split_dyf3` added to public API exports

## 0.7.4

- Default `num_stability_seeds` to 0 (off) for 3-4x `fit()` speedup

## 0.7.3

- Require `dyf-rs>=0.6.0` for `ComputeBackend` support

## 0.6.2

### Added

- **`CategoryGraph.lca_depth()`** — returns the depth of the lowest common ancestor between two taxonomy nodes. Enables distinguishing wrong-domain errors (LCA at root) from imprecise matches (LCA within same segment).

## 0.6.1

Term disambiguation for thin-margin catalog matching, plus public API cleanup.

### Added

- **Term disambiguation in CatalogSpace** — `_compute_branch_terms()` computes TF-IDF discriminating terms per CategoryGraph branch at `fit()` time. Optional `query_text` parameter on `match_single()` and `match()` applies an additive term-affinity boost during bottom-up parent scoring. Fixes thin-margin mismatches like "bone drill" routing to Hardware instead of Medical. No `query_text` = no boost = identical to previous behavior.
- **`tokenize()` public API** — renamed from `_tokenize` and exported from `dyf.splits`. Used internally by splits, cluster_tree, and catalog modules.
- **`compute_embedding_keywords()` export** — previously defined but not reachable from `dyf` package; now exported.

## 0.6.0

Cluster labeling is now deterministic and hierarchy-aware.

Previous releases used LLM-generated labels with heuristic keyword matching — labels were non-reproducible and couldn't leverage the DYF tree's inherent vocabulary separation. This release replaces that with a structural approach: the DYF tree's PCA-based splits naturally separate distinct vocabularies, and BIRCH clusters can be mapped back to tree nodes via item overlap. Together these produce deterministic, LLM-free cluster labels with hierarchical context.

The bottom-up parent selection fix completes this theme — even the catalog matching system now trusts commodity-level signals over abstract class embeddings when the data supports it.

### Added

- **Split-based TF-IDF keyword extraction** (`src/dyf/splits.py`) — each PCA split in the DYF tree cleanly separates vocabularies; `compute_split_keywords()` extracts discriminative terms per split side without any LLM calls. New `splits` subcommand in `dyf_enrich.py`.
- **Cluster-tree DAG** (`src/dyf/cluster_tree.py`) — connects BIRCH spatial clusters to DYF tree nodes via item overlap, enabling deterministic path labels and contrastive sibling keywords for cluster naming.
- **Cluster glyphs as separate metadata** — `annotate_cluster_names()` returns `(clean_names, glyphs_dict)` instead of prepending glyph characters to name strings. Stored in `cluster_glyphs_{k}_{dim}` metadata, exposed via MCP `get_cluster_info()`.

### Fixed

- **Bottom-up parent selection** in `CatalogSpace._match_with_levels()` — parent signal now derived from child similarities (max aggregation) instead of class-level embedding similarity. Fixes cross-segment homograph bug (e.g. "electrosurgical pencil" matching "Writing instruments" instead of "Surgical instruments").
- **Within-z depth tiebreaker** — when two depths have equal discrimination, prefer the deeper level (principle of least power).

## 0.5.0

CatalogSpace multi-catalog matching, .dyf enrichment pipeline, Fisher weighting experiments, categorical DAG module. See git log for details.

## 0.4.1

Badges, dyf.io links, gitignore cleanup.

## 0.3.0

Simplify to raw scores, remove recovery bucket logic (breaking).

## 0.2.0

Rename OutlierClassifier to DensityClassifier (breaking).

## 0.1.0

Initial release: DYF Python wrapper over dyf-rs.

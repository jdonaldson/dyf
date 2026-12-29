# dyf vs k-means scoreboard, 2026-12-27

One place for the tests of dyf's cuts and structural signals against k-means. Cold-read, section by section; this version includes
the corrections. "Average cut" means dyf with 1 bit per level, cut at the average instead of at zero.

Groups hold about 64 points and counts match within a row, except in the bridge and hash-code tests, where each method
picked its own size (mostly 64 to 256) on tuning queries. Rules were written into the scripts before their first run, except the rows
marked descriptive.

## Head to head

| job | measure | dyf | k-means | result |
|---|---|---|---|---|
| Search, same method (`search_ivf`), descriptive | recall@10, mean of 1% and 3% scored, 8 sets | average cut .799; today's cut .703 | .889 | k-means 8/8 |
| Grow by splitting, random arrival | old points moved per step; final recall | 14.2%; .765 | 12.9%; .847 | k-means 8/8 on both |
| Grow by splitting, topics arriving in turn | same | 7.4%; .710 | 7.4%; .801 | movement tied (dyf lower on 5/8); recall k-means 8/8 |
| Grow without splitting, descriptive | final recall, random / topics (nothing moves) | today .436 / .340; average cut .563 / .406 | .661 / .475 | k-means 8/8 |
| Search with bridges, density and entropy | recall@10 at 3% and 6% total work, 7 sets | plain .858, all .913 | plain .931, all .956 | k-means 7/7, and on SwDA |
| Broaden to same-topic items | share of list on topic, 9 sets | all signals .594 | all signals .622 | k-means 8/9 |
| Memory for a frozen language model | four pre-registered tests | no registered win | also lost to recent-state kNN | see nn_growth_2026_12 findings |

- dyf's own `search()` ranks leaves by its cuts instead of by centres: today .635, average cut .736. It is not on the
  same row because its extra work is different (planes on the path, against one product per centre).
- "Grow without splitting" is what dyf ships (`extend_lazy_index`). The splitting versions are prototypes.
- Growth rule: dyf beat refitting k-means (PASS) but not split-only k-means (0/8), so overall FAIL.
- In split-only methods "moved" counts the smaller half of each split, so it measures how even the splits are. No old
  points from different groups are ever mixed. Random cuts move 15.0% / 13.1%.
- Today's 3-bit cut, growing by splits, moves the fewest points (8.8% / 6.7%), with much lower recall (.668 / .600).
- Rebuilding each step moves 41% / 66% of old points for today's dyf tree and 46% / 44% for k-means.

## Which signal helps?

Each signal is added alone to the plain method, tuned on separate queries. Search leaves out SwDA (see Limits).

| signal | search, dyf groups | search, k-means groups | broadening, dyf groups | broadening, k-means groups |
|---|---|---|---|---|
| none | .858 | .931 | .525 | .525 |
| bridge lean | .898 | .944 | .561 | .570 |
| entropy (when to stop) | .866 | .942 | cannot reorder | cannot reorder |
| gap between best two centres (rival to entropy) | .862 | .936 | cannot reorder | cannot reorder |
| density (group spread) | .860 | .933 | .528 | .530 |
| group centre | is the plain method | is the plain method | .551 | .572 |
| bit differences | | | .534 | |
| hierarchy (smallest shared branch) | | | .546 | .589 |
| Louvain community | | | .561 | .586 |
| walk over linked groups | | | .561 | .595 |
| ordinary 8-number key per point (rival to bridge) | .890 | .951 | | |
| query expansion (no groups) | | | .560 | .560 |
| all together | .913 | .956 | .594 | .622 |

"All together" is bridge, density and entropy for search. For broadening it also includes group centre and query expansion.

- **Search:** bridge passes on dyf groups (8/8) and fails on k-means groups. Density and entropy fail on both. The
  8-number key beats bridge on k-means groups and nearly equals everything combined; bridge leads it slightly on dyf groups.
- **Broadening:** bridge passes on both kinds of group; hierarchy and walk pass on k-means groups only; group centre,
  Louvain, density and bit differences fail. Combining beats the best single signal on 9/9 sets (dyf) and 7/9 (k-means).
- **dyf's own hierarchy is not special:** a hierarchy built over k-means groups beats it on 8/9 sets.
- **Part of the k-means broadening gain is just "same group as the query".** That bonus alone gives +.077 on CLINC150,
  +.033 on Banking77, +.028 on CIFAR-100 and +.018 on Caltech-101, against +.098, +.042, +.030 and +.017 for the walk. On
  20 Newsgroups it gives only +.005, so links do the work there. The other four sets were not checked.

## Hash codes inside k-means groups

k-means chooses the groups; 8 bytes per point choose what to compare in full. Recall@10 at 3% and 6% total work, 8 sets,
two seeds, ties counted as found, query projections charged. The rule was written before the run. Cold-read;
the reader's separate implementation matched on four sets. Both seeds use the same 1,000 queries. Every key costs 8 extra
bytes per point. Plain is .935 here and .931 above because this section includes SwDA. This is a known design (inverted
lists with short codes and exact re-ranking, e.g. IVF + RaBitQ; rotation before taking signs, ITQ).

| key, 8 bytes per point | mean recall | sets ahead of plain by .01 or more |
|---|---|---|
| none (plain) | .935 | |
| 64 bits, fitted directions, rotated | .980 | 7/8 |
| 64 bits, fitted directions | .979 | 7/8 |
| 40 fitted bits + bridge lean | .976 | 6/8 |
| 16 half-byte values | .964 | 6/8 |
| 8 one-byte values | .953 | 6/8 |
| 40 random bits + bridge lean | .948 | 4/8 |
| bridge lean | .945 | 4/8 |
| 64 bits, random directions, simple per-bit decoding | .944 | 2/8 |

- Passed: the hash helps; fitted directions beat random ones (8/8 by .005 or more); sign bits beat the scalar keys tested
  (8 one-byte values: ahead on 8/8, by .005 on 7/8; 16 half-byte values: ahead on 7/8, mean +.017).
- Random bits do better with least-squares decoding. In the reader's check on four sets that closed part of the gap, and
  fitted bits still won all 8 runs.
- Failed: spending 24 of the 64 bits on bridge lean is slightly worse (mean -.004, a tie on Caltech-101). Adding bridge lean
  on top of the same bits was not tested.
- Product quantization, the usual 8-byte code, was missing from this test. In the reader's check on four sets it roughly
  tied the fitted bits; the next section tests it on all eight.
- SwDA gains least (.961 to .966). There 16 half-byte values do slightly better (.970).
- "Fitted" means principal directions of all offsets from group centres. dyf's trees fit one to three directions per
  node, so this uses dyf's kind of cut, not dyf's code. Work is counted, not timed; for dyf groups and time see the next section.

## Second hash test: dyf groups, product quantization, real time

Cold-read; this version includes the corrections. The rules were in the script when its hash was saved, before a smoke
run on Caltech-101 and CLINC150 and before the full runs. Same 8 sets, seeds, tuning split and work accounting as above.

Recall@10 at equal counted work, 8 bytes per point:

| key | k-means groups | dyf groups (average cut) |
|---|---|---|
| none (plain) | .935 | .860 |
| 64 fitted bits, rotated | .981 | .960 |
| product quantization, 8 codebooks of 256 | .984 | .972 |
| 64 random bits, least-squares decoding | .961 | .921 |
| fitted bits shuffled inside each group (null) | .863 | .758 |

- "The partition stops mattering once bits are added": FAIL. dyf groups with bits trail k-means groups with bits on 8/8,
  mean -.021 (it was -.075 without bits). They beat plain k-means groups on 7/8, all but SwDA.
- "Bits hold up against product quantization": FAIL, narrowly. Mean -.0034 against a limit of -.003; within .005 on 6/8.
  SwDA (-.017) accounts for more than half of the total gap; without it the mean is -.0015. On dyf groups product
  quantization leads by .012, again about half of it from SwDA (.006 without it).
- Many arms picked the largest group size on offer (n/256). Offering larger groups on three small sets changed nothing for
  k-means groups and gave dyf groups with bits up to +.004, so the .021 gap may be slightly overstated.

Real time, one thread, k-means groups, compiled kernels in the same style for both arms, settings picked on 200 tuning
queries, median of 5 passes over 600 others:

| set | plain, ms per query (recall) | hash, ms per query (recall) | speedup at the 95% target |
|---|---|---|---|
| SwDA | .285 (.955) | .194 (.940) | 1.47x |
| 20 Newsgroups | .067 (.960) | .049 (.956) | 1.37x |
| Banking77 | .034 (.961) | .026 (.951) | 1.31x |
| Wikipedia, 1024 numbers | .418 (.941) | .340 (.953) | 1.23x |
| CLINC150 | .048 (.946) | .039 (.945) | 1.22x |
| arXiv | .371 (.963) | .316 (.955) | 1.17x |
| OASST1 | .199 (.964) | .181 (.956) | 1.10x |
| Caltech-101 | .019 (.967) | .019 (.965) | .98x |

- "Worth building" (hash at least 1.5x faster at 95% recall on 6/8): FAIL, 0/8, median 1.23x. At the 90% target 1/8
  (median 1.16x), at 98% 2/8 (median 1.22x).
- **Recall is not equal within a row**, so read the speedups as rough. The cold reader re-timed five sets, taking each
  arm's fastest setting that reached 95% on the test queries (reduced grids for SwDA and Wikipedia): SwDA 1.20x,
  CLINC150 1.10x, Banking77 1.29x, Caltech-101 1.01x, Wikipedia 1.39x, or 1.51x with a finer choice of how many points to
  compare. The other three were not redone. The verdict does not change.
- Timings carry noise: on Banking77 the same plain setting was timed twice, at .028 and .034 ms. The table uses
  the slower one, which favours hash; the reader's repeats gave about .029. Differences of .1x on small sets mean little.
- On random data (100,000 vectors of 1,024 numbers), comparing a vector in full cost 79 ns when vectors were read in a row
  and 236 ns when scattered. Counted work treats both as equal, which probably explains much of the shortfall; how much was
  not measured. The kernel does not prefetch, so these speedups describe this kernel, not a limit of the method.
- The timing run was restarted twice, with the rule unchanged. First, the number of points compared in full was capped
  at 640 and hash reached the cap. Second, the check against numpy caught ties at the cutoff crowding out better points
  (hash only, .36% of searches on 20 Newsgroups). Along with that fix I sped up the hash side's cutoff step, after seeing its
  first timings: Wikipedia went from 1.08x to 1.23x and arXiv from 1.06x to 1.17x. All sets were then retimed.
- Wikipedia ran on battery power and arXiv partly so. Rerun on mains, same script: 1.21x and 1.17x at the 95% target, against
  1.23x and 1.17x in the table.
- Product quantization was not timed. dyf's `search_ivf`, called from Python, took .18 to 3.33 ms with
  the same groups and number of groups opened; its recall was not measured.

## Skipping groups, buckets, centrality and published rivals

Cold-read, corrected. Same 8 sets, one thread, compiled kernels. Settings are picked on 200 tuning queries; every setting on
an arm's time/recall frontier is then timed on 600 others, median of 7 interleaved passes, and time is read from a fitted curve at
equal TEST recall. Differences of about .05x are within the error of that reading. All numbers here are at 95% recall. The three tests use k-means seeds 0, 1 and 2.

"Skipping" orders groups by centre score plus a multiple of the group's spread, and passes over a group when its size times the
chance of beating the current 10th best result is too small.

| question | median speedup | sets reaching the bar | rule (6/8) |
|---|---|---|---|
| Hash buckets inside k-means groups over plain groups | .78x | 1/8 at 1.05x | FAIL |
| Buckets + spread + skipping + posture over plain groups | .96x | 1/8 at 1.1x | FAIL |
| Posture (where a bucket's true neighbours live) over the step before | 1.12x | 6/8 at 1.05x | PASS as written, but see below |
| Posture over shuffled posture | 1.02x | 4/8 at 1.03x | FAIL |
| Skipping over plain, seed 0 | 1.19x | 7/8 at 1.1x | PASS |
| Skipping over plain, seed 1 | 1.22x | 8/8 at 1.1x | PASS |
| Skipping over plain, seed 2 | 1.16x | 5/8 at 1.1x | FAIL, borderline |
| Group popularity (neighbour links received) over skipping | 1.00x | 1/8 at 1.05x | FAIL |
| PageRank over popularity | 1.00x | 0/8 at 1.03x | FAIL |
| Posture of whole groups over skipping | 1.01x | 0/8 at 1.05x | FAIL |
| Skipping over SPANN's cutoff | 1.33x | 6/8 at 1.05x | PASS |
| Skipping over the better of two Optimist versions | 1.18x | 8/8 at 1.05x | PASS |
| Skipping over Quake's rule | 1.22x | 7/8 at 1.05x | PASS |
| SPANN's cutoff over plain | .96x | 4/8 at 1.1x | FAIL |

- **Skipping helps at 95% recall, by an amount that depends on the data.** By the fitted curve it was ahead of plain on every set in
  all three tests. Seed 2: SwDA 2.04x, CLINC150 1.34x, Banking77 1.31x, Caltech-101 1.22x, 20 Newsgroups 1.11x, Wikipedia
  1.09x, arXiv 1.08x, OASST1 1.05x. Three of these sit at the 1.1x bar: read by straight lines between timed settings instead of a
  fitted curve, seed 2 gives 7/8, with Wikipedia at .90x. Seed 1 then gives 7/8. No test reached 1.5x on 6/8.
- **At 98% recall skipping missed the target on Wikipedia in all three tests, and plain did not.** A likely reason is that
  skipping was offered at most 96 groups and plain up to 256.
- **The posture PASS is mostly extra tuning.** That arm had a finer grid of settings than the step before. With posture switched
  off and the same grid, the reader still measured gains of 1.07x and 1.09x on 20 Newsgroups (1.11x with posture) and 1.05x and
  1.06x on Caltech-101 (1.12x). Shuffled posture is itself 1.05x faster than the step before (median).
- **The buckets cost speed.** With skipping in both, buckets are slower than no buckets on 8/8 (median .72x). Buckets made
  by k-means inside each group beat hash buckets on 8/8 (median 1.13x), and only match plain groups (.98x).
- Seeds 0 and 1 used spread in 16 directions, seed 2 one number per group. I switched after seeing one number do at least as well
  on the first five sets of the seed 1 test (it did on all 8).
- Dropping group size from the skipping rule changes almost nothing (median 1.01x; OASST1 1.09x).
- **Quake's rule was close to switched off on two sets.** On arXiv and Wikipedia it reached 95% only with a stopping value above 1,
  which its chances cannot reach. Banking77 has no Quake ratio and counts as a miss. A finer grid, run by the reader on two sets,
  leaves skipping ahead: 1.20x on arXiv, 1.25x on OASST1.
- **Most of skipping is already known** (SPANN 2021, Optimist 2024, Quake 2025). The rivals are our own versions written from the
  papers, on far fewer points than they were designed for, and skipping had the largest grid of settings, which favours it.
- Changes and order: the bucket script was changed after a trial on Caltech-101 (its spread was guessed too small), before any
  other set. The rule for skipping without buckets was added after that trial showed 1.22x; without Caltech-101 it is 6/7.
  The seed 1 test was written after seeing three sets of the seed 0 test; on the other five it is 5/5.
- Shuffled posture swaps only within a k-means group, so it keeps the group's own posture.

## Alternating k-means and hashing

Cold-read, corrected. Same 8 sets, one seed, about 64 points per group, 8 passes. In "hash proposes" cuts fitted to the
current centres suggest candidates and the nearest one wins. In "hash decides" the bucket is the group.

| loop | mean recall after 1, 2, 4, 8 passes | placing one point | placing all points, per pass |
|---|---|---|---|
| Plain k-means | .858, .906, .923, .928 | 40.7 us | .12 s |
| Hash proposes, cut in the widest gap | .858, .903, .921, .926 | 12.0 us | 1.12 s |
| Two-level centres (the standard shortcut) | .858, .903, .921, .927 | 7.9 us | .65 s |
| Hash proposes, random cuts | .858, .904, .921, .929 | 37.4 us | 3.29 s |
| Hash decides | .858, .807, .826, .830 | .7 us | .43 s |
| dyf's average cut, no loop | .861 | | |

- Passed: the hash can carry k-means (6/8); cuts fitted to the centres place points faster than random cuts (8/8; recall is
  no better, .926 against .929); "hash decides" is better after 8 passes than after 2 (8/8).
- Even after 8 passes "hash decides" is below the single k-means pass it started from (.830 against .858). Each of its passes
  includes a full k-means pass, which its .43 s covers.
- Failed: faster whole builds than matrix products (0/8); faster than two-level centres (1/8); cutting in gaps instead of at the
  average (4/8); "hash decides" better than dyf's own cut (0/8, it is worse on all eight).

## Growing sizes, and hash first

Cold-read, corrected. One source only: 628,409 distinct arXiv titles and abstracts, all-MiniLM-L6-v2, 384 numbers. 1,000 are held
out as queries. Two k-means seeds on the same points and queries, one thread, equal test recall as above. "Hash first" starts from
dyf's average cuts, then lets each point move to the nearest of the 128 groups closest to its own, for one or three rounds.
Hierarchical k-means splits into at most 128 parts at a time and gets the same repair. Each method could search groups of about 64 or
256 points. **At 627,409 points all methods in this table searched groups of 256**, so that is the build time to compare; the
rules were written for 64. Mean of two seeds:

| build | search time at 95% relative to flat: 30,000 points | same, 627,409 points | build seconds, groups of 256 | build seconds, groups of 64 |
|---|---|---|---|---|
| Flat k-means, 4 passes | 1.00 | 1.00 | 12.6 | 36.9 |
| Hierarchical, 1 repair round | .99 | 1.04 | 6.3 | 8.8 |
| Hierarchical, 3 repair rounds | .92 | .95 | 9.4 | 14.2 |
| Hash first, 1 repair round | 1.00 | 1.18 | 12.1 | 22.9 |
| Hash first, 3 repair rounds | .93 | .99 | 15.3 | 28.1 |
| dyf's average cut, no k-means | 1.40 | 2.06 | 10.4 | 20.4 |
| Hash places points in every pass | .99 | 1.03 | 67.6 | 213.0 |
| Two-level centres place points in every pass | not searched | not searched | 34.1 | 64.0 |

- **Passed: k-means keeps its lead over dyf's cuts** (2.10x and 2.03x at the largest size). The two-seed mean grew at every size:
  1.40, 1.51, 1.60, 2.06.
- **Failed: hash first.** Three rounds of repair bring dyf's cuts level with flat k-means for search. But at the size searched they
  take longer to build than flat (15.3 s against 12.6) and than hierarchical with three rounds (9.4 s). At 64 points per group they
  build faster than flat and still half as fast as hierarchical. Most of the time is the cuts, mainly dyf-core's
  Rust fit rather than Python; see the next section for faster ones.
- **Failed: hierarchical k-means with one repair round.** At groups of 64 it built 4.3x and 4.1x faster than flat (needed 5x); at the
  size searched, 2.0x. Its search time was 1.05 and 1.03 of flat's against a limit of 1.05, which is too close to call: the
  reader's own rebuild gave 1.07.
- **Failed: hash for building.** It is 11x slower than hierarchical at groups of 256, 24x at 64, and slower than comparing every
  point with every centre.
- **Failed: a hierarchy over FLAT k-means' centres** (.97x and 1.05x, needed 1.2x), and hash as the better hierarchy (.76x and .75x
  of two-level's speed).
- **Not covered by a rule: hierarchical groups of 64 with two-level centres** had the lowest mean search time at every size. Over
  flat at 627,409 it was 1.19x (seed 0) and 1.38x (seed 1), and those groups built in 8.8 s. Two-level centres were tried only
  on flat and one-round hierarchical groups. Tested since; see "Two-level search" below.
- Hierarchical builds end with more groups than flat: 8% more at 256 points per group, 17% more at 64. Groups larger than 256 were
  not offered and might suit flat k-means at the largest size.
- dyf's cuts do not depend on the seed, so its two runs differ only in timing. More passes would not help flat k-means: 12 instead of
  4 searched no faster in the reader's rebuild.
- One correctness check on 10,000 points came before the script's hash was saved. No rule was changed after it.

## Faster cuts for hash first

Cold-read twice, corrected. Same arXiv points, queries, search and repair as "Growing sizes": 627,409 points, groups of 256, one thread
(Rust's too). A profile put about two thirds of dyf's cuts (8.0 of 11.9 s; the log was not saved) inside dyf-core's Rust fit, which uses
every point of a group to pick each direction. Two replacements were tested. Group averages were also compiled for every method, k-means
included, which is why the k-means builds here are faster than in the earlier table.

- **Compiled cuts**: direction from 1,024 sampled points and 8 power iterations; points split one row at a time in a compiled loop.
- **Batched cuts**: the top 7 levels are planned on 32,768 sampled points (1,024 points, 16 iterations each) and all points are projected
  on those 127 directions in one matrix product. The compiled cuts, with 256 points and 8 iterations, finish each part. About half of
  the time saved over compiled cuts comes from that smaller sample, not from batching.

Means of two seeds. The tests used different seeds, so compare within a test:

| build | test 1 (seeds 0, 1): build s | search at 95% over flat | test 2 (seeds 2, 3): build s | search at 95% over flat |
|---|---|---|---|---|
| Flat k-means, 4 passes | 8.3 | 1.00 | 8.2 | 1.00 |
| Hierarchical, 1 repair round | 2.0 | 1.00 | 2.0 | .95 |
| Hierarchical, 3 repair rounds | 3.0 | .94 | 3.0 | .93 |
| dyf-core's cuts, 3 rounds | 13.6 | .98 | | |
| Compiled cuts, 3 rounds | 4.2 | 1.02 | 4.1 | .99 |
| Batched cuts, no repair | | | 1.0 | 2.04 |
| Batched cuts, 1 round | | | 1.5 | 1.09 |
| Batched cuts, 3 rounds | | | 2.4 | .95 |

- **Hierarchical k-means with ONE round is still the better buy.** It searches level with batched cuts with three rounds (batched takes
  1.04x and .96x its time) and builds about 20% faster (2.0 against 2.4 s). Batched cuts with one round are the cheapest repaired build
  (1.5 s) but search 16% and 14% slower than hierarchical with one.
- **Test 2, passed narrowly: batched cuts with three rounds** against hierarchical with three: faster build (2.4 against 3.0 s), search
  1.04x and 1.01x against a limit of 1.05. At 98% recall seed 2 was 1.07x. Not settled: hierarchical over flat alone moves from .92x to
  1.03x between seeds. The rule was fixed before the run, but after a cold reader's prototype on seeds 0 and 1 (1.02x and 1.07x, as
  reported, no file), which would have failed. The 32,768-point plan and the 256 x 8 setting came from that prototype.
- **Test 1, passed: compiled cuts within 5% of dyf-core's** after three rounds (1.04x on both seeds). Not free: 1.07x at 98% recall.
  Sampling and too few iterations are mixed together, as 8 iterations often miss the exact main direction at the first cut. dyf-core's
  cuts ignore the seed, so this is one reference build timed twice.
- **Test 1, failed: compiled cuts against hierarchical k-means.** Slower to build and, at equal rounds, 7% to 26% slower to search.
- Hierarchical builds end with 7% to 8% more groups. All seeds share the same points and queries. The compiled cuts' settings were
  chosen by eye on 100,000 points; batched settings were not swept. Three cuts per split: next section.

## Faster directions at three bits per split

Cold-read twice and corrected. dyf's default is three cuts at 0. Only the
fit was swapped, for an uncompiled NumPy prototype with a quick solver (8 vectors, 4 rounds) that never forms a covariance matrix.
"Sampled" gives it at most 1,024 points of a node, "all points" every point. Rules and settings were fixed before the main test,
which used minimum leaf sizes of 118 to 152 matched for dyf-core's fit (clustering also .67x and 1.5x those). Builds were timed in the real `build_dyf_tree`; recall and
clustering used a replica of its recursion.

| main test | sampled (3 seeds) | all points (1 seed) | random directions (3 seeds) |
|---|---|---|---|
| Recall, mean change over 8 sets | -.001 | +.004 | -.351 |
| Recall, worst set | -.019 (20 News) | -.007 | -.487 |
| Clustering ARI, mean change over 9 sets | -.001 | -.004 | -.013 |
| Clustering ARI, worst set | -.016 | -.028 | -.064 |

- **Sampled directions: FAIL overall.** Search failed (limit -.01 on any set); clustering and speed passed. Median speedup 2.07x on one
  thread, 1.81x with default threads. On 627,409 arXiv points: 1.58x (5.7 to 3.6 s) and 1.46x (5.2 to 3.6 s).
- **The 20 Newsgroups loss was mostly fewer leaves, not worse cuts.** At the same minimum leaf size its sampled trees had fewer leaves (231 to
  253 against 266), which lowers recall by itself. Follow-up, five new seeds: -.011 at the same setting, +.005 at the same number of
  leaves. The new seeds also lost .0165 on Banking77 and .0146 on Caltech-101 at the same setting, so the failure is not one set. At
  equal leaves the sampled fit's worst sets were Caltech-101 -.013 (sd .017 over seeds) and arXiv -.008.
- **All points passed the search and clustering limits** but would have failed the speed rule: median 1.31x with default threads and 1.51x
  on one thread at these leaf sizes, 1.04x at 627,409 points (the reader's runs, no file). With five new seeds its worst set was
  -.005 at the same setting and -.003 at equal leaves.
- **At `min_leaf_size=4`, the function's actual default** (follow-up, five sets of up to 100,000 points, default threads): all points built 2.25x to
  3.47x faster than dyf-core's fit and sampled 2.35x to 3.56x, so sampling adds almost nothing. Recall changed by .004 at most.
  Random directions lost .11 to .23 there in the reader's run, so that is real evidence. SwDA, arXiv and wiki were left out; the reader's
  single builds gave 2.0x, 3.4x and 6.2x with no recall loss.
- **Noise check**: dyf-core's own fit on a random 90% of each node moves recall by +.019 on CLINC150, +.015 on SwDA and under .005 on the
  other sets' means, so each exact baseline is one draw. 20 Newsgroups moved by .001.
- Clustering is weak evidence: random directions missed the mean limit narrowly (-.013 against -.01), though they also broke the
  worst-set limit.
- The one-cut speedup above is not a like-for-like reference: it compared a batched, compiled build on one thread. The closest match,
  sampled compiled cuts, was 4.6x. A compiled version of this solver has not been timed.
- **Same cuts, cheaper (NumPy prototype; the Rust version is in the next section)**: for nodes of at most d/2 points, take the directions from the n x n matrix of products between
  points and leave larger nodes to dyf-core. At `min_leaf_size=4` every point landed in an identical leaf on five sets, and builds
  were 2.64x to 4.62x faster (default threads). This supersedes both approximate fits, since the tree doesn't change.
  Clustering scores move with leaf ORDER alone: on identical leaves Banking77 scored .504 and .464, so differences of that size on
  one tree mean nothing. Script `same_cuts_small_node_shortcut_test_2026_12_28.py`.

## Small-node shortcut in dyf-core

Cold-read, corrected. Branch `perf/small-node-pca` of dyf-core (local commit, not merged). Nodes of at most d/2 points get their directions from
the n x n matrix of products between points instead of the d x d covariance; larger nodes are unchanged.

- **First criteria: FAIL (on record).** Eight sets, 20 levels. Faster passed: median 3.77x at `min_leaf_size=4` (1.68x to 7.12x), 1.06x at 118 to
  152. Same tree failed: three sets differ in a few points (20 Newsgroups 99.897% in an identical leaf, needed 99.9%). Never slower failed: SwDA
  .93x, though it has no small nodes there and a longer repeat gave .99x. In four differing nodes, one point each sat within 3.2e-6 of a cut.
- Two of those rules were badly made: "same order" allowed no difference at all, and 3% was below the timing noise. Justin then said
  nothing depends on getting the same tree.
- **New criteria, at the settings callers use: PASS on all four.** They were written after the failure and its diagnosis, so the cut-distance
  limit (1e-5) confirms a known size of error. Other datasets were used. Default threads, 11 builds:

| settings (levels / bits / minimum leaf) | speedup |
|---|---|
| sec10quant filings, 229,243 points, 4/4/10 | 1.56x (4.58 to 2.94 s) |
| `DenseSearch` defaults 16/3/12, five sets | median 1.65x, 1.01x to 2.27x |
| indexing defaults 4/3/5, five sets | median 1.21x, 1.00x to 1.60x |

- MNIST and Fashion-MNIST gain nothing. Recall moved by .0001 at most; it could hardly have failed, since the trees are almost identical.
- The right-cuts check also skipped directions below .1% of the top eigenvalue, which its docstring omits. Without that skip both builds
  would fail alike on one filings node.
- **Slower case**: small nodes made of a few repeated points are computed twice, up to 23% slower per node in the reader's synthetic test.
  They were 1 of 1,250 sampled nodes in real data.
- Not tested: Linux, Windows, other BLAS libraries.

## Hash splits for k-means, and cuts informed by k-means

Cold-read, corrected; the confirmation on fresh sets was added afterwards and is not cold-read. One thread. The hash is a tree of cuts,
each at the average, planned on at most 32,768 sampled points. Rules were fixed before the runs. k-means' first split had been timed and a
check of region sizes had run by then.

**Do the shapes k-means finds make a better hash? Yes, modestly.** Share of a held-out query's true 10 nearest points in its own region:

| how the regions are made | first test, 8 sets | confirmation, 7 other sets |
|---|---|---|
| k-means regions | .764 | .722 |
| Cuts from 2-means, best of 4 starts on 4,096 points per node | | .596 |
| Cuts from 2-means on k-means centres, one start | .655 | |
| Main direction, spread inside k-means groups shrunk | .651 | |
| Main direction of the k-means centres | .645 | |
| Main direction of the points (dyf's cut) | .635 | .569 |
| Random directions | .337 | |

- **First test: FAIL** for all three informed cuts (needed .02 on 6 of 8 sets; the best had 3). The cold reader showed the 2-means arm was weak:
  with several starts it passed on the same sets. Shrinking within-group spread lost to dyf's cut on 4 of 8 sets.
- **Confirmation, one frozen variant: FAIL, narrowly.** Better than dyf's cut on 7/7 sets, mean +.027, but by .02 on only 4 (needed 5). It
  took about 5 times as long as dyf's cuts to plan and place.
- **k-means' own regions keep far more**: +.129 and +.153 over dyf's cuts. Uneven regions explain little of it: dyf's are about as uneven,
  and k-means with 1.25 times as many, so smaller, regions still gained +.142 on the seven sets.
- Untested guess at why: a tree places a point with log2(R) yes/no decisions and one wrong turn is final, while k-means compares all R
  centres. Greedy planning and forcing each cut to the average may matter too.

**Do hashes help split up k-means? Not at the top level.** The hash makes 128 regions, sampled k-means runs inside each down to about 256
points, then one repair round. Against hierarchical k-means with one round, arXiv (627,409) and sec10quant filings (228,243), seeds 4 and 5:

| top split | build time over hierarchical | search time over hierarchical at 95% |
|---|---|---|
| Main-direction cuts | .99 to 1.03 | 1.04 to 1.16 |
| Cuts from 2-means on k-means centres, one start | 1.09 to 1.13 | 1.02 to 1.28 |
| Random cuts | .93 to 1.05 | 1.74 to 2.10 |

- **Failed**: needed a build at least 10% faster and search within 5%, on both datasets and seeds. Better 2-means cuts plan more slowly, and in
  the reader's check they did not rescue it.
- On arXiv the build half was close to impossible: the first split is .22 s of a 1.9 s build, about 11%. On the filings it is about 20%.

## Two-level search, recall misses, and reading a bucket from one end

Each main test was cold-read and is corrected here; the move-or-copy check came out of a cold read and was not itself reviewed.
Hierarchical k-means groups throughout, one query at a time. arXiv has 627,409 points, sec10quant filings 228,243, Wikipedia 199,000.

**Does two-level search pay? Yes, by about 1.2 to 1.35x at 95% recall on arXiv and filings. Not on Wikipedia.** The query is compared with
"super-centres" (k-means over the group centres), then only with the centres under the nearest few. Rule: at least 1.2x at 95% recall on arXiv
and filings, seeds 6 and 7.

| data | 90% | 95% | 98% | 95%, no fitted curve | first version, 95% (superseded) |
|---|---|---|---|---|---|
| arXiv | 1.39x, 1.43x | 1.35x, 1.33x | 1.30x, 1.24x | 1.23x, 1.18x | 1.42x, 1.52x |
| Filings | 1.50x, 1.45x | 1.27x, 1.22x | 1.00x, 1.03x | 1.24x, 1.23x | 1.51x, 1.32x |
| Wikipedia (not judged) | 1.10x, 1.12x | 1.04x, 1.03x | .97x, .99x | 1.01x, 1.03x | 1.19x, 1.21x |

- **PASS as written, with a thin margin.** Read by straight lines between timed settings, one arXiv run is 1.18x. Only medians were saved, so there are
  no error bars, and the two seeds share their points and 1,000 queries: this is closer to two datasets measured twice than to four replications.
- **The first version overstated the gain.** Its baseline compared the query with centres one at a time in a loop; one BLAS matrix product is 2 to
  4 times faster. Both arms now use it. Points inside groups are still read by a loop in both; at groups of 256 and up BLAS may be a few percent faster,
  which would help one-level search slightly.
- The gain includes the smaller groups that two levels make affordable (about 64 points against about 128), not only the lookup. Smaller groups build more
  slowly: 4.0 s against 2.5 s on arXiv, 2.0 s against 1.5 s on filings. 64 was the smallest size offered.
- **Effect on earlier timings here:** the hash-code, bucket and skipping tests ranked centres with the same slow loop in both arms. Those methods save
  points, not centres, so the loop probably understated their gains. Not remeasured.

**What do missed true neighbours share?** Groups of about 64, two-level search at 95% recall, 5,000 queries on each of arXiv and filings.

- **They sit in sparse places, near an edge, and in hard queries.** Density alone predicts a miss with AUC .777 (filings) and .709 (arXiv), about as
  well as the gap to the second-nearest centre (.773, .725). The hardest 10% of queries hold 71% and 60% of misses; about 40% would be expected by chance.
- **dyf's tree adds nothing**: +.000 and +.002 AUC over the gap. The rule "dyf's signals add something" PASSED as written (+.040, +.042), but
  the name misleads: the gain is from density and group shape, which come from the k-means groups.
- How the query scores against the centres is the strongest signal (+.078, +.102 over the gap). As computed it needs every centre ranked.
- **About 20% of misses are points that were not in their nearest group**, against 6 to 7% of all true neighbours, because one repair round
  leaves k-means unfinished.

**Copy edge points into a second group, or move points to the right one? Move first.** "Copying pays" PASSED as written (26 to 29% of misses recovered against
14 to 17% from reading more groups, at equal points), but over half of that came from misplaced points. Comparisons needed, centres included:

| step | arXiv, 95% / 97% recall | filings, 95% / 97% recall |
|---|---|---|
| One exact k-means pass, against none | .93 / .93 | .93 / .95 |
| Then copying the 20% with the smallest gap, against not copying | .97 / .99 | .95 / .94 |
| Then copying them to a group chosen as in Google's SOAR | .94 / .95 | .92 / .91 |

- After three passes SOAR-style copying still saves 5 to 8%, for 20% more stored vectors. Counts, not time; timed later in "Storing bridge points in two groups".

**Can a bucket be read from the end facing the query? The pattern is real; no speedup has been shown.** Exploratory, no rule.

- Along a group's own main axis, 48 to 49% of true neighbours are in the first quarter from the query's end (25% by chance); with three axes, 73 to 76%.
- Reading the same fraction of every group loses to smaller groups. One budget per query across all groups reads fewer points at 95% recall than whole groups of
  about 64: main axis .58x (filings) and .72x (arXiv), best of three axes .54x and .58x, a three-number sketch per point .28x and .40x.
- **Those counts leave out comparing the query with the axes**, which costs more than it saves if done for every group. Done only for nearby groups, total
  products fall 4 to 11% on filings, and whole groups of about 128 need fewer still while every centre is ranked. A rough timing showed no meaningful gain.
- Untested, and the best chance for it: together with two-level search, or with vectors on disk, where fetching points is the cost.

## A reading budget for each query

Cold-read, corrected. Hard queries hold most of the misses, so: read the best few groups, look at the scores so far, and set how many more to read for this
query. The idea is known (learned early termination, Li et al. 2020). All arms use two-level search over the same groups of about 64 or 128 points. "Skip" is the
skipping described above; "without density" leaves out the two signals that use group spread. A formula fitted on 3,000 training queries sets the budget.
Two seeds, each with its own 2,000 timed queries, one thread.

- Rule "effort pays", at least 1.1x over the faster of a fixed budget and skipping at 95% recall, in every run and both ways of reading: **FAIL** (1.03x to 1.13x).
- Rule "density helps effort", at least 1.05x: **FAIL** (.93x to 1.02x).

Average speedup of per-query effort over each rival (range over two seeds and two readings):

| recall | data | over fixed budget | over skipping | over effort without density |
|---|---|---|---|---|
| 90% | arXiv | 1.06x (1.06 to 1.07) | 1.04x (1.02 to 1.06) | 1.01x (1.00 to 1.03) |
| 90% | Filings | 1.13x (1.10 to 1.15) | .96x (.94 to .98) | 1.01x (1.00 to 1.01) |
| 95% | arXiv | 1.13x (1.09 to 1.16) | 1.08x (1.03 to 1.12) | .98x (.93 to 1.02) |
| 95% | Filings | 1.27x (1.20 to 1.30) | 1.08x (1.04 to 1.13) | .99x (.98 to 1.00) |
| 98% | arXiv | 1.26x (1.19 to 1.32) | 1.21x (1.15 to 1.28) | 1.08x (1.02 to 1.19) |
| 98% | Filings | 1.42x (1.37 to 1.47) | 1.18x (1.04 to 1.36) | .98x (.95 to 1.00) |

- **It is better than skipping at 95% recall, but by about 8%, under the bar.** The rule was strict: an arm truly 1.1x faster would nearly always miss it in one of
  eight readings. The average is also under 1.1x, so the FAIL is fair.
- **The gain grows with recall.** At 98% it led in all eight readings, by about 1.2x. No rule was set for 98%, so that is a lead, not a result. At 90% there is none.
- **Density adds nothing at 90% or 95%.** The gain at 98% on arXiv is absent on filings. The 10th best similarity so far probably carries the same information.
- **Skipping still helps on top of two-level search**: 1.17x over a fixed budget on filings and 1.05x on arXiv, at 95%.
- **Single readings are noisy.** Seed 1 was run twice and one ratio moved from 1.22x to 1.07x, mostly because different settings were picked. Ranges are not error bars.
- The reader's intervals, from resampling queries, give 1.05x to 1.10x over the best rival at 95% for both sets together. They leave out setting choice, so are too narrow.
- Costs not in the timings: 3,000 training queries with exact neighbours. About 12% of filings test queries have a near-identical point in the index.
- Order: points read were counted first, on a third seed. After that and before any timing, skipping got more settings, and effort combined with skipping was
  dropped. That drop was weakly founded: no gain was seen at 90 and 95%, but its settings could not reach 98% on arXiv, so it is untested there.
- The boosted-tree rows in the saved counts are broken (they predicted up to 357,931 finds in a group; the most seen was 8) and say nothing about better models. The
  oracle row is the best stopping point in the centre ranking, not a floor for methods that pass over groups.
- Seed 1 was repeated because Spotlight re-indexing loaded the machine, decided before any time was seen. The repeats are what is shown; both versions FAIL. Seed 2
  ran just after that load, with light status checks alongside; methods took turns, so a bias is unlikely.

## Storing bridge points in two groups

Cold-read, corrected. Follows the counts in "Copy edge points into a second group". The 20% of points most torn between two groups are also stored in a second one:
the next nearest, or one where the point sits in a different direction from the centre (Google's SOAR). Two-level search, groups of about 64 or 128 points, three seeds
with their own 3,000 timed queries, one thread. Dropping a point read twice is included in the time. "Before" is hierarchical k-means with one repair round in this
benchmark's own search code, not dyf's shipped search.

At 95% recall. The range treats the three seeds as the sample; the script's own intervals are narrower because they hold builds and settings fixed.

| speedup | arXiv | Filings | rule |
|---|---|---|---|
| Extra k-means pass + different-direction copies, over before | 1.19x (1.10 to 1.27) | 1.21x (1.12 to 1.29) | at least 1.10x on average: **PASS** |
| Those copies, over the extra pass alone | 1.10x (1.02 to 1.18) | 1.13x (1.07 to 1.20) | at least 1.05x on average: **PASS** |
| Extra pass alone, over before | 1.08x (.94 to 1.25) | 1.06x (1.05 to 1.08) | none |
| Nearest-group copies, over the extra pass alone | 1.06x (.99 to 1.13) | 1.08x (1.06 to 1.11) | none |
| Different-direction over nearest-group copies | 1.04x (1.00 to 1.07) | 1.05x (1.00 to 1.10) | none |

- **Bridge points are useful as a placement signal.** This is a k-means result: dyf's tree is not involved, and the method is Google's.
- **The whole setup is the sturdier claim.** It holds under five ways of reading the curves and with any seed dropped. The copies' own gain on arXiv is thinner: 1.06x if only
  the settings with groups of about 64 are kept.
- **Part of the copies' gain is unfinished k-means.** About a fifth of the copied points were still nearer another centre. In the reader's rougher timings (good to about 4%),
  two more passes and no copies gave 1.04x to 1.07x on filings and nothing on arXiv; copies after three passes still added about 1.03x, 1.12x and 1.11x on filings.
- **At 98% recall** the setup is 1.22x faster on both (1.10 to 1.34 on arXiv, 1.06 to 1.40 on filings). No rule was set there. **90% on filings cannot be read**: one seed had no setting low enough.
- **Costs**: 20% more stored vectors. On one core, choosing the copies takes about 52 s on arXiv and 9 s on filings, against 4 s and 2 s to build the groups and 9 s and 2 s for
  the pass. No rule covered build time.
- **Leads from the reader, one filings seed each**: looking only at the 128 centres nearest a point's own takes 1.2 s instead of 8.7 s and keeps most of the gain (1.08x against
  1.10x); copying 10% keeps most of it (1.09x against 1.10x); groups of about 32 without copies are about 1.13x faster than groups of 64, and copies still help there.
- "Points read" in the script's output leaves out centres and is a poor cross-check. Earlier counts with centres predicted 1.06x and 1.09x from the copies.
- Limits: queries are held-out documents, not user queries. 12.6% of filings test queries have a near-identical point in the index. The design came from earlier tests on the same two datasets.

### A cheaper version: repair rounds, 10% copies, a quick chooser, smaller groups

Cold-read, corrected. Same setup with new seeds and queries. Every arm could use target sizes of 32, 64 or 128 (32 and 64 average about 22 and 45 points on filings; 64 averages 55
on arXiv). "Before" has one repair round. The recipe has three repair rounds instead of the exact pass, and copies 10% of points, chosen by looking at 128 centres. Settings were
picked by counted work, not by one timing, and up to 16 per arm were timed.

| at 95% recall | arXiv | Filings | rule |
|---|---|---|---|
| Recipe over before | 1.09x (1.03 to 1.16) | 1.08x (1.01 to 1.15) | at least 1.10x on both: **FAIL** |
| Its copies, over three repair rounds alone | 1.03x (1.02 to 1.04) | 1.04x (1.02 to 1.07) | at least 1.05x on both: **FAIL** |
| Build time against before, sizes 32 / 64 | 2.80x / 2.48x | 2.48x / 2.09x | at most 3x: **PASS** |
| Three repair rounds over one, no copies | 1.06x (1.01 to 1.12) | 1.03x (.95 to 1.12) | none |
| 20% copies over 10% | 1.02x (.97 to 1.07) | 1.00x (.95 to 1.05) | none |

- **Under the bar, but not nothing.** The recipe beat "before" and the no-copy arm in all six runs. Dropping any seed leaves both FAILs in place.
- **This does not overturn the test above.** Four things changed at once: the exact pass, the chooser, the share copied and the sizes on offer.
- **On filings the baseline got faster**, mostly from smaller groups (1.19x, against 1.07x for the best recipe). **On arXiv the recipe got slower** and group size does not explain
  it. Fewer copies, repair in place of the exact pass, the quick chooser and noise are all candidates; the split is unknown.
- **Smaller groups are the cheapest gain on filings** (about 1.15x from 64 to 32, one seed, the reader's timing) and are slower on arXiv. The best size depends on the data.
- **The quick chooser agrees less than first reported.** The smoke test's 98.6% used 20,000 points. On all of filings it picks the same second group for 87% of points.
- About a fifth of the copied points were still nearer another centre, so part of the copies' gain is again unfinished k-means.
- **Lead, one seed each, the reader's timing**: the exact pass with 10% copies and the quick chooser gave 1.15x on filings and 1.12x on arXiv. Its build would be about 2.6x and 4x.
- Counted work leaves out a cost per group opened, so on arXiv it sent about 40% of the timed settings to size 32, which is slower there. All arms were affected alike.

## Better starting centres for k-means

Cold-read, corrected. Every split starts from randomly picked points. Rivals: k-means++ (the plain version, one candidate per step), and the middles of regions made by dyf-style
cuts. Six builds per arm on arXiv and filings, all with about the same number of groups (nominal size 64). Search work at 95% recall is counted, not timed.

| start, k-means rounds | work, arXiv | work, filings | build time, arXiv / filings |
|---|---|---|---|
| random, 12 (today) | 1 | 1 | 1 |
| k-means++, 12 | .995 | .995 | 1.22x / 1.25x |
| dyf-style cuts, 12 | .979 (6/6 builds) | .939 (6/6) | 1.51x / 1.67x |
| random, 3 | 1.056 | 1.032 | .65x / .58x |
| dyf-style cuts, 3 | 1.020 | .952 | 1.17x / 1.31x |

- Rule "a better start pays", at least 3% less work on both: **FAIL**. Cuts pass on filings and miss on arXiv.
- Rule "a quicker build", 3 rounds with at most 1% more work in at most 85% of the time: **FAIL**.
- **Cuts had less work in all 12 builds, but on arXiv that mostly did not repeat.** On three fresh query sets the same cuts gave .997 there (.988 over all six sets, .975 to 1.001).
  Filings repeated (.945). Treating the three query sets as the sample, neither gain at 95% is certain (arXiv within .026 of its value, filings within .073).
- **The gain is mostly evenness.** Cut-based starts need slightly more groups for 95% recall, but each costs less to read: group sizes vary by .33 of their mean against .55 on filings,
  .23 against .38 on arXiv.
- **More cleanup is as good a use of the time** (the reader's runs, same seeds): random starts with two repair rounds do .970 on arXiv in 1.39x the time; with three, .946 on filings in 1.54x.
- **The cuts were slower than needed.** With 64 sampled points per cut instead of 1,024 the reader got similar gains for 1.08x to 1.10x the build time (a later check: about 1% worse on arXiv). That choice was made on a
  judged seed, so the next test uses fresh ones.
- The first smoke run gave cuts 21% fewer groups than random at the same nominal size. Targets were then set so that counts match, before any judged run.

### Even groups, for the same build time

Cold-read, corrected. Fresh query sets, six builds per arm, matched group counts, two repair rounds. Each number is an arm's counted search work at 95% recall over what random starts
reach in the same build time by doing more repair (1 is level, lower is better). Rule for each arm: at most .97 on average on both datasets, below 1 in at least 5 of 6 builds.

| arm | arXiv | filings | rule |
|---|---|---|---|
| quick dyf-style cuts as starts | 1.008 | .971 (6/6 builds) | **FAIL** |
| cuts into 8 regions, then random picks inside them | 1.011 | 1.014 | **FAIL** |
| random starts and a penalty for crowded groups | 1.026 | .981 | **FAIL** |
| cuts and penalty | 1.000 | .949 (6/6, .93 to .97) | **FAIL** |

- **On arXiv nothing beat more repair on random starts**, and more even groups did not help: sizes varied by .15 of their mean instead of .37, with no change in work.
- **On filings cuts and cuts plus penalty do help**, 3% to 5% for the same build time. Filings groups start out more uneven (.55). The gain is smaller at 98% recall.
- Rule "evenness is enough", penalty within .01 of cuts: **FAIL** (.018, .011), **but the penalty was faulty**. It overcorrects, so group sizes swing from round to round. With the
  correction damped, the reader's runs on the same seeds put it level with cuts on both datasets (.993 and 1.001 of their work). That needs fresh seeds. It still would not help arXiv.
- **Hash buckets rarely stay together.** Buckets of about 8 points sit wholly in one k-means group 1.5% of the time on arXiv and 22% on filings. A point and its 7 true nearest
  neighbours manage only 4.9% and 37%, so much of this is the data. Placing whole buckets of 8 raises the squared distance to centres by about 25%: too coarse for final
  placement. Speeding up early rounds that way is untested.
- The reader found that these are noisy at the .01 level: which super-centres are drawn moves one build by .4% (arXiv) and .85% (filings).

## Default changes tested

- Average cut at 3 bits: fail. Nothing got meaningfully worse, but no set gained the required .03.
- Average cut at 1 bit: search passed 8/8. Clustering failed on AG News (-.052) and SwDA (-.061), and builds took about
  4.3x longer.

## Limits

- **SwDA and ties:** 43% of its queries have more than ten items tied for the top ten. The original bridge scoring
  favoured key-based methods there. Rescored with equal budgets and ties counted as found, k-means plain is .954 and
  bridge .943; dyf plain is .876 and bridge .898. Other sets moved by .001 or less. No verdict changed. Settings were not retuned.
- **Broadening harness check:** failed as written on k-means groups (shuffled communities gained .010, limit .005). The
  shuffled signal still rewarded the query's own group. On the five sets checked afterwards, that bonus alone explains it on
  k-means groups. The .005 to .008 shuffled gain on dyf groups for CLINC150 and Banking77 is unexplained.
- Work is counted in vector products, not time, except in the timing table. Broadening scores every point, so it says nothing about search cost.
- At most 100,000 points for search (627,409 in the growing-sizes test), 50,000 for growth, 20,000 for broadening. Two or three seeds; one for dyf's own
  search and the default changes.
- The one-bit default script was edited after its search and clustering runs, to fix only its routing-work counter.
- Same-topic labels are a narrow stand-in for "related".
- Not compared: drift detection, deduplication, and picking a clustering resolution from a few labels.

## Sources

Scripts in this folder: `native_search_kmeans_comparison`, `native_search_average_cut_test`,
`group_stability_under_growth_test`, `bridge_sort_density_entropy_search_test`, `broadening_all_signals_test`,
`broadening_shuffle_check_followup`, `hash_codes_inside_kmeans_groups_test`,
`hash_codes_dyf_groups_and_timing_test`,
`kmeans_hash_buckets_expansion_and_posture_test`, `kmeans_group_skipping_centrality_posture_test`,
`group_skipping_vs_published_rivals_test`, `kmeans_and_hash_alternating_loop_test`,
`embed_arxiv_628k_minilm_for_scaling_test`, `hierarchical_kmeans_and_hash_scaling_test`, `scoreboard_cold_read_followups`, `one_bit_centred_default_test`,
`centred_cut_default_gate` (all `_2026_12_27.py`) and `nn_growth_2026_12/`. Results are in the matching `~/.cache/dyf_*` folders.
- `compiled_sampled_cuts_hash_first_build_test_2026_12_28.py` (results `~/.cache/dyf_compiled_sampled_cuts_2026_12_28/`)
- `batched_matrix_product_cuts_hash_first_build_test_2026_12_28.py` (results `~/.cache/dyf_batched_cuts_2026_12_28/`)
- `fast_directions_at_dyf_default_three_bits_test_2026_12_28.py` and two `fast_directions_three_bits_followups_*` scripts (results `~/.cache/dyf_fast_directions_three_bits_2026_12_28/`)
- `same_cuts_small_node_shortcut_test_2026_12_28.py` and three `small_node_pca_*_2026_12_28.py` scripts (results `~/.cache/dyf_small_node_pca_2026_12_28/`)
- The committed scripts were formatted after their runs, with no change to the code. The hashes saved before each run match the as-run
  versions listed in `as-run-script-hashes-before-formatting-2026-12-28.sha256`. Exception: `one_bit_centred_default_test` was patched after
  its search and clustering runs (routing-work counter only).
- `kmeans_informed_cuts_and_hash_split_kmeans_test_2026_12_28.py` and `two_means_cuts_confirmation_on_fresh_sets_2026_12_28.py` (results `~/.cache/dyf_kmeans_informed_cuts_2026_12_28/`)
- `two_level_search_over_hierarchical_groups_test_2026_12_28.py` (superseded baseline; results `~/.cache/dyf_two_level_search_2026_12_28/`) and
  `two_level_search_with_matrix_products_test_2026_12_28.py` (results `~/.cache/dyf_two_level_matrix_products_2026_12_28/`)
- `why_true_neighbours_are_missed_test_2026_12_28.py` (results `~/.cache/dyf_recall_misses_2026_12_28/`) and
  `move_points_or_copy_them_check_2026_12_28.py` (results `~/.cache/dyf_move_or_copy_points_2026_12_28/`)
- `search_bucket_from_the_query_end_probe_2026_12_28.py` and `one_cutoff_across_buckets_from_the_query_end_probe_2026_12_28.py`
  (results `~/.cache/dyf_bucket_from_query_end_2026_12_28/`)
- `read_more_groups_for_hard_queries_test_2026_12_28.py` (results `~/.cache/dyf_effort_per_query_2026_12_28/`)
- `copy_bridge_points_timing_test_2026_12_28.py` (results `~/.cache/dyf_copy_bridge_points_timing_2026_12_28/`, with the reader's script)
- `cheaper_bridge_copies_test_2026_12_28.py` (results `~/.cache/dyf_cheaper_bridge_copies_2026_12_28/`)
- `kmeans_starting_centres_test_2026_12_28.py` (results `~/.cache/dyf_kmeans_starting_centres_2026_12_28/`)
- `even_groups_for_the_same_build_time_test_2026_12_28.py` (results `~/.cache/dyf_even_groups_same_build_time_2026_12_28/`, with the reader's scripts)

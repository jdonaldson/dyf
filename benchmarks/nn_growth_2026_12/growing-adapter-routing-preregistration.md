# Do adapters routed by a growing dyf tree forget less when a domain returns?

Pre-registration, written 2026-12-26 before any adapter code was written or run. Exploratory; dyf's shipped code is
unchanged. Third attempt in this folder: cell counts (all of H1-H7 failed) and a kNN trust gate (lost to a lookup by
current token) both judged dyf on next-token detail, where cheap lookups win. This one judges it at passage level.

## Setup

- **Network**: SmolLM2-360M base, frozen. Cached final normed states (fp16) and the frozen output head.
- **Adapter**: low-rank residual on the final state, `h' = h + U (V^T h)`, rank 8, `U` zero at the start, so a new
  adapter changes nothing. Output `softmax(W_head h')`. Only the final layer is adapted (a limit, below).
- **Passage**: 128 tokens. A passage is routed by the mean state of the **previous** passage, so no routing decision
  sees the tokens it predicts.
- **Online protocol**: score a 512-token window with the adapters as they stand, then one Adam step per adapter on
  the window's tokens routed to it. Nothing is trained on a token before it is scored.
- **Streams**: development = the six cached streams of the first run (2 samples); test = the twelve fresh streams of
  the matched-memory rerun (4 independent samples), rotations of SEC / arXiv / Python, the fourth segment returning to
  the first domain with new documents.

## Arms

| arm | adapters | routing | growth |
|---|---|---|---|
| `shared_small` | 1, rank 8 | none | none |
| `shared_matched` | 1, rank 128 (same parameters as 16 x rank 8) | none | none |
| `shared_replay` (**incumbent**) | 1, rank 128 | none | each step also replays one stored past window (reservoir of 64 windows) |
| `kmeans_fixed` | 16 | nearest of 16 k-means centres fitted on warm-up passages | none |
| `dyf_fixed` | about 16 | frozen dyf tree on warm-up passages | none |
| `kmeans_grow` | 4 growing to 16 | nearest centroid; split by 2-means | yes |
| `dyf_grow` (**candidate**) | 4 growing to 16 | dyf tree; split by dyf's one-bit PCA sign test | yes |
| `domain_oracle` | 3 | true domain label (ceiling for routing, not deployable) | none |
| `dyf_grow_shuffled` | as candidate | passages assigned to leaves at random, same leaf sizes (null) | yes |

Growth: on the shared schedule (12 splits spread evenly over the stream), split the leaf with the largest summed
loss since its last split, using up to 64 kept passage means; both children start as copies of the parent adapter.
At most one split per window.

## Outcomes

- **Primary**: mean loss over the first 20k tokens of the returning segment (where forgetting shows).
- **Secondary**: mean loss over the whole stream.
- Reference only: the earlier exact-kNN gain on the same development streams (+.078 nats).

Adam learning rate from {1e-4, 3e-4, 1e-3}, chosen per arm on development whole-stream loss, frozen in
`growing-adapter-frozen-settings.json` before any test stream is scored. Intervals: bootstrap over 10-window text
blocks, resampled jointly across rotations that share them.

## Decisions fixed now (test streams only)

| # | question | passes if |
|---|---|---|
| A1 **stop rule** | does dyf routing forget less than the standard fixes? | `dyf_grow` beats `shared_matched` **and** `shared_replay` on the primary outcome by >= .010 nats, 95% CI above 0, 4/4 samples, and is no worse on the whole stream by more than .002 |
| A2 | is it dyf, or any routing that grows? | `dyf_grow` beats `kmeans_grow` on the primary outcome by >= .003, CI above 0 |
| A3 | does growth help? | `dyf_grow` beats `dyf_fixed` on the primary outcome by >= .003, CI above 0 |
| A4 | how much of the oracle's routing benefit does it reach? | descriptive: (`shared_matched` - `dyf_grow`) / (`shared_matched` - `domain_oracle`) on the primary outcome |

If A1 fails, adapter routing by a growing dyf tree is closed in this form. The shuffled null must not pass A1's bar
against `shared_matched`; if it does, the result is about splitting parameters, not about routing, and A1 is void.

**Expectations, stated in advance**: `domain_oracle` forgets least. Replay is a strong incumbent, and A1 fails more
likely than not. A2 is close to a tie, as every earlier dyf-vs-k-means comparison in this folder was.

## Known limits

- Final layer only. A pass says nothing about adapters inside the network; a fail does not rule them out.
- Three very different domains with abrupt switches. Routing is easiest here; slow drift would be harder.
- One Adam step per window. A different update budget could change the ranking.
- Warm-up passages are few (548), so the starting trees and k-means centres are coarse.

## Deviations

(none yet)

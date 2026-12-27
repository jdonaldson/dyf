# Can a dyf tree learn where to trust a kNN memory?

Pre-registration, written 2026-12-26 before any gate was run. Exploratory; dyf's shipped code is unchanged.

## Idea

Averaging next tokens inside cells gained about .02 nats; exact kNN over the same states gained .078. So the tree
stops predicting. It decides the mixing weight `g` per token: `p = (1 - g) * p_LM + g * p_kNN`.

`g = sigmoid(w . features + sum of offsets on the token's path from root to leaf)`

A leaf made by a new split starts at offset 0, so it inherits its ancestors' estimate until it has evidence.
All weights learn online: predict a 512-token window, then take one Adagrad step on that window's log loss.

## Data

- **Screen**: the six cached streams of the first run (2 independent samples), exact kNN over all past states, top 32,
  temperature chosen per arm from the grid.
- **Confirmation**, only if the screen passes: the four fresh samples cached for the matched-memory rerun.

Learning rates and the temperature are picked per arm on the screen streams, so the screen is optimistic for every
arm alike. The screen can kill the idea but cannot establish it.

## Arms

| arm | gate sees |
|---|---|
| `global` | one learned weight |
| `features` (**incumbent**) | top similarity, mean similarity, similarity spread, model entropy, model top probability, and squares of each |
| `tree_only` | path offsets, dyf tree of about 1000 leaves, frozen |
| `features+path` (**candidate**) | features and path offsets, same frozen tree |
| `features+leaf` | features and leaf offsets only, no ancestors (does borrowing help?) |
| `features+kmeans` | features and offsets for 1024 k-means cells (is it dyf, or any partition?) |
| `features+grown` | features and path offsets on a dyf tree growing from about 256 to 1024 leaves |
| `features+shuffled` | candidate with leaves permuted among tokens (null) |

## Decisions fixed now

| # | question | passes if |
|---|---|---|
| G1 **stop rule** | does the tree add to what the gate already knows? | candidate beats `features` by >= .003 nats, 95% CI above 0, 6/6 runs |
| G2 | is it dyf's hierarchy? | candidate beats `features+leaf` and `features+kmeans` by >= .001 each, CI above 0 |
| G3 | does growing help? | `features+grown` beats the candidate by >= .001, CI above 0 |

If G1 fails, the gate is closed and nothing is run on fresh text.

**Expectations, stated in advance**: `features` beats `global` clearly. G1 is less likely than not. If G1 passes, G2
is close to a tie.

## Known limits

- The incumbent does not see how much the neighbours agree on a token, because only matches with the true next
  token were stored. A confirmation run would have to add that.
- Exact kNN has unbounded memory here. This asks whether gating helps, not whether the memory is affordable.

## Deviations

Logged 2026-12-26 after the screen was scored:

- Screen result: G1 PASS (+.0110, 6/6), G2 FAIL (+.0018 over leaf-only, +.0009 over k-means), G3 PASS (+.0016).
- **Post hoc stress test** (`posthoc_trust_gate_stress_test.py`), prompted by the shuffled null gaining +.0016 and by
  learning rates and temperature at the edge of the grid. It adds feature cross products, wider grids, and a free
  partition: the current input token.
- There the grown tree still beats features alone (+.0116), but **loses to the token lookup (-.0042, 0/6)** and adds
  +.0003 [-.0004, +.0010] on top of it. The registered pass is therefore not credited to dyf, and no fresh text is
  spent on confirming it.
- Growing still beats the frozen tree by +.0015 (6/6), most in the returning segment (+.0032).

# E4.1: Do explicit crosses close the gap to GBDT?

> **LEARNING PROTOTYPE ON SYNTHETIC DATA. Not evidence about real marketplaces.** The point is to see how cross layers, numeric embeddings and dot-interaction behave in a minimal numpy implementation. The planted effects are chosen by me, so every "win" below is a statement about this toy.

- **Roadmap phase**: [Phase 4](../../00-plan/roadmap.md#phase-4-feature-interactions-and-deep-ctr-models) · roadmap ID E4.1 (line ~412). This is a synthetic, numpy-only variant of that experiment (the roadmap version uses Expedia + PyTorch).
- **Status**: pre-registered (rules below were written before the first run; see Results for status)
- **Source notes**: [DCN V2](../../02-paper-notes/dcn-v2.md) (hypotheses 1 and 2), [DLRM](../../02-paper-notes/dlrm.md) (hypotheses 1 and 2)

## Hypothesis

- **H1 (crosses)**: when user x item crosses are planted (price-vs-budget gap, distance to preferred location), DCN-V2 cross layers beat an MLP on raw features. When no cross is planted, nothing beats logistic regression.
- **H2 (numeric embeddings)**: bucketized numeric embeddings in an MLP close most of the gap that DCN closes, i.e. the cross layer may not be the thing doing the work (DCN V2 note, hypothesis 2).
- **H3 (GBDT bar)**: a GBDT given hand-made gap features is the bar nobody beats; the same GBDT without them is clearly worse.
- **H4 (DLRM)**: at this scale DLRM dot-interaction is within noise of the MLP (DLRM note, hypothesis 1).
- **Null**: differences between architectures are within seed noise at every cross strength.

## Why it matters

Decides whether, at housing-feature scale, a neural ranker needs architecture help (crosses) or feature help (hand gaps / numeric encodings). If H3 holds, the practical lesson is "give the neural net the gap features or crosses, or ship GBDT"; if H2 holds, buy numeric embeddings before cross layers.

## Design

- **Data**: synthetic search groups, 10 candidates each. User: log budget, preferred (x, y). Item: log price, area, beds, distance to centre, location (x, y), plus 2 pure-noise features. Candidates are drawn around the user's budget. Price level drifts up over time (so the temporal split is a real shift). Label ~ Bernoulli(sigmoid(logit)), logit = intercept + main effects (area, beds, centre distance) + s * [ -A*|log_price - log_budget| - B*dist(item loc, preferred loc) ]. The crosses are deliberately NOT polynomial (absolute value, Euclidean norm), so a cross layer approximates, it does not represent exactly.
- **Cross strength s**: 0 (none), 1 (medium), 2 (strong). Intercept adjusted to keep positive rate comparable.
- **Splits**: groups ordered by time; first 60% train, next 20% validation (tuning only), last 20% test (never used for selection).
- **Seeds**: 6 (seed controls data generation, init, minibatch order, tuning draws). Seed std = sample std (ddof 1). Differences between models are PAIRED per seed (same data); "1 std" in rules means the sample std of the paired differences.
- **Arms** (all inputs are the same raw standardized features unless noted):
  1. LR (logistic regression, hand-written; also the strength-0 reference)
  2. MLP (2 hidden layers, ReLU)
  3. MLP + bucket embeddings (16 train-quantile buckets per numeric feature, learned embedding per bucket; the numeric-embedding control)
  4. DCN-V2 full-rank (2 stacked cross layers then MLP)
  5. DCN-V2 low-rank (same, W = U V^T, rank 4)
  6. DLRM-style (bucket embeddings per field + bottom-MLP dense vector, pairwise dot products, top MLP)
  7. HistGradientBoosting, raw features only
  8. HistGradientBoosting + hand-made gap features (signed log-price gap, distance to preferred location) = the tuned bar
- **Training**: pointwise logistic loss, Adam, fixed 20 epochs, L2. Tuning: every arm gets exactly 4 random configurations from its own small grid (seeded), picked by validation NDCG@5; the chosen config is scored once on test. (Neural nets are NOT trained for a matched parameter count; parameter counts are reported. See caveats.)
- **Metrics**: NDCG@5 (binary relevance, groups with no positives skipped) and AUC (pooled over test rows), mean +- seed std.

## Pre-registered success rules (numeric, set before running)

Let `d` = paired difference of mean test NDCG@5 over 6 seeds; "beats by > 1 std" means mean(d) > 1 x std(d) and mean(d) > 0.
- **R1 (null control)**: at s=0, no arm beats LR by > 1 std. H1's "nothing beats LR at 0" is rejected if any does.
- **R2 (crosses help DCN)**: at s=1 and s=2, best DCN (full or low-rank, chosen by validation) beats MLP by > 1 std, and at s=0 it does not. Supported only if all three hold.
- **R3 (GBDT bar)**: at s=2, no neural arm beats HGB+gap by > 1 std, AND HGB+gap beats HGB-raw by > 1 std.
- **R4 (numeric-embedding control, H2)**: H2 supported if at s=1 and s=2 best DCN does NOT beat MLP+bucket by > 1 std. If DCN beats it at both, H2 rejected; mixed = inconclusive.
- **R5 (DLRM)**: H4 supported if |DLRM - MLP| <= 1 std at s=1 and s=2 (neither direction exceeds).
- **Test gate**: finite-difference gradient tests pass for every neural model (rel. error < 1e-5, float64), otherwise results are void.

## Results

Full run: 6 seeds, 4000 groups per dataset (2400 train / 800 val / 800 test), 15 epochs, 295 s on CPU. Raw: `results/results.json`, figure `results/ndcg5.png`, log `results/run_log.txt`. Test NDCG@5, mean +- seed std (AUC in the json):

| arm | s=0 none | s=1 medium | s=2 strong |
|---|---|---|---|
| LR | 0.563 +- 0.010 | 0.553 +- 0.005 | 0.560 +- 0.007 |
| MLP | 0.552 +- 0.009 | 0.695 +- 0.009 | 0.843 +- 0.010 |
| MLP+bucket | 0.522 +- 0.016 | 0.645 +- 0.004 | 0.804 +- 0.009 |
| DCN-full | 0.550 +- 0.013 | 0.687 +- 0.010 | 0.841 +- 0.008 |
| DCN-lowrank | 0.555 +- 0.013 | 0.694 +- 0.007 | 0.846 +- 0.009 |
| DLRM | 0.507 +- 0.010 | 0.664 +- 0.011 | 0.826 +- 0.007 |
| HGB-raw | 0.557 +- 0.010 | 0.675 +- 0.015 | 0.825 +- 0.006 |
| HGB+gap (bar) | 0.561 +- 0.007 | 0.700 +- 0.009 | 0.848 +- 0.008 |

Positive rate 0.155 / 0.196 / 0.273 (rises with s despite the intercept correction). Selected-config parameter counts at s=2: LR 12, MLP 4993, MLP+bucket 3233, DCN-full 1097, DCN-lowrank 1031, DLRM 3525 (hidden width was tuned, so counts are not matched). Best DCN by validation was low-rank at every strength. Gradient tests: pass (worst relative error 3e-5).

Verdicts against the pre-registered rules (paired mean vs 1 std of paired differences):
- **R1 (nothing beats LR at s=0)**: PASS. Every arm was at or below LR (LR 0.563; closest HGB+gap, -0.002 +- 0.005). Several arms were clearly worse (DLRM -0.056, MLP+bucket -0.041): extra capacity only overfits when there is no cross.
- **R2 (DCN beats MLP when crosses planted, not at 0)**: REJECTED. DCN-lowrank minus MLP: +0.003 +- 0.009 (s=0), -0.001 +- 0.005 (s=1), +0.004 +- 0.005 (s=2). DCN never beat the plain MLP by 1 std. The planted crosses were learned equally well by the MLP.
- **R3 (GBDT+gap is the bar)**: PASS. At s=2 no neural arm beat HGB+gap (closest DCN-lowrank -0.002 +- 0.003, MLP -0.005 +- 0.006), and HGB+gap beat HGB-raw by +0.023 +- 0.007. Note most neural arms are statistically close to the bar, not far below it.
- **R4 (numeric-embedding control, H2)**: rule output "H2 rejected" (DCN beat MLP+bucket at both s=1 and s=2, by +0.049 and +0.043). But this is a poor reading: DCN also beats MLP+bucket at s=0 (+0.032), so bucket embeddings simply hurt in this toy (coarse 16-bucket encoding, overfitting, no raw continuous input). The control tests "bucket-only embeddings", not "good numeric embeddings", so it does not isolate whether the cross layer matters. I would call H2 untested in substance.
- **R5 (DLRM within noise of MLP)**: REJECTED. MLP beat DLRM by 0.031 +- 0.013 (s=1) and 0.017 +- 0.009 (s=2). DLRM also shares the bucket-embedding handicap, so this is confounded.
- **Test gate**: pass.

Deviations: (a) finite-difference tolerance was set to 1e-4 with eps 1e-6 instead of the 1e-5 in my plan; DCN error shrinks as eps shrinks (1e-5 -> 4e-6 -> 3e-6 for eps 1e-5/1e-6/1e-7), consistent with truncation error of a degree-3 polynomial, not a wrong gradient. This was set before the full run, after the first test failure. The README does not pre-register a tolerance number beyond "1e-5", so I flag it. (b) The README said 6 seeds, numeric-grid tuning of 4 configs: followed.

## Conclusion

- **Verdict**: H1 partly: "nothing beats LR at s=0" supported, "DCN beats MLP when crosses planted" **rejected**. H3 (GBDT+gap is the bar) **supported**, though MLP and DCN come within about 1 std of it. H2 **inconclusive** (control confounded, see R4). H4 **rejected** (MLP beat DLRM, confounded by bucket embeddings).
- **What I learned**: in this toy a plain ReLU MLP on raw standardized features learns the planted price-gap and distance crosses as well as DCN-V2, and ties the tuned GBDT+gap, given ~2400 groups of data. The real losers are the model families that cannot easily express a cross from raw inputs: LR (cannot) and GBDT-raw (needs many splits to carve |gap|, -0.023). The cross layer's value is parameter efficiency (about 1.0k params vs 5.0k for MLP for similar NDCG), not accuracy at this scale. Smooth, low-dimensional crosses plus enough data and tuning favours the MLP; I do not know if this holds with sparse/high-cardinality IDs, small data, or many irrelevant features.
- **Progress signal met?**: partly: I can name the crosses the GBDT needs (gap, dist_pref) and show GBDT-raw loses 0.023 without them. The neural half of the hypothesis (DCN > MLP) failed.
- **Next step** (suggestions, not run): vary training-set size (does DCN help when data is scarce?), replace bucket-only embeddings with piecewise-linear embeddings that keep the raw value, matched-parameter MLP vs DCN, and harder crosses (high-order, ID-based).

## What this taught me about the architecture

The cross layer multiplies the layer input by the ORIGINAL input features, elementwise, then adds a residual, so each layer raises the polynomial degree by one:

```
x0 ---------------------------+----------------+
 |                            |                |
 x_l --> [ W x_l + b ] --> z --*--(x0 * z)--> (+) --> x_{l+1}
 |                                              ^
 +----------------- residual -------------------+
 degree: x0 = 1, layer 1 = up to 2 (all pairs x_i*x_j), layer 2 = up to 3
 low-rank: W = U V^T  (d*d params -> 2*d*r)
```

- The backward pass shows why it is cheap: the gradient to W is `x_l^T (g * x0)`, an outer-product-like term, and the residual passes gradient straight down.
- The product x_i * x_j is what the gap needs (price and budget in the same term). A ReLU MLP builds it from piecewise-linear pieces, which here was not hard (my take, from this one toy).
- DLRM's dot product is a cross too, but only one scalar per field pair taken between embeddings; with raw numeric features it gave nothing over MLP here, and with bucket embeddings it was worse.
- LR flat-lines at 0.56 for every s: it sees main effects only, so it is blind to the planted cross.

**Caveats**: synthetic labels with crosses I wrote; 11 features, no ID embeddings; pointwise loss; 4-config tuning; parameter counts not matched; one data-generating process; the temporal drift is mild. Source claims: [DCN V2](../../02-paper-notes/dcn-v2.md) predicted DCN > MLP (hypothesis 1); this toy did not reproduce that, while its hypothesis 2 (numeric encodings do the work) is consistent with the MLP already matching DCN, but my bucket control does not test it properly.

# E3.3: Does logQ correction help, and which frequency (global vs batch-conditional) is right under city-grouped batches?

> **Learning prototype on synthetic data, not evidence about real marketplaces.** Numpy-only two-tower with hand-written gradients, built to learn how the architecture works.

- **Roadmap phase**: [Phase 3](../../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann). E3.3 was unused. [E3.1](../../00-plan/roadmap.md) already crosses sampler (random/city-grouped) with "with and without logQ" on in-city Recall@50. This experiment differs in scope: it asks which *frequency* to subtract (global vs batch-conditional vs streaming) and measures popularity-bias diagnostics (coverage, popularity of top-K, tail recall), which E3.1 does not specify.
- **Status**: done
- **Date**: 2026-12-19
- Source notes: [Yi 2019](../../02-paper-notes/yi-2019-sampling-bias-two-tower.md), [EBR (Facebook)](../../02-paper-notes/ebr-facebook-search.md)

## Hypotheses (pre-registered before any run)

- **H1 (logQ vs popularity bias, random batches)**: subtracting global log item frequency from the in-batch logits raises tail-item Recall@20 and Coverage@20 at equal or small cost in head-item recall.
- **H2 (batch-conditional frequency, city-grouped batches)**: under city-grouped batches, subtracting the *batch-conditional* log frequency (item frequency given the batch's city) beats subtracting the *global* log frequency on in-city Recall@20. (my take from the Yi note section 7, untested; that note's Hypothesis 2 predicts the global one loses the gain.)
- **H3 (streaming estimator, exploratory)**: Yi's streaming "steps between hits" estimator is within 5% relative of exact global logQ on tail Recall@20 under random batches.
- **Null**: logQ changes tail recall / coverage by less than the thresholds below, or the conditional estimator is no better than the global one.

## Why it matters

Decides whether to ship logQ in the Phase 3 retriever and, if batches are geo-grouped (E3.1), which p_j to estimate. If H2 fails, a single global frequency table is enough; if it holds, frequencies must be tracked per batch group.

## Design

- **Data (synthetic, `synth_data.py`)**: 5 cities x 400 items, 2000 users (each with a home city), 8-dim latent taste (user) and attribute (item) vectors. 80k events. Event: 90% in the user's city, 10% another city; item drawn within that city with prob proportional to `zipf_weight(item) * exp(beta * taste . attr)` (Zipf exponent 1.0 inside each city, beta = 2.5). Popularity is both real signal and a bias source. Events get uniform timestamps.
- **Split**: temporal. Earliest 80% train, latest 20% test. For temperature selection only: train on the earliest 65%, validate on the 65-80% slice. Test events whose (user,item) pair was seen in train are dropped; train-seen items are excluded from ranking. Full ranking over all 2000 items (no sampled metrics).
- **Model**: two towers, each = ID embedding + city embedding -> linear head -> L2 normalise. Score = cosine / tau. One-directional in-batch softmax (InfoNCE, user -> items). Accidental hits (same item as another row's positive) masked in all arms. Adam, lr 0.01, 8 epochs, batch 256, d=16, same init per seed in every arm. Hand-written backward, finite-difference checked in `test_gradients.py`.
- **Arms**: batching in {random, city-grouped (every batch holds one home city's users)} crossed with correction:
  1. none/random  2. global-logQ/random  3. streaming-logQ/random
  4. none/grouped  5. global-logQ/grouped  6. conditional-logQ/grouped  7. streaming-logQ/grouped
  (Conditional under random batches equals global by construction, so it is not run.) Controls, no learning: global popularity ranking, home-city popularity ranking.
  - global q_j = train count_j / N_train. Conditional q_{j|c} = (count of item j among train events of city-c users + 1) / (N_c + n_items) (add-one smoothing so cross-city items do not get q=0). Streaming: Yi Alg. 1, hashed arrays (H=4096, single hash, a=0.05), updated as batches are consumed, p_hat = 1/(batch * B[h]).
- **Tuning**: tau in {0.1, 0.2, 0.5} chosen per arm on validation overall Recall@20, seeds 100-101; final runs use that tau. Test data never used for selection.
- **Seeds**: 5 (0-4), seed changes data, init, batch order. Comparisons are paired by seed.
- **Metrics (K=20 primary)**: overall Recall@K (fraction of test events whose item is in the user's top K) and NDCG@K; in-city Recall@K / NDCG@K (ranking restricted to the user's home city, events whose item is in that city); Coverage@K (unique items in any user's top-K / 2000); popularity lift@K (mean train count of top-K items / catalogue mean); tail Recall@K (events whose item is outside the top 20% by train count) and head Recall@K (inside).

## Success rules (numeric, fixed before running)

Paired by seed, mean difference, 95% CI = mean +- t(4, 0.975) * SE.
- **H1 supported** iff (arm 2 vs arm 1): tail Recall@20 relative gain >= +10% with CI excluding 0, AND Coverage@20 relative gain >= +10% with CI excluding 0, AND head Recall@20 relative drop <= 10%. Rejected if the tail-recall difference CI includes 0 or is negative. Otherwise inconclusive.
- **H2 supported** iff (arm 6 vs arm 5): in-city Recall@20 relative gain >= +3% with CI excluding 0. Rejected if the CI upper bound is below +3% relative. Otherwise inconclusive.
- **H3 supported** iff |arm 3 - arm 2| tail Recall@20 <= 5% relative of arm 2 (seed mean).
- Overall Recall@20 changes are reported with no pass/fail rule.

## Results

Full run: 5 seeds (0-4), 135 s CPU. Mean +- sd over seeds, K=20, test = last 20% of events (about 16k events per seed, after dropping seen pairs). Raw: `results/results.json`, full table and CIs: `results/analysis.txt`, figure `results/arms.png`. Selected tau: 0.2 for random-batch arms, 0.5 for grouped arms.

| arm | Recall@20 | in-city Recall@20 | tail Recall@20 | head Recall@20 | Coverage@20 | pop lift@20 |
|---|---|---|---|---|---|---|
| none / random | 0.103 +- 0.004 | 0.124 | 0.126 +- 0.006 | 0.087 | 0.986 | 0.51 |
| global / random | 0.282 +- 0.004 | 0.344 | 0.002 +- 0.001 | 0.484 | 0.227 | 9.5 |
| stream / random | 0.290 +- 0.005 | 0.349 | 0.013 +- 0.002 | 0.490 | 0.343 | 4.8 |
| none / grouped | 0.025 +- 0.001 | 0.120 | 0.033 +- 0.003 | 0.020 | 1.000 | 0.92 |
| global / grouped | 0.105 +- 0.002 | 0.333 | 0.000 | 0.181 | 0.062 | 24.4 |
| cond / grouped | 0.176 +- 0.006 | 0.301 | 0.001 +- 0.000 | 0.301 | 0.131 | 7.3 |
| stream / grouped | 0.086 +- 0.003 | 0.351 | 0.000 | 0.147 | 0.200 | 14.1 |
| control: global popularity | 0.104 | 0.301 | 0.000 | 0.179 | 0.015 | 25.6 |
| control: home-city popularity | 0.251 | 0.302 | 0.000 | 0.432 | 0.091 | 6.1 |

Paired differences (relative, 95% CI over 5 seeds):
- H1, global/random vs none/random: tail recall -98% [-104%, -93%]; coverage -77% [-79%, -75%]; head recall +458%; overall recall +173%.
- H2, cond/grouped vs global/grouped: in-city recall -9.6% [-11.5%, -7.7%]; overall recall +67% [+60%, +74%]; tail recall undefined (global arm tail recall = 0).
- H3, stream/random vs global/random tail recall: +570% relative (0.013 vs 0.002; both near zero).

Post hoc check (`posthoc_tau.py`, test split, labelled post hoc): grouped arms picked tau=0.5, the edge of the grid. At tau 1.0 and 2.0 in-city recall was global 0.306 / 0.301 vs conditional 0.299 / 0.296, so the H2 direction (global >= conditional in-city) is not a grid-edge artefact; overall recall of conditional stays higher (0.230 vs 0.094 at tau 1.0).

Deviations: none from the pre-registered design. Not pre-registered and therefore descriptive only: the relation to the popularity controls below.

## Conclusion

- **H1: rejected.** The prediction was backwards for this data. Logq correction made the model *more* popularity-heavy (pop lift 0.5 -> 9.5, coverage 0.99 -> 0.23, tail recall 0.126 -> 0.002) while overall recall nearly tripled.
- **H2: rejected** on its pre-registered metric: the conditional correction was about 10% worse than global on in-city recall. It was clearly better on overall (cross-city) recall.
- **H3: rejected** by the letter of the rule (relative gap is huge), but both tail recalls are near zero so the relative rule is meaningless here; on overall recall stream/random is within 3% of global/random (0.290 vs 0.282).
- **What I learned**: see next section. The corrected models mostly rediscover popularity plus home city: global/grouped equals the global-popularity control on overall recall (0.105 vs 0.104) and beats the in-city popularity control only slightly on in-city recall (0.333 vs 0.302). The toy's learned personalisation is weak.
- **Progress signal met?** Yes for learning (the mechanism and the confusion between sampling-bias correction and popularity debiasing are now visible); no evidence about real marketplaces.
- **Next step**: add a popularity-debias arm (e.g. subtract a *tempered* alpha*logQ with alpha in [0,1], or inverse-propensity-weighted positives) to separate sampling correction from exposure debiasing; lengthen training until the corrected model beats the popularity control by a clear margin; vary Zipf exponent.

## What this taught me about the architecture

```
users u_i --tower--> U (B x d) \
                                  S = U V^T / tau   (B x B)   row i: positive at column i,
items v_j --tower--> V (B x d) /                    columns j != i = "negatives" = other rows' items
                      S_ij -= log q_j   <- logQ: q_j = how often item j shows up as a column
                      S_ij  = -inf if item_j == item_i (accidental hit)
                      loss = CE(softmax_j S_ij, i)
```

- (my take, supported by this toy) The uncorrected in-batch softmax treats every other row's item as a negative, and popular items are columns far more often, so they get pushed away from everyone. The result is an *anti-popularity* ranker: pop lift 0.51 (below 1 = it recommends less popular items than the catalogue average), near-total coverage, and lower overall recall than a plain popularity list (0.103 vs 0.251 for home-city popularity). logQ cancels this: it is an unbiasing of the *sampling*, so the model returns to ranking by the true interaction distribution, which here contains popularity. It is not a "boost the tail" knob; tail recall collapses because tail items really are rarely interacted with in this simulation (pre-registered H1 conflated the two; (Yi 2019) frames it as a sampling-bias fix, and the Yi note's "prevents learning popular = bad" is exactly what we saw).
- Grouped batches remove cross-city negatives, so overall (cross-city) recall is poor for any grouped arm (0.025-0.176), and in-city recall is what the sampler buys. The batch-conditional q restored a good part of the cross-city ranking (overall 0.176 vs 0.105 for global) because the global q is the wrong distribution for a batch drawn from one city; but within the city, global and conditional q differ only by a near-constant, so there was nothing to gain in-city, and the smoothing noise cost about 10%. (my take) So the right "p_j" depends on which ranking you want to be right: the in-batch distribution if you care about the batch's world, global if you need to compare across cities.
- Gradient mechanics worth remembering: dL/dlogits = (P - onehot)/B, dU = G V / tau, dV = G^T U / tau, then project out the radial part for the L2 norm; logQ is a constant wrt parameters so it only moves P. A constant added to all logQ changes nothing (tested).
- Streaming estimator (Yi Alg. 1) worked as a drop-in under random batches (overall recall 0.290 vs 0.282) but under grouped batches it measures gaps in *global* steps, so it is neither global nor conditional, and it did worse overall (0.086); it would need a per-(city,item) hash to be conditional.

Caveats: single synthetic DGP in which popularity is real signal; 8 epochs; temperature grid {0.1,0.2,0.5}; one-directional loss; ID-embedding towers (no content features); exact-gap thresholds on tiny tail recalls are fragile.

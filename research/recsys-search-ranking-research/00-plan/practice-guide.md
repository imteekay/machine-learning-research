# RecSys & Search Ranking Practice Guide

The [roadmap](./roadmap.md) says what to learn and the [study guide](./study-guide.md) says where. This guide says **how to practice each phase so it stays in memory**, and how to check that it did. The method is in [Practicing Research](../../craft-of-research/practicing-research.md); the reasons are in [Effective Learning](../../learning/effective-learning.md). Read those once.

The track has 13 phases, so each phase here is short: a few recall questions, drills, an exit test and one learning experiment.

## Table of Contents

- [How to use this guide](#how-to-use-this-guide)
- [More strategies from the wider literature](#more-strategies-from-the-wider-literature)
- [Your first week](#your-first-week)
- [Phase 0: Metrics and evaluation harness](#phase-0-foundations-metrics-and-evaluation-harness)
- [Phase 1: Collaborative filtering](#phase-1-collaborative-filtering-and-matrix-factorization)
- [Phase 2: Learning to rank](#phase-2-learning-to-rank-and-gbdt-rankers)
- [Phase 3: Two-tower retrieval](#phase-3-two-tower-retrieval-contrastive-learning-and-ann)
- [Phase 4: Feature interactions](#phase-4-feature-interactions-and-deep-ctr-models)
- [Phase 5: Sequential recommendation](#phase-5-sequential-and-session-based-recommendation)
- [Phase 6: Multimodal](#phase-6-multimodal-and-content-representations)
- [Phase 7: Multi-task ranking](#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking)
- [Phase 8: Re-ranking and policy](#phase-8-re-ranking-policy-and-marketplace-objectives)
- [Phase 9: Evaluation science](#phase-9-evaluation-science-and-marketplace-experiments)
- [Phase 10: Production](#phase-10-production-recommender-systems)
- [Phase 11: Exploration and bandits](#phase-11-exploration-bandits-and-reinforcement-learning)
- [Phase 12: Generative recommendation](#phase-12-frontier-generative-and-llm-based-recommendation)
- [Track progress](#track-progress)

## How to use this guide

Per phase:

1. **Recall questions**: answer on paper first, then open the answer. Queue the ones you miss.
2. **Drills**: from a blank file, at most one peek. The check column says how to know it is right.
3. **Exit test**: the roadmap's exit checks with a pass rule.
4. **Learning experiment**: tests your practice, not the recommender.

Many roadmap experiments here already have a toy implementation ([LEARNINGS](../04-experiments/LEARNINGS.md)). Those results come from **simulators I wrote**, so treat them as evidence about mechanisms, not about real logs. Where an answer below cites one, it says so.

## More strategies from the wider literature

These come from [Memory Systems and Card Craft](../../learning/memory-systems-and-card-craft.md). Most of that evidence is practitioner experience, so treat the numbers as starting points and check them against your own delayed recall.

1. **Cards per phase.** Each phase below ends its drills with *card seeds*. Add the ones you can answer, rewrite them in your own words, and use the [card checklist](../../craft-of-research/templates/card-checklist.md). Aim for 2 or 3 related cards per idea (never one orphan).
2. **Anchor papers and skims.** Deep-read only a handful of anchor papers per phase (for example: YouTube two-tower (Covington 2016), SASRec, DCN V2, DLRM and MMoE) and write 5 to 20 cards each. Skim the rest and write cards only if you can make at least 5 good questions.
3. **Tweak and predict.** After you reproduce a result from the toy experiments in `04-experiments/`, change 1 to 5 lines and write down the expected effect first. Each phase has one suggested tweak.
4. **Budget.** About 10 to 15 minutes a day of review. If you are over budget, stop adding cards for a week.
5. **Retention as a dial.** Foundations (metrics, losses, splits) are worth high retention. Paper details are not. Lower the target for peripheral cards instead of skipping days.
6. **Is it worth a card?** If you need it within about 5 days, cram instead. If you can look it up cheaply and rarely use it, skip it.
7. **Explain it.** Once a week write one plain-language page on this phase, and see where you stall (self-explanation; moderate evidence).

## Your first week

Do this if recsys is your primary track; if not, use the "Friday" row only.

| Day | Do |
| --- | --- |
| Mon | Baseline tasks 1 and 2 from [Practicing Research](../../craft-of-research/practicing-research.md#start-here-the-baseline-week). Test Phase 0 prerequisites cold |
| Tue | Drill P0-1 and P0-2 |
| Wed | Baseline task 3 on a recsys paper from the roadmap (pass 1, then claim, evidence, assumption, weakness closed-book) |
| Thu | Baseline task 4 on roadmap experiment E0.1 |
| Fri | Quiz: five Phase 0 and 1 questions below, from memory |
| Weekend | Phase 0 milestone (`recsys-eval`), baseline task 5, first weekly review |

## Phase 0: Foundations, metrics and evaluation harness

Roadmap: [Phase 0](./roadmap.md#phase-0-foundations-metrics-and-evaluation-harness).

<details><summary>Q1. Why can NDCG@10 and Recall@10 disagree?</summary>

NDCG rewards position and Recall only counts whether positives appear. Toy case: one user, two positives. List A has them at ranks 1 and 10, list B at ranks 4 and 5. Recall@10 is 1.0 for both, but A has higher NDCG because rank 1 weighs most.
</details>

<details><summary>Q2. Why does a 14-day label window need a gap before the test period?</summary>

Without a gap, a label built from events after the cutoff can overlap the training period, leaking the outcome. The gap (the roadmap uses 30 days) keeps label windows apart.
</details>

<details><summary>Q3. How can sampled metrics mislead?</summary>

Ranking among a few sampled negatives can reverse the ordering of models that full ranking gives. Use full ranking when the catalogue allows it (E0.1 tests this).
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P0-1 | Write a temporal split with a gap | Assert no label window crosses the cutoff |
| P0-2 | Write NDCG@K, Recall@K, MRR | Matches a library on a random list; the toy case in Q1 |
| P0-3 | Write catalogue coverage and novelty | Popularity baseline has low coverage |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Recall@K versus NDCG@K: what does each reward?
- *motivation:* Why does a test period need a gap after the training period?
- *comparison:* Sampled versus full-ranking metrics: when can they reverse model order?
- *Tweak and predict:* In P0-1, remove the gap. Predict how the test metric changes, then check.

**Exit test.** Explain the NDCG/Recall disagreement with a toy example; explain the gap; show your harness reproduces a published baseline number within its interval. **Pass:** all three unaided, harness test run from a clean checkout.

**Learning experiment.** *H: writing P0-2 from blank on day 7 and day 30 has fewer errors each time.* Log errors.

## Phase 1: Collaborative filtering and matrix factorization

Roadmap: [Phase 1](./roadmap.md#phase-1-collaborative-filtering-and-matrix-factorization).

<details><summary>Q1. Why does MF collapse onto popular items in a unique-inventory market?</summary>

Popular items have the most interactions, so latent factors fit them best, and unique short-lived items have too few. E1.1 hypothesizes catalogue coverage under 10% for ALS against over 40% for a content-based item-kNN.
</details>

<details><summary>Q2. Why does BPR sample negatives, and what goes wrong with popular ones?</summary>

Implicit data has only observed positives, so unobserved items stand in as negatives. Sampling by popularity makes negatives that are probably liked, which gives noisy gradients.
</details>

<details><summary>Q3. Name three ways to recommend a brand-new listing.</summary>

Content-based similarity (item attributes or photos), a content tower in a two-tower model, and an exploration policy that gives new items some exposure.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P1-1 | Write the ALS update for implicit feedback with confidence weights | Loss decreases on a toy matrix |
| P1-2 | Write EASE in about 20 lines of NumPy | Matches a closed-form solve on a small matrix |
| P1-3 | Write BPR with negative sampling | Beats popularity on a toy set |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *comparison:* ALS versus BPR: what does each optimize?
- *motivation:* Why is EASE a hard baseline to beat?
- *definition:* Confidence weights in implicit ALS.
- *Tweak and predict:* In P1-3, sample negatives by popularity instead of uniformly. Predict the direction of change in catalogue coverage, then check.

**Exit test.** Derive the ALS update; explain BPR negatives; name three cold-start options. **Pass:** two separate days.

**Learning experiment.** *H: learning ALS and BPR on different days, then comparing them in a mixed quiz (insight 8), beats learning both on one day.* Compare quiz scores at day 14.

## Phase 2: Learning to rank and GBDT rankers

Roadmap: [Phase 2](./roadmap.md#phase-2-learning-to-rank-and-gbdt-rankers).

<details><summary>Q1. Why does a ranker trained on logged results inherit the old ranker's biases?</summary>

Users only interact with what was shown, so labels reflect the old ranker's positions and selection. Training on them reinforces what it already preferred; position and selection bias need handling (Phase 7 and 9).
</details>

<details><summary>Q2. What is a query group and why do listwise losses need it?</summary>

All candidates for one search. Pair and listwise losses compare items inside a group, and metrics are averaged per group.
</details>

<details><summary>Q3. What does LambdaRank add to a pairwise loss?</summary>

It weights each pair by the change in NDCG that swapping them would cause, so mistakes near the top cost more.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P2-1 | Write the LambdaRank gradient for one swapped pair | Sign and weight match a worked example |
| P2-2 | Write rolling temporal CV for grouped data | No future rows in train |
| P2-3 | Write search-relative features (rank within a search) | Constant within a group gives 0 |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *short proof:* The weight LambdaRank gives to a swapped pair.
- *motivation:* Why do pair and listwise losses need query groups?
- *condition reversal:* Rolling temporal CV is valid only if ... (what must not cross the cut?)
- *Tweak and predict:* In P2-2, shuffle the folds randomly instead. Predict the size of the metric inflation, then check.

**Exit test.** Derive the LambdaRank gradient; explain inherited bias; defend your CV to a skeptic. **Pass:** the defense names the leak you checked for.

**Learning experiment.** *H: after drilling P2-1 three times at 1, 3 and 7 days I derive it without peeks at day 21.*

## Phase 3: Two-tower retrieval, contrastive learning and ANN

Roadmap: [Phase 3](./roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann).

<details><summary>Q1. What does logQ correction do, and what did the toy show?</summary>

In-batch negatives are sampled in proportion to popularity, so popular items are over-penalized and an uncorrected softmax behaves like an anti-popularity ranker. logQ subtracts log sampling probability from the logits. In the E3.3 toy, overall recall rose from 0.103 to 0.282, tail recall fell toward 0, and the batch-conditional version helped across cities but was 9.6% worse within a city. It is a sampling-bias correction, not a debiasing knob.
</details>

<details><summary>Q2. What does the temperature do?</summary>

It scales logits, which controls how much weight hard negatives get. Low temperature focuses on the hardest negatives.
</details>

<details><summary>Q3. Why mask false negatives?</summary>

A location or item can be a positive for many users, so it may appear as a "negative" for another user in the batch.
</details>

<details><summary>Q4. Choose an ANN index for 5M × 64-d vectors with p99 under 10 ms.</summary>

HNSW is the usual starting point for this size when memory allows; IVF-PQ if memory is tight. Justify with measured recall and latency.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P3-1 | Write in-batch InfoNCE with learnable temperature | Matches a reference loss on a random batch |
| P3-2 | Add logQ correction and false-negative masking | Masked entries do not affect the gradient |
| P3-3 | Build and query an ANN index, measuring recall@k | Recall against exact search |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *motivation:* What does logQ correction fix, and what did the toy show?
- *definition:* Temperature in InfoNCE.
- *comparison:* HNSW versus IVF-PQ: what do you trade?
- *Tweak and predict:* In P3-2, remove false-negative masking. Predict what happens to items that are positives for many users.

**Exit test.** Derive the InfoNCE gradient and show what τ does; explain logQ and masking in three minutes; pick and justify an ANN index. **Pass:** the explanation is understood by a colleague who did not already know it.

**Learning experiment.** *H: predicting (with a probability) which way head and tail recall move before each E3.3-style run gives a Brier score under 0.25 by the 6th run.*

## Phase 4: Feature interactions and deep CTR models

Roadmap: [Phase 4](./roadmap.md#phase-4-feature-interactions-and-deep-ctr-models).

<details><summary>Q1. Write the DCN-V2 cross layer and say what it does to polynomial degree.</summary>

`x_{l+1} = x0 * (W x_l + b) + x_l`. Each layer raises the polynomial degree by one; a low-rank `W = U V^T` keeps it cheap.
</details>

<details><summary>Q2. Why does numeric scaling matter for MLPs but not for trees?</summary>

Trees split on thresholds, so monotone rescaling changes nothing. MLPs are sensitive to input scale through gradients and initialization.
</details>

<details><summary>Q3. What did the E4.1 toy say about crosses?</summary>

With smooth, low-order planted crosses a plain MLP matched DCN-V2 (which had about 5× fewer parameters), so the cross layer's edge was efficiency; GBDT needed hand-made gap features to express the cross. The numeric-embedding control was confounded, so that part is inconclusive.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P4-1 | Write a DCN-V2 cross layer and count its parameters | Count matches `sum(p.numel())` |
| P4-2 | Write a factorization-machine second-order term in O(nk) | Matches the O(n²k) form |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *short proof:* Write the DCN-V2 cross layer and count its parameters.
- *comparison:* DCN-V2 versus a factorization machine: which interactions does each model?
- *motivation:* Why does numeric scaling matter for MLPs and not for trees?
- *Tweak and predict:* In P4-1, remove the skip connection `+ x_l`. Predict the effect on training stability and on the order of the polynomial.

**Exit test.** Write the cross layer from memory and count parameters; explain scaling. **Pass:** two days.

**Learning experiment.** *H: drilling by blank-page writing at 1, 3 and 7 days beats rereading the DCN-V2 paper for the same time.* Quiz both at day 14.

## Phase 5: Sequential and session-based recommendation

Roadmap: [Phase 5](./roadmap.md#phase-5-sequential-and-session-based-recommendation).

<details><summary>Q1. Why might BERT4Rec beat SASRec in some papers and not in replications?</summary>

Differences in training budget, loss, negatives and baseline tuning can outweigh the architecture. The roadmap notes that loss and negatives matter more than causal versus masked.
</details>

<details><summary>Q2. Why must item and user embeddings come from the same model version?</summary>

They live in one learned space; mixing versions makes distances meaningless.
</details>

<details><summary>Q3. What does a time-gap embedding replace?</summary>

A hand-coded recency decay: the model learns how much a given gap should matter (E5.2 tests it against a tuned decay).
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P5-1 | Write SASRec's forward pass with the causal mask and shapes | Future positions get zero attention |
| P5-2 | Write full-ranking evaluation for next-item prediction | No test item in the history |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* The causal mask in SASRec.
- *comparison:* SASRec versus BERT4Rec: what differs besides causal versus masked?
- *motivation:* Why use a time-gap embedding?
- *Tweak and predict:* In P5-1, remove positional information. Predict what the model can still learn, then check.

**Exit test.** Explain the BERT4Rec/SASRec disagreement; draw the journey tower with shapes; explain version coupling. **Pass:** the drawing is correct unaided.

**Learning experiment.** *H: after building SASRec from blank, I can predict from the code which of three tweaks changes the result most, better than before.* Predict first, then run.

## Phase 6: Multimodal and content representations

Roadmap: [Phase 6](./roadmap.md#phase-6-multimodal-and-content-representations).

<details><summary>Q1. Why does a zero-initialized gate make adding a modality safe?</summary>

At step 0 the output equals the tabular-only model, so images are let in only where they help. The gate value shows how much photos matter.
</details>

<details><summary>Q2. ID embeddings versus modality encoders for cold items?</summary>

Modality encoders generalize to new items; ID embeddings fit warm items better but have nothing for cold ones.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P6-1 | Write gated fusion with zero-init | Output equals the base model at init |
| P6-2 | Write cross-attention pooling over a variable set of images | Output invariant to image order |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *motivation:* Why does a zero-initialized gate make adding a modality safe?
- *comparison:* ID embeddings versus modality encoders for cold items.
- *definition:* Cross-attention pooling over a set of images.
- *Tweak and predict:* In P6-1, initialize the gate to 1 instead of 0. Predict the effect on the tabular-only baseline's behavior at step 0.

**Exit test.** Explain the gate and the ID/modality trade-off. **Pass:** written, two days.

**Learning experiment.** *H: writing P6-1 once and then explaining it aloud makes me find at least one hidden assumption.* Log it.

## Phase 7: Multi-task ranking and joint retrieval and ranking

Roadmap: [Phase 7](./roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking).

<details><summary>Q1. Why do two-tower models lose in-search, and how can you fix it?</summary>

They lack user-by-item crosses, the query context and real-time item features. Fixes: a search head over interaction terms, a context tower, search-only real-time features.
</details>

<details><summary>Q2. What is the seesaw effect and how does PLE address it?</summary>

Improving one task hurts another when experts are shared. PLE adds task-specific experts next to shared ones.
</details>

<details><summary>Q3. Why not use position as a feature?</summary>

It will not be available at serving time and the model learns the old ranker's position effect. Use propensity weighting or train without it.
</details>

<details><summary>Q4. A head trained with pos_weight is miscalibrated. What do you subtract at serving?</summary>

log(pos_weight) from the logit (E7.2).
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P7-1 | Write a shared-bottom model with several heads and pos_weight loss | Gradient flows to all heads |
| P7-2 | Write ECE and a logit correction | ECE falls, ranking unchanged |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *motivation:* Why does a two-tower model lose to a ranker in search?
- *short proof:* Subtract what from the logit to undo pos_weight?
- *comparison:* Shared-bottom versus PLE: what is the seesaw effect?
- *Tweak and predict:* In P7-1, add position as a feature. Predict how offline and online results differ, and why.

**Exit test.** The three roadmap questions, closed-book. **Pass:** two days.

**Learning experiment.** *H: ECE drops by more than half after the correction, as predicted before running.* Compare with your prediction.

## Phase 8: Re-ranking, policy and marketplace objectives

Roadmap: [Phase 8](./roadmap.md#phase-8-re-ranking-policy-and-marketplace-objectives).

<details><summary>Q1. Why does a multiplicative demand penalty depend on calibration?</summary>

It multiplies the score by a function of a probability, so a miscalibrated probability changes the ranking in unintended ways. The γ also depends on the score scale.
</details>

<details><summary>Q2. What limits a re-ranker?</summary>

Its similarity measure. In the E8.2 toy, gains grew with satiation strength and shrank with relevance noise, and the calibrated arm won mostly because it used true categories. Demand balancing is pure cost unless the world has a capacity externality.
</details>

<details><summary>Q3. Name three ways a policy can backfire.</summary>

Hiding the user's actual favorite; repeat suppression removing a valid re-visit; demand balancing pushing users to worse substitutes.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P8-1 | Write MMR re-ranking | λ=1 gives the original order |
| P8-2 | Write `score × (1 − p)^γ` and a γ sweep | γ=0 is unchanged |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* MMR re-ranking.
- *motivation:* Why does a multiplicative demand penalty depend on calibration?
- *condition reversal:* Demand balancing is pure cost unless ... (what must the world contain?)
- *Tweak and predict:* In P8-2, sweep γ from 0 to a large value. Predict the shape of the relevance-versus-congestion curve before plotting it.

**Exit test.** Calibration dependence; three backfires. **Pass:** one example each from your own toy runs.

**Learning experiment.** *H: after drilling interleaved P8-1/P8-2 questions I choose the right re-ranker for a described situation at least 4 of 5 times.*

## Phase 9: Evaluation science and marketplace experiments

Roadmap: [Phase 9](./roadmap.md#phase-9-evaluation-science-and-marketplace-experiments).

<details><summary>Q1. Compute an IPS estimate for a 3-item example.</summary>

Estimate = mean over logged events of `reward × π_new(a|x) / π_log(a|x)`. For example, logged items A, B, C with logging probabilities 0.5, 0.3, 0.2, new-policy probabilities 0.2, 0.2, 0.6 and rewards 1, 0, 1: terms 0.4, 0 and 3, mean 1.13. Weights this large show the variance problem.
</details>

<details><summary>Q2. What is SUTVA and how do marketplaces break it?</summary>

Each unit's outcome depends only on its own treatment. In a marketplace, arms compete for the same inventory, so one arm's treatment changes the other's outcome.
</details>

<details><summary>Q3. What did the E9.1 toy show?</summary>

User-side A/B overstated the effect under scarcity: in the tightest regime the global effect was about 0 while the A/B showed a gain. City-cluster randomization cut bias at a variance cost; CUPED cut SD by only 1% and cannot touch bias; interleaving always preferred the treatment, even where the true effect was about 0. The pre-registered supply regime had a true effect of about 0, so a milder "tight" regime was added post hoc.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P9-1 | Write IPS, SNIPS and doubly robust estimators | Unbiased on a uniform-logging toy |
| P9-2 | Write team-draft interleaving | Credits are symmetric when rankers are equal |
| P9-3 | Write CUPED | Variance falls when the covariate is predictive |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *short proof:* Compute an IPS estimate for a three-item example.
- *condition reversal:* IPS is valid only if the logging policy ... (what coverage is needed?)
- *comparison:* A/B test versus interleaving: which is more sensitive, and why?
- *Tweak and predict:* In P9-1, make the logging policy deterministic. Predict what happens to the IPS estimate, then check.

**Exit test.** IPS by hand; two ways marketplaces violate SUTVA; defend a proxy metric. **Pass:** two days.

**Learning experiment.** *H: computing the IPS example by hand at 1, 7 and 21 days stays correct without peeks.*

## Phase 10: Production recommender systems

Roadmap: [Phase 10](./roadmap.md#phase-10-production-recommender-systems).

<details><summary>Q1. List five sources of online/offline skew.</summary>

Different feature code paths; stale features; time-travel joins; missing values filled differently; version mismatch between model and embeddings.
</details>

<details><summary>Q2. What does a point-in-time join prevent?</summary>

Training on feature values that were not yet known at the event time.
</details>

<details><summary>Q3. Why use shadow mode?</summary>

To validate a new model on real traffic without exposing users.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P10-1 | Draw the serving path with a latency per hop | Hops sum within budget |
| P10-2 | Write a point-in-time join | No feature newer than the event |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Point-in-time join.
- *motivation:* Why use shadow mode?
- *comparison:* Batch, streaming and request-time features: freshness versus cost.
- *Tweak and predict:* In P10-2, skip the point-in-time join on a toy. Predict the direction of the offline metric change.

**Exit test.** Draw the path; list five skew sources. **Pass:** correct and unaided.

**Learning experiment.** *H: drawing the serving path from memory at 7 and 30 days improves its accuracy.*

## Phase 11: Exploration, bandits and reinforcement learning

Roadmap: [Phase 11](./roadmap.md#phase-11-exploration-bandits-and-reinforcement-learning).

<details><summary>Q1. Why can logs without exploration not evaluate a new policy?</summary>

Actions the new policy would take were never tried, so their rewards are missing and importance weights are undefined.
</details>

<details><summary>Q2. What did the E11.1 toy find?</summary>

Randomized rules (Thompson) spread a batch across listings while deterministic rules piled onto one, which hurts under delay and demand caps. A content-based cold-start prior mattered more than the action rule. Replay is unbiased but only 1/K of logs match, so error grows about √K.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P11-1 | Write Thompson sampling for Bernoulli arms | Regret grows sublinearly on a toy |
| P11-2 | Write LinUCB | Matches a reference on a toy context set |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *short proof:* Thompson sampling update for Bernoulli arms.
- *condition reversal:* Off-policy evaluation needs logs that ... (what must the logging policy have done?)
- *comparison:* UCB versus Thompson sampling.
- *Tweak and predict:* In P11-1, add a delay before rewards arrive. Predict which policy suffers more, then check.

**Exit test.** Explain the exploration-evaluation link; implement Thompson from memory. **Pass:** two days.

**Learning experiment.** *H: predicting the ordering of three policies before running gives a Brier score under 0.25.*

## Phase 12: Frontier: generative and LLM-based recommendation

Roadmap: [Phase 12](./roadmap.md#phase-12-frontier-generative-and-llm-based-recommendation).

<details><summary>Q1. What are semantic IDs and why do they share statistical strength?</summary>

Items are encoded into short codes by quantizing content embeddings (RQ-VAE), so similar items share code prefixes and a model can generalize across them, including cold items.
</details>

<details><summary>Q2. One argument for and one against LLM re-ranking in latency-bound search.</summary>

For: flexible, text-native and can explain. Against: latency and cost, and it needs guards against unsupported output.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P12-1 | Write residual quantization of embeddings | Reconstruction error falls with levels |
| P12-2 | Write an autoregressive decoder over code tokens | Beam search returns valid codes |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Semantic ID.
- *motivation:* Why do shared code prefixes help cold items?
- *comparison:* Generative retrieval versus a two-tower model.
- *Tweak and predict:* In P12-1, reduce the number of quantization levels. Predict how reconstruction error and cold-item recall change.

**Exit test.** Explain semantic IDs; argue both sides of LLM re-ranking. **Pass:** the arguments include a number.

**Learning experiment.** *H: connecting this phase to Phase 3 in a one-sentence note (layering, insight 7) raises my recall of both.*

## Track progress

| Phase | Drills done | Exit test passed (dates) | Delayed recall at 30 days |
| --- | --- | --- | --- |
| 0 | | | |
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 5 | | | |
| 6 | | | |
| 7 | | | |
| 8 | | | |
| 9 | | | |
| 10 | | | |
| 11 | | | |
| 12 | | | |

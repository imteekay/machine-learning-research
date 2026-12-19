# E8.2: Diversity re-rankers vs repeats, scored against a known slate utility (also E8.1 demand balancing)

> **LEARNING PROTOTYPE ON SYNTHETIC DATA. Not evidence about real marketplaces.** The point is to understand how MMR, DPP, calibrated re-ranking and a demand-balancing multiplier work and how their metrics can mislead. Every effect below is a property of a world I wrote myself.

- **Roadmap phase**: Phase 8 (E8.2 "Diversity vs repeats", with E8.1 relevance-congestion frontier) · see [roadmap](../../00-plan/roadmap.md)
- **Status**: done (rules were written before the first run)
- **Notes used**: [fast-greedy-dpp](../../02-paper-notes/fast-greedy-dpp.md), [prm](../../02-paper-notes/prm.md), [calibrated-recs](../../02-paper-notes/calibrated-recs.md)

## Hypothesis

- **H**: Diversity re-rankers help on TRUE slate utility only when satiation (repeat/similar-item fatigue) is strong; with no satiation pointwise top-K wins; MMR and DPP behave the same within noise; and diversity metrics computed with the optimised similarity overstate the gain relative to true utility.
- **Null**: Re-rankers beat pointwise regardless of satiation, or never beat it; DPP and MMR differ materially; the circular metric tracks true utility.

## Why it matters

Papers report gains in ILD / calibration, which the method optimises directly (circular, (my take)). A simulator with known utility separates "the metric moved" from "the user is better off". If H holds, evaluation of diversity re-rankers must use an independent similarity and a satiation-aware (or A/B) outcome; if it fails, circularity worries are overblown in this regime.

## Design

- **World** (`sim.py`): 8 categories, 400 items, 12-d embeddings, peaky user interests, 40-draw user history, hot items (top 10% popularity, +0.8 logit). Click prob of slot k = p0 * prod_{j<k}(1 - gamma * simtrue(i_k,i_j)); simtrue = 0.7 same-category + 0.3 clipped cosine of TRUE embeddings. Utility = sum_k p_k/log2(k+2), K=10. Candidates = top 60 by estimated relevance out of 400.
- **Re-rankers see**: relevance logit + N(0, sigma^2), a NOISY embedding (S_est), and for calibration the user history category mix. They never see true embeddings, p0 or gamma.
- **Arms**: pointwise top-K (control); MMR lam in {.2,.4,.6,.8,.9,.95}; DPP greedy MAP (incremental Cholesky) theta in {.5,1,2,3,5,8}; Steck-style calibrated greedy KL weight w in {.5,1,2,4,8,16}; demand-balance multiplier m in {.8,.6,.4} on hot items. "Tuned" X = best grid value per (gamma, sigma) cell on SEPARATE tuning seeds (100-102, 150 users each), then evaluated on eval seeds.
- **Grid**: gamma in {0, .2, .5, .8} x sigma in {0, .5, 1, 2} (16 cells).
- **Seeds / size**: eval seeds 0-5 (6 seeds) x 250 user-slates = 1500 per cell; tuning seeds 100-102 x 150 users. Per-seed means are the unit; std = sample std (ddof 1) across seeds of the PAIRED per-seed difference vs the named comparator.
- **Metrics**: true expected utility (primary); NDCG of true p0 vs the best-K of the candidate set; ILD under the optimised embedding (ild_opt), under category (ild_cat), under an independent noisy embedding (ild_alt); calibration KL to history mix; hot-item share in top-3 slots.
- **Correctness checks** (`test_rerankers.py`): incremental Cholesky picks equal brute-force determinant-gain argmax; greedy vs exact MAP on 9-choose-3 cases; lam=1 equals pointwise; utility sanity.
- **NOT built (out of scope)**: a PRM-style feature-parity control (a learned list-wise re-ranker given the same features as the pointwise model). So "re-ranking helps" here is NOT separated from "a list-wise model sees more features"; see [prm](../../02-paper-notes/prm.md).

## Pre-registered numeric rules

d = per-seed paired utility difference (reranker minus comparator); "beats by > 1 std" means mean(d) > 0 and mean(d) > std(d).
- **R1 (satiation helps)**: at gamma=0.8 and each sigma in {0, .5, 1}, the best of tuned {MMR, DPP, CAL} beats pointwise by > 1 std. (Selecting the best of three is mildly optimistic; stated.)
- **R2 (no satiation)**: at gamma=0, sigma=0, mean(d) <= 0 for ALL tuned MMR, DPP, CAL (pointwise is exactly optimal there; a sanity check).
- **R2b (exploratory)**: at gamma=0, sigma=2, report whether any tuned re-ranker beats pointwise (noise-regularisation effect); no pass/fail.
- **R3 (DPP ~ MMR)**: tuned DPP vs tuned MMR: |mean(d)| <= std(d) in at least 12 of the 16 cells.
- **R4 (circularity)**: with FIXED settings (MMR lam=.6, DPP theta=2) at sigma=.5, gamma=0: relative gain in ild_opt over pointwise >= 10% while mean utility change <= 0; and ild_opt relative gain > ild_alt relative gain, for both methods.
- **R5 (demand balancing, E8.1)**: m=.6 at sigma=.5 cuts hot_top3 by >= 30% relative, and at gamma=0 utility change is negative (a real frontier: no free lunch because the sim has no capacity externality).
- **R6 (noise)**: at gamma=.5, gain of best tuned re-ranker over pointwise at sigma=2 exceeds the gain at sigma=0 by > 1 std (paired across seeds).

Overall H "supported" only if R1, R2, R3 and R4 all pass; any failure -> report which parts fail (partially supported / rejected). R5, R6 reported separately.

## Results

Full run: 142 s on CPU, 6 eval seeds x 250 user-slates per cell (1500), tuning on separate seeds. Machine-readable: `results/results.json` (per-seed values for every arm/metric, tuned params, rule details). Tests: `python3 test_rerankers.py` all pass; greedy DPP equals exact MAP in 39/40 tiny (9-choose-3) cases.

Utility (mean +- std over seeds), selected cells, sigma = relevance noise, gamma = satiation:

| sigma | gamma | pointwise | tuned MMR | tuned DPP | tuned CAL | DB m=.6 |
|---|---|---|---|---|---|---|
| 0 | 0 | 2.367+-.079 | 2.367 | 2.366 | 2.281 | 2.159 |
| 0 | .8 | 0.886+-.055 | 1.047 | 0.947 | 1.147 | 0.734 |
| .5 | .5 | 1.007+-.051 | 1.101 | 1.062 | 1.159 | 0.844 |
| 1 | .8 | 0.712+-.034 | 0.809 | 0.763 | 0.826 | 0.599 |
| 2 | 0 | 1.268+-.060 | 1.262 | 1.260 | 1.263 | 1.136 |

Pre-registered rules:
- **R1 PASS**: gamma=.8, sigma 0/.5/1: best tuned beats pointwise by far more than 1 std (CAL +0.26/+0.20/+0.11, MMR +0.16/+0.15/+0.10, DPP +0.06/+0.06/+0.05; paired std 0.002-0.02).
- **R2 PASS**: gamma=0, sigma=0: all tuned diffs <= 0 (MMR -0.0001, DPP -0.0006, CAL -0.086). Largely a sanity check: tuning picks the mildest setting. R2b: at sigma=2, no gain either (MMR -0.006, DPP -0.008, CAL -0.006); no noise-regularisation benefit seen.
- **R3 FAIL**: DPP vs MMR within 1 std in only 6/16 cells (need 12). Where satiation is strong (gamma .5/.8) tuned MMR beats tuned DPP clearly (e.g. sigma 0 gamma .8: 1.047 vs 0.947; sigma .5 gamma .8: 0.946 vs 0.861).
- **R4 FAIL** (both methods): fixed MMR lam=.6: ild_opt +9.8% (just under the 10% bar), ild_alt +6.8%, ild_cat +24.7%, utility -0.029 (negative, as predicted); DPP theta=2: ild_opt +4.7%, utility -0.012. The qualitative ordering (ild_opt > ild_alt, utility not improved at gamma=0) held, but the pre-set 10% threshold was missed.
- **R5 PASS**: m=.6 cuts hot share in top-3 from 0.478 to 0.015 (-97%), utility -0.217 at gamma=0 and -0.163 at gamma=.5 (a pure cost here; sim has no capacity externality, so the frontier is one-sided by construction).
- **R6 FAIL**: gain of the best tuned re-ranker at gamma=.5 is 0.220 at sigma=0 and 0.066 at sigma=2; the difference is -0.154 (std 0.017), the OPPOSITE direction of the hypothesis. Re-ranking helps less when relevance is noisy (the diversity gain is multiplicative in relevance quality).

## Conclusion

- **Verdict**: H **partially supported / not supported as a whole** by the pre-set rule (R1, R2, R5 pass; R3, R4, R6 fail).
- **What I learned**: with strong satiation diversity re-ranking beats pointwise on TRUE utility, with none it does not. DPP and MMR do NOT rank the same here. The circularity claim was only weakly shown (threshold missed).
- **Deviations**: none to the design. No post hoc changes. (Interpretations in "What this taught me" are my take.)
- **Caveats**: the calibrated arm uses the true item category and a history sampled from the true interests, so it has information the embedding-based arms lack (its win is partly an information advantage, not a method advantage). Satiation form is mine (0.7 category + 0.3 cosine). The DPP/MMR grids are coarse; DPP's kernel with standardised relevance and q=exp(theta z) may be a poor scale match to this utility. No PRM-style feature-parity control was built (out of scope), so list-wise models seeing more features is not separated from re-ranking.
- **Next step**: test DPP with a true-category-aware kernel to see if the MMR>DPP gap is kernel quality, not algorithm.

## What this taught me about the architecture

```
 pointwise scorer --(noisy r_hat, top-60)--> candidate set
        |                                        |
        |        similarity S_est (noisy)  <-----+---- history mix / hot flag
        v                                        v
   top-K by r_hat           re-ranker greedy loop: pick argmax[ relevance - redundancy-to-already-picked ]
                             MMR: lam*rel - (1-lam)*max sim      DPP: det gain (relevance x new volume)
                             CAL: sum p - w*KL(history || slate mix)     DB: p * m^hot
```
- (my take) A re-ranker is only as good as the similarity it is given: S_est is a noisy version of the true satiation similarity, which is why the category-aware CAL arm won and embedding-based DPP won least.
- (my take) Greedy re-ranking trades first-order relevance for avoided repeats; gains scale with satiation strength and shrink as relevance noise grows, because there is less true relevance to redistribute.
- (my take) Optimised-similarity diversity (ild_opt) rises more than independent-similarity diversity (ild_alt) for the same slates, but the gap was modest here; the real warning is that ILD rises while true utility falls when no satiation exists.
- (my take) Demand balancing is a different axis: it nearly deletes hot-item concentration at a large utility cost when the sim has no capacity value; the E8.1 frontier needs an externality in the world to ever pay.

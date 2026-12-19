# Insights and Open Questions

Cross-paper insights from the 39 notes in [02-paper-notes](../02-paper-notes/) (architecture pass, 2026-12-19), plus the open questions they leave. Structure of the pass: [industrial-recsys-architecture.md](./industrial-recsys-architecture.md).

**Confidence rules.** *High* = stated in a paper's tables/equations and consistent across papers; *Medium* = one paper, author-reported, or read from extracted text without viewing figures; *Low* = my deduction or abstract-only. Anything from a note with status `skimmed (abstract only)` (MMoE, PLE) is provisional. Online A/B numbers are author-reported and unverified. Tags: **(paper)**, **(my take)**.

## Insights

| # | Insight | Evidence | Confidence | Notes |
| --- | --- | --- | --- | --- |
| 1 | In-batch negatives over-penalize popular items; subtracting log-frequency (logQ) corrects it and beat plain softmax at every temperature offline | (paper) [Yi 2019](../02-paper-notes/yi-2019-sampling-bias-two-tower.md) | High (offline), Low (online: +0.37% vs +0.20%, no CI) | No ablation separating correction from normalization/temperature |
| 2 | In geo-grouped batches the correction frequency must be conditional on the batch grouping | (my take) from Yi + [E7.0](../04-experiments/E7.0-mini-recsys-poc.md) | Medium | Untested |
| 3 | Random negatives beat non-click impression negatives; hard negatives help only in small doses (≤2 per positive online, ranks 101–500) | (paper) [Facebook EBR](../02-paper-notes/ebr-facebook-search.md) | High | Matches the negatives story in the [two-tower primer](./contrastive-two-tower-primer.md) |
| 4 | None of HNSW, ScaNN or Faiss tests metadata filtering; a selective city filter is a likely recall failure for post-filtered graph/IVF search | (paper) no filtering in [hnsw](../02-paper-notes/hnsw.md), [scann](../02-paper-notes/scann.md), [faiss-gpu](../02-paper-notes/faiss-gpu.md); (my take) failure mode | High (absence), Medium (failure) | Per-city shards or exact search may suffice at city scale |
| 5 | Tuned baselines shrink "feature interaction" gains to ~0.002 AUC; DLRM's contribution is systems, not accuracy; none of the three compares to GBDT | (paper) [dcn-v2](../02-paper-notes/dcn-v2.md), [deepfm](../02-paper-notes/deepfm.md), [dlrm](../02-paper-notes/dlrm.md) | Medium (read via HTML) | Reinforces roadmap E4: GBDT must be the bar |
| 6 | Target-aware attention and cheap hard search over long history capture most sequence value (hard vs soft search AUC 0.6604 vs 0.6625) | (paper) [din](../02-paper-notes/din.md), [sim](../02-paper-notes/sim.md) | Medium | Alibaba data, author-reported |
| 7 | SASRec's reported results use 100 sampled negatives, which can reorder models vs full ranking | (paper)+(my take) [sasrec](../02-paper-notes/sasrec.md) | High | Same issue as roadmap E0.1 |
| 8 | Part of multi-interest gains is better pooling: MIND with K=1 already beats YouTube DNN by 17–31% HR | (paper) [mind](../02-paper-notes/mind.md) Table 2; deduction (my take) | Medium | Overlaps E7.0's attention-vs-mean result |
| 9 | Entire-space training (CTR × CVR) fixes click-conditioned selection bias but not label delay or listings leaving the market | (paper) [esmm](../02-paper-notes/esmm.md); (my take) housing | High (paper), Medium (take) | AUC-only evidence, no calibration |
| 10 | IPS makes click risk unbiased only when every rank has p>0; under-estimated propensities hurt, conservative ones are tolerable | (paper) [joachims](../02-paper-notes/joachims-propensity-svmrank.md), [agarwal](../02-paper-notes/agarwal-position-bias-harvesting.md) | High | Rank-only propensity may be invalid on maps/grids |
| 11 | Delayed-feedback methods trade label accuracy against freshness via a wait window (best ~15 min on Criteo) | (paper) [yang-es-dfm](../02-paper-notes/yang-es-dfm.md) | Medium | Housing delays are days/weeks, untested |
| 12 | Pointwise top-N crowds out minor interests even under a perfect model, so calibration is a list-level property | (paper) [calibrated-recs](../02-paper-notes/calibrated-recs.md) | High (argument), Low (numbers: not extracted) | |
| 13 | PRM's online GMV gain is mostly the pre-trained user vector (+6.65% vs +0.36% base); the feature-parity control is missing | (paper) numbers, (my take) confound, [prm](../02-paper-notes/prm.md) | Medium | |
| 14 | Greedy DPP is fast enough for serving (~1 ms/request) but diversity is scored with the similarity it optimizes (circular) | (paper)+(my take) [fast-greedy-dpp](../02-paper-notes/fast-greedy-dpp.md) | Medium | |
| 15 | Generative-recommender scaling claims depend on long dense histories; OneRec's offline metric is circular (same reward model builds the DPO pairs) | (paper)+(my take) [hstu](../02-paper-notes/hstu.md), [onerec](../02-paper-notes/onerec.md), [tiger](../02-paper-notes/tiger.md) | Medium | Papers have internal inconsistencies, flagged in each note |
| 16 | Sparse rows can sync every minute while dense params sync daily with little loss; Monolith's live-A/B "14–18% AUC" is implausible and unverified | (paper)+(my take) [monolith](../02-paper-notes/monolith.md) | Medium | Criteo comparison mixes freshness with extra data |
| 17 | Skew is a monitoring problem; no ML Test Score test exceeded 80% adoption across 36 Google teams | (paper) [ml-test-score](../02-paper-notes/ml-test-score.md), [hidden-technical-debt](../02-paper-notes/hidden-technical-debt.md) | High | |
| 18 | CUPED cuts variance by (1−ρ²) but cannot remove bias; under marketplace interference, which side to randomize depends on which side is constrained | (paper) [cuped](../02-paper-notes/cuped.md), [johari](../02-paper-notes/johari-two-sided-experiments.md) | High (CUPED), Medium (simulation-based theory) | Variance reduction can make a biased estimate look more certain (my take) |
| 19 | Interleaving needs 1–2 orders of magnitude less click data than absolute metrics but measures preference, not effect size, and cannot see listing-side interference | (paper)+(my take) [chapelle-interleaving](../02-paper-notes/chapelle-interleaving.md) | Medium (skimmed) | |
| 20 | Offline replay for bandits is unbiased only under uniform random logging and needs K·T logged events to keep T; Thompson degrades less than UCB under delayed feedback | (paper) [linucb](../02-paper-notes/linucb.md), [thompson-sampling-empirical](../02-paper-notes/thompson-sampling-empirical.md) | High (replay), Medium (simulation) | Single run, no CIs |
| 21 | Zeroing the preference embedding for ~50% of entities in training buys cold-start recall without hurting warm recall | (paper) [dropoutnet](../02-paper-notes/dropoutnet.md) | Medium | Random split, one seed; simulated cold start ≠ new item |
| 22 | None of the three or more papers reports CIs for most online claims; sampled metrics, random splits and circular offline metrics recur across notes | all notes | High | Evaluation hygiene is the repeated weakness |

## Open questions

1. Does logQ still help when popularity is less skewed or the catalogue is small, and does it need per-city p_j under city-grouped batches? (insights 1–2)
2. How much recall does post-filtered HNSW/IVF lose at 0.1–5% filter selectivity, and do per-city indexes recover it? (4)
3. Does the DCN V2 gain over a tuned MLP survive numeric embeddings, temporal splits and a tuned GBDT? (5)
4. Does the sequence-model advantage survive full-ranking evaluation and a content+geo encoder on new listings? (6, 7)
5. How do late-funnel heads with rare, delayed labels get trained: entire-space product or delay-aware method? Can listing removal be modelled separately from delayed conversion? (9, 11)
6. Does list-level re-ranking beat feature-parity pointwise ranking when labels are rare? Can diversity be measured independently of the similarity used to optimize it? (13, 14)
7. How do semantic IDs and ID admission thresholds treat perishable and cold inventory? (15, 16)
8. Does an unbiased marketplace design (customer vs listing vs geo-cluster randomization, plus interleaving and CUPED) rank the same way under non-replenishing listings and a ranking intervention? (18, 19)
9. Does explicit exploration matter for retiring, scarce listings under delayed rewards, or does exploit-only come within a point of Thompson (as in the ads simulator)? (20)
10. MMoE/PLE: are gains parameter-matched and tuned against shared-bottom? (**not answerable** without full text)

## POC gate decisions (stage 3)

Checked against E7.0 (toy synthetic stack; tested geo, attention-vs-mean, city batches, search head, multiplier). No `04-experiments/README.md` or `LEARNINGS.md` exists yet, and the roadmap IDs are unreserved for new E-numbers beyond those in the roadmap. **No experiment has been pre-registered or run in this pass.** The candidates below pass the "falsifiable gap" test; running them spends compute and time, so they wait for confirmation. Ordered by value, at most one per phase, untested domain first (per saved research preference):

| Rank | Phase | Candidate | Gap not covered by E7.0 | Decision it would change |
| --- | --- | --- | --- | --- |
| 1 | 9 | Abstract simulator with non-replenishing listings and a top-K ranking intervention: compare customer-side, listing-side, geo-cluster, interleaving and CUPED-adjusted estimators on bias and RMSE vs the known effect (use the roadmap's E9.x slot) | Untested domain (evaluation); no real data needed | Which online design to trust in later phases |
| 2 | 3 | logQ ablation, per-city vs global p_j under city-grouped batches, on a bigger public dataset | E7.0 tested city batches only, not logQ | Phase 3 loss |
| 3 | 4 | DCN V2 vs MLP vs DLRM-style vs tuned GBDT on Expedia or a Criteo subset, temporal split | Untested domain; roadmap E4 slot | Tower/ranker architecture |
| 4 | 8 | MMR vs DPP vs multiplier, with PRM-style feature-parity control | E7.0 tested only the multiplier | Phase 8 policy |
| 5 | 11 | Retiring arms, delayed rewards, shared demand: TS vs UCB vs exploit-only | Untested domain | Whether Phase 11 needs explicit exploration |

No POC for ANN filtering, generative recommenders, MMoE/PLE or streaming freshness: the first is cheap to defer, the second needs real dense histories, the third lacks full text, the fourth does not change a decision yet.

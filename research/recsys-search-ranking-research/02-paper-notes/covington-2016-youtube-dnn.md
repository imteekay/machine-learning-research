# Covington 2016: YouTube two-stage DNN (candidate generation as extreme classification + watch-time ranking)

> Covington, Adams, Sargin (Google). *Deep Neural Networks for YouTube Recommendations*. RecSys '16, Boston (2016). [PDF](../papers/covington-2016-deep-neural-networks-youtube-recommendations.pdf) · DOI: 10.1145/2959100.2959190 (no arXiv; PDF from Google Research publication page) · Code: none · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann) (also touches ranking and example-age/freshness)
- **Funnel stage**: retrieval (main) and ranking
- **Status**: read (text layer extracted and read in full; Figs. 3-7 captions read, plots not visually inspected, so curve values are not recorded)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: a two-network funnel: candidate generation poses "next watch" as softmax over millions of videos with sampled negatives, then a ranking DNN with weighted logistic regression predicts expected watch time. (paper, Sec. 2-4)
- **Why it matters for recsys/search**: the founding industrial template for embeddings + ANN retrieval and for label/context design lessons that offline metrics miss. (paper)
- **Main claim**: deep nets as a nonlinear generalisation of MF beat the prior MF system; label choice, example age, and holding out the future rather than a random item mattered more in A/B than offline. (paper, Sec. 3.4-5)

## 2. Problem it solves

Scale, freshness (hours of uploads per second), and noisy implicit feedback. (paper, Sec. 1)

## 3. Method

- Candidate generation: P(w_t = i | U,C) = exp(v_i . u) / sum_j exp(v_j . u); user vector u from averaged embeddings of watches and search tokens (bag size up to 50 each) + demographics + example age, through ReLU tower (1024-512-256 best-tradeoff region). (paper, Sec. 3.1-3.3)
- Training: sample negatives from a background distribution (several thousand negatives), importance-weight correction; reported >100x speedup vs full softmax; hierarchical softmax tried and was worse. Serving is nearest neighbour in dot-product space; A/B results "not particularly sensitive" to the ANN algorithm. (paper, Sec. 3.1) Note: this is item-ID output embeddings (single-sided), not a content item tower; Yi 2019 generalises this to a deep item tower.
- Example age feature: feed training-example age, set to 0 (or slightly negative) at serving, to remove bias toward the past. (paper, Sec. 3.3, Fig. 4)
- Label and context: train on all YouTube watches (including off-recommendation), fixed number of examples per user, discard sequence of search page to avoid leakage, and predict the next watch by rolling back history instead of a random held-out watch (Fig. 5). (paper, Sec. 3.4)
- Ranking: weighted logistic regression, positives weighted by watch time, negatives weight 1, exp(x) at inference approximates E[T]; features are quantile-normalised plus x^2 and sqrt(x); embeddings shared per ID space. (paper, Sec. 4)

## 4. Data

Proprietary YouTube logs: about one billion parameters, hundreds of billions of examples. Candidate experiments: vocabulary of 1M videos and 1M search tokens, 256-dim embeddings, trained to convergence over all users. Ranking evaluated on next-day holdout impressions. No public data. (paper, Sec. 1, 3.5, 4.3)

## 5. Evaluation and results

- Offline candidate generation: holdout MAP rises with depth (0 to 4 layers) and with added signals (watches only, + searches, + example age, all features); the paper reports this only as Fig. 6, so I do not record numbers. Metric detail beyond "MAP" and the holdout protocol (random or next-day) is not specified for this figure. (paper)
- Ranking, Table 1 (weighted per-user pairwise loss, next-day holdout): none 41.6%; 256 ReLU 36.9%; 1024-512-256 34.6% (best). Dropping powers of continuous features raised loss by 0.2%; unweighted positives raised it by 4.1%. (paper)
- Live: claims example age "increased the watch time dramatically on recently uploaded videos" and that label choice helped live metrics; no A/B numbers are given. (paper; qualitative, unverifiable)
- Baselines: prior MF system (rank loss) and "linear and tree-based methods" for ranking; their tuning is not described. (paper)

## 6. Critical analysis

- Limitations (paper): offline metrics do not always correlate with A/B; surrogate-label choice is hard to measure offline. (paper, Sec. 2, 3.4)
- Weaknesses I see (my take): few numbers, no CIs, no ablation tables for CG besides a figure, no public data, baselines under-described, the loss correction in the sampled softmax is cited but not written out. Prediction of the next watch still trains on feedback shaped by past recommendations (exposure bias not handled).
- What would change my mind: a public-data replication showing example-age gain is mostly a recency prior that a simple recency feature reproduces.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supplies the funnel template and the "avoid leaking the label surrogate" and "temporal holdout" rules for Phase 3 and 4. (my take)
- Transfer to a housing marketplace (my take): (a) example age maps to listing age: listings are perishable, a model trained on a window of several weeks learns the window-average popularity of a listing that has since been rented; feeding listing age (zero at serving) prevents recommending stale inventory by averaged likelihood. (b) The "predict the future, not a random held-out item" rule matters for session-based house hunting where later views are narrower. (c) Fixed examples per user prevents power-users (agents/investors) from dominating the loss. (d) Mean-of-embeddings history was best here; E7.0 compared attention vs mean at toy scale only, so this is a baseline to beat at scale, not a conclusion.
- Hypotheses worth testing:
  1. H: adding listing-age-at-example-time as a training feature (set to 0 at serving) raises Recall@50 on next-week held-out sessions by >=5% relative over a model without it and reduces the share of already-leased listings retrieved. Null: <2%. Prevents the retriever from surfacing listings that were popular on average but are gone.
  2. H: random-holdout evaluation overstates retrieval recall versus next-event (rollback) evaluation by >=20% relative on housing session data, and changes the ranking of at least one model pair. Matters because it decides which offline protocol can be trusted for model selection.
  3. H: capping examples per user (equal weighting) improves recall for low-activity users without losing >1% overall.

## 8. Related work

- Yi 2019 ([yi-2019-sampling-bias-two-tower.md](yi-2019-sampling-bias-two-tower.md)) replaces single-sided sampled softmax with in-batch logQ for deep item towers; Huang 2020 ([ebr-facebook-search.md](ebr-facebook-search.md)); Cheng 2016 Wide and Deep.

## Resources

- [PDF](../papers/covington-2016-deep-neural-networks-youtube-recommendations.pdf) · DOI 10.1145/2959100.2959190

# Yi 2019: logQ-corrected in-batch softmax for two-tower retrieval with streaming frequency estimation

> Yi, Yang, Hong, Cheng, Heldt, Kumthekar, Zhao, Wei, Chi (Google). *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*. RecSys '19, Copenhagen (2019). [PDF](../papers/yi-2019-sampling-bias-corrected-two-tower-retrieval.pdf) · DOI: 10.1145/3298689.3346996 (no arXiv; PDF from Google Research publication page) · Code: none found · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann)
- **Funnel stage**: retrieval
- **Status**: read (text layer extracted and read in full; figures 1-5 captions and tables read, plots not visually inspected)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: train a two-tower retriever with a batch (in-batch negatives) softmax, subtract log(p_j) from each logit where p_j is the item's probability of appearing in a batch, and estimate p_j from a stream with a hashed, SGD-style "steps between hits" estimator. (paper, Sec. 3-4)
- **Why it matters for recsys/search**: in-batch negatives are drawn from the power-law item distribution, so popular items are over-penalised as negatives; the correction is one line of loss code. (paper, Sec. 3)
- **Main claim**: correction beats uncorrected batch softmax at every temperature tested, offline on Wikipedia and YouTube, and gave a larger live engagement gain (+0.37% vs +0.20% over production). (paper, Tables 1-3)

## 2. Problem it solves

Large item corpora (10M+), sparse data on tail items, and cold start for fresh content. Deep item towers make sampling many negatives per example expensive, so in-batch negatives are the cheap choice, but they bias the softmax toward the batch sampling distribution. (paper, Sec. 1, 3)

## 3. Method

- Two towers u(x), v(y), score s = <u,v>; L2-normalised embeddings and temperature tau divide the logit ("improves trainability"; tau tuned for recall). (paper, Sec. 3)
- Loss: reward-weighted batch softmax, `s_c(x,y_j) = s(x,y_j) - log(p_j)` applied to all in-batch logits (Eq. 4). Reward r_i is an example weight (e.g. 0 for a click with little watch time, 1 for full watch). (paper)
- Frequency estimator (Alg. 2): hashed arrays A (last step seen) and B (moving average of the step gap delta); p_hat = 1/B[h(y)]. Update B <- (1-a)B + a(t - A). Proposition 4.1 gives bias (decays as (1-a)^t) and a variance bound; higher a adapts faster but adds variance. Needs no fixed vocabulary, works with distributed workers via global step. (paper, Sec. 4)
- Alg. 3: m hash functions, take max of the B_i (count-min-sketch style) to reduce collision over-estimation of frequency. (paper)
- YouTube system: seed-video + watch-history (average of video-id embeddings) query tower, candidate tower with video/channel/topic features, hashed OOV buckets, shared ID embeddings; sequential daily training consuming data oldest to newest; index built from the right tower, tree/quantised-hash MIPS (details glossed). (paper, Sec. 5)

## 4. Data

- Wikipedia English link graph (ref [16] in paper): 5.3M pages, 430M links, 510K title n-grams, 403.4K categories; label = link x->y; 10% of links held out. (paper, Sec. 6.2) Public; not added to datasets.md by me (coordinator decides).
- YouTube: billions of clicks per day over many days; proprietary. 10M-video index, covers >90% of training examples. After a 15-day catch-up, each later day holds out 10% for evaluation; results averaged over 7 days. (paper, Sec. 6.3) Temporal (forward-in-time) with a within-day random 10% holdout.

## 5. Evaluation and results

- Metric: Recall@K against the full corpus (not sampled). (paper, Sec. 6.2) Offline YouTube reward set to 1 for all clicks. (paper)
- Baselines: mse-gramian (MSE on observed pairs plus Gramian regulariser, lambda tuned by line search "best results reported") and plain batch softmax at 3 temperatures. Temperatures were swept for both softmax variants, so the comparison is tuned on both sides. (paper)
- Wikipedia, Table 1 (Recall@10 / @100 / @300): mse-gramian 0.0432 / 0.2027 / 0.3530; best plain (tau=0.07) 0.0643 / 0.3746 / 0.5991; best corrected (tau=0.05) 0.0987 / 0.4835 / 0.7413. Corrected beats plain at each tau. (paper)
- YouTube, Table 2 (Recall@10 / @50): mse-gramian 0.0768 / 0.1338; best plain 0.2728 / 0.4586; best corrected 0.2960 / 0.5322. (paper)
- Live A/B, Table 3: plain +0.20%, corrected +0.37% on an engagement metric vs production (neural nominator added to the nominators). The metric is unnamed and no confidence intervals are given. (paper; author-reported, not independently verified)
- Frequency-estimator simulation (Sec. 6.1): M=1000 items, B=128, H=5000, q_i proportional to i^-2 then switched; multiple hashes at equal bucket budget reduce L1 error; lower a lowers steady error, higher a adapts faster. (paper, Figs. 4-5; read from captions and text only)

## 6. Critical analysis

- Limitations (paper): the offline reward is simplified to 1 because "not obvious" how to evaluate continuous reward offline; adaptive sampling for items with content features is called an open problem; indexing details glossed. (paper)
- Weaknesses I see (my take): the absolute offline gain is large for Wikipedia (about +54% relative Recall@10) but the live gain is a fraction of a percent with no CI. No ablation separating "correction" from "normalisation + temperature". One seed, no variance reported. The correction targets sampling bias only; it does not address false negatives (items the user would like but are in-batch negatives) or exposure bias in the positives. Estimator assumes stationary-ish per-item frequency inside the moving average window.
- What would change my mind: a re-run showing the gain vanishes when plain softmax uses the best temperature and mixed uniform negatives, or when popularity is much less skewed.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: directly supports the Phase 3 two-tower baseline; the correction is the controlled-negatives piece. (my take)
- Transfer to a housing marketplace (my take): listings are perishable and exposure is highly skewed toward a few "hot" listings, so in-batch negatives penalise exactly the listings that are genuinely desirable; logQ prevents the retriever from learning "popular = bad". Streaming frequency (hash on listing id, moving average of step gap) fits churning inventory with no fixed vocabulary, and a new listing's frequency is learnable within a few steps. Batching by city (as in E7.0) changes p_j: the in-batch probability is then conditional on city, so p_j must be estimated per-city-batch or the correction is wrong. Delayed, rare labels (leases) mean clicks/visits are the positives; the frequency of an item as a positive and its frequency in the batch are the same quantity here, which is a subtlety if rewards weight examples. Interference: correction is blind to marketplace supply constraints.
- Hypotheses worth testing:
  1. H: with the logQ correction, Recall@50 of a content-based listing two-tower on temporally split visit data improves over plain in-batch softmax (tuned tau for both) by a relative >=10%. Null: <3%. Matters because it tests whether the Yi result transfers to a skewed but smaller-catalogue domain and prevents shipping an uncorrected popularity penalty.
  2. H: under city-grouped batches, using a global p_j instead of a per-city p_j loses the gain (correction becomes <50% as large). Matters because naive reuse of the global estimator in geo-grouped batches silently mis-corrects.
  3. H: the streaming estimator with a ~ 0.01-0.05 tracks a mid-experiment inventory-popularity shift with lower L1 error than a static batch-count table. Prevents stale frequency after seasonal shifts.

## 8. Related work

- Covington 2016 (sampled softmax with importance weighting, see [covington-2016-youtube-dnn.md](covington-2016-youtube-dnn.md)); Bengio and Senecal 2008 (adaptive importance sampling, the logQ origin); Krichene et al. (mse-gramian baseline); Huang 2020 ([ebr-facebook-search.md](ebr-facebook-search.md)) uses triplet loss with random negatives instead.

## Resources

- [PDF](../papers/yi-2019-sampling-bias-corrected-two-tower-retrieval.pdf) · DOI 10.1145/3298689.3346996

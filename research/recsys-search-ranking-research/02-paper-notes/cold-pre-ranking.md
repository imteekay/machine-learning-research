# COLD: compute-cost-aware, fully online deep pre-ranking

> Zhe Wang, Liqin Zhao, Biye Jiang, Guorui Zhou, Xiaoqiang Zhu, Kun Gai (Alibaba). *COLD: Towards the Next Generation of Pre-Ranking System*. DLP-KDD 2020 workshop (with KDD), arXiv v2 17 Aug 2020 (v1 31 Jul 2020). [PDF](../papers/cold-computing-power-cost-aware-pre-ranking.pdf) · arXiv: 2007.16122 · Code: none found (not inspected) · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems), secondary [Phase 4](../00-plan/roadmap.md#phase-4-feature-interactions-and-deep-ctr-models)
- **Funnel stage**: ranking (pre-ranking, between retrieval and ranking)
- **Status**: read (full text, 8 pages; arXiv v2)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A pre-ranking system that treats serving compute as an optimisable variable. It scores ~10^4 candidates with a 7-layer MLP that uses user, ad and user-ad cross features, instead of a two-tower inner product. Feature groups are chosen with an SE-block importance score under QPS/latency limits, and inference is accelerated (parallelism, column-wise features, FP16 + MPS). Training and serving are fully online. (paper, S1-3)
- **Why it matters for recsys/search**: It reframes pre-ranking as an algorithm-system co-design problem. The two-tower restriction caps expressiveness (no cross features) and forces offline pre-computed vectors, so the model updates slowly. (paper, S1.1, S2.2)
- **Main claim**: Against the production two-tower pre-ranker, COLD gives +6.1% CTR / +6.5% RPM on normal days and +9.1% / +10.8% during Double 11, with GAUC 0.6391 vs 0.6232. (paper, Tables 1-2; author-reported online A/B, not independently verified)

## 2. Problem it solves

(paper) Pre-ranking scores M ~ 10^4 candidates and keeps N ~ hundreds for the ranker, under a 10-20 ms budget (S1, S2). The prior "generation 3" solution (two-tower, offline user and ad vectors, online dot product) has three problems: (i) no user-ad cross features, (ii) vectors take hours to pre-compute, so it adapts slowly to shifts such as Double 11, (iii) switching user and ad index versions across two online systems at the same time is fragile, and a delayed switch hurts quality (S2.2).

## 3. Method

(paper)
- **Model (S3.1)**: GwEN (group-wise embedding network, the "baseModel" of DIN), a 7-layer FCN `Din x 1024 x 512 x 256 x 128 x 64 x 2` over concatenated feature-group embeddings of dim 16, including cross features (S4.1).
- **Flexible architecture via SE block (S3.2, Eq. 2)**: an SE block yields a scalar weight per feature group. The top-K groups are selected, then the candidate is tested offline on GAUC, QPS and RT. The final K is chosen by "several heuristic tries" as the best GAUC under a system constraint. The paper notes the final version was chosen manually by experience (S4.4).
- **Engineering (S3.3)**: split one query into several parallel inference RPCs (a trade-off against duplicated user-side computation); multi-threaded feature computation; column-wise (cache-friendly, SIMD) feature computation, Fig. 5; GPU FP16 inference with a parameter-free `linear_log` input transform to avoid FP16 overflow from sum-pooled features (Eq. 3, Fig. 6); CUDA MPS to cut kernel-launch overhead.
- **Fully online infrastructure (S3.4, Fig. 7)**: both training and serving are online, with no offline vector pre-computation. A/B results take hours instead of days.

## 4. Data

(paper) Proprietary Alibaba display-advertising logs, more than 90 billion training samples (S4.1). No public dataset; the authors say there are "merely public datasets or pre-ranking systems for this task" (S4). Nothing to add to [datasets](../03-data/datasets.md). The split is not described (not stated whether it is temporal; the paper says samples are collected from system logs).

## 5. Evaluation and results

(paper, author-reported)
- **Metrics**: GAUC; a new top-k recall that measures agreement between the pre-ranker's top-k and the ranker's top-m (DIEN, ranked by eCPM = pCTR x bid) from the same candidate set (Eq. 4); QPS and RT (S4.1).
- **Offline (Table 1)**: two-tower GAUC 0.6232 / recall 88%; COLD 0.6391 / 96%; DIEN (the ranker) 0.6511 / 100%.
- **Online A/B (Table 2)**: COLD vs two-tower: normal days +6.1% CTR, +6.5% RPM; Double 11 +9.1% CTR, +10.8% RPM. No sample size, confidence intervals or duration are reported.
- **System (Table 3)**: two-tower 60000+ QPS at 2 ms on a 96-core CPU machine; COLD 6700 QPS at 9.3 ms and DIEN 629 QPS at 16.9 ms, both on one NVIDIA T4. The hardware differs between rows, so QPS is not like-for-like.
- **Cross-feature / cost ablation (Table 4)**: no cross features 6860 QPS / 8.6 ms / GAUC 0.6281; production (partial cross features) 6700 / 9.3 ms / 0.6391; all features 2570 / 10.6 ms / 0.6467.
- **Precision ablation (Table 5)**: FP32 2800 QPS; FP16 3400 (+21%); FP16+MPS 6700 (about 2.4x FP32, the paper says "double").
- **Baselines**: the single baseline is the production two-tower model with a small MLP (200x200x10), emb dim 16. The two-tower baseline is not shown to be tuned beyond being the current production version. Evaluation uses logged candidates, with GAUC rather than sampled-item ranking.

## 6. Critical analysis

- Limitations (paper): the authors say the heuristic choice of K is manual and that other compression methods (pruning, NAS) are applicable but untested (S3.2, S4.4). Details are scoped to one display-ads system and "situations may vary".
- Weaknesses I see (my take):
  - The headline gain confounds three changes (cross features, deeper model, online learning); the paper only partly separates them (Table 4 isolates cross features, not online learning).
  - The two-tower baseline was never given an online-learning variant, and COLD gets 4x hardware-class cost. Online lift therefore reflects cost spent as much as architecture.
  - GAUC differences are small (0.6232 to 0.6391) and no variance is given. The top-k recall improvement of 88% to 96% depends on unspecified k and m.
  - The SE-block importance weights are used for ranking feature groups only; no evidence that SE weights rank groups better than permutation importance or ablation.
  - Pre-ranking scores are for ads with bids; the objective (eCPM alignment with the ranker) may not carry over to organic housing recommendations.
- What would change my mind: an ablation with the two-tower baseline also trained online, and a repeat with variance across runs; a cost-matched two-tower plus late-interaction baseline.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supports the funnel-design thread: each stage must be evaluated by agreement with the downstream stage, and by latency/cost, not only by its own AUC.
- Transfer to a housing marketplace (location, perishable inventory, interference):
  - Housing candidate sets per query are usually much smaller (hundreds to low thousands after geo filter) than 10^4 ads. A GPU cost-aware pre-ranker may be over-engineered; the relevant lesson is the top-k recall against the ranker metric and the feature-group cost/benefit selection. (my take)
  - Perishable inventory (a listing is rented and disappears) is analogous to the new-ad freshness problem: a two-tower index with daily vectors misses new or just-changed listings (price drops, status changes). Online or frequently refreshed features help this. (paper claims COLD is friendlier to new ads, S3.4; my take for housing)
  - Rare delayed labels (rental/lead conversions) make a fully online learner much harder than for clicks; online learning needs fast proxy labels. (my take)
  - Cross features such as user-location x listing-neighbourhood, or budget x price, are exactly what two-tower cannot express. This is the main transfer.
- Hypotheses worth testing:
  1. H1: with cross features of (query geo, price band, listing neighbourhood) a pre-ranker improves top-k recall against the ranker by at least 5 points over a two-tower with the same latency budget. Why: a two-tower cannot express geo-price interactions, so it can drop candidates the ranker would have kept. Null: recall difference under 2 points.
  2. H2: on a toy cascade, a pre-ranker refreshed hourly beats the same model refreshed daily on new-listing recall during a simulated inventory shift. Why: stale pre-ranker vectors systematically under-rank listings that just changed.
  3. H3 (cheap, uses existing harness): SE-style feature-group importance picks the same top-K groups as ablation; if not, the cost-aware selection claim is unreliable.

## 8. Related work

(paper) Cascade ranking for e-commerce search (Liu et al. 2017); YouTube DNN two-tower (Covington 2016); DIN/DIEN (Zhou 2018/2019); SE-Net (Hu 2018); FiBiNET and AutoFIS for feature selection; TDM (Zhu 2018). See also [Practical Lessons (Facebook)](practical-lessons-facebook-ads.md) for the earlier cascade mention and feature-importance pruning.

## Resources

- arXiv: https://arxiv.org/abs/2007.16122 (v2, 17 Aug 2020)
- No official code located. Not inspected.

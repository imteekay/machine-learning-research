# Fast Greedy DPP: O(N^2 M) exact greedy MAP inference for diverse top-N lists

> Chen, Zhang, Zhou. *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity*. NeurIPS 2018 (venue from memory, not verified). [PDF](../papers/chen-2018-fast-greedy-map-dpp.pdf) · arXiv: 1709.05135 (v2 2018-05-26; first posted 2017-09-15) · Code: none inspected

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 8](../00-plan/roadmap.md#phase-8-re-ranking-policy-and-marketplace-objectives)
- **Funnel stage**: ranking (diversification re-rank)
- **Status**: read (extracted from the ar5iv HTML render; local PDF not rendered here, so figures were not viewed and figure curves are described only as the text states them)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A Cholesky-incremental greedy algorithm for DPP MAP inference, plus a sliding-window variant for long lists (paper, Sec. 3-4).
- **Why it matters for recsys/search**: It makes principled relevance-vs-diversity selection cheap enough for serving (sub-millisecond to ~1 ms per request in Table 1).
- **Main claim**: About 100x faster than an exact lazy greedy baseline on synthetic data with no accuracy loss; best relevance-diversity trade-off among compared methods; online +1.33% titles watched, +1.52% watch minutes vs control (paper, Sec. 6.1, Table 2).

## 2. Problem it solves

DPP is an elegant model of repulsion but MAP inference is NP-hard and prior greedy implementations were O(M^4) or approximate, too slow for real-time recommendation (paper, Sec. 1).

## 3. Method

- Kernel L = Diag(r) S Diag(r), r relevance, S = (1+<f_i,f_j>)/2 similarity in [0,1] (paper, Sec. 5, Eq. 11).
- Tunable trade-off: theta*sum(r) + (1-theta)*logdet(S_R); equals a DPP with kernel scaled by exp(alpha r) (paper, Sec. 5, Eq. 13).
- Greedy picks argmax of log d_i^2 with incremental Cholesky updates: O(M^3) unconstrained, O(N^2 M) for N items (paper, Sec. 3, Alg. 1).
- Sliding window: diversity enforced only against the last w-1 items, O(wNM) (paper, Sec. 4, Alg. 2).

## 4. Data

- Netflix Prize: ratings >=4 binarized; 436,674 users, 11,551 movies, 56.4M ratings. Million Song Dataset: 213,949 users, 20,716 songs, 8.5M plays (paper, Sec. 6.2). Both public.
- Split: one (short) or five (long) random held-out items per user; random, not temporal (paper, Sec. 6.2-6.3).
- Candidates: union of 50 nearest items per profile item from an item-based recommender (median |C| about 735 / 811); relevance is aggregated similarity.
- Synthetic: Gaussian features, M 2000-6000, 10 trials (Sec. 6.1).

## 5. Evaluation and results

- Baselines: MMR, MSD, Entropy, Cover (short lists), MMR/MSD (long lists). Tuning of baselines' trade-off parameters is by sweep along the curve (paper, Figs 3-4).
- Metrics: MRR / nDCG for relevance; ILAD/ILMD (intra-list average/min distance) and windowed variants for diversity; PW Recall (App. C). Evaluation over the candidate set, not full catalog ranking.
- Table 1 runtime (ms avg): DPP 0.73 (Netflix), 0.76 (MSD) vs MMR 0.23, MSD 0.21; Entropy 200.7 and Cover 120.2 on Netflix.
- Fig 2: MRR peaks around theta of 0.7 (paper text). Figs 3-4: DPP best trade-off except Cover on Netflix short lists.
- Table 2 online A/B, 4 weeks, 5% of users per arm, top-8: MMR +0.84% titles / +0.86% minutes; DPP +1.33% / +1.52%. Author-reported, no CI, not verified. Theta tuned by authors.

## 6. Critical analysis

- Limitations (paper): weak theoretical guarantee of greedy; theta hand-tuned; numerical issues when d_j near 0; "work in progress" preprint (Sec. 1, 7, App. B).
- Weaknesses I see (my take): speedup measured on synthetic data only; diversity is measured with the same similarity S used to optimize it (circular); no user-level interest model; one online system and no significance; item embeddings define "similar", so quality of S dominates.
- What would change my mind: a diversity metric independent of S (e.g., coverage of held-out categories, long-term retention).

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: tests whether slate-level objectives can be served in the latency budget.
- Transfer to a housing marketplace (my take): similarity S can be geo + price + type, so the kernel penalizes five near-identical listings in one building or block; with unique perishable inventory, redundancy wastes scarce first-page slots and concentrates demand on one listing (interference). Sliding window fits scrolled feeds. Delayed labels mean the theta cannot be tuned on clicks alone. Phase link: [Phase 8](../00-plan/roadmap.md#phase-8-re-ranking-policy-and-marketplace-objectives).
- Hypotheses worth testing:
  - H1: Window-DPP with geo+price similarity raises top-20 neighborhood/price-band coverage at less than 1% relative NDCG loss on a synthetic housing generator; null if NDCG loss exceeds 1% for equal coverage gain vs MMR.
  - H2: In a simulated finite-inventory market, DPP-diversified slates lower per-listing demand concentration (Gini of views) versus pure relevance ranking. Prevents wasted demand on one listing while similar ones sit idle.

## 8. Related work

MMR (Carbonell & Goldstein), Kulesza & Taskar DPP, Wilhelm et al. (YouTube DPP, 2018), Han et al. approximate greedy DPP, Steck calibrated recommendations (see [calibrated-recs](calibrated-recs.md)).

## Resources

- arXiv: https://arxiv.org/abs/1709.05135
- ar5iv render used: https://ar5iv.labs.arxiv.org/html/1709.05135

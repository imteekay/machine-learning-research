# PRM: Transformer re-ranker over the whole list with a pre-trained personalized vector

> Pei, Zhang, Zhang, Sun, Lin, Sun, Wu et al. *Personalized Re-ranking for Recommendation*. RecSys 2019. [PDF](../papers/pei-2019-prm-personalized-reranking.pdf) · arXiv: 1904.06813 (v2, 2019-07-23; first posted 2019-04-15) · Code/data: released E-commerce Re-ranking dataset (link in paper; not inspected)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 8](../00-plan/roadmap.md#phase-8-re-ranking-policy-and-marketplace-objectives)
- **Funnel stage**: ranking (re-ranking, final stage)
- **Status**: read (content extracted from the ar5iv HTML render of v2; the local PDF could not be rendered in this environment, so figures were not viewed directly; numbers below come from that extraction and are worth a spot check against the PDF)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A self-attention re-ranker that takes the ranked list from any base ranker and rescores all items jointly in one forward pass, with a per-user personalized vector (PV) concatenated to each item (paper, Sec. 4).
- **Why it matters for recsys/search**: Pointwise rankers score items independently and ignore list context (what else is on the page). Re-ranking is the cheapest place to model item-item effects and per-user intent.
- **Main claim**: PRM beats DLCM (GRU re-ranker) and LTR re-rankers offline, and the personalized variant gives a large online GMV lift (paper, Tables 3, 5, 6).

## 2. Problem it solves

Learning-to-rank scores each item in isolation, so it misses mutual influence between items in the list (paper, Sec. 1). RNN re-rankers (DLCM, GlobalRerank) lose information over distance; decoder-style re-rankers (Seq2Slate) need n sequential steps, which breaks online latency budgets (paper, Sec. 2).

## 3. Method

- Input: initial list of up to n=30 items, item features X, plus a pre-trained personalized vector PV per item, plus learnable position embedding PE, projected to d (paper, Eq. 3-5).
- Encoder: N stacked Transformer encoder blocks (multi-head self-attention + FFN, residual, layer norm); output is a softmax over items used directly as the new score, so re-ranking is one pass (paper, Eq. 6-9).
- Loss: negative log-likelihood of click labels over the list (paper, Eq. 9).
- PV: hidden vector from a separate click model trained on all platform logs using user history and profile; not trained end-to-end with the re-ranker (paper, Sec. 4.5, Eq. 10).
- Position embedding encodes the order from the initial ranker, so the model is a refinement, not a fresh ranking (my take).

## 4. Data

- Yahoo! Letor (Webscope v2.0): 29,921 requests, 709,877 docs, labels 0-4 binarized with a threshold; impression probability simulated as 1/pos^eta (paper, Sec. 5.1, Table 2). No user features, so no personalized variant.
- E-commerce Re-ranking (released): 743,720 users, 7,246,323 items, 14,350,968 requests, binary clicks from a production recommender (paper, Table 2). CTR is at most about 5%.
- Train/val/test splits, seeds and epochs: not reported (paper). Not added to datasets.md by me (coordinator-owned).

## 5. Evaluation and results

Author-reported:
- Baselines: SVMRank, LambdaMART, DNN LTR (Wide&Deep, production ranker), DLCM. Seq2Slate and GlobalRerank excluded for sequential decoding (paper, Sec. 5.2). Tuning of baselines not documented (my take: unknown).
- Metrics: P@5/10, MAP@5/10/30 offline (full list, not sampled negatives); online PV, IPV, CTR, GMV (paper, Sec. 5.3).
- Yahoo, SVMRank init (Table 3): MAP 62.14 (SVMRank), 64.50 (DLCM), 65.60 (PRM-BASE); LambdaMART init: DLCM 65.24, PRM-BASE 65.72. Gain over DLCM is small (+0.7 to +1.7% relative MAP).
- Ablation (Table 4): removing position embedding is the only notable loss (MAP 65.60 to 64.73); heads and blocks 1-6 barely matter; b=8 overfits.
- E-commerce (Table 5): MAP DLCM 28.19, PRM-BASE 28.85, PRM-Personalized-Pretrain 30.15.
- Online A/B vs DNN LTR with no re-ranker (Table 6): GMV +0.13% DLCM, +0.36% PRM-BASE, +6.65% PRM-Personalized-Pretrain; CTR +0.97 / +1.16 / +2.60%. Author-reported, no CIs or significance tests, not independently verified.
- Attention analysis (Sec. 5.7, Figs 2-3): attention higher between same-category and similar-price items.

## 6. Critical analysis

- Limitations (paper): personalization is two-stage and only evaluated on the proprietary-origin E-commerce data; ablations only on SVMRank lists; diversity not explicitly optimized (Sec. 6).
- Weaknesses I see (my take): no splits/variance reported; Yahoo setup uses simulated impressions; the GMV jump is driven by PV (extra user signal) rather than by list modeling, so the comparison conflates "more features" with "re-ranking"; online baseline has no re-ranker, so the PV model's gain may partly be a better user model that could be fed to the base ranker instead; training on logged clicks of the previous ranker has exposure bias that is not addressed.
- What would change my mind: a re-ranker with PV fed into the base ranker as a control; replication on a public log with real impressions.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: tests whether list-level context adds signal beyond pointwise scores.
- Transfer to a housing marketplace (my take): listings are unique and perishable, so list context means "which other near-identical listings sit on this page" (cannibalization, redundant same-building results), and PV maps to a renter's inferred budget/commute/must-haves. Labels are rare and delayed (visit/proposal, not clicks), so clicks as the re-ranker target risk optimizing the wrong thing; interference between users competing for the same listing is not modeled by a per-user list loss. Phase link: [Phase 8](../00-plan/roadmap.md#phase-8-re-ranking-policy-and-marketplace-objectives).
- Hypotheses worth testing:
  - H1: On a small-N, location-heavy synthetic list generator, a self-attention re-ranker with position embedding beats a pointwise GBDT on list-level NDCG only when item-item interactions (price/location similarity) are present in the generator; null if equal with interaction off. Matters because it separates real list signal from extra features.
  - H2: Gain from PV disappears when the same user features are given to the base ranker (feature-parity control). Prevents attributing feature gain to re-ranking.

## 8. Related work

DLCM (Ai et al. 2018), Seq2Slate, GlobalRerank, DIN (user-conditioned attention), Transformer (Vaswani 2017).

## Resources

- arXiv: https://arxiv.org/abs/1904.06813
- ar5iv render used for extraction: https://ar5iv.labs.arxiv.org/html/1904.06813

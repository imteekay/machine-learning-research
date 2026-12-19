# ESMM: Entire Space Multi-Task Model for post-click conversion

> Ma, Zhao, Huang, Wang, Hu, Zhu, Gai (Alibaba). *Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate*. SIGIR 2018, Ann Arbor. [PDF](../papers/esmm-entire-space-multi-task-model.pdf) · arXiv: [1804.07931v2](https://arxiv.org/abs/1804.07931) (submitted 21 Apr 2018, v2 24 Apr 2018) · DOI: 10.1145/3209978.3210104 · Code: none inspected · Data: [Ali-CCP, Tianchi dataId=408](https://tianchi.aliyun.com/datalab/dataSet.html?dataId=408)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 7](../00-plan/roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking)
- **Funnel stage**: ranking
- **Status**: read (the arXiv v2 is the 4-page SIGIR short paper; fully read, incl. Table 1-2, Fig. 2-3)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Train CTR and CTCVR heads over all impressions, with pCVR as an intermediate product (pCTCVR = pCTR x pCVR) and a shared embedding table. (paper, Eq. 1-3, Fig. 2)
- **Why it matters for recsys/search**: Any downstream-event model (click -> booking, view -> contact) trained only on the clicked subset is evaluated on all candidates at inference: sample selection bias. ESMM removes it without propensity weights.
- **Main claim**: Absolute AUC +2.56% (CVR) and +3.25% (CTCVR) over BASE on the public set; +2.18% / +2.32% on the 8.9B-impression production set. (paper, Table 2, Sec. 3.3; author-reported)

## 2. Problem it solves

(paper) Conventional CVR models train on clicked impressions S_c but score the entire impression space: sample selection bias (Fig. 1). Also data sparsity: CVR training data is ~4% of CTR data (Table 1 ratios). Prior fixes: oversampling, AMAN negative sampling (underestimates), rejection-sampling UNBIAS (numerical instability). Delayed feedback is explicitly out of scope (Sec. 2.2).

## 3. Method

- (paper) Two towers of the same Embedding+MLP structure; embedding dictionary shared (feature-representation transfer). Loss = CE(click, pCTR) + CE(click&conversion, pCTR x pCVR), both over all impressions; no direct CVR loss (Eq. 3).
- (paper) Multiplication form avoids the instability and >1 outputs of DIVISION (pCTCVR / pCTR).
- (paper) Setup: embedding dim 18, MLP 360x200x80x2, Adam, same hyperparameters for all competitors, no per-method tuning beyond sampling rates (AMAN {10,20,50,100}%, oversampling {2,3,5,10}).
- (my take) Identifiability rests on the label chain y -> z; pCVR is only constrained through the product, so calibration of pCVR alone is not guaranteed.

## 4. Data

(paper) Product Dataset: Taobao recommender logs, 48M users, 23.5M items, 8,950M impressions, 324M clicks, 1,774k conversions. Public Dataset (1% sample, 38GB): 0.4M users, 4.3M items, 84M impressions, 3.4M clicks, 18k conversions (Table 1). Public release is the first with sequential click+conversion labels. Split: first half in time = train, second half = test (Sec. 3.1). Access: Tianchi (account may be needed; not verified by me).

## 5. Evaluation and results

- Metric: AUC; CVR task on clicked impressions, CTCVR task on all impressions (pCTR from a shared separately trained CTR net). 10 repeats, mean +- std. Not a ranking metric (no NDCG); no sampled-negatives issue since AUC over test impressions.
- Table 2 (public, author-reported): BASE 66.00 / 62.07; AMAN 65.21 / 63.53; OVERSAMPLING 67.18 / 63.05; UNBIAS 66.65 / 63.56; DIVISION 67.56 / 63.62; ESMM-NS 68.25 / 64.44; ESMM 68.56 / 65.32 (CVR AUC / CTCVR AUC). Std 0.3-0.7, so ESMM vs ESMM-NS CVR gap (0.31) is within ~1 std.
- Fig. 3: gains persist across 1%, 20%, 40%, 100% of production data; all methods improve with more data (read from plot).
- No online A/B reported. BASE = production model (Sec. 3.3).

## 6. Critical analysis

- Limitations (paper): delayed feedback not handled; sub-networks could be swapped for stronger ones.
- Weaknesses I see (my take): AUC-only, absolute AUC gain of ~2 points with tiny conversion base rate (18k positives on public set); no calibration/log-loss reported though pCVR is used for bidding; the "bias elimination" is argued, not measured (no randomized-exposure test set). ESMM-NS vs ESMM is the only isolation of embedding sharing. Impressions are not exposure-randomized, so exposure-selection bias (items never shown) remains.
- What would change my mind: ESMM gap disappearing when the BASE gets a shared pretrained embedding, or against a click-weighted (IPS) baseline on a randomized slice.

## 7. Relevance to my research

- Research proposal: supports the multi-stage funnel / delayed-label hypotheses.
- Transfer to a housing marketplace (my take): the funnel impression -> click -> contact -> visit -> proposal -> lease has the same nested-label structure, but labels beyond contact are rare and delayed by days to weeks; the entire-space trick fixes selection bias, not delay. Unique perishable inventory means a listing can leave before the downstream label arrives, so the "conversion" is censored. Geography: sparsity per city is stronger than in Taobao, so the shared embedding transfer may matter more.
- Hypotheses worth testing:
  1. Training the contact head on all impressions via pCTR x pCVR beats a contact-given-click head on NDCG@k of the final contact objective, by more than seed std, because the inference space includes never-clicked listings (failure prevented: over-ranking listings that look good only conditional on click).
  2. With delayed labels at 7+ day windows, ESMM's gain shrinks vs. a delay-aware baseline (failure prevented: attributing censoring to model quality).
  3. Gain is larger for sparse cities than dense ones (data-sparsity route via shared embedding).

## 8. Related work

Chapelle 2014 (delayed feedback), Zadrozny 2004 (selection bias), Zhang 2016 (bid-aware unbiased learning), Pan 2008 (AMAN), Ruder 2017 (MTL survey). See also [MMoE](mmoe.md), [PLE](ple.md).

## Resources

- [arXiv abs](https://arxiv.org/abs/1804.07931) · [ACM DOI](https://doi.org/10.1145/3209978.3210104)

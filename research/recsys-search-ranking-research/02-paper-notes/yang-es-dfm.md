# ES-DFM: delayed-feedback CVR with elapsed-time sampling and importance weights

> Yang, Li, Han, Zhuang, Zhan, Zeng, Tong. *Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling*. AAAI 2021; arXiv v4 (16 Jul 2021; v1 6 Dec 2020). [PDF](../papers/yang-2020-es-dfm-elapsed-time-sampling.pdf) · arXiv: 2012.03245v4 · Code: https://github.com/ThyrixYang/es_dfm (public Criteo only; not inspected) · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 7](../00-plan/roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking), [Phase 9](../00-plan/roadmap.md#phase-9-evaluation-science-and-marketplace-experiments)
- **Funnel stage**: ranking (streaming/online training of CVR heads)
- **Status**: read (main paper; the supplementary appendix with the bias proof and baseline details was not read)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Streaming CVR training where each click waits an elapsed time e ~ p(e|x) before labeling; positives that arrive later are re-inserted as duplicated positives; a loss reweighted by two learned classifiers (delayed-positive prob p_dp, real-negative prob p_rn) corrects the induced label bias. (paper, Eq. 17)
- **Why it matters for recsys/search**: labels arrive late and positives are rare; waiting gives accurate labels but stale models, not waiting gives fresh but wrong negatives. This paper makes the wait an explicit, tunable distribution. (paper)
- **Main claim**: ES-DFM beats DFM, FSIW, FNC and FNW on AUC, PR-AUC and NLL on Criteo and a private Taobao log, and shows a 7-day online A/B lift. (paper, Table 2, RQ4)

## 2. Problem it solves

A click is a fake negative if conversion time h exceeds elapsed time e at observation; DFM (Chapelle 2014) optimizes the observed rather than true distribution; FNW (Ktena 2019) trains on immediate fake negatives, amplified under traffic shifts such as promotions; FSIW (Yasui 2020) waits but cannot correct labels afterward. (paper, Intro)

## 3. Method

- Observed vs true conditionals: q(y=0|x)=p(y=0|x)+p(y=1|x)p(h>e|x,y=1); q(y=1|x)=p(y=1|x)p(h<=e|x,y=1) (Eq. 2-3); after inserting delayed positives, re-normalized (Eq. 6-7). (paper)
- Importance weights: w for y=1 is 1+p_dp(x); for y=0 is (1+p_dp(x)) p_rn(x) (Eq. 13-14, 17). Both are probabilities in [0,1], argued to limit variance versus ratio-based weights. (paper)
- Weight models f_dp, f_rn are MLPs of the same architecture as the CVR model, trained jointly on a delayed stream (e.g. 30-day delayed labels) with loss masks. (paper)
- Bias analysis (Eq. 18-19): if f_rn is imperfect, the optimum is p(y=1|x) / (p(y=1|x) + p_neg(x) f_rn(x)); bias is larger when the true CVR is high; longer e reduces bias. (paper; proof in unread supplement)
- Implemented p(e|x) as a constant c (Dirac), tuned. (paper, Sec. "Choice of p(e|x)")
- Assumption p(x)~q(x) in Eq. 11 (delayed positives are a small share). (paper)

## 4. Data

- Criteo conversion logs: 60 days, 15,898,883 samples, 3,619,801 conversions, average CVR 0.2269, 9 categorical + 8 continuous features. Public, original Criteo URL broken; authors host a copy in their repo, Criteo terms apply. (paper, Table 1)
- Taobao: 14 days, 9.8e9 samples, 0.32e9 conversions, avg CVR 0.03273; private, not reproducible. (paper, Table 1)
- Split: first half for pre-training, second half for streaming simulation; hourly windows by click time; train on hour t (training data rebuilt with fake negatives), test on hour t+1 using original labels (temporal, not random). (paper)

## 5. Evaluation and results

- Metrics: AUC, PR-AUC, NLL, plus relative metrics R-AUC/R-PR-AUC/R-NLL = fraction of the Vanilla-to-Oracle gap closed. (paper)
- Baselines: Pre-trained, Vanilla finetune, DFM, FNW, FNC, FSIW; Oracle uses true labels. Authors state hyperparameters tuned for all methods; model fixed at MLP [256,256,128]; baseline details only in the supplement. Single MLP architecture only. (paper)
- Table 2, Criteo: ES-DFM AUC 0.8402, PR-AUC 0.6393, NLL 0.3924 vs Vanilla 0.8376 / 0.6288 / 0.4047 and Oracle 0.8450 / 0.6469 / 0.3868. Taobao: 0.8895 / 0.6762 / 0.1112 vs Vanilla 0.8842 / 0.6645 / 0.1141 and Oracle 0.8949 / 0.6875 / 0.1079. Significance via t-test p<0.05 vs best baseline (number of repeated runs not stated in the main text). DFM and FSIW are worse than Vanilla; FNW is the best baseline on PR-AUC/NLL. (paper)
- Gap closed (author-defined): ES-DFM R-AUC 0.356 / R-PR-AUC 0.580 / R-NLL 0.683 on Criteo; 0.495 / 0.509 / 0.468 on Taobao. (paper)
- Fig. 2: best c is about 15 minutes on Criteo (about 35% of conversions observed); c above 1 hour hurts sharply. Fig. 3: under label-swap disturbance of positives, ES-DFM degrades less than FNW and FSIW. Online A/B (7 days, Taobao): AUC +0.3%, CVR +0.7%, GMV +1.8% vs best baseline; author-reported, no CIs given. (paper)

## 6. Critical analysis

- Limitations (paper): p(e|x) is a constant in experiments; the bias is non-zero with imperfect f_rn; assumption p(x)~q(x).
- Weaknesses I see (my take): Criteo best c is minutes (Fig. 2) on a 60-day log, while housing conversions (contact to visit to lease) take days to weeks, so the optimal c and the benefit may differ greatly; the Oracle gap on Criteo is only 0.0074 AUC so R-metrics look large from small absolute AUC moves; DFM's failure to converge may reflect implementation rather than the method; the A/B is private and unreplicable.
- What would change my mind: a replication on Criteo using the released code where FNW tuned with an equal budget matches ES-DFM; or a long-delay setting (days) where ES-DFM's weights have high variance.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: treats rare, delayed labels, the pain point for a Phase 7 conversion/contact head and for Phase 9 label-aware evaluation windows.
- Transfer to a housing marketplace (location, perishable inventory, interference): (my take) delay is long and the listing may vanish before the label arrives (listing rented), so "fake negative" is partly the inventory dying, not a late conversion; elapsed-time e should depend on price/segment and city (the paper itself suggests price-dependent waiting); promotional-spike failure of FNW maps to seasonal move-in surges. Interference: conversions on one listing remove it for others, which this i.i.d. importance-weighting ignores.
- Hypotheses worth testing:
  1. On a synthetic stream with lognormal delays (median days) and a mid-run demand surge, ES-DFM weights close more of the Vanilla-to-Oracle gap than FNW; failure prevented: a model biased toward low CVR during surges.
  2. Tuning a per-segment constant c beats a single global c when delay scales differ by 5x or more; failure prevented: waiting too long for fast segments (stale) or too short for slow ones (fake negatives).
  3. Releasing listing-removed as a distinct label (not a negative) changes the weight models' calibration; tests whether perishable inventory needs a censoring-aware extension.

## 8. Related work

Chapelle 2014 (DFM), Yoshikawa & Imai 2018 (NoDeF), Ktena et al. 2019 (FNW/FNC), Yasui et al. 2020 (FSIW), delayed bandits (Vernade et al. 2020). Conceptually the label-side analogue of IPS in [Joachims 2016](./joachims-propensity-svmrank.md).

## Resources

- arXiv abs: https://arxiv.org/abs/2012.03245
- Supplement (not read): https://github.com/ThyrixYang/es_dfm/blob/master/aaai21_sup.pdf

# Propensity SVM-Rank: unbiased learning-to-rank from position-biased clicks via IPS

> Joachims, Swaminathan, Schnabel. *Unbiased Learning-to-Rank with Biased Feedback*. arXiv v1 (16 Aug 2016, "under review" version; published at WSDM 2017, pp. 781-789). [PDF](../papers/joachims-2016-unbiased-ltr-biased-feedback.pdf) · arXiv: 1608.04468v1 · Code: SVM-Rank with IPS weights "will be available online" (not inspected) · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 9](../00-plan/roadmap.md#phase-9-evaluation-science-and-marketplace-experiments), [Phase 7](../00-plan/roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking)
- **Funnel stage**: ranking (training objective), evaluation (counterfactual)
- **Status**: read (arXiv v1, 4 PDF pages of two-column text; WSDM camera-ready not compared)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A counterfactual framework: treat the click-observation event as missing-not-at-random, weight each observed click by 1/propensity (inverse propensity scoring, IPS), and run ERM on that unbiased risk estimate. Instantiated as Propensity SVM-Rank with a position-based examination model. (paper, Sec. 4-6)
- **Why it matters for recsys/search**: Clicks on a ranking mostly reflect where an item was shown. Training on raw clicks makes the model reproduce the old ranker. IPS gives a consistent objective without randomizing production. (paper)
- **Main claim**: Under the position-based model, the IPS risk is unbiased if p_r > 0 for all ranks (Eq. 5); click noise keeps the risk minimizer unchanged (Sec. 5.2). Naive training has asymptotic bias that more data does not fix; IPS has only variance that more data shrinks (Sec. 7.2). (paper)

## 2. Problem it solves

Implicit feedback is cheap but presentation-biased: clicks over-sample top ranks, click-vs-skip preferences only oppose the presented order, and click models need repeated queries (Sec. 1). The paper wants LTR from observational click logs, non-repeating queries, and no full-traffic randomization. (paper)

## 3. Method

- Counterfactual model: relevance r_i(y) exists for every result, but is only observed where o_i(y)=1. Propensity Q = P(o=1 | x, shown ranking, r). IPS estimate of the loss for any new ranking is unbiased if Q > 0 for relevant results and propensities depend only on observables (Sec. 4). (paper)
- Position-based propensity: P(e=1 | rank) = p_rank; examination = observation; the estimator sums rank(y | S(x)) / p_rank over clicked results (Eq. 5). (paper)
- Click noise: eps+ for relevant, eps- for irrelevant; the order of risk is preserved (Sec. 5.2). (paper)
- Propensity estimation: swap the document at landmark rank k=1 with rank r on a small traffic subset; CTR ratio gives p_r/p_1; only relative values matter (Sec. 5.3). (paper)
- Propensity SVM-Rank: linear scorer, each click is a training example weighted 1/q_j in a one-slack structural SVM; candidate set a few hundred docs from a stage-one ranker (Sec. 6). (paper)
- Variance control: clipping propensities at tau, max{tau, Q} (Sec. 7.2). (paper)

## 4. Data

- Synthetic: Yahoo Learning to Rank Challenge set 1, relevance binarized (ratings 3-4 = relevant), disjoint train/val/test queries from the official split. A production ranker S0 is a Ranking SVM trained on 1% of the full-information training data; clicks simulated with p_r = (1/rank)^eta, default eta=1, eps-=0.1, eps+=1 (about 33% noisy clicks, rank-10 examination 10%). (paper, Sec. 7.1)
- Real: an anonymized live scientific-article search engine; 21 days of clicks from a hand-crafted linear ranker; 1000-dim features; 7 days of swap interventions for propensities (landmark k=1, ranks 1-21, smallest p_r about 0.12). Temporal split: first 16 days train (5,437 click events), last 5 days validation (1,755), then retrain on all 21 days. (paper, Sec. 7.6)
- No new dataset for [datasets](../03-data/datasets.md) beyond Yahoo LTR (access requires a Yahoo Webscope/Kaggle-type agreement; not verified here).

## 5. Evaluation and results

- Metric (synthetic): average rank of relevant results on the full-information test labels (lower is better); skyline = noise-free full-info Ranking SVM; baseline = Naive SVM-Rank (all q=1), plus the production ranker S0. Parameters (C, tau) chosen on a validation set generated with the same click model; IPS estimator used for validation of the propensity model. Full ranking of the candidate set, not sampled. (paper)
- Fig. 1: Naive SVM-Rank learning curve is flat (about 12.1 average rank) while Propensity SVM-Rank approaches the skyline (about 10.4) as clicks grow to 1.7M; at small data (1.7E3 clicks) Naive wins and clipping fixes it. Values read from the plot (my take: approximate). (paper, Fig. 1)
- Fig. 2-3: IPS advantage grows with presentation-bias severity eta and with click noise eps-, up to 0.3 (59.8% of clicks on irrelevant docs). (paper)
- Fig. 4: misspecified propensities help if conservative (overestimating small propensities, assumed eta<1) and hurt if underestimating them (eta>1). (paper)
- Online (Table 1): per-query balanced interleaving, Propensity SVM-Rank vs Prod: 87 wins / 48 losses / 83 ties (two-tailed sign test p=0.001); vs Naive SVM-Rank: 95 / 60 / 102 (p=0.006). Author-reported, one search engine, small query counts. (paper)
- Baselines: the naive and production rankers are the only baselines; no GBDT or deep LTR comparison; linear model only. (paper, my take)

## 6. Critical analysis

- Limitations (paper): propensity model is a simple position-only examination model; trust bias and saliency are mentioned but not evaluated; unbiasedness needs p_r > 0 and unconfoundedness; high variance at small data.
- Weaknesses I see (my take): (1) the real-world result is a few hundred interleaved queries on a niche engine, so effect sizes are noisy; (2) swap interventions cost user experience and the propensity curve is assumed stationary and context-free; (3) pointwise-click risk assumes clicks imply relevance up to noise independent of position (no trust bias); (4) the simulated clicks follow the exact model the method assumes, so Figs. 1-4 test robustness to parameters, not to a wrong model family (except Fig. 4 on eta); (5) the arXiv v1 is the submitted draft and the WSDM version may differ.
- What would change my mind: a deep, feature-rich ranker trained on real logs with only IPS weights failing to beat a position-as-feature baseline; or propensities that are not identifiable from small swaps.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supplies the counterfactual objective behind the position-debiasing claims in Phases 7 and 9; pairs with the propensity-estimation note [agarwal-position-bias-harvesting](./agarwal-position-bias-harvesting.md).
- Transfer to a housing marketplace (location, perishable inventory, interference): (my take) listing grids and maps have non-monotone examination (map pins, "sort by newest"), so a rank-only p_r is wrong; examination likely depends on rank x device x map viewport. Unique perishable inventory means few repeat (query, listing) pairs, which is the regime where this paper's no-repeat-query property helps. Interference: IPS corrects exposure of one listing but not competition between listings for the same renter, so it fixes position bias, not marketplace interference.
- Hypotheses worth testing (each could become an experiment in `../04-experiments/`):
  1. On simulated marketplace sessions with a map+list examination model, a rank-only IPS weight leaves more residual bias than a rank x viewport propensity; failure it prevents: a model that learns "listings at slot 1 are good" and entrenches the incumbent ranker.
  2. Propensity clipping with tau chosen on a validation IPS estimate beats unclipped IPS below roughly 1e5 clicks, matching Fig. 1; matters because housing click volume per city is small.
  3. A position-as-feature-then-zeroed baseline matches IPS on a toy stack (E7.0-style), which would make the cheap method sufficient.

## 8. Related work

Click models (cascade, DBN), BLBF/counterfactual risk minimization (Swaminathan & Joachims 2015), Wang et al. 2016/2018 selection bias in personal search, Schnabel et al. 2016 recommendations as treatments. Follow-up: [Agarwal et al. 2019](./agarwal-position-bias-harvesting.md) for propensity estimation, [Yang et al. 2021](./yang-es-dfm.md) for the delayed-label analogue of IPS.

## Resources

- arXiv abs: https://arxiv.org/abs/1608.04468
- WSDM 2017 version: DOI 10.1145/3018661.3018699 (not accessed; DOI from memory, verify before citing)

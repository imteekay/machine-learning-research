# Intervention Harvesting: position-bias propensities from logs of multiple rankers

> Agarwal, Zaitsev, Wang, Li, Najork, Joachims. *Estimating Position Bias without Intrusive Interventions*. WSDM 2019 (Melbourne); arXiv v1, 12 Dec 2018. [PDF](../papers/agarwal-2018-estimating-position-bias-intervention-harvesting.pdf) · DOI 10.1145/3289600.3291017 · arXiv: 1812.05161v1 · Code: none stated · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 9](../00-plan/roadmap.md#phase-9-evaluation-science-and-marketplace-experiments), [Phase 7](../00-plan/roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking)
- **Funnel stage**: ranking, evaluation
- **Status**: read (arXiv v1 full text, 9 pages)
- **Read on**: 2026-12-19
- **Scope note**: substituted for Zhao et al. 2019 (RecSys, "shallow tower" position bias), whose full text was not accessible (Google Research page has no PDF; ACM returned 403). Only the abstract and secondary summaries were seen for Zhao, so no note was written for it.

## 1. TL;DR

- **What**: A way to estimate position-bias propensities (p_k / p_1) from click logs of two or more historical rankers, treating the different ranks a document receives under different rankers as a "virtual swap experiment", combined with an AllPairs extremum (weighted cross-entropy) estimator. (paper, Sec. 3-4)
- **Why it matters for recsys/search**: IPS-style debiasing (see [Joachims 2016](./joachims-propensity-svmrank.md)) needs propensities; swap experiments degrade UX, and EM click models can be biased by a wrong relevance model. Logs of A/B arms are available for free. (paper)
- **Main claim**: Under the PBM and the condition that query distribution is independent of the ranker (Eq. 1), interventional sets S_{k,k'} give consistent propensity estimates with no relevance model and no extra intervention; AllPairs is more efficient than PivotOne and AdjacentChain. (paper, Props. 1-2)

## 2. Problem it solves

Estimating position propensities without (a) repeated queries (generative PBM), (b) a jointly learned relevance model (regression EM; misspecification biases p), or (c) intrusive randomized swaps. (paper, Sec. 1)

## 3. Method

- PBM: P(C=1 | q,d,k) = p_k rel(q,d). Only relative p_k/p_1 needed. (paper, Sec. 3.1)
- Interventional set S_{k,k'}: (q,d) pairs for which one ranker puts d at k and another at k'. Weights w(q,d,k) = sum_i n_i 1[rank_i = k] correct non-uniform assignment; weighted click rates c^k and non-click rates have expectation p_k * r_{k,k'} (Prop. 1-2), so relevance cancels in the ratio. (paper, Sec. 3.3-3.4)
- Estimators: PivotOne (ratio to rank 1), AdjacentChain (product of adjacent-rank ratios), AllPairs (maximize sum over (k,k') of c log(p_k r_{k,k'}) + non-click log(1 - p_k r_{k,k'}); O(M^2) variables). (paper, Sec. 4)
- Key assumption (Eq. 1): ranker choice independent of query/user; true by construction in A/B tests, must be checked for sequential production rankers. (paper)
- Contextual PBMs are feasible by partitioning data (e.g. navigational vs informational). (paper, Sec. 3.1)

## 4. Data

- Arxiv full-text search: 3 rankers, 53,000 queries and 25,600 clicks, 14 May to 1 Aug 2018, all six conditions collected simultaneously; half for the Swap(1,k) gold standard (ranks 1-21), half for harvesting. (paper, Sec. 5.1)
- Google Drive Search (internal): 877,689 queries over two weeks of April 2018, A/B of production vs a new ranker, top-5 overlay, at most one click per query; gold standard = Swap(k,k+1) + AdjacentChain collected at a different time and ranker (assumed stationary). Internal data, not public. (paper, Sec. 5.2)
- Simulation: Yahoo LTR Challenge relevance judgments, two Ranking SVM rankers with controlled training overlap; n_i = 99,720 queries per ranker default, eta=1, eps-=0.1, M=10, 6 runs. (paper, Sec. 5.3)

## 5. Evaluation and results

- Arxiv (Fig. 1): AllPairs curve mostly inside the gold-standard 95% bootstrap CI (1000 samples) and its CI is substantially tighter than the swap experiment's, with the same number of queries. Only 7.39% of docs shared the same rank across all three rankers, so about 93% contributed. (paper)
- Drive (Fig. 2): AllPairs close to gold standard; regression EM and raw CTR substantially off. Note the CTR baseline ignores relevance confounding. (paper)
- Simulation metric: MSE of inverse relative propensity p_1/p_i (Sec. 5.3). AllPairs recovers the true curve (Fig. 3); AdjacentChain needs at least about one order of magnitude more data for the same MSE (Fig. 4a); error rises when rankers are nearly identical or very dissimilar (candidate sets beyond rank 10); robust to noise (4d) and imbalance (4f); MSE of both methods increases sharply for steep curves (eta large, 4e) because small propensities are inverted and few clicks reach deep ranks. (paper)
- Baselines: PivotOne (not reported), AdjacentChain, EM, CTR. No tuning details for EM given. Full-ranking simulation; real data use logged rankings, no sampled-metric issue. (paper)

## 6. Critical analysis

- Limitations (paper): PBM only (position-only examination); needs rankers that differ in placement; assumes ranker choice independent of query.
- Weaknesses I see (my take): the Drive gold standard was collected at a different time and ranker, so agreement is weaker evidence than Arxiv; Arxiv is a small engine; confidence intervals say nothing about downstream ranking quality (no IPS-trained ranker is evaluated here); with more than 10 candidates the method discards interventions beyond rank M.
- What would change my mind: harvesting from sequential (non-randomized) production rankers showing drift in query mix that biases p_k, in a real log with a known swap gold standard.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: gives a cheap, A/B-log-based way to obtain the p_k needed for IPS in Phase 9 offline evaluation and Phase 7 training.
- Transfer to a housing marketplace (location, perishable inventory, interference): (my take) listings are unique and short-lived, so "same (query, listing) under two rankers" is the only source of interventions and it is available only for listings alive during an A/B overlap; two-sided interference means the A/B condition (Eq. 1) can break: a ranker change shifts which renters see which listings and which supply is consumed. Maps: the propensity should be per surface (list vs map vs carousel).
- Hypotheses worth testing:
  1. In a simulator with two rankers of overlap 0.5-0.9, AllPairs recovers a known two-surface (list + map) examination curve with MSE comparable to Fig. 4; failure it prevents: shipping IPS weights from a wrong curve (Joachims Fig. 4: underestimated small propensities hurt).
  2. With supply consumption (a listing removed after a rental), harvested propensities from sequential rankers become biased relative to a concurrent A/B; matters because it quantifies when Eq. 1 fails in a perishable-inventory market.

## 8. Related work

Joachims et al. 2017 (the IPS framework and swap intervention), Wang et al. 2018 (regression EM, personal search), Ai et al. 2018 (dual learning), Carterette & Chandar 2018. Complements [Joachims 2016](./joachims-propensity-svmrank.md).

## Resources

- arXiv abs: https://arxiv.org/abs/1812.05161
- Zhao et al. 2019 (not read): https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/ (RecSys DOI 10.1145/3298689.3346997)

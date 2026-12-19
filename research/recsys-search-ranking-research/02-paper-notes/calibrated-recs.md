# Calibrated Recs: KL-divergence calibration metric plus greedy submodular re-rank

> Steck. *Calibrated Recommendations*. RecSys 2018 (Vancouver, pp. 154-162). [PDF](../papers/steck-2018-calibrated-recommendations.pdf) (third-party-hosted copy of the ACM paper) · DOI: 10.1145/3240323.3240372 (ACM PDF blocked for automated download) · Code: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 8](../00-plan/roadmap.md#phase-8-re-ranking-policy-and-marketplace-objectives)
- **Funnel stage**: ranking (post-processing re-rank)
- **Status**: skimmed (text extracted from the PDF by a custom stream decoder: prose, section structure, and the experimental setup were read; math symbols, Table 2 values, Figs 1-2 and the Appendix were lost, so numeric results are NOT recorded)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Defines calibration (recommended list's category mix matches the user's history) and a KL-divergence metric, then a greedy re-ranker trading relevance against calibration (paper, Sec. 3-4).
- **Why it matters for recsys/search**: Accuracy-optimal ranking amplifies a user's main interest and crowds out minor ones; this is a list-level property that pointwise training cannot see.
- **Main claim**: Greedy re-ranking improves calibration continuously with only small recall loss for modest weights, and accuracy drops fast only at large weights (paper, Sec. 6, Table 2 text).

## 2. Problem it solves

Top-N by probability is deterministic, so a 70/30 romance/action user gets 100% romance, even under a perfect model; this is shown with thought experiments (class imbalance, varying movie probabilities, LDA) (paper, Sec. 2). Diversity in the min-similarity sense does not target proportionality (Sec. 5.1).

## 3. Method

- p(g|u): genre distribution of the user's history (optionally weighted by recency); q(g|u): distribution of the recommended list, weighted by rank (paper, Sec. 3).
- Metric: KL(p||q~) with smoothing q~=(1-alpha)q+alpha p (small alpha) so zeros are defined; properties: zero at perfect calibration, penalizes dropping rare genres more, prefers less extreme lists (Table 1 compares with BinomDiv and DP) (paper, Sec. 3, 5.1). Exact alpha value lost in extraction.
- Re-rank: MMR-style objective (1-lambda)*score + lambda*(-KL), greedy; greedy on a surrogate submodular function gives the (1-1/e) guarantee; each prefix is greedy-optimal for its length; several category types can be summed (paper, Sec. 4, Appendix).
- Extension: mix p with a prior (uniform or population) to add exploration outside past interests (paper, Sec. 5.1).
- Suggested schedule: small lambda early in the list, larger later (paper, Sec. 6).

## 4. Data

MovieLens 20M, ratings >=4 as implicit plays; about 10M plays, 21k movies, 140k users; genres weighted equally per movie; random 99/1 split (about 100k test plays) (paper, Sec. 6). Public (GroupLens).

## 5. Evaluation and results

- Baseline recommender: weighted 50-d matrix factorization tuned for recall@50 (paper, Sec. 6). Evaluation of recall is on held-out plays; no other baselines, deliberately, since diversity metrics disagree (paper, Sec. 6).
- Qualitative (author-reported): the baseline's KL has a wide spread across users (Fig 1); a user case study shows main genres over-represented and minor genres absent at top-50, fixed by re-ranking (Fig 2). Numbers in Table 2 not recoverable here.
- No online A/B in this paper (my take: none seen in the text I could read).

## 6. Critical analysis

- Limitations (paper): calibration trades off accuracy, expected (Sec. 2.1).
- Weaknesses I see (my take): only offline, one dataset, one base model, one random split; calibration target is the past, which can lock users into history (acknowledged, prior is the fix); assumes reliable category labels; lambda is global.
- What would change my mind: online evidence that calibrated lists change retention, which was reported by later Netflix work, not verified by me.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: formalizes a list-level fairness/coverage objective alongside accuracy.
- Transfer to a housing marketplace (my take): categories can be neighborhoods, price bands, bedrooms; a renter who browsed 70% area A / 30% area B should see both, which prevents the top-N from collapsing to the modal neighborhood when the user is still exploring locations. Caveat: housing intent is often transient (a move has an end), so a history-based p(g|u) goes stale quickly; weights should be recency-heavy and short-window. Delayed rare labels mean calibration cannot be validated by clicks alone. Phase link: [Phase 8](../00-plan/roadmap.md#phase-8-re-ranking-policy-and-marketplace-objectives).
- Hypotheses worth testing:
  - H1: On a synthetic multi-area user simulator, KL-calibrated greedy re-ranking increases held-out coverage of minor areas by at least 20% relative for at most 2% recall@k loss; null if loss exceeds that.
  - H2: Recency-weighted p(g|u) (short half-life) beats uniform-history p(g|u) on held-out area hits when intent drifts. Prevents calibrating to a stale target.

## 8. Related work

Vargas et al. (proportionality / binomial diversity), Santos et al. (xQuAD), Chen et al. DPP (see [fast-greedy-dpp](fast-greedy-dpp.md)), Nemhauser et al. submodular greedy bound, 2025 survey arXiv 2507.02643.

## Resources

- DOI: https://doi.org/10.1145/3240323.3240372
- Third-party-hosted PDF used: https://salanghei.github.io/download/paper/CalibratedRecommendations.pdf

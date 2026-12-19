# PLE: Progressive Layered Extraction for multi-task recommendation

> Tang, Liu, Zhao, Gong (Tencent). *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations*. RecSys 2020 (Best Long Paper), published 2020-09-22. Source (no PDF saved): [ACM DL](https://doi.org/10.1145/3383313.3412236) · DOI: 10.1145/3383313.3412236 · Code: none · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 7](../00-plan/roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking)
- **Funnel stage**: ranking
- **Status**: skimmed (abstract only)
- **Read on**: 2026-12-19

Access note: no open full-text found. The ACM PDF URL returned an HTML page; a third-party mirror link returned HTML; a university teaching slide deck (third-party, Chinese, copying figures/equations from the paper) was accessible and shows the CGC/PLE diagrams and Eq. 2-5 (gate g^k(x)=w^k(x)S^k(x), softmax weights over shared + task-k experts, task tower on top), but it is secondary material and is not treated as the paper. Abstract/metadata came from search-engine summaries of the ACM/OpenAlex records, not read by me on the publisher page. No PDF is saved.

## 1. TL;DR

- **What**: Multi-level experts with explicit task-specific and shared experts; gates at upper levels take lower-level gate fusions as selectors ("progressive routing"). CGC is the single-level version. (paper via abstract + secondary slides)
- **Why it matters for recsys/search**: Targets the "seesaw" where improving one task degrades another under complex, sample-dependent correlation.
- **Main claim**: (abstract, via search summary) outperforms state-of-the-art MTL on a Tencent video-recommendation dataset of ~1 billion samples and is deployed online; NOT VERIFIED: specific metrics/lifts.

## 2. Problem it solves

(paper, abstract) Negative transfer / seesaw in MTL due to loosely correlated or conflicting tasks (the slide deck states the same, secondary).

## 3. Method

(secondary slides) Shared experts + per-task experts; per-task gate over (task-specific + shared) experts (CGC); stacking extraction layers where shared gate sees all experts, task gates see own + shared. NOT VERIFIED: expert counts, joint-loss weighting scheme, training details.

## 4. Data

NOT VERIFIED: abstract mentions a Tencent video dataset (~1B samples; proprietary) and, per my recollection only, public benchmarks. No dataset to add.

## 5. Evaluation and results

NOT VERIFIED: baselines, tuning, metrics, splits, A/B numbers. Do not infer.

## 6. Critical analysis

- Limitations (paper): unreadable.
- Weaknesses I see (my take, provisional): more parameters than MMoE, so gains may partly be capacity; tuning parity with MMoE is unknown; evidence on proprietary data.
- What would change my mind: a parameter-matched MMoE and tuned shared-bottom performing equally on a public multi-task set.

## 7. Relevance to my research

- Transfer to a housing marketplace (my take): explicit task-specific experts matter where one objective (e.g. lease) has far fewer labels and conflicts with an engagement objective (clicks on cheap listings); shared experts could carry geography/price semantics.
- Roadmap: [Phase 7](../00-plan/roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking)
- Hypotheses worth testing:
  1. At matched parameter count, PLE/CGC beats MMoE on the rare late-funnel head only when click and late-funnel labels are weakly correlated (failure prevented: wasting capacity on an architecture whose gain is just parameters).
  2. Seesaw is measurable: report per-task delta vs. single-task baselines and require no task to lose beyond noise.

## 8. Related work

[MMoE](mmoe.md), [ESMM](esmm.md), Cross-stitch, Sluice networks, ML-MMoE (named in the secondary slides).

## Resources

- [ACM DL](https://doi.org/10.1145/3383313.3412236)

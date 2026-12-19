# MMoE: Multi-gate Mixture-of-Experts for multi-task learning

> Ma, Zhao, Yi, Chen, Hong, Chi (Google). *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts*. KDD 2018 (London). Source (no PDF saved): [Google Research page](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) · DOI: [10.1145/3219819.3220007](https://doi.org/10.1145/3219819.3220007) · Code: none inspected · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 7](../00-plan/roadmap.md#phase-7-multi-task-ranking-and-joint-retrieval-and-ranking)
- **Funnel stage**: ranking
- **Status**: skimmed (abstract only)
- **Read on**: 2026-12-19

Access note: the official ACM PDF returned an HTML landing page to my fetch and no open PDF was found (Google page lists none; a third-party mirror link returned an HTML page, not a PDF). Only the abstract on the Google Research page was read. Everything below tagged (paper) is from that abstract; items marked NOT VERIFIED were not read.

## 1. TL;DR

- **What**: Experts shared across tasks, with one softmax gate per task that mixes expert outputs; towers on top. (paper, abstract; architecture details beyond that are my background knowledge, not verified here)
- **Why it matters for recsys/search**: Sharing parameters across objectives (click, dwell, save) cuts serving cost, but hard-shared bottoms hurt when tasks are weakly related. Per-task gates let the model learn task relatedness from data.
- **Main claim**: (paper, abstract) outperforms baselines on synthetic data with controlled task relatedness when tasks are less related; improves trainability under varying data/initialization randomness; gains on a binary classification benchmark and a large-scale Google content recommender.

## 2. Problem it solves

(paper, abstract) Quality of common multi-task models depends on task relatedness; recommenders must optimize several goals at once.

## 3. Method

(paper, abstract) Shared expert submodels, a separate gating network per task. NOT VERIFIED: expert/tower sizes, gate form, loss weighting, load-balancing.

## 4. Data

NOT VERIFIED beyond abstract: synthetic data with tunable task correlation; a "binary classification benchmark"; Google content recommendation system (proprietary). No dataset to add to datasets.md.

## 5. Evaluation and results

NOT VERIFIED: baselines, metrics, tuning, splits, numbers, online results. The abstract gives only qualitative claims.

## 6. Critical analysis

- Limitations (paper): not readable from abstract.
- Weaknesses I see (my take, provisional): the headline synthetic result is a controlled-correlation setting; whether real recsys tasks look like it is untested in the abstract. Proprietary online evidence cannot be reproduced.
- What would change my mind: the full paper's real-data tables showing gate usage differs across tasks; or a tuned shared-bottom matching MMoE.

## 7. Relevance to my research

- Research proposal: Phase 7 multi-task ranking baseline.
- Transfer to a housing marketplace (my take): objectives (contact, visit, lease, quality) are loosely related and have wildly different label rates and delays; per-task gates let sparse late-funnel heads lean on different experts than click. Risk: with rare labels the late-funnel gate may be noisy; expert collapse.
- Hypotheses worth testing:
  1. MMoE beats shared-bottom on the late-funnel head's AUC when its correlation with click is low, with no loss on click (failure prevented: negative transfer from a dominant click task).
  2. Gate entropy per task diverges across tasks on real data (checks that gates are actually used).

## 8. Related work

Shared-bottom (Caruana 1998), MoE (Jacobs 1991). Follow-ups: [PLE](ple.md); [ESMM](esmm.md) for the label-structure angle.

## Resources

- [Google Research page](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) · [DOI](https://doi.org/10.1145/3219819.3220007)

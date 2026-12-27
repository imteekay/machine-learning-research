# The past, present and future of self-driving laboratories (Nat Rev Chem 2026)

> Canty R.B., Abolhasani M. *The past, present and future of self-driving laboratories*. Nature Reviews Chemistry 10, 523–537 (31 Jul 2026). DOI: 10.1038/s41570-026-00847-2 · No code.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (metadata only)
- **Read on**: 2026-12-27

**Evidence caveat**: the article page returned HTTP 503. Bibliographic details are from Crossref. Contents were **not read**. Note that this is a *chemistry* review, so its systems may differ from cell-biology automation.

## 1. TL;DR

- **What**: a review of self-driving laboratories, i.e. closed loops where AI proposes experiments, robots run them and results steer the next round (the roadmap page's description of the topic).
- **Why it matters for the virtual cell**: (my take) Phase 6's closed loop ([E6.3](../04-experiments/closed-loop-and-translation/E6.3-active-learning-loop/), [E6.5](../04-experiments/closed-loop-and-translation/E6.5-active-perturbation-selection/)) is simulated. This review is the reference for what real automation requires (throughput, error handling, autonomy levels).
- **Main claim**: not extracted (not read).

## 2–5. Problem, method, data, results

Not applicable until read. When reading, capture: how autonomy levels are defined, what limits adoption, and what experiment-selection methods are used.

## 6. Critical analysis

- Limitations (paper): unknown.
- Weaknesses I see (my take): chemistry loops have fast, low-noise readouts. Perturbation screens have slow, noisy, batch-confounded readouts, so simulated gains in E6.3/E6.5 may not transfer.
- What would change my mind: evidence of closed loops working with noisy biological readouts.

## 7. Relevance to my research

- Use as the real-world reference when interpreting E6.3/E6.5 results and when writing their limitations.

## 8. Related work

- [Active learning (DrugReflector)](./active-learning-drugreflector.md)
- [AIxBio roadmap mapping](../01-foundations/aixbio-roadmap-mapping.md)

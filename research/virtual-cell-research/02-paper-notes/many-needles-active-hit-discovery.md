# Many needles in a haystack: active hit discovery for perturbation experiments

> Rubbi A., Merchant A., Ogden S., Akbarnejad A., Liò P., Vakili S., Lotfollahi M. *Many Needles in a Haystack: Active Hit Discovery for Perturbation Experiments*. ICML 2026; arXiv 2605.10196 (2026-05-11).

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract only (full text not read).**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Budgeted perturbation screens aim to maximize hits (effect above a threshold); pure exploration wastes budget and Bayesian optimization over-exploits a single optimum. (paper)
- **Approach**: Probability-of-Hit acquisition: rank candidates by posterior probability of exceeding the threshold in sequential experimental design; asymptotic optimality proven. (paper)
- **Results**: On synthetic benchmarks and real immunology data (incl. Schmidt IL-2): up to 6.4% improvement over baselines on Schmidt IL-2; no other numbers in the abstract. (paper)
- **Implications**: Hit-maximization is a distinct objective from model fit.

## 1. TL;DR

- **What**: Acquisition function for hit discovery.
- **Why it matters for the virtual cell**: It formalizes experimental design for screens, the Phase 6 loop; the gain (6.4%) is modest.
- **Main claim**: Probability-of-Hit beats standard acquisition functions for hit discovery. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: A 6.4% gain on one dataset is an upper bound in the abstract; hit threshold choice drives results. (my take) **(my take)**
- What would change my mind: Consistent gains across datasets and thresholds.

## 7. Relevance to my research

- Hypotheses worth testing: *Probability-of-Hit gains shrink as the hit rate rises*.

## 8. Related work

[DrugReflector](./active-learning-drugreflector.md), [Closed-loop review](./closed-loop-target-discovery-virtual-cell.md).

## Resources

- https://arxiv.org/abs/2605.10196

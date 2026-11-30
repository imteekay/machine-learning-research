# Foundation models improve perturbation response prediction

> Cole E., et al. (GenBio AI). *Foundation Models Improve Perturbation Response Prediction*. bioRxiv 2026.02.18.706454 (2026-02-19). Code: github.com/genbio-ai/foundation-models-perturbation

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Only fragments of the abstract (via a mirror/search) were reachable; full text rate-limited. First-author attribution from the search listing.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract fragments)
- **Read on**: 2026-11-30

## Research summary

- **Context**: earlier studies argued FMs do not beat simple baselines. **(paper)**
- **Approach**: build and test ways to combine several foundation models for genetic and chemical perturbation prediction. **(paper)**
- **Results**: some FMs fail to beat simple baselines while others clearly improve predictions; with enough data models approach fundamental performance limits, taken as evidence FMs improve cellular response simulation. **(paper)**
- **Implications**: the "positive case" to compare setups against negative papers. **(roadmap)**

## 1. TL;DR

- **What**: a positive-result paper.
- **Why it matters for the virtual cell**: forces the question "what differs in the setup" (splits, metrics, FM combination, data size).
- **Main claim**: FM combinations improve perturbation prediction. **(paper)**

## 2–5. Problem, method, data, results

Not read.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: "approach performance limits" depends on the noise ceiling definition; compare with [calibrated metrics](./calibrated-metrics-dl-outperform.md). **(my take)**
- What would change my mind: gains persisting under Systema-style corrected metrics and a linear baseline pretrained on perturbation data.

## 7. Relevance to my research

- Hypotheses worth testing: *the positive result disappears when baselines include a linear model pretrained on another perturbation dataset* (see [linear baselines](./deep-learning-vs-linear-baselines.md)).

## 8. Related work

[PertEval-scFM](./perteval-scfm.md), [Deep learning vs linear](./deep-learning-vs-linear-baselines.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.02.18.706454v1

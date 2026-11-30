# Empirical evaluation of single-cell foundation models for predicting cancer outcomes

> Elmarakeby H., Roman A., Johri S., Van Allen E. M. *Empirical Evaluation of Single-Cell Foundation Models for Predicting Cancer Outcomes*. bioRxiv 2025.10.31.685892 (2025-11-03) · PMC12637420

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from search excerpts; the source's own scope numbers disagree (abstract: nine models, three baselines, six tasks; full text: twelve models, three baselines, seven tasks).**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: scFMs are proposed for cancer analysis.
- **Approach**: Systematic evaluation of single-cell foundation models against simpler baselines on cancer-specific tasks (e.g. breast-cancer subtype prediction; treatment-effect identification in breast and lung cancer). (paper)
- **Results**: FMs perform well on tumor-microenvironment cell annotation but offer little advantage over simpler methods for patient-level clinical and biological outcomes; the authors call for methodological innovation and larger cohorts. (paper)
- **Implications**: An honest test of clinical value: FMs help cell-level labeling, not patient outcomes.

## 1. TL;DR

- **What**: Negative clinical-utility result.
- **Why it matters for the virtual cell**: Directly tests the Phase 6 hypothesis that FM representations add value beyond baselines.
- **Main claim**: scFMs give little advantage for patient-level outcomes. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Scope inconsistent across versions; small cohorts limit power. (my take) **(my take)**
- What would change my mind: Positive outcome gains replicated in a larger cohort with calibrated baselines.

## 7. Relevance to my research

- Hypotheses worth testing: *Patient-level outcome AUROC from scFM embeddings is within noise of pseudobulk + clinical covariates*.

## 8. Related work

[CAR T scFM](./scfm-car-t-response.md), [CancerFoundation](./cancerfoundation.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12637420/

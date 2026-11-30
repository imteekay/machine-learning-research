# Active learning framework leveraging transcriptomics identifies modulators of disease phenotypes (DrugReflector)

> DeMeo B., et al. (Cellarity / Shalek lab). *Active learning framework leveraging transcriptomics identifies modulators of disease phenotypes*. Science (2025-10-23). DOI: 10.1126/science.adi8577

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Science page 403; summary from the Shalek Lab abstract page, a Cellarity press release and a Nature Reviews Drug Discovery highlight excerpt (abstract level).**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Phenotypic screens are costly; transcriptomic signatures can guide selection.
- **Approach**: DrugReflector: an active deep-learning framework trained to predict small-molecule modulators from compound-induced transcriptomic signatures, refined by closed-loop experimental feedback. (paper)
- **Results**: 13–17× increase in phenotypic hit rate across two hematological discovery campaigns. (paper)
- **Implications**: A real-world closed loop with a large hit-rate gain.

## 1. TL;DR

- **What**: Active learning for phenotypic screens.
- **Why it matters for the virtual cell**: Direct evidence that a model-in-the-loop design raises hit rates, the Phase 6 closed-loop claim.
- **Main claim**: Active learning with transcriptomic signatures raises hit rates 13–17×. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Baseline is presumably random/standard screening, not a competitive model; 'hit' definition and campaign size not read. (my take) **(my take)**
- What would change my mind: A comparison against a strong non-active baseline at equal budget.

## 7. Relevance to my research

- Hypotheses worth testing: *active selection beats a one-shot predictor trained on the same initial data*.

## 8. Related work

[Many needles](./many-needles-active-hit-discovery.md), [PertAdapt](./pertadapt-closing-the-loop.md).

## Resources

- https://shaleklab.com/publication/active-learning-framework-leveraging-transcriptomics-identifies-modulators-of-disease-phenotypes/

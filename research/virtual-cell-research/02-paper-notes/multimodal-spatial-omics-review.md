# Multimodal spatial omics: from data acquisition to computational integration

> Isik E. B., et al. (Univ. Manchester; Rattray M., Georgaka S.). *Multimodal Spatial Omics: From Data Acquisition to Computational Integration*. arXiv 2601.12381 (2026-01-18); roadmap cites Patterns 2026 (journal version unconfirmed).

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Publisher page 403; summary from the arXiv listing excerpts. Body not read.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: spatial omics now spans many modalities. **(paper)**
- **Approach**: review from experimental generation to computational analysis to challenges; contrasts *co-profiling* (multiple modalities from the same section, no co-registration needed, exact spatial correspondence) with *serial-section* workflows. **(paper)**
- **Stated challenge**: differences in scale, resolution and modality make integration hard. **(paper)**
- **Implications**: co-profiled data are the clean ground truth for cross-modal training. **(my take)**

## 1. TL;DR

- **What**: a technology + integration review.
- **Why it matters for the virtual cell**: helps pick which spatial datasets give true pairs (co-profiled) versus approximate pairs (serial sections).
- **Main claim**: integration depends on acquisition design. **(paper)**

## 2–5. Problem, method, data, results

Review; not read.

## 6. Critical analysis

- Weaknesses I see: unknown beyond abstract. 
- What would change my mind: n/a.

## 7. Relevance to my research

- Train cross-modal models on co-profiled data; treat serial-section pairs as noisy labels.
- Hypotheses worth testing: *alignment trained on serial sections degrades more at tissue borders than in interiors because of registration error*.

## 8. Related work

[SWITCH](./switch-spatial-multiomics.md), [SpaTranslator](./spatranslator.md).

## Resources

- https://arxiv.org/abs/2601.12381

# RisQ: learning the shared structure of human health across diseases, modalities and time

> Hager P., Roth B., Bühler N., ..., Schnabel J. A., Adams L., Rueckert D., Theis F. J., Casale F. P. *Learning the shared structure of human health across diseases, modalities, and time* (RisQ). medRxiv 2026.07.07.26357373 (2026-07-09) · code: github.com/RisQ-Lab/RisQ (not fetched)

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract only (read by a fetch agent); not peer-reviewed.**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Risk models treat diseases independently or use few inputs.
- **Approach**: A unified representation of health across diseases, modalities and time, queried in natural language to estimate risk for arbitrary diseases and horizons; trained and validated on 488,170 UK Biobank participants and evaluated without retraining on 257,538 All of Us participants. (paper)
- **Results**: Outperforms disease-specific models, multi-disease frameworks and tabular foundation models (no numbers in the abstract); gene-level loss-of-function links to cross-disease risk profiles (HBB, SLC22A12, CASR, LDLR). (paper)
- **Implications**: A patient-level model; not a cell model.

## 1. TL;DR

- **What**: Patient-level multi-modal health model.
- **Why it matters for the virtual cell**: It is the 'virtual patient' end of the cell→tissue→patient ladder; shows what a patient-level baseline looks like.
- **Main claim**: Shared structure across diseases improves risk prediction. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Population-level cohorts, not mechanistic; no cell-level link yet; numbers not read. (my take) **(my take)**
- What would change my mind: A multi-task linear baseline matching RisQ.

## 7. Relevance to my research

- Hypotheses worth testing: *cell-level virtual-cell features add predictive value on top of RisQ-style patient embeddings for treatment response*.

## 8. Related work

[AI-driven digital organism](./ai-digital-organism.md), [scFM cancer outcomes](./scfm-cancer-outcomes-evaluation.md).

## Resources

- https://www.medrxiv.org/content/10.64898/2026.07.07.26357373v1

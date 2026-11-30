# EVA: a foundation model advancing translational drug development in immuno-inflammation

> Scienta team. *EVA: a Foundation Model Advancing Translational Drug Development in Immuno-Inflammation*. bioRxiv 2025.05.02.651839; later arXiv versions: *EVA: Towards a universal model of the immune system* (2602.10168); NeurIPS 2026 poster 'When Transcriptomic Foundation Models Scale' (EVA-RNA)

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from search excerpts; the versions describe different scopes (50M-parameter RNA model in the preprint; 60M EVA-RNA weights released; 440M multimodal model = 300M expression + 85M histology encoder + 55M fusion head in the arXiv version) and I did not verify authorship.**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Immune-mediated diseases need translational models across drug-development stages.
- **Approach**: RNA-seq immunology atlas pretraining (EVA-RNA: 545k human and mouse samples); arXiv version adds a histology encoder and fusion head and a benchmark of 39 tasks across the drug-development pipeline. (secondary)
- **Results**: Claims SOTA on each task category vs other biological FMs; one summary cites treatment-outcome AUROC 0.650 vs scGPT. (secondary, unverified)
- **Implications**: Immuno-inflammation is the most likely first clinical use; EVA combines expression and histology.

## 1. TL;DR

- **What**: Immune-focused multimodal FM.
- **Why it matters for the virtual cell**: A concrete multimodal (RNA + H&E) patient-level model in a disease area aligned with the roadmap's immunology priority.
- **Main claim**: Domain-focused FMs improve translational tasks. (secondary)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Versions disagree on scope; AUROC 0.650 is modest and company-authored preprint results are unverified. (my take) **(my take)**
- What would change my mind: Independent replication against linear baselines.

## 7. Relevance to my research

- Hypotheses worth testing: *an AUROC of 0.65 for treatment outcome does not exceed a pseudobulk logistic-regression baseline*.

## 8. Related work

[scDrugMap](./scdrugmap.md), [RisQ](./risq.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.05.02.651839v1

# PerturBase: a catalog of single-cell perturbation datasets

> Wei Z., Si D., Duan B., Gao Y., Yu Q., Zhang Z., Guo L., Liu Q. *PerturBase: a comprehensive database for single-cell perturbation data analysis and visualization*. Nucleic Acids Research 53(D1):D1099 (2025). DOI: 10.1093/nar/gkae858

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Abstract + intro verbatim; methods/results from a model summary (flagged).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: CRISPR and chemical perturbation single-cell datasets are large, heterogeneous and hard to reuse. **(paper)**
- **Gap**: a harmonized catalog with consistent processing. **(paper)**
- **Approach**: "Dataset" and "Perturbation" modules; QC, denoising, DE, functional analysis, perturbation relationships; summary: Scanpy processing, Mixscape denoising, five DE methods (scMAGeCK, GSFA, SCEPTRE, Wilcoxon, t-test). **(paper / summary)**
- **Results**: 122 datasets from 46 studies (115 single-modal, 7 multi-modal), 24,254 genetic and 230 chemical perturbations, ~5M cells, human and mouse. Case studies: Papalexi (IFNGR1/2, JAK2, STAT1 knockouts cluster apart from IRF1) and Srivatsan (188 compounds in A549, K562, MCF7). **(paper / summary)**
- **Implications**: a lookup for choosing evaluation datasets beyond K562. **(my take)**

## 1. TL;DR

- **What**: a perturbation-dataset database.
- **Why it matters for the virtual cell**: eval design needs diverse datasets; the catalog shows what exists and how each was processed.
- **Main claim**: harmonized processing and visualization make datasets comparable. **(paper)**

## 2–5. Problem, method, data, results

As above; no predictive model.

## 6. Critical analysis

- Limitations (summary): arbitrary 5-count sgRNA threshold; HVG filtering can drop perturbation-specific DEGs; batch effects and cell-cycle confounding; protein and multi-modal data not analysed. **(summary)**
- Weaknesses I see: harmonized processing may differ from the original; licensing not stated in the text read. **(my take)**
- What would change my mind: re-derived results matching the original studies.

## 7. Relevance to my research

- Use to pick held-out *datasets* (not just held-out perturbations) for OOD evaluation.
- Hypotheses worth testing: *models trained on one cell type fail on others more than on new perturbations of the same cell type*.

## 8. Related work

[Pertpy](./pertpy.md), [Replogle 2022](./replogle-2022-genome-scale-perturb-seq.md).

## Resources

- https://academic.oup.com/nar/article/53/D1/D1099/7815638

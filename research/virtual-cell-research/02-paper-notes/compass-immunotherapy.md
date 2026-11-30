# Compass: generalizable AI predicts immunotherapy outcomes across cancers and treatments

> Shen et al. *Generalizable AI predicts immunotherapy outcomes across cancers and treatments*. Nature Medicine (2026-07-03). DOI: 10.1038/s41591-026-04502-7 · medRxiv 2025.05.01.25326820 · PubMed 40385399

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Journal page gated; summary from the medRxiv/PubMed abstract and news pieces; final-version wording may differ.**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Checkpoint-inhibitor response is hard to predict from single biomarkers.
- **Approach**: Compass: pan-cancer foundation model on bulk tumor transcriptomes with a concept-bottleneck design through 44 immune concepts; pretrained on 10,184 tumors across 33 cancer types. (paper)
- **Results**: Evaluated in 16 independent cohorts (1,133 patients per a news summary); beat 22 baselines (precision, MCC, AUPRC); generalized to unseen cancer types and treatments; stratified responders had longer overall survival (HR 4.7). Authors say it is a research model needing prospective validation and must not be used alone to deny immunotherapy. (paper)
- **Implications**: Concept bottlenecks give interpretable patient-level prediction.

## 1. TL;DR

- **What**: Interpretable bulk-RNA response model.
- **Why it matters for the virtual cell**: A patient-level clinical claim with interpretable intermediate concepts, the kind of output Phase 6 wants.
- **Main claim**: Generalization across cancers/treatments via immune concepts. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Retrospective cohorts; bulk RNA, so no cell-level resolution; baseline definitions (22) not read. (my take) **(my take)**
- What would change my mind: Prospective validation or a pseudobulk+clinical-covariate baseline matching it.

## 7. Relevance to my research

- Hypotheses worth testing: *a concept-bottleneck from single-cell-derived immune concepts matches Compass's bulk-derived concepts*.

## 8. Related work

[BulkFormer](./bulkformer.md), [scFM cancer outcomes](./scfm-cancer-outcomes-evaluation.md).

## Resources

- https://pubmed.ncbi.nlm.nih.gov/40385399/

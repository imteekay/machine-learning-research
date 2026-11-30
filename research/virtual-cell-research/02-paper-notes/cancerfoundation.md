# CancerFoundation: a scRNA-seq foundation model to decipher drug resistance in cancer

> Theus A., Barkmann F., Wissel D., Boeva V. *CancerFoundation: A single-cell RNA sequencing foundation model to decipher drug resistance in cancer*. bioRxiv 2024.11.01.621087 (NeurIPS 2024 workshop, listed as 'CancerGPT') · code: github.com/BoevaLab/CancerFoundation

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from search excerpts.**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: General scFMs are trained mostly on healthy cells.
- **Approach**: Trained exclusively on malignant cells (~1M cells) with tissue- and technology-aware oversampling and domain-invariant training for underrepresented cancer types and technologies. (paper)
- **Results**: Reported to outperform other scFMs on zero-shot batch integration and drug-response prediction, with gains for unseen cell lines and drugs. (paper)
- **Implications**: Domain-specific pretraining may beat scale for disease contexts.

## 1. TL;DR

- **What**: Cancer-specific scFM.
- **Why it matters for the virtual cell**: A disease-specific corpus is an alternative to universal models; baseline strength (PCA) unreported in excerpts.
- **Main claim**: Malignant-only pretraining improves drug-response transfer. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Baselines/numbers not read; ~1M cells is small; possible overlap of cell lines between train and test. (my take) **(my take)**
- What would change my mind: Gains persisting over PCA/linear baselines on a held-out cell-line and held-out-drug split.

## 7. Relevance to my research

- Hypotheses worth testing: *malignant-only pretraining beats generic pretraining on held-out-drug response only for cell lines with matching lineage*.

## 8. Related work

[scDrugMap](./scdrugmap.md), [scFM cancer outcomes](./scfm-cancer-outcomes-evaluation.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2024.11.01.621087v1

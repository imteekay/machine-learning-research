# Benchmarking transcriptomics foundation models for perturbation analysis: one PCA still rules them all

> Bendidi I., Whitfield S., Kenyon-Dean K., Ben Yedder H., El Mesbahi Y., Noutahi E., Denton A. K. (Valence Labs / Recursion). *Benchmarking Transcriptomics Foundation Models for Perturbation Analysis: one PCA still rules them all*. arXiv 2410.13956 (v2, Nov 2024); NeurIPS 2024 AIDrugX workshop.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read abstract + HTML verbatim to §4 and Table 2; appendix summary-level.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (method-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: scGPT, Geneformer, CellPLM, UCE used as perturbation embeddings. **(paper)**
- **Gap**: compare against PCA and scVI on perturbation tasks. **(paper)**
- **Approach**: batch mixing (iLISI), linear probing, kNN, perturbation consistency, known-relationship recall (CORUM, HuMAP, Reactome, SIGNOR, StringDB), Spearman reconstruction, "Structural Integrity"; embeddings post-processed by centering/scaling or TVN. Datasets: Replogle 2022 (K562 CRISPRi, 1.98M cells), L1000 CRISPR (bulk), Joung 2023 (training only). **(paper)**
- **Results (Table 2, best post-processing)**: Replogle linear top-1: PCA 0.033, scVI 0.016, random 0.001, Geneformer 0.002, scGPT 0.004; CORUM recall: scVI 0.503, PCA 0.450, UCE 0.366, scGPT 0.389, Geneformer 0.149; Spearman: scVI 0.265, PCA 0.215, UCE 0.172, scGPT 0.180; L1000 Spearman: scVI 0.928, PCA 0.882, Geneformer 0.748. **(paper)**
- **Implications**: PCA/scVI beat FMs on most tasks; FMs mix batches well but recover biology poorly. **(paper)**

## 1. TL;DR

- **What**: a PCA-centered FM benchmark.
- **Why it matters for the virtual cell**: sets the representation baseline for Phase 4 and the likelihood point (ZINB vs Poisson best by assay, so assay-aware likelihoods).
- **Main claim**: simple baselines beat transcriptomic FMs. **(paper)**

## 2–5. Problem, method, data, results

As above. Appendix linear top-1 values are on a different scale than Table 2 (PCA 3.27 vs 0.033); cite Table 2.

## 6. Critical analysis

- Limitations (from reading): two datasets; iLISI can reward noise; scVI erratic on L1000; small differences on some metrics. **(my take)**
- Weaknesses I see: no mean/linear-regression baseline in the read text. **(my take)**
- What would change my mind: FMs matching PCA on recall after fine-tuning.

## 7. Relevance to my research

- Always include PCA and scVI in any embedding comparison (E2.1 does).
- Hypotheses worth testing: *the FM–PCA gap on known-relationship recall shrinks after perturbation-specific fine-tuning*.

## 8. Related work

[Zero-shot scFM limitations](./zero-shot-scfm-limitations.md), [Simple models beat scFMs](./simple-models-beat-scfms.md).

## Resources

- https://arxiv.org/abs/2410.13956

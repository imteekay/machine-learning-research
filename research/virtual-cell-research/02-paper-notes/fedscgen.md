# FedscGen: privacy-preserving federated batch effect correction of scRNA-seq data

> Bakhtiari M., Bonn S., Theis F., Zolotareva O., Baumbach J. *FedscGen: privacy-preserving federated batch effect correction of single-cell RNA sequencing data*. Genome Biology 26:216 (2025). DOI: 10.1186/s13059-025-03684-6 · PMC12285155 · FeatureCloud app

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Publisher page gated; summary from search excerpts.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (excerpts)
- **Read on**: 2026-11-30

## Research summary

- **Context**: batch correction needs pooled data, but sharing is limited by genomic privacy. **(paper)**
- **Gap**: a correction method that does not pool raw data. **(paper)**
- **Approach**: scGen's VAE extended with secure multiparty computation; two workflows: training the VAE federatedly, then correction by computing mean latent features per shared cell type; the correction workflow also supports adding new studies. **(paper)**
- **Results**: on Human Pancreas it matches centralized scGen on NMI, GC, ILF1, ASW_C, kBET and EBM. **(paper)**
- **Implications**: multi-hospital integration without moving data. **(my take)**

## 1. TL;DR

- **What**: federated scGen.
- **Why it matters for the virtual cell**: clinical corpora cannot be pooled; this shows batch correction can be federated at near-centralized quality.
- **Main claim**: federation + SMPC retains correction quality. **(paper)**

## 2. Problem it solves

Privacy-preserving integration.

## 3. Method

Latent mean per cell type, aggregated under SMPC; scGen-style latent arithmetic.

## 4. Data

Human Pancreas benchmark and others (not read).

## 5. Evaluation and results

Parity with centralized scGen on scIB-type metrics.

## 6. Critical analysis

- Limitations: relies on shared cell-type labels across sites. **(my take, from the described design)**
- Weaknesses I see: scIB metrics (partly silhouette-based) are the yardstick; SMPC does not stop leakage from the *output* (see [leakage note](./sc-count-matrix-privacy-leakage.md)). **(my take)**
- What would change my mind: a held-out donor re-identification test on corrected outputs.

## 7. Relevance to my research

- Candidate recipe when Phase 6 clinical data stays at hospitals.
- Hypotheses worth testing: *corrected FedscGen outputs are no more donor-identifiable than centralized-scGen outputs*.

## 8. Related work

[scGen](./scgen.md), [CLIFTI-GPT](./clifti-gpt.md), [silhouette shortcomings](./silhouette-shortcomings.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12285155/

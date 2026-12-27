# Perturb-multiome: TF networks disproportionately enrich for heritability of blood cell phenotypes

> Martin-Rufino J. D., et al. (Sankaran lab, Dana-Farber / Boston Children's, with Lander lab). *Transcription factor networks disproportionately enrich for heritability of blood cell phenotypes*. Science 388:52–59 (2025). PMC12168499 · Preprint: bioRxiv 2024.09.09.611392

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Science page blocked (403); summary from press releases and search excerpts. First-author initials/other authors not verified.**

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (secondary sources)
- **Read on**: 2026-11-30

## Research summary

- **Context**: TFs shape differentiation, and most trait variants lie in noncoding accessible chromatin. **(paper)**
- **Gap**: connect TF perturbation to chromatin accessibility and expression in the same cell. **(paper)**
- **Approach**: *Perturb-multiome*: CRISPR perturbation of master TFs in primary human hematopoietic stem and progenitor cells with joint single-cell chromatin accessibility and gene expression, focused on erythropoiesis (nearly half of blood-trait variants associate with the erythroid lineage). **(paper)**
- **Results**: variants in TF-sensitive accessible regions make up <0.3% of the genome but show ~100-fold enrichment for blood cell phenotype heritability, well above other accessible regions; these regions also harbor mutations linked to blood disorders. **(paper, via press)**
- **Implications**: perturbation + ATAC data define regulatory function, not just accessibility. **(my take)**

## 1. TL;DR

- **What**: joint ATAC+RNA readout of TF knockouts in primary cells.
- **Why it matters for the virtual cell**: it is "the dataset that tests the Master's hypothesis most directly" (roadmap): ATAC context + perturbation → RNA response, with a disease-genetics link.
- **Main claim**: TF-sensitive accessible regions concentrate trait heritability. **(paper)**

## 2. Problem it solves

Separating regulatory from merely accessible chromatin.

## 3. Method

Perturb-multiome in primary HSPCs; details not read.

## 4. Data

Primary human HSPC erythroid differentiation, multiome + guides. Add to [datasets](../03-data/datasets.md) when the exact accession is confirmed.

## 5. Evaluation and results

Heritability enrichment (stratified analyses) rather than model benchmarking.

## 6. Critical analysis

- Limitations: one lineage and a limited TF set; primary-cell data scale small relative to K562 screens *(my take, from the described scope)*.
- Weaknesses I see: a small TF panel limits ML training; may serve best as an evaluation set. **(my take)**
- What would change my mind: model results replicated on a second lineage.

## 7. Relevance to my research

- The test bed for the Master's H1: does ATAC conditioning reduce held-out-TF error?
- Hypotheses worth testing: *TF-sensitive accessible regions are predicted better by RNA+ATAC than RNA-only for held-out TFs* ([E3.1](../04-experiments/multiomics-chromatin/E3.1-atac-regulatory-info/README.md), [E3.3](../04-experiments/multiomics-chromatin/E3.3-chromatin-predicts-response/README.md)).

## 8. Related work

[GET](./get-general-expression-transformer.md), [ChromBERT](./chrombert.md), [scCLIP](./scclip.md).

## Tested in this repo (E3.3, E4.1)

Measured baseline ATAC (per cell type × day) added to an RNA context did not lower OOD error for unseen TFs or unseen states (E4.1, H1 rejected at 16 contexts); non-lineage TFs gained a little, lineage TFs lost. See [E4.1](../04-experiments/perturbation-and-causality/E4.1-context-conditioned-perturbation/README.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12168499/

# GenePT: simple and effective embedding model for single-cell biology built from ChatGPT

> Chen Y., Zou J. *Simple and effective embedding model for single-cell biology built from ChatGPT*. Nature Biomedical Engineering (2024-12-06). DOI: 10.1038/s41551-024-01284-6 · Preprint: *GenePT: a simple but effective foundation model for genes and cells built from ChatGPT* (bioRxiv 2023.10.16.562533)

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Journal page gated; summary from search excerpts (abstract level).**

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: scFMs need expensive pretraining on millions of cells. **(paper)**
- **Gap**: can text knowledge alone give gene and cell embeddings? **(paper)**
- **Approach**: embed NCBI gene summaries with GPT-3.5 (later text-embedding-3-large) to get gene embeddings; cell embeddings by (a) expression-weighted average of gene embeddings or (b) a sentence embedding of gene names ordered by expression. **(paper)**
- **Results**: comparable or better than models pretrained on millions of cells on gene-property and cell-type tasks; no pretraining or curation needed. Embeddings on Zenodo. **(paper)**
- **Implications**: text gives a free gene prior, usable for unseen perturbation targets. **(my take)**

## 1. TL;DR

- **What**: LLM text embeddings of genes as the foundation.
- **Why it matters for the virtual cell**: a perturbation model needs a representation for *unseen* knocked-out genes; GenePT provides one without expression data. Used inside [scGenePT](./scgenept.md) and as a baseline for GEARS-style priors.
- **Main claim**: simple text embeddings match pretrained scFMs on some tasks. **(paper)**

## 2–5. Problem, method, data, results

Not read in detail; benchmark tasks not enumerated in the excerpts.

## 6. Critical analysis

- Limitations: not read.
- Weaknesses I see: gene summaries are dominated by well-studied genes (literature bias), so embeddings are better for popular genes; knowledge may leak benchmark labels. **(my take)**
- What would change my mind: performance stratified by gene annotation depth.

## 7. Relevance to my research

- Cheap perturbation embedding baseline for [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md): text embedding vs co-expression embedding vs shuffled.
- Hypotheses worth testing: *text embeddings generalize to unseen knockouts worse for poorly annotated genes*.

## 8. Related work

[scGenePT](./scgenept.md), [LangPert](./langpert.md), [Cell2Sentence](./cell2sentence.md).

## Resources

- https://doi.org/10.1038/s41551-024-01284-6 · https://zenodo.org/records/10833191

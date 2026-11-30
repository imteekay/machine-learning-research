# Single-cell metadata as language (blog)

> Svensson V. *Single-cell metadata as language*. nxn.se blog, 2024-02-04. https://www.nxn.se/valent/2024/2/4/single-cell-metadata-as-language

Conventions: **(paper)** = stated in the post; **(my take)** = my own inference. Full text read. Blog post, not peer-reviewed, no quantitative evaluation.

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: read
- **Read on**: 2026-11-30

## Research summary

- **Context**: metadata across scRNA-seq datasets is inconsistently formatted. **(paper)**
- **Gap**: harmonization (matching field and cell-type names, subset relations) is needed before integration or modeling. **(paper)**
- **Approach**: serialize each cell's text metadata as JSON and embed it with a text embedding model (text-embedding-3-small, 1,536-d). **(paper)**
- **Results (qualitative)**: on 5,760 cells (100 per dataset from 58 datasets), cells cluster by dataset; within a dataset by tissue and disease state; PBMC cells sit closer to "Blood" than other cells without being told PBMC is a subset of blood. **(paper)**
- **Implications**: metadata embeddings could replace one-hot dataset covariates in conditional VAEs, f(z, g(metadata)), and enable natural-language queries. **(paper)**

## 1. TL;DR

- **What**: a proposal and small demo of metadata embeddings.
- **Why it matters for the virtual cell**: a perturbation model needs context (cell line, tissue, donor, assay). Embedded metadata generalizes to unseen contexts where one-hot cannot.
- **Main claim**: metadata is a language and should be a modeling input. **(paper)**

## 2. Problem it solves

One-hot batch/condition covariates carry no similarity structure and cannot handle unseen values.

## 3. Method

JSON serialization → text embedding → PyMDE visualization; proposed use as conditioning in cVAEs. **(paper)**

## 4. Data

58 datasets, 100 random cells each, kept if textual metadata present; numeric metadata excluded. **(paper)**

## 5. Evaluation and results

Qualitative visualization only; no baselines. **(paper)**

## 6. Critical analysis

- Limitations (paper): untested beyond exploration; unclear how embeddings distinguish keys from values; joint fine-tuning not done. **(paper)**
- Weaknesses I see: dataset-of-origin clustering means the embedding mostly encodes the lab, the opposite of what a batch covariate should do for transfer. A leakage test is needed. **(my take)**
- What would change my mind: a held-out-dataset task where metadata-embedding conditioning beats one-hot.

## 7. Relevance to my research

- Context-awareness in the Master's model can be partly metadata-driven; the same idea underlies text embeddings for unseen perturbations (GenePT).
- Hypotheses worth testing: *conditioning a cVAE on metadata embeddings improves reconstruction on an unseen study versus one-hot, without increasing batch leakage in the latent* (extends E1.1).

## 8. Related work

[scvi-tools](./scvi-tools.md), [scGenePT](./scgenept.md).

## Resources

- https://www.nxn.se/valent/2024/2/4/single-cell-metadata-as-language

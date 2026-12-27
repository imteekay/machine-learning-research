# hECA v2.0: an AI-ready ensemble cell atlas of single-cell RNA and ATAC data

> hECA consortium. *hECA v2.0: an AI-ready ensemble cell atlas of single-cell RNA and ATAC sequencing data*. Scientific Data (2025). DOI: 10.1038/s41597-025-06426-2 · PMC12852668 · Data: NGDC OMIX010495, OMIX008091

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Publisher page was login-gated; summary from search listings and the repository records. Details of annotation accuracy not read.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (abstract/listing level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: hECA v1 assembled a cell-centric atlas of scRNA-seq. **(paper)**
- **Gap**: AI-ready, multi-modal (RNA + ATAC) data with harmonized metadata. **(paper)**
- **Approach**: v2.0 adds scATAC-seq, ~10x more transcriptomic datasets than v1; standardized expression and chromatin matrices, harmonized metadata, re-annotation with a unified hierarchical cell-type framework. **(paper)**
- **Results**: about 10.8M RNA cells and about 1.4M ATAC cells across ~40 organs (sources differ: one lists 1,450,511 ATAC cells and 42 organs); used to pre-train the generative model scMulan. **(paper, figures vary by source)**
- **Implications**: an unpaired RNA+ATAC atlas for Phase 3. **(my take)**

## 1. TL;DR

- **What**: RNA+ATAC atlas, standardized.
- **Why it matters for the virtual cell**: the Master's hypothesis needs ATAC context; this is a large pretraining and evaluation source for RNA/ATAC alignment.
- **Main claim**: harmonized matrices + metadata + hierarchical annotation make the data AI-ready. **(paper)**

## 2. Problem it solves

No single place with consistently processed RNA and ATAC and shared annotation.

## 3. Method

Standardization, harmonization, unified hierarchical annotation. **(paper)**

## 4. Data

As above; some files at NGDC are controlled access, which matters for data governance. **(paper)**

## 5. Evaluation and results

Use as a pretraining corpus for scMulan; no model benchmark read.

## 6. Critical analysis

- Limitations (paper): not read.
- Weaknesses I see: RNA and ATAC cells are mostly from *different* experiments, so cell-level pairing is absent; paired multiome is much smaller. Annotation harmonization quality is unverified here. **(my take)**
- What would change my mind: an audit of annotation consistency between RNA and ATAC subsets.

## 7. Relevance to my research

- Use for unpaired alignment pretraining; evaluate on true paired multiome ([E3.2](../04-experiments/multiomics-chromatin/E3.2-rna-atac-alignment/README.md)).
- Hypotheses worth testing: *alignment trained on unpaired hECA RNA and ATAC recovers pairing in held-out paired multiome above a donor-shuffled null*.

## 8. Related work

[Arc Virtual Cell Atlas](./arc-virtual-cell-atlas.md), [CELLxGENE Discover](./cellxgene-discover.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12852668/

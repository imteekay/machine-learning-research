# Scanpy / AnnData: the core data structures of single-cell analysis in Python

> Wolf F. A., Angerer P., Theis F. J. *SCANPY: large-scale single-cell gene expression data analysis*. Genome Biology 19:15 (2018). DOI: 10.1186/s13059-017-1382-0 · Code: github.com/scverse/scanpy, github.com/scverse/anndata

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Written from background knowledge; numbers not re-checked are marked *(unverified)*.

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: single-cell datasets grew to millions of cells; R tools of the time did not scale and Python lacked a standard container. **(paper)**
- **Gap**: an efficient, shared data structure and a scalable analysis toolkit. **(paper)**
- **Approach**: AnnData (matrix X, annotations obs/var, layers, embeddings obsm, graphs obsp, unstructured uns) plus Scanpy functions for QC, normalization, PCA, neighbor graph, Leiden, UMAP, DE, trajectory (PAGA). **(paper)**
- **Results**: analysis of ~1.3M cells on a single machine, with a neighbor-graph approach that scales near-linearly. **(paper, number unverified)**
- **Implications**: AnnData is the interchange format of every model in this roadmap. **(my take)**

## 1. TL;DR

- **What**: container + toolkit that became the scverse standard.
- **Why it matters for the virtual cell**: all scFMs, Pertpy, scvi-tools and CELLxGENE Census read/write AnnData. The Phase 1 pipeline (sharded AnnData, PyTorch streaming) builds directly on it.
- **Main claim**: a unified annotated matrix with sparse storage makes large-scale analysis tractable. **(paper)**

## 2. Problem it solves

Fragmented formats and non-scalable tools for million-cell data.

## 3. Method

- **AnnData layout**: `X` (cells × genes, sparse), `obs`/`var` DataFrames, `layers` (raw counts, normalized), `obsm` (PCA, UMAP), `obsp` (kNN graph), `uns`, backed (on-disk, HDF5/Zarr) mode. **(code)**
- **Neighbor graph + Leiden** replaces distance matrices; PAGA gives coarse trajectories. **(paper)**
- **Design choice that matters**: keep raw counts in a layer; normalized values overwrite `X` by default. Generative models need raw counts (NB likelihood). **(my take)**

## 4. Data

Examples: PBMC 3k/68k, 1.3M mouse brain cells (10x). *(unverified list)*

## 5. Evaluation and results

Runtime and memory comparisons with R tools; qualitative agreement of clusters and trajectories. **(paper)**

## 6. Critical analysis

- Limitations (paper): in-memory by default; interoperability with R via conversion. **(paper)**
- Weaknesses I see: defaults hide assumptions (log1p of 10⁴-scaled counts, HVG selection) that change perturbation metrics. **(my take)**
- What would change my mind: a perturbation benchmark that is insensitive to these defaults.

## 7. Relevance to my research

- Phase 1 milestone: sharded AnnData with `layers['counts']` always present.
- Hypotheses worth testing: *Δ-metrics computed on X vs on counts layer disagree on lowly expressed genes*.

## 8. Related work

[scvi-tools](./scvi-tools.md), [Pertpy](./pertpy.md), [single-cell best practices](./single-cell-best-practices.md).

## Resources

- https://doi.org/10.1186/s13059-017-1382-0

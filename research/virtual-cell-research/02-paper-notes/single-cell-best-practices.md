# Single-cell best practices: the practical reference for every preprocessing step

> Heumos L., Schaar A. C., Lance C., et al. *Best practices for single-cell analysis across modalities*. Nature Reviews Genetics (2023) · Online book: https://www.sc-best-practices.org

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. Written from my background knowledge of the book's structure, not re-read line by line; details I did not verify are marked *(unverified)*.

- **Roadmap phase(s)**: [Phase 0](../00-plan/roadmap.md#phase-0-foundations), [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: single-cell analysis has many preprocessing choices with no consensus. **(paper)**
- **Gap**: a reference that compares choices by benchmark evidence rather than habit. **(paper)**
- **Approach**: a living book organized by workflow stage and modality (RNA, ATAC, multiome, spatial, perturbation, CITE-seq). **(paper)**
- **Results**: concrete recommendations per step (below). **(paper)**
- **Implications**: it is the checklist behind the Phase 1 pipeline and the assumptions log of the Phase 0 milestone. **(my take)**

## 1. TL;DR

- **What**: a community-maintained manual of analysis steps with benchmark-backed defaults.
- **Why it matters for the virtual cell**: preprocessing defines what "expression change" means. A perturbation model inherits every QC, normalization and HVG decision.
- **Main claim**: choices should follow benchmarks and be reported, not copied. **(paper)**

## 2. Problem it solves

Reproducible, defensible preprocessing for scRNA-seq and multi-omics.

## 3. Method (what the book recommends, in the order of a pipeline)

- **QC**: filter by counts, genes and mitochondrial fraction with data-adaptive thresholds (MAD-based), then ambient RNA (SoupX, CellBender) and doublets (scDblFinder, Scrublet). **(paper)**
- **Normalization**: shifted log of size-factor-scaled counts is a robust default; analytic Pearson residuals suit variance stabilization. **(paper)**
- **Feature selection**: HVGs; deviance-based selection is an alternative. **(paper)**
- **Dimensionality reduction**: PCA first, UMAP for display only. **(paper)**
- **Integration**: choose by benchmark (scIB); scVI/scANVI for large data with labels, Harmony for simple cases. **(paper)**
- **Annotation**: automatic transfer plus marker review. **(paper)**
- **Perturbation/multi-omics chapters**: ATAC (peak calling, TF-IDF + LSI), multiome (WNN, MultiVI), spatial. **(paper)**

## 4. Data

Tutorial datasets (PBMC, bone marrow, 10x Multiome). The book is also the source for the Phase 0 milestone dataset.

## 5. Evaluation and results

Recommendations rest on cited benchmarks, e.g. Luecken 2022 (scIB), Germain 2020 (pipelines). *(unverified citations)*

## 6. Critical analysis

- Limitations (paper): defaults are for standard 10x data; not tuned for perturbation screens. **(paper)**
- Weaknesses I see: no guidance on how preprocessing choices change *perturbation* metrics (e.g. log1p shrinks fold changes of lowly expressed genes). **(my take)**
- What would change my mind: a benchmark showing that normalization choice moves Δ-prediction rankings.

## 7. Relevance to my research

- Hypotheses worth testing: *the ranking of perturbation models under Pearson-delta changes when the control normalization changes from log1p to Pearson residuals* (cheap ablation on the [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md) harness).
- Use: write every chosen threshold into the Phase 1 data policy.

## 8. Related work

[scvi-tools](./scvi-tools.md), [Scanpy/AnnData](./scanpy-anndata.md), [Pertpy](./pertpy.md).

## Resources

- https://www.sc-best-practices.org

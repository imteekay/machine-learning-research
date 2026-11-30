# Pertpy: an end-to-end framework for perturbation analysis

> Heumos L., Ji Y., May L., et al. *Pertpy: an end-to-end framework for perturbation analysis*. Nature Methods (2025). DOI: 10.1038/s41592-025-02909-7 · Code: github.com/scverse/pertpy

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Written from background knowledge of the paper and library; unverified details marked.

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: perturbation screens (Perturb-seq, drug, cytokine) vary in format and analysis. **(paper)**
- **Gap**: no common framework for loading, QC-ing, comparing and modeling them. **(paper)**
- **Approach**: a scverse module with dataset loaders, guide assignment, Mixscape-style perturbation scoring, DE, distance-based metrics (E-distance, Wasserstein, MMD), compositional (scCODA), enrichment, and model wrappers. **(paper)**
- **Results**: reproduces published analyses on several screens in one API. **(paper)**
- **Implications**: it is the data and metrics workhorse for Phase 4 and the standard way to fetch Norman/Replogle. **(my take)**

## 1. TL;DR

- **What**: a toolbox for the whole perturbation workflow.
- **Why it matters for the virtual cell**: the proposal's main metric (E-distance) and the standard datasets (Norman 2019, Replogle 2022) are available here; using one implementation avoids metric drift between papers.
- **Main claim**: a unified, modular framework makes perturbation analyses comparable and reproducible. **(paper)**

## 2. Problem it solves

Re-implementation of loaders and metrics across projects.

## 3. Method

- **Perturbation scoring**: Mixscape identifies cells that received the guide but show no effect (escapers) by comparing to a local control neighborhood. **(paper)** This is the knockdown-efficiency issue in E0.4.
- **Distances**: `Distance` class with E-distance, MMD, Wasserstein, classifier-based. Permutation tests give significance. **(paper)**
- **Differential expression**: pseudobulk with edgeR/pyDESeq2 wrappers. **(paper)**
- **Metadata**: harmonized dataset loaders and Cell Ontology / drug annotations. **(paper)**

## 4. Data

Public screens: Norman 2019, Replogle 2022 (K562 essential), Dixit 2016, Papalexi, sci-Plex, among others. *(unverified list)*

## 5. Evaluation and results

Case studies recapitulate previous analyses; no leaderboard. **(paper)**

## 6. Critical analysis

- Limitations (paper): tools wrap existing methods; quality depends on them. **(paper)**
- Weaknesses I see: E-distance defaults in PCA space depend on the number of PCs and cells, and are not corrected for systematic variation (see Systema). **(my take)**
- What would change my mind: sensitivity analysis showing E-distance rankings are stable across PCs and subsampling.

## 7. Relevance to my research

- Use for data loading in E0.2/E0.5 and Phase 4; fix the metric implementation and report PCs and cell counts.
- Hypotheses worth testing: *E-distance between true and predicted populations ranks models differently at 10 vs 50 PCs* (extends E0.3).

## 8. Related work

[Systema](./systema.md), [PerturBench](./perturbench.md), [scanpy-anndata](./scanpy-anndata.md).

## Resources

- Docs: https://pertpy.readthedocs.io

# rapids-singlecell: GPU-accelerated single-cell analysis at scale

> Dicks S., Heumos L., May L., et al. (13 authors, incl. Theis F. J.). *GPU-accelerated single-cell analysis at scale with rapids-singlecell*. arXiv 2603.02402 (2026).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Only the abstract page was read.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: CPU pipelines take hours to days for filtering, normalization and clustering at tens of millions of cells. **(paper)**
- **Gap**: interactive atlas-scale analysis. **(paper)**
- **Approach**: GPU framework on CuPy and NVIDIA RAPIDS, working on AnnData, near drop-in replacements for Scanpy steps. **(paper)**
- **Results**: speedups of up to several hundred-fold vs optimized CPU baselines, hours to minutes; biological interpretation consistent. **(paper)**
- **Implications**: atlas-scale preprocessing on one GPU. **(my take)**

## 1. TL;DR

- **What**: Scanpy-compatible GPU backend.
- **Why it matters for the virtual cell**: QC, normalization, PCA, neighbors and batch correction for 100M-cell corpora become feasible without a cluster.
- **Main claim**: hundreds-fold speedups with consistent results. **(paper)**

## 2. Problem it solves

Slow, memory-heavy CPU preprocessing at atlas scale.

## 3. Method

CuPy sparse/dense arrays, RAPIDS cuML/cuGraph for neighbors and clustering. **(paper)**

## 4. Data

Not named in the abstract.

## 5. Evaluation and results

Speedups and consistency; numbers not read.

## 6. Critical analysis

- Limitations (paper): not read.
- Weaknesses I see: GPU float precision and approximate neighbors can change embeddings slightly; for metric comparisons use one backend throughout. **(my take)**
- What would change my mind: a perturbation metric that differs between CPU and GPU preprocessing.

## 7. Relevance to my research

- Use for Phase 1 preprocessing on large slices; log the backend in the data policy.
- Hypotheses worth testing: *CPU and GPU PCA/neighbor outputs give the same model ranking on E0.4/E2.1 harness data*.

## 8. Related work

[scanpy-anndata](./scanpy-anndata.md), [annbatch](./annbatch.md).

## Resources

- https://arxiv.org/abs/2603.02402

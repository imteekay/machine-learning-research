# annbatch: terabyte-scale training of biological data in AnnData

> Gold I., Fischer F., Arnoldt L., Wolf F. A., Theis F. J. *annbatch unlocks terabyte-scale training of biological data in anndata*. arXiv 2604.01949 (2026). Code: github.com/scverse/annbatch

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Only the abstract page was read.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: datasets exceed memory; data access is the bottleneck; formats must handle heterogeneous metadata and sparse and dense assays. **(paper)**
- **Gap**: no AnnData-native out-of-core minibatch loader. **(paper)**
- **Approach**: a mini-batch loader native to anndata for disk-backed training, compatible with scverse. **(paper)**
- **Results**: up to ~10x higher throughput; training time from days to hours on single-cell transcriptomics, microscopy and WGS benchmarks. **(paper)**
- **Implications**: a scverse-native alternative to scDataset. **(my take)**

## 1. TL;DR

- **What**: an AnnData-native loader.
- **Why it matters for the virtual cell**: keeps the pipeline inside scverse (obs metadata, layers) while streaming from disk.
- **Main claim**: order-of-magnitude loading speedup. **(paper)**

## 2. Problem it solves

Memory-bound training on terabyte-scale AnnData.

## 3. Method

Not read beyond the abstract (disk-backed, AnnData-native).

## 4. Data

Single-cell transcriptomics, microscopy, whole-genome sequencing (abstract).

## 5. Evaluation and results

Throughput and wall-clock; baselines not named in the abstract.

## 6. Critical analysis

- Limitations (paper): not read.
- Weaknesses I see: throughput claims need a stated baseline; sampling bias vs random is not mentioned in the abstract. **(my take)**
- What would change my mind: a direct comparison with scDataset on identical hardware and tasks.

## 7. Relevance to my research

- Candidate loader for the Phase 1 milestone; pick by a small benchmark on my shards.
- Hypotheses worth testing: *annbatch and scDataset give equal Δ-prediction quality with different throughput*.

## 8. Related work

[scDataset](./scdataset.md), [rapids-singlecell](./rapids-singlecell.md).

## Resources

- https://arxiv.org/abs/2604.01949

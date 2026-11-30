# scDataset: scalable data loading for deep learning on large-scale single-cell omics

> D'Ascenzo D., Cultrera di Montesano S. *scDataset: Scalable Data Loading for Deep Learning on Large-Scale Single-Cell Omics*. ICML 2026 (arXiv 2506.01883 v3).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Only the abstract page was read; numbers and baselines beyond it are unknown.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: training on hundreds of millions of cells needs disk-based loading. **(paper)**
- **Gap**: true random sampling is slow (random access); sequential streaming is fast but biased and hurts performance. **(paper)**
- **Approach**: a PyTorch loader with block sampling and batched fetching for quasi-random minibatches, working directly on AnnData; theoretical bounds on minibatch diversity. **(paper)**
- **Results**: over two orders of magnitude faster than true random sampling on Tahoe-100M, with matching performance on several classification tasks and architectures. **(paper)**
- **Implications**: I/O, not model compute, is the 100M-cell bottleneck. **(my take)**

## 1. TL;DR

- **What**: a block-sampling data loader.
- **Why it matters for the virtual cell**: the Phase 1 milestone (sharded AnnData streamed to PyTorch) needs exactly this trade-off between I/O speed and batch diversity.
- **Main claim**: quasi-random block sampling matches random sampling quality at a fraction of the cost. **(paper)**

## 2. Problem it solves

Biased minibatches from sequential reads vs prohibitive random access.

## 3. Method

Fetch contiguous blocks, shuffle across blocks, batch multiple fetches. Diversity is bounded theoretically. **(paper)**

## 4. Data

Tahoe-100M among others (abstract).

## 5. Evaluation and results

Speed vs random sampling; accuracy parity across tasks and models. **(paper)**

## 6. Critical analysis

- Limitations (paper): not read.
- Weaknesses I see: perturbation data is ordered by condition on disk, so block sampling can put one perturbation in a minibatch; plate and donor structure need stratification. **(my take)**
- What would change my mind: parity shown on a perturbation task with condition-sorted shards.

## 7. Relevance to my research

- Shard writer must shuffle at write time by perturbation and donor.
- Hypotheses worth testing: *block size beyond k cells per condition lowers held-out Δ-prediction quality on Tahoe-100M-like data*.

## 8. Related work

[annbatch](./annbatch.md), [scanpy-anndata](./scanpy-anndata.md), [Tahoe-100M](./tahoe-100m.md).

## Resources

- https://arxiv.org/abs/2506.01883

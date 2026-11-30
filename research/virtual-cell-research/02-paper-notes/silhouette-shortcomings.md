# Shortcomings of silhouette in single-cell integration benchmarking

> Rautenstrauch P., Ohler U. *Shortcomings of silhouette in single-cell integration benchmarking*. Nature Biotechnology 44(6):954–958 (2026), Brief Communication. DOI: 10.1038/s41587-025-02743-4 · Preprint: *Metrics Matter: Why We Need to Stop Using Silhouette in Single-Cell Benchmarking* (bioRxiv 2025.01.21.634098)

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Only the abstract-level summary (search listing) was reachable; the article is paywalled. Numbers and figures were not read.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: scIB-style benchmarks use silhouette scores for batch removal and bio-conservation. **(paper)**
- **Gap**: silhouette was designed for unsupervised clustering; integration benchmarks assign cells by external labels (cell type, batch), so its assumptions are violated. **(paper)**
- **Approach**: analysis of silhouette on integration outputs, including nested batch effects. **(paper)**
- **Results**: silhouette-based metrics cannot reliably assess batch removal or biological conservation, and batch-removal scores are unreliable under nested batch effects. **(paper)**
- **Implications**: use local-mixing batch metrics (e.g. iLISI/kBET-style) combined with cell-type-level bio-conservation. **(paper)**

## 1. TL;DR

- **What**: a critique of silhouette as an integration metric.
- **Why it matters for the virtual cell**: integration method rankings, and hence which data a model is trained on, can be artifacts of the metric.
- **Main claim**: silhouette should not be used for integration scoring. **(paper)**

## 2. Problem it solves

Unreliable method selection in integration benchmarks.

## 3. Method

Conceptual and empirical demonstration that silhouette assumptions (compact, well-separated clusters; clusters defined by data) fail when labels are external and batches nest inside studies. Details not read.

## 4. Data

Not read.

## 5. Evaluation and results

Not read; headline claim above.

## 6. Critical analysis

- Limitations (paper): not read beyond the abstract.
- Weaknesses I see: the recommended replacement metrics (local mixing) have their own sensitivity to neighborhood size. **(my take)**
- What would change my mind: a benchmark where silhouette and local-mixing agree across nested designs.

## 7. Relevance to my research

- E1.1 must not rely on silhouette alone: pair scIB with a downstream functional metric (held-out disease AUROC).
- Hypotheses worth testing: *method rankings from silhouette-based batch scores differ from rankings by local mixing on nested-batch data*.

## 8. Related work

[Informed batch correction](./informed-batch-correction.md), [drifting islands of embedding metrics](./drifting-islands-embedding-metrics.md).

## Resources

- https://doi.org/10.1038/s41587-025-02743-4 · https://www.biorxiv.org/content/10.1101/2025.01.21.634098

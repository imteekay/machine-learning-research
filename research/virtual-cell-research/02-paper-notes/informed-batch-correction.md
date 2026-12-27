# Toward informed batch correction for single-cell transcriptome integration (Perspective)

> Li S., Lücken M., Marioni J. C., Teichmann S. A., He P. *Toward informed batch correction for single-cell transcriptome integration*. Nature Computational Science 6(2):123–133 (2026). DOI: 10.1038/s43588-025-00943-1

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Only the abstract-level summary (via search listing) was reachable; the full text is paywalled. Everything below is limited to that and is flagged accordingly.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: batch correction is routine in single-cell integration. **(paper)**
- **Gap**: algorithms over- or under-correct; standards, transparency and metadata are inconsistent. **(paper)**
- **Approach**: a Perspective organizing methods into *data cleaning* (remove known technical artifacts) and *data integration* (align datasets across experiments). **(paper)**
- **Results**: no new experiments; a call for frameworks that learn interpretable gene and cell representations and model technical and biological variation explicitly ("informed" correction). **(paper)**
- **Implications**: correction strength should be a decision tied to what biology must survive. **(my take)**

## 1. TL;DR

- **What**: a taxonomy plus an argument for informed correction.
- **Why it matters for the virtual cell**: over-correction erases disease or perturbation signal; under-correction lets a model learn the lab.
- **Main claim**: neither blind removal nor none is acceptable; model the sources of variation explicitly. **(paper)**

## 2. Problem it solves

Choosing how much to correct without knowing what signal is technical.

## 3. Method

Taxonomy only: cleaning (ambient RNA, doublets, depth) vs integration (alignment). Details beyond the abstract not read. **(paper)**

## 4. Data

None (Perspective).

## 5. Evaluation and results

Not applicable.

## 6. Critical analysis

- Limitations (paper): the authors flag inconsistent standards and incomplete metadata. **(paper)**
- Weaknesses I see: a perspective gives no quantified over-correction test; E1.1 supplies one. **(my take)**
- What would change my mind: a method that is shown to preserve a known donor-level disease signal while removing study batch.

## 7. Relevance to my research

- Supports the E1.1 design: check disease AUROC on a held-out study after integration, not only scIB scores.
- Hypotheses worth testing: *correction strength (e.g. number of covariates removed) trades off batch variance against disease AUROC along a monotone curve*; extend [E1.1](../04-experiments/measurement-and-batch-effects/E1.1-integration-without-erasing-disease/README.md).

## 8. Related work

[scPoli](./scpoli.md), [silhouette shortcomings](./silhouette-shortcomings.md), [batch effects in scFMs](./batch-effects-scfm-barrier.md).

## Resources

- https://www.nature.com/articles/s43588-025-00943-1 · eScholarship: https://escholarship.org/uc/item/1vj9j4zr

# cellNexus: QC, annotation, aggregation and analytical layers for Human Cell Atlas data

> Shen M., Gao Y., Liu N., Bhuva D., Milton M., Henao J., ..., Polo M. J., Mangiola S. *cellNexus: Quality control, annotation, aggregation and analytical layers for the Human Cell Atlas data*. bioRxiv 2026.04.14.718336 (2026-04-17), CC-BY-NC 4.0 · https://cellnexus.org

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only was reachable.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: HCA collections lack a standard QC, annotation, normalization and analysis layer. **(paper)**
- **Gap**: ready-to-use analytical layers over CELLxGENE data. **(paper)**
- **Approach**: linked QC layers, metadata enrichment, normalized expression, analysis, and aggregation (pseudobulk, cell–cell communication); continuous integration with CELLxGENE releases; web interface and R/Python APIs. **(paper)**
- **Results**: a multi-tissue immune cell-communication map across ageing; macrophage–muscle axes among the most depleted regenerative interactions with age. **(paper)**
- **Implications**: precomputed layers cut preprocessing but inherit upstream gaps. **(my take)**

## 1. TL;DR

- **What**: a derived, QC'd layer over CELLxGENE.
- **Why it matters for the virtual cell**: precomputed QC and pseudobulk give training-ready inputs and consistent DE baselines.
- **Main claim**: standardized analytical layers make HCA data reusable. **(paper)**

## 2. Problem it solves

Every user redoing QC and annotation on the same data.

## 3–5. Method, data, results

Not read beyond the abstract.

## 6. Critical analysis

- Limitations (paper): not checked.
- Weaknesses I see: inherits CELLxGENE metadata gaps; CC-BY-NC restricts commercial reuse, which matters for company work (check licensing before use). **(my take)**
- What would change my mind: QC thresholds shown to be tissue-appropriate by external audit.

## 7. Relevance to my research

- Candidate source of QC-flagged cells for the Phase 1 pipeline; read thresholds before adopting.
- Hypotheses worth testing: *training on cellNexus-QC'd cells raises unseen-donor annotation F1 compared with raw CELLxGENE cells of equal count*.

## 8. Related work

[CELLxGENE Discover](./cellxgene-discover.md), [single-cell best practices](./single-cell-best-practices.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.04.14.718336v1

# CZ CELLxGENE Discover: curated, schema-standardized single-cell corpus and Census

> CZI Cell Science Program, Abdulla S., et al. *CZ CELLxGENE Discover: a single-cell data platform for scalable exploration, analysis and modeling of aggregated data*. Nucleic Acids Research 53(D1):D886–D900 (2025). DOI: 10.1093/nar/gkae1142 · Portal: cellxgene.cziscience.com

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read via a model-extracted summary of the main text (first ~40k characters verbatim, remainder summarized); figures are from that and may be imprecise.

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: single-cell data is scattered across portals with inconsistent metadata. **(paper)**
- **Gap**: no curated, searchable, model-ready corpus. **(paper)**
- **Approach**: a versioned minimal schema (11 required metadata fields, raw counts required, ontology labels) validated at submission, curators working with contributors; Explorer, Gene Expression and Census (TileDB-SOMA, Python/R). **(paper)**
- **Results**: >93M unique cells (~169M total cells, 1,550+ datasets, 449 tissues, 40 assay types; ~63% human, 32% mouse); Census streams 65M+ cells and computes HVGs on an 8 GB laptop; marker-gene recall vs HuBMAP averaged 33% across 127 cell types (partly blamed on noisy ground truth). **(paper, approximate)**
- **Implications**: it is the default pretraining source. **(my take)**

## 1. TL;DR

- **What**: a curated corpus plus tools.
- **Why it matters for the virtual cell**: standardized schema + raw counts make cross-study pretraining and metadata-as-input possible.
- **Main claim**: schema curation enables scalable exploration and modeling of aggregated data. **(paper)**

## 2. Problem it solves

Heterogeneous metadata blocks corpus-wide search and meta-analysis.

## 3. Method

Schema reviewed every ~6 months; data served as H5AD/Seurat; Census with PyTorch loaders. **(paper)**

## 4. Data

As above. Add to [datasets](../03-data/datasets.md) if not already present.

## 5. Evaluation and results

Performance of tools (4.3M-cell dataset explored in under a minute) and marker recall (33%). **(paper)**

## 6. Critical analysis

- Limitations (paper): no batch correction; ethnicity and age underrepresented (mostly adults, European or unknown); labels depend on contributors; Census covers non-spatial human and mouse RNA only. **(paper)**
- Weaknesses I see: uneven tissue and disease coverage means pretraining is dominated by what was submitted; donor and disease imbalance shapes any "universal" model. **(my take)**
- What would change my mind: held-out-study results showing no loss from the label noise.

## 7. Relevance to my research

- Phase 1 milestone uses a Census slice. Record the Census version tag in every config.
- Hypotheses worth testing: *the 33% marker recall is dominated by a few tissues; annotation F1 for unseen donors varies with the contributor's labeling style* (extends [E1.2](../04-experiments/measurement-and-batch-effects/E1.2-curation-vs-size/README.md)).

## 8. Related work

[scBaseCount](./scbasecount.md), [Arc Virtual Cell Atlas](./arc-virtual-cell-atlas.md), [metadata as language](./single-cell-metadata-as-language.md).

## Resources

- https://academic.oup.com/nar/article/53/D1/D886/7912032 · https://cellxgene.cziscience.com/

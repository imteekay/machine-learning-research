# Arc Virtual Cell Atlas (and Lamin mirror): unified observational + perturbational corpus

> Arc Institute. *Virtual Cell Atlas*. https://arcinstitute.org/tools/virtualcellatlas · Sun S., Rybakov S., Enard F., Sriworarat C., Wolf A. (Lamin Labs). *Simpler queries for the Arc Virtual Cell Atlas's 2.5B profiles*, 2026-06-09, https://blog.lamin.ai/arc-virtual-cell-atlas

Conventions: **(paper)** = stated on the page; **(my take)** = my own inference. Both pages read in full (data portal and blog, not peer-reviewed papers).

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: read
- **Read on**: 2026-11-30

## Research summary

- **Context**: observational atlases and perturbation screens live in separate resources. **(paper)**
- **Gap**: one curated open collection for training virtual-cell models. **(paper)**
- **Approach**: Arc's atlas collects Tahoe-100M (~100M cells, ~60k drug perturbation experiments, 50 cancer models, 1,100+ drugs; CC0), scBaseCount (>500M cells) and the 2025 Virtual Cell Challenge H1 hESC perturbation sets; released Feb 2025. Lamin mirrors it in LaminDB: ~2.5B profiles mapping to ~600M cells in ~460k parquet/h5ad files (41 TB, GCS), releases 2025-02-25 (>230M cells, 21 organisms) and 2026-01-12 (>502M cells, 27 organisms). **(paper)**
- **Results**: loader throughput 50k–80k vectors/s with annbatch/scDataset on locally cached arrays (Lamin). **(paper)**
- **Implications**: the largest open mix of observational and perturbational data. **(my take)**

## 1. TL;DR

- **What**: a corpus + a queryable mirror.
- **Why it matters for the virtual cell**: it is the main source for "pretrain on observation, fine-tune on perturbation", and Tahoe-100M is the biggest perturbation set listed.
- **Main claim**: unified, versioned access to observational and perturbational data. **(paper)**

## 2. Problem it solves

Fragmented corpora and heavy access friction at 40 TB scale.

## 3. Method

Versioned release tags; Lamin adds metadata/query over the same files. **(paper)**

## 4. Data

As above. Note a discrepancy: the Arc page lists scBaseCount as 21 organisms/72 tissues, the bioRxiv paper 27 organisms/75 tissues (release difference, unresolved).

## 5. Evaluation and results

Access benchmarks only; no model evaluation.

## 6. Critical analysis

- Limitations (paper): Lamin is a query layer over the same data; Arc disease labels are study-level. **(paper)**
- Weaknesses I see: counts change between releases, so any result must pin the release tag; a corpus 80% observational may not teach perturbation response. **(my take)**
- What would change my mind: ablation showing observational pretraining helps held-out perturbation prediction.

## 7. Relevance to my research

- Pin release tags in configs. Use Tahoe-100M subsets for drug-response experiments (Phase 4).
- Hypotheses worth testing: *adding scBaseCount pretraining to a model fine-tuned on Tahoe-100M does not improve unseen-drug prediction beyond fine-tuning alone*.

## 8. Related work

[scBaseCount](./scbasecount.md), [Tahoe-100M](./tahoe-100m.md), [scDataset](./scdataset.md), [annbatch](./annbatch.md).

## Resources

- https://arcinstitute.org/tools/virtualcellatlas · https://blog.lamin.ai/arc-virtual-cell-atlas

# scBaseCount: an AI agent-curated, uniformly processed single-cell data repository

> Youngblut N. D., Carpenter C., Nayebnazar A., Adduri A., Shah R., et al., Goodarzi H., Roohani Y. H. *scBaseCount: an AI agent-curated, uniformly processed, and autonomously updated single cell data repository*. bioRxiv 2025.02.27.640494 (v3, 2025-11-02). A later Cell version is cited by Arc (not read).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only was reachable; no results tables read.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: SRA holds a large amount of scRNA-seq, but metadata is unstandardized and processing differs per study. **(paper)**
- **Gap**: a uniformly reprocessed corpus from raw reads. **(paper)**
- **Approach**: an AI agent discovers 10x datasets in SRA, extracts and standardizes metadata, and the reads are processed uniformly (intronic and exonic counts, non-coding expression). **(paper)**
- **Results**: >502M cells, 27 organisms, 75 tissues; abstract claims improved alignment and better downstream model performance, no numbers given in the abstract. **(paper)**
- **Implications**: uniform processing removes one source of batch effects; the agent pipeline is a template for autonomously updating repositories. **(paper)**

## 1. TL;DR

- **What**: agent-curated, uniformly reprocessed corpus.
- **Why it matters for the virtual cell**: pretraining at scale with consistent alignment and gene annotation; tests the curation-vs-size question.
- **Main claim**: AI-agent curation scales metadata harmonization. **(paper)**

## 2. Problem it solves

Heterogeneous reprocessing and metadata in public scRNA-seq.

## 3. Method

Agentic metadata extraction + uniform alignment of raw reads. Detailed accuracy of the agent not read.

## 4. Data

Sample-weighted to what was submitted to SRA (10x only). **(my take)**

## 5. Evaluation and results

Not read beyond the abstract claim.

## 6. Critical analysis

- Limitations (paper): not checked.
- Weaknesses I see: agent-extracted metadata can be wrong silently; uniform processing does not remove donor or protocol effects. **(my take)**
- What would change my mind: a manual audit of the agent's metadata against ground truth.

## 7. Relevance to my research

- [E1.2](../04-experiments/measurement-and-batch-effects/E1.2-curation-vs-size/README.md) found diversity beat uniformity across mixed chemistry and uniformity helped within one chemistry; scBaseCount is the natural real-data test.
- Hypotheses worth testing: *a model trained on a scBaseCount subset matches a CELLxGENE subset of equal size on unseen-donor annotation*.

## 8. Related work

[CELLxGENE](./cellxgene-discover.md), [Arc Virtual Cell Atlas](./arc-virtual-cell-atlas.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.02.27.640494v3

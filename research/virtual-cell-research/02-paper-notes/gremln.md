# GREmLN: a regulatory-network-aware transcriptomics foundation model

> Zhang M., Swamy V., Cassius R., Dupire L., Kanatsoulis C., Paull E., AlQuraishi M., Karaletsos T., Califano A. *GREmLN: A Cellular Regulatory Network-Aware Transcriptomics Foundation Model*. bioRxiv (July 2025), DOI: [10.1101/2025.07.03.663009](https://doi.org/10.1101/2025.07.03.663009); also listed at ICLR 2026 (per search results, not verified) · Code: not found in the text I read

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (bioRxiv full text; table values not available in what I read; code not found)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: (paper) A 10.3M-parameter scRNA foundation model whose attention is biased by a gene regulatory network (ARACNe) via a graph diffusion kernel.
- **Why it matters for the virtual cell**: (my take) Injects mechanistic prior structure (regulation) into an FM rather than learning it only from co-expression.
- **Main claim**: (paper) Highest classification metrics on an immune benchmark and best masked-edge prediction vs scGPT, Geneformer, scFoundation, with far fewer parameters. Exact values were not in the text I read.

## 2. Problem it solves

(paper) Rank/token-based scFMs ignore gene-gene regulatory structure.

## 3. Method

- (paper) Diffusion kernel from the normalized Laplacian of a cell-type GRN, exp(-beta*lambda) with Chebyshev approximation, applied to attention queries only (keys and values untouched).
- (paper) Tokens: gene identity embedding plus expression-rank embedding (100 bins), CLS token, 15% masked. Objective: masked gene modeling conditioned on the GRN.
- (paper) GRNs: ARACNe per Louvain cluster, merged to a cell-type consensus (binomial null, 5% FDR). One epoch on 8 H100s.

## 4. Data

(paper) About 11M healthy human scRNA profiles, 19K genes, 162 cell types from CELLxGENE. Evaluation: human immune (16 types), cancer-infiltrating myeloid cells (9 cancers, 6 as reference), 10 held-out non-immune cell types for zero-shot annotation.

## 5. Evaluation and results

- (paper) Frozen embeddings with linear/shallow MLP probes against scGPT (33M), Geneformer (30M), scFoundation (100M).
- (paper) Annotation best on immune data; zero-shot non-immune "competitive"; edge prediction best on immune and cancer myeloid. No numeric values read.

## 6. Critical analysis

- Limitations (paper): static graph; quality depends on the network; symmetric adjacency loses direction; only transcriptional regulation modeled.
- Weaknesses I see (my take): the ARACNe graph is derived from the same expression data, so edge-prediction wins may reflect circularity; no perturbation benchmark in what I read; baselines are other scFMs, not PCA/linear (see [simple-models-beat-scfms](simple-models-beat-scfms.md)).
- What would change my mind: a perturbation-prediction benchmark against linear baselines, and edge prediction scored on external ground truth (ChIP-seq, CRISPRi).

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: (my take) Tests whether network priors help generalization to unseen perturbations.
- Hypotheses worth testing:
  1. Ablate the GRN (random graph with matched degree) when fine-tuning on Norman or Replogle data: falsified if Pearson-delta is unchanged.
  2. Compare ARACNe edges to public ChIP-seq/CRISPRi-derived TF targets: falsified if precision is not above co-expression-only edges.
  3. Compare GREmLN embeddings with PCA on cell-type annotation at matched labels: falsified if the gap over PCA is within noise.

## 8. Related work

[regformer](regformer.md), [scprint](scprint.md), [scgpt](scgpt.md), [geneformer](geneformer.md), [scfoundation](scfoundation.md), GRNFormer (arXiv 2503.01682).

## Resources

- Preprint: https://www.biorxiv.org/content/10.1101/2025.07.03.663009v1.full

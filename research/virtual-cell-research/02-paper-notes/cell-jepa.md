# Cell-JEPA: latent representation learning for single-cell transcriptomics

> ElSheikh A., Wang R.-X., Wu W., Wen Y., Dibaeinia P., Zhang J. Y., Hu J. Y.-C., Knudson M., Babu S., Sun S.-H., Khan A. A., Liu H. *Cell-JEPA: Latent Representation Learning for Single-Cell Transcriptomics*. arXiv 2602.02093 (2026-02-02).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read via the abstract plus ~40k characters of HTML verbatim and a model-extracted summary for tables and limitations; those numbers are summary-level.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: read (method-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: reconstruction-based scFMs may encode dropout and technical noise. **(paper)**
- **Gap**: predict in latent space instead of reconstructing counts. **(paper)**
- **Approach**: built on scGPT: gene-ID + value embedding, 50 per-cell quantile bins, ≤600 expressed genes. Student sees masked input, an EMA teacher sees unmasked input; cosine JEPA loss on `<cls>` embeddings plus scGPT-style masked-value MSE (loss weights ~1000:1), masking 0.15. ~28M parameters, 12 layers, 512-d, 44 epochs, ~1 day on one A5000. **(paper, summary-level)**
- **Results**: zero-shot AvgBIO 0.72 vs 0.53 for scGPT (36% relative); PBMC-10K finetune 0.783 vs 0.753; absolute perturbation Pearson Norman 0.787 vs 0.631, Adamson 0.937 vs 0.905 — but on every *delta* metric it is below scGPT (e.g. Norman Δpearson 0.059 vs 0.103). **(paper, summary-level)**
- **Implications**: latent prediction helps cell-state separation, not effect size. **(my take)**

## 1. TL;DR

- **What**: scGPT with a JEPA objective.
- **Why it matters for the virtual cell**: a controlled test of "abstract state vs reconstruction". The gain is in absolute state, not in perturbation effect.
- **Main claim**: latent-space prediction gives better zero-shot embeddings. **(paper)**

## 2. Problem it solves

Noise-fitting of reconstruction objectives.

## 3. Method

As above; same data and recipe as the scGPT baseline for a clean comparison.

## 4. Data

~800K human kidney cells (CELLxGENE Census 2023-05-15); PBMC-10K; Adamson (K562 CRISPRi) and Norman (K562 CRISPRa).

## 5. Evaluation and results

Baseline is scGPT only; no PCA/HVG baseline in the summary, which is the bar that matters ([simple models beat scFMs](./simple-models-beat-scfms.md)). The absolute-vs-delta split is the key observation: absolute Pearson is inflated by the shared control state (see Systema).

## 6. Critical analysis

- Limitations (paper): kidney-only pretraining; 28M parameters may be small; JEPA applied only to scGPT; delta metrics limited; possible batch and depth confounding; perturbation evidence "preliminary", K562 only. **(paper)**
- Weaknesses I see: no linear/PCA baseline; absolute Pearson rewards the mean; source inconsistencies (fine-tuning time given as 2 h and ~22 h; "five limitations" lists six). **(my take)**
- What would change my mind: zero-shot gain persisting against PCA and under batch-aware metrics, and a delta gain.

## 7. Relevance to my research

- Hypotheses worth testing: *the JEPA gain over reconstruction disappears when comparing to PCA on held-out donors, and delta metrics stay worse* (extends E2.1 with a JEPA head).

## 8. Related work

[GeneJepa](./genejepa.md), [scGPT](./scgpt.md), [Systema](./systema.md).

## Resources

- https://arxiv.org/abs/2602.02093

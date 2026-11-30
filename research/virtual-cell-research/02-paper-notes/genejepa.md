# GeneJepa: a predictive world model of the transcriptome

> Litman E., Myers T., Agarwal V., Mittal E., Li O., Gopinath A., Kassis T. (Biostate AI, Stanford). *GeneJepa: A Predictive World Model of the Transcriptome*. bioRxiv 2025.10.14.682378 (2025-10-15). Authors are Biostate AI employees, some shareholders.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read via abstract + ~40k characters verbatim + a model summary; summary-level numbers flagged.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: read (method-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: token-reconstruction models overfit noisy counts and batch artifacts. **(paper)**
- **Gap**: predict in embedding space. **(paper)**
- **Approach**: ~45% of expressed genes (random permutation) form one target block; student encoder, EMA teacher (momentum 0.996→0.9995), MLP predictor seeing only context; cosine predictive loss + VICReg variance/covariance terms. Tokenizer: learnable gene-ID embedding + Fourier features of log-normalized expression (no binning). Perceiver encoder. ~59k-gene vocabulary. Trained on Tahoe-100M with 4×H100. **(paper)**
- **Results**: PBMC3k frozen linear probe Macro-F1 0.69 (scGPT 0.23); kNN Macro-F1 0.38 (0.25); sci-Plex dose regression rRMSE 0.94× baseline (summary); in-silico TP53 "knockout" by latent arithmetic moves a control projection 0.60→3.27 (summary). **(paper)**
- **Implications**: unvalidated latent knockouts; strong frozen-probe gains over scGPT only. **(my take)**

## 1. TL;DR

- **What**: JEPA on Tahoe-100M with Perceiver and Fourier value encoding.
- **Why it matters for the virtual cell**: it claims a "world model" with in-silico knockouts and dose sweeps in latent space; tests value encoding without binning.
- **Main claim**: predicting embeddings beats reconstruction for transfer. **(paper)**

## 2. Problem it solves

Noise and batch overfitting of token reconstruction.

## 3. Method

As above; test-time scaling by reading more gene chunks (PBMC68k Macro-F1 ~0.02 with one read to ~0.35 with four, summary-level).

## 4. Data

Tahoe-100M (>100M profiles, ~1,000 cancer lines, >3,000 small molecules). Evaluations on PBMC3k, HLCA, sci-Plex v3, Open Problems PBMC perturbation.

## 5. Evaluation and results

Baselines are scGPT and UCE as frozen extractors with the same readout; no PCA baseline mentioned. Open Problems perturbation probe is uncalibrated (cosine 0.37, Pearson 0.35).

## 6. Critical analysis

- Limitations (paper): pretraining dominated by cancer cell lines; no batch/domain-invariance term; knockout results latent-only and need wet-lab validation. **(paper)**
- Weaknesses I see: knockout "direction" depends on a proxy mutant set; the P53 sweep is Spearman +1.0 in text and −1.00 in a figure (sign convention unclear); trained on cell lines, evaluated on PBMC. **(my take)**
- What would change my mind: PCA parity test and a ground-truth knockout (Perturb-seq) check of latent arithmetic.

## 7. Relevance to my research

- Hypotheses worth testing: *latent-vector knockouts correlate with measured Perturb-seq Δ above a shuffled-gene control* (a falsifiable check of "world model" claims, link E6.4).

## 8. Related work

[Cell-JEPA](./cell-jepa.md), [Tahoe-x1](./tahoe-x1.md), [Tahoe-100M](./tahoe-100m.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.10.14.682378v1

# AlphaGenome: advancing regulatory variant effect prediction

> Avsec Z., Latysheva N., Cheng J., et al. (Google DeepMind). *Advancing regulatory variant effect prediction with AlphaGenome*. Nature (Jan 2026); bioRxiv preprint DOI: [10.1101/2025.06.25.661532](https://doi.org/10.1101/2025.06.25.661532) · Code/API: non-commercial research API offered by DeepMind (per search results; repo not read)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (bioRxiv v1, first ~100k of ~440k characters; Nature version not accessible; Methods and Discussion not read)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: (paper) A 1 Mb-input sequence model predicting 5,930 human / 1,128 mouse tracks across 11 modalities (RNA-seq, CAGE, PRO-cap, splicing, DNase/ATAC, histone and TF ChIP-seq, contact maps) at up to 1 bp resolution.
- **Why it matters for the virtual cell**: (my take) The current strongest unified sequence-to-multimodal-regulation model; the natural cis-regulatory module of a virtual cell.
- **Main claim**: (paper) Matches or exceeds external models in 24 of 26 variant-effect evaluations (preprint; the published abstract reportedly says 25 of 26, per a search snippet) and 22 of 24 track-prediction evaluations.

## 2. Problem it solves

(paper) Previous models trade off input length, resolution and modality coverage; AlphaGenome unifies them, including splicing, in one model.

## 3. Method

(paper) U-Net-like: encoder downsampling, transformer blocks for long range, decoder upsampling; sequence parallelism over 8 TPUv3 with 131 kb chunks; 1D embeddings (1 bp, 128 bp) and 2D (2048 bp) for contacts. Trained on human and mouse with 4-fold cross-validation plus all-folds teachers, then distilled into one student model (under 1 s per variant on an H100).

## 4. Data

(paper) Human and mouse genome tracks from public consortia (specific sources not read in my pass).

## 5. Evaluation and results

- (paper) Cell-type-specific expression log-fold change +17.4% relative to Borzoi.
- (paper) eQTL tissue-weighted Spearman 0.39 to 0.49 and sign auROC 0.75 to 0.80 vs Borzoi; recovers 41% of GTEx eQTLs at 90% sign accuracy vs 19% for Borzoi.
- (paper) Splicing state of the art on 6 of 7 benchmarks; Pangolin better on MFASS (auPRC 0.54 vs 0.51).
- (paper) 99% (465/471) of validated enhancer-gene pairs fall within 1 Mb.

## 6. Critical analysis

- Limitations (paper): intermediate splicing efficiency imprecise; cell-type-specific deviations hard; eQTL performance decays with distance. Others per a third-party summary (not verified): nothing beyond the 1 Mb window.
- Weaknesses I see (my take): training tracks are bulk or pseudobulk assays; no perturbation-response or trans inputs; model weights and use constrained by non-commercial terms (per search results).
- What would change my mind: independent benchmarks on held-out cell types where it fails to beat Borzoi/Decima.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: (my take) Upstream sequence prior; test whether it adds anything beyond expression-space virtual-cell models.
- Hypotheses worth testing:
  1. Score promoter/enhancer CRISPRi-tiling data (public Gasperini/Fulco K562 screens) with AlphaGenome vs Borzoi: falsified if AUPRC for enhancer-gene links is not higher than Borzoi's and an ABC-score baseline.
  2. Use AlphaGenome DNase/RNA deltas for SNVs in a K562 MPRA: falsified if it does not beat a k-mer baseline in Spearman.
  3. Add AlphaGenome gene-level embeddings to a perturbation predictor: falsified if held-out-perturbation Pearson-delta is unchanged.

## 8. Related work

[borzoi](borzoi.md), [decima](decima.md), [scooby](scooby.md), Enformer, Pangolin, [survey-transformers-genome-language-models](survey-transformers-genome-language-models.md).

## Resources

- Preprint: https://www.biorxiv.org/content/10.1101/2025.06.25.661532v1.full
- PubMed: https://pubmed.ncbi.nlm.nih.gov/41606153/

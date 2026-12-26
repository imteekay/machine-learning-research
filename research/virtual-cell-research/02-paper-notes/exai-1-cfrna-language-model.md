# Exai-1: small multi-modal generative cfRNA model (sequence embeddings + abundance)

> Karimzadeh M, Sababi AM, Momen-Roknabadi A, Chen N-C, Cavazos TB, ... Hormozdiari F, Alipanahi B, Goodarzi H (20 authors, Exai Bio Inc.). *A multi-modal cell-free RNA language model for liquid biopsy applications*. bioRxiv (v1, 2025-04-01). DOI [10.1101/2025.03.26.645557](https://doi.org/10.1101/2025.03.26.645557) · Code: none stated

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: see the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md)
- **Status**: skimmed (full text read through an HTML extraction; the last ~5k characters were only reference/sharing boilerplate; figures not seen)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: A 3.6M-parameter variational transformer autoencoder over 7,349 cfRNA abundance features, whose feature embeddings are initialised from RNA-FM sequence embeddings (top 32 PCs), with extra tokens for cancer detection, tissue of origin, assay version and biofluid. **(paper)**
- **Why it matters**: A "foundation model" that is tiny and abundance-centred; it tests whether sequence priors help on count data and whether a latent space transfers plasma to serum. **(my take)**
- **Main claim**: Masked-feature R2 0.89 (0.88-0.89) vs 0.57 for the dataset-mean baseline; synthetic augmentation gives +0.032 AUC (0.014-0.051); plasma-trained classifier on original features drops from 0.74 to 0.56 AUROC on serum, and the Exai-1 latent space is claimed to fix this (numbers only in a figure). **(paper)**

## Research summary

- **Context**: cfRNA is noisy, batch-sensitive and sample-limited. **(paper)**
- **Gap**: Denoising, data augmentation and cross-biofluid transfer for cfRNA. **(paper)**
- **Approach**: Masked reconstruction (Smooth L1) + KL + triplet + cross-entropy on 4 special tokens. **(paper)**
- **Results**: See TL;DR and section 5. **(paper)**
- **Implications**: Reconstruction R2 is a weak argument for diagnostic value; downstream gains are modest and in small-N regimes. **(my take)**

## 3. Method

- Input: log1p CPM of 7,349 cfRNA features + 4 special tokens (CD, TOO, AV, BT). Each sequence embedding is multiplied by its abundance. Encoder: reduce to 128-d, self-attention, Gaussian latent of 32-d; decoder mirrors it with reconstruction and classification heads. **(paper)**
- Training: 25% of features masked per batch, batch 256, lr 1e-4, wd 1e-5, 5,000 epochs, single T4 GPU for 60 hours. **(paper)**
- "Over 306 billion tokens" is claimed in the abstract; how tokens are counted is not explained, and 13,014 samples are the data. **(paper)**

## 4. Data

- 13,014 blood samples (6,792 serum, 6,222 plasma) from 11 suppliers and more than 128 collection sites, mean depth 46 +/- 26M single-end reads; 7,265 cancer, 5,749 without known cancer. **(paper)**
- Cancers: breast 2,956; lung 1,932; colorectal 753; kidney 313; stomach 307; pancreas 213; bladder 169; prostate 156; liver 145; uterine 95; esophageal 91; ovarian 71; cervical 64. **(paper)**
- Split 8,339 / 2,079 / 2,596 (train/val/test). Data is in-house; no data-availability statement found. Feature-selection counts are inconsistent (Methods 799,289 small RNAs; Results 9,491,734 features; threshold 1% vs 2%). **(paper)**

## 5. Evaluation and results

| Task | Result | 95% CI |
|---|---|---|
| Masked-feature R2 | 0.89 vs 0.57 mean baseline | 0.88-0.89 / 0.55-0.59 |
| Augmentation (XGBoost, 50-400 samples), mean AUC gain | +0.032 | 0.014-0.051, p<0.005 |
| Ovarian (N=48) augmentation | +0.063 | 0.004-0.11, 10 seeds |
| Plasma-trained, plasma AUROC | 0.74 | 0.70-0.77 |
| Plasma-trained, serum AUROC | 0.56 | 0.51-0.61 |

- Latent-space classifier on serum: "higher and comparable", no numbers in text. Batch correction vs PCA/Harmony and denoising results: figure-only. **(paper)**
- Intervals exist for the table above (good) but not for the claims the paper is built on (latent transfer, batch correction). **(paper/my take)**
- A Databricks co-authored vendor post reports "Orion" lung cancer 94% sensitivity at 87% specificity in 1,050 patients/controls and a ~30% gain on held-out data, with no CI, independent cohort or named comparator, and internally inconsistent stage wording (all stages vs early stage). This is vendor-only evidence and not in the preprint. **(my take)** https://www.databricks.com/blog/exai-bio-databricks-accelerating-ai-powered-liquid-biopsy-early-cancer-detection

## 6. Critical analysis

- Limitations (paper): no dedicated section; Discussion says more data would help.
- Weaknesses I see (my take):
  - Single vendor, in-house data, no external cohort, no stated code/weights/license/data access. Preprint v1; I found no peer-reviewed version.
  - Unclear whether augmentation experiments used test-split samples; unclear how 5-fold CV interacts with the fixed splits.
  - Whether the pretrained RNA-FM prior helps is only tested via ablations I could not see (Supp. Fig. 2).
  - Reconstruction R2 against a dataset-mean baseline is easy to beat; a PCA/low-rank baseline is the fair one.
  - The serum drop 0.74 to 0.56 suggests assay-version/biofluid shift dominates; the fix is shown only in a figure.
  - Authors are company employees and the company funded the work.
- What would change my mind: leave-one-supplier-out evaluation with CIs, PCA/NMF baselines, and a public cohort.

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1**: shows a small abundance model with CI-reported metrics, and the cohort/biofluid shift (0.74 to 0.56) that holdout tests must expose.
- **E4**: the plasma to serum transfer is a concrete transfer test; the proposal should hold out supplier/site.
- **FW2**: weak evidence that RNA-FM sequence initialisation of abundance features matters; test with a random-initialisation ablation.
- **E2**: the special-token design (assay version, biofluid) is a template for conditioning on batch/modality metadata.
- **E0**: its augmentation gain is a synthetic-mixture-like question; informs mixture design.
- E3, FW3: little. **(my take)**

## 8. Related work

[Eigen Bio raw reads](cfrna-raw-reads-foundation-model-mced.md); RNA-FM; scFMs in [SAE note](scfm-sparse-autoencoders.md) for the latent-structure analysis.

## Resources

- bioRxiv: https://www.biorxiv.org/content/10.1101/2025.03.26.645557v1.full (the .full.pdf exceeded the fetch size limit)
- Could not verify: code/weights/data availability (not found), figure numbers, supplementary tables, peer-reviewed version.

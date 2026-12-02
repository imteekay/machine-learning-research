# Spatial Proteomics and Multimodal Tissue Models: Foundations

Primer on the background needed to read [VirTues-M2](../02-paper-notes/virtues-m2.md) and the tissue-scale papers in Phase 5: what multiplex imaging measures, how a vision transformer is pretrained without labels, how variable marker panels become model inputs, and how frozen encoders are evaluated. It does not repeat the roadmap-level survey in [multimodal-and-spatial.md](./multimodal-and-spatial.md) or the cancer primer in [computational-oncology.md](./computational-oncology.md).

How to read this file: each concept is written as *what it is → why you must master it*. Tags: **[solid]** = textbook or well-established, **[abstract]** = from a paper I read (here mostly the VirTues-M2 paper and code), **[mine]** = my own inference, untested.

## Table of Contents

- [1. Multiplex imaging and H&E](#1-multiplex-imaging-and-he)
- [2. Crops, ROIs, whole slides, registration and pairing](#2-crops-rois-whole-slides-registration-and-pairing)
- [3. Self-supervised ViT pretraining (DINO, iBOT, KDE)](#3-self-supervised-vit-pretraining-dino-ibot-kde)
- [4. Variable marker panels as model inputs](#4-variable-marker-panels-as-model-inputs)
- [5. Early vs late fusion and missing modalities](#5-early-vs-late-fusion-and-missing-modalities)
- [6. Evaluating frozen encoders](#6-evaluating-frozen-encoders)
- [7. Virtual staining and panel selection](#7-virtual-staining-and-panel-selection)
- [8. Open questions](#8-open-questions)

---

## 1. Multiplex imaging and H&E

- **H&E (hematoxylin and eosin)**: a two-dye stain that shows nuclei (blue/purple) and cytoplasm/extracellular matrix (pink) as an RGB image. **[solid]** → Cheap and routine for nearly every cancer patient, so it is the only modality with millions of samples. You must know what it can and cannot resolve (tissue architecture yes, protein identity only indirectly).
- **Multiplex spatial proteomics**: imaging of dozens of protein markers on the same tissue, one grayscale channel per antibody. **[solid]** → It gives cell types and states (CD8 T cell, PanCK tumour, etc.) in their spatial context, which is the tissue-scale "virtual instrument" readout.
- Platforms **[solid]**: *CODEX/PhenoCycler* and *Orion* (fluorescence, cyclic staining, can share a section with H&E); *IMC* (imaging mass cytometry, metal-tagged antibodies, ablates the tissue so no same-slide H&E, coarsest resolution ~1 µm/px); *MIBI* (ion-beam mass spec). → Resolution, noise and panel differ per platform, so a model trained on one platform meets a distribution shift on the next (the batch-effect problem of this field).
- A **marker panel** is the set of antibodies used in one study; panels of 30-60 markers differ by cohort and organ. **[solid]** → Panel heterogeneity is the main reason fixed-channel CNNs/ViTs do not transfer across cohorts.
- Preprocessing used by VirTues-M2 **[abstract]**: resize to 1 µm/px, clip each channel at its cohort's 99th percentile, rescale to [0,1], light Gaussian blur. → Per-channel normalisation is a modelling decision; q99 files ship with the repo's example data.

## 2. Crops, ROIs, whole slides, registration and pairing

- **WSI vs ROI/core**: H&E slides are gigapixel whole-slide images; many multiplex datasets are small regions of interest or tissue-microarray cores. **[solid]** → Grid tiling suits WSIs; for cores, VirTues-M2 instead picks 256² crops by greedy coverage of the tissue mask (95% target) **[abstract]**.
- **Registration**: aligning H&E to the multiplex image so pixels correspond. **Pairing** only says both modalities exist for the same patient/section. **[solid]** → Pixel-level virtual staining needs registered pairs; unregistered or unpaired data can still serve self-supervised pretraining.
- **Patient-level splits**: all crops of a patient go to the same side of a split. **[solid]** → Crops of one tissue are near-duplicates, so crop-level splits leak and inflate every metric. The VirTues-M2 corpus splits 80/20 by patient per cohort **[abstract]**.

## 3. Self-supervised ViT pretraining (DINO, iBOT, KDE)

- **ViT**: an image becomes a sequence of patch tokens (here 14×14 px) plus a [CLS] token, and a transformer attends over all of them. **[solid]** → It is the backbone of every model in this phase; token count, not pixel count, sets the cost.
- **DINO (self-distillation)**: a student network matches the output distribution of a slowly updated (EMA) teacher on different crops of the same image; the teacher is centred (Sinkhorn-Knopp in DINOv2) and sharpened to avoid collapse. **[solid]** → Gives image-level (CLS) embeddings with no labels, which is how a pathology/proteomics encoder is trained at scale.
- **iBOT (masked-patch version)**: the student sees masked patch tokens and must predict the teacher's prototype assignment for those patches. **[solid]** → Gives good patch-level features, needed for segmentation and virtual staining.
- **Register tokens**: extra learnable tokens that absorb high-norm "artifact" attention. **[solid]** → Cleaner patch maps for dense tasks.
- **KoLeo vs KDE regulariser**: both spread embeddings apart to avoid dimensional collapse; VirTues-M2 swaps DINOv2's KoLeo for a kernel density term with a von Mises-Fisher kernel (κ=0.1, weight 0.1) because near-identical crops are common **[abstract]**. → The choice affects stability when a dataset has many near-duplicates (tissue cores).
- **Continual pretraining from an H&E model** (Hibou-L init) **[abstract]**. → Reusing a strong H&E encoder is cheaper than starting from scratch, but it makes "what did multiplex add?" harder to attribute **[mine]**.

## 4. Variable marker panels as model inputs

- **Problem**: the channel count and identity change with each study. A conv layer with fixed input channels cannot take that. **[solid]**
- **Solution used by VirTues / VirTues-M2 [abstract/code]**: embed each marker's protein with a **protein language model (ESM-2)**, project it, and add it to that channel's patch tokens; then run **attention across channels at each spatial position** (marker attention) and keep one summary token per position. The output token count no longer depends on the number of channels. → Marker identity becomes data, so unseen panels are in principle admissible, and a marker never seen in pretraining still gets an embedding from its sequence **[mine: how well this works for unseen proteins is not shown by the paper, as far as I read]**.
- **Training for robustness [abstract]**: every crop sees a random 75-90% subset of its markers, with a cap of 30 channels. → This is a cheap way to teach tolerance to missing markers, and the stated reason the model should handle partial panels.
- **Baseline to keep in mind [mine]**: mean intensity per marker over a crop (or a cell) with a linear classifier; any claim about robustness to panel changes should be compared with this.

## 5. Early vs late fusion and missing modalities

- **Late fusion**: separate encoders per modality, combine their embeddings at the end. **Early fusion**: tokens from all modalities enter one transformer and attend to each other. **[solid]** → Early fusion lets cross-modal context shape each modality's tokens but is costlier and harder to train; VirTues-M2 reports early fusion beats late fusion on NSCLC grading (p=0.027) **[abstract]**.
- **Missing modality**: replace the missing tokens by a learned per-modality mask token and train with modality dropout (one modality dropped in local views with p=0.7 in VirTues-M2). **[abstract]** → A single model then serves H&E-only, multiplex-only and paired inputs, matching how clinical data actually arrive.
- **Masking schedule up to 90-100% of one modality [abstract]** → trains the encoder to in-paint a modality from the other, which is the mechanism behind virtual staining.

## 6. Evaluating frozen encoders

- **Linear probe**: freeze the encoder, fit a logistic/linear head on its embeddings. **[solid]** → Isolates representation quality from fine-tuning capacity; always pair with a trivial baseline.
- **ABMIL (attention-based multiple-instance learning)**: a bag of crop embeddings (one tissue/patient) is pooled with learned attention weights and a label is predicted for the bag. **[solid]** → Patient/slide labels exist, crop labels usually do not.
- **Survival metrics [solid]**: *C-index* = probability that, for a random comparable pair, the patient with the higher predicted risk fails earlier (0.5 random, 1 perfect); *hazard ratio* from a Cox model comparing high- vs low-risk groups; Kaplan-Meier curves and log-rank tests. → Small validation cohorts (VirTues-M2's external set has n=39, 16 events) give wide intervals, so look for bootstrapped CIs and paired tests of the C-index difference rather than the point value.
- **Segmentation/phenotyping**: instance F1 at an IoU threshold (0.5 for VirTues-M2's headline) and per-class F1 **[solid]**.
- **Virtual staining metrics [abstract]**: Pearson correlation, SSIM, MSE, each capturing a different property (pattern, structure, magnitude). → Pearson alone can look good for a blurry mean prediction.

## 7. Virtual staining and panel selection

- **Virtual staining / marker completion**: predict a marker's image from H&E or from other markers, using the encoder's in-painting ability. **[abstract]** → If it works, it turns expensive assays into cheap inference; the risk is hallucinated signal that looks plausible. Validation needs held-out patients and measured ground truth.
- **Panel selection with RL (MAVIS)**: a policy picks the next marker to measure, starting from H&E, using the foundation-model embedding as state; reported to match a full panel with 8 markers **[abstract]**. → Connects directly to the virtual-cell idea of choosing the next experiment (Phase 6 closed loop). **[mine]** The reward is the downstream phenotyping score, so the selected panel is task-specific.

## 8. Open questions

- **[mine]** Does robustness to removed markers hold against the mean-intensity baseline across removal fractions? (Candidate experiment for this phase.)
- **[mine]** How much of the multiplex benefit survives if the H&E branch is swapped for a stronger or weaker H&E model?
- **[mine]** Does ESM-2 identity carry information beyond a learned marker-ID embedding, e.g. for rare markers?

Related notes: [virtues-m2](../02-paper-notes/virtues-m2.md), [VirTues](../02-paper-notes/virtual-tissues-virtues.md), [UNI](../02-paper-notes/uni-pathology-fm.md), [evaluation metrics for biology models](./evaluation-metrics-for-biology-models.md).

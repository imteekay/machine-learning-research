# VirTues-M2: a multimodal (H&E + multiplex) foundation model for tissue proteomics and morphology

> von Querfurth, Klein, Vincent-Cuaz, Jain, Cheng, Wenckstern, Cheng, Liakopoulos, Michielin, Haberecker, Wicki, Frossard, Bunne. *A multimodal foundation model for tissue proteomics and morphology in cancer*. arXiv preprint (2026, v2 27 Nov). [PDF](https://arxiv.org/pdf/2611.31451v2) (47 MB, not stored in `../papers/`) · arXiv: 2611.31451 · Code: [bunnelab/virtues-m2](https://github.com/bunnelab/virtues-m2) (MIT) · Weights: [HF bunnelab/virtues-m2](https://huggingface.co/bunnelab/virtues-m2), branch `v2` (CC BY-NC 4.0)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: read (main text, Methods, Tab. S31; appendix tables only skimmed; code read for model + tokenizer)
- **Read on**: 2026-12-02
- **Builds on**: [VirTues](./virtual-tissues-virtues.md) (multiplex-only predecessor)

## 1. TL;DR

- **What**: a 0.3B-parameter ViT-L that embeds H&E, multiplex spatial proteomics, or both in one early-fusion backbone, initialised from the H&E model Hibou-L and continually pretrained with a multimodal DINOv2 recipe (paper).
- **Why it matters for the virtual cell**: it is the first open model where tissue morphology and protein-level state share one latent space, so "virtual" readouts (marker completion, virtual staining, panel design) become a property of the encoder. Marker identity is an input (ESM-2 embedding), so the panel can change at inference.
- **Main claim**: one backbone covers H&E-only, multiplex-only and paired inputs. The joint model beats either unimodal model on NSCLC grading and phenotyping/segmentation, and finds survival-stratifying tissue signatures in a new 1,053-patient NSCLC cohort (paper).

## 2. Problem it solves

(paper) Spatial proteomics images have a variable number and identity of channels (a marker panel differs by cohort, platform, organ), few cohorts are paired with H&E, and registration is often imperfect. Standard vision models assume fixed RGB channels and single modality, and DINOv2-style pretraining has no notion of multiple modalities. H&E foundation models (UNI, Hibou) ignore the molecular layer; multiplex models (VirTues) ignore morphology.

## 3. Method

**Tokenisation (paper + code, `virtuesm2/models/multiplex_tokenizer.py`)**
- Each multiplex channel is tiled into 14×14 patches. A shared linear layer (196 → 1024) embeds every patch. Each channel's ESM-2 protein embedding goes through a learned linear layer and is **added** to all of that channel's patch tokens (code).
- Tokens are grouped by spatial position. A learnable summary token is added per position, then **two marker-attention layers** (attention across channels at one position) run; only the summary token is kept. The number of tokens becomes independent of channel count (N tokens per image) (code: `encoder_pattern="vv"`, 8 heads, ff 2048).
- H&E uses plain RGB 14×14 patch embedding. A missing modality is replaced by a learned mask token per modality.

**Encoder (paper + code, `virtuesm2_hf.py`)**: ViT-L, 24 layers, 16 heads, dim 1024, SwiGLU, 4 register tokens, layerscale 1e-5. Input is `[CLS, 4 REG, mx tokens, HE tokens]`, i.e. 2N+5 tokens, shared learnable positional embedding. Both modalities attend to each other.

**Pretraining (paper)**: DINOv2 student/teacher, modified:
- iBOT patch loss computed **separately per modality** (Sinkhorn-Knopp centering per modality), averaged 0.5/0.5.
- DINO CLS loss with 2 global (224²) and 8 local (98²) crops; in local views one modality is dropped with p=0.7.
- KoLeo replaced by a **KDE regulariser** on CLS tokens (von Mises-Fisher kernel, κ=0.1, weight 0.1) to avoid collapse when crops look alike.
- Masking schedule: progressively up to 90-100% masking of one modality, so one modality can be in-painted from the other (this prepares virtual staining).
- Augmentation: **random 75-90% marker subset per crop**, channel cap of 30, brightness/shift, blur; HED stain jitter for H&E.
- Sampling: 50/50 H&E vs multiplex, cohort weight (1/|D|)^0.25, paired crops oversampled ×2.
- Compute: 64 GH200 GPUs, batch 1,664, FSDP + xformers, 125k iterations, lr 5.3e-3 (Tab. S31).

**Downstream heads (paper)**: encoder frozen. Crop-level tasks use a linear probe; ROI/tissue-level use ABMIL (8 heads, hidden 256); a CellViT/InstanSeg-style decoder does panoptic segmentation; a decoder does virtual staining/marker completion; MAVIS (RL) selects markers sequentially starting from H&E.

## 4. Data

- (paper) 37 spatial proteomics cohorts, 17,275 multiplex tissues, 5,849 patients, ~270M cells, 314 distinct markers, >13 organs, platforms IMC, Orion, PhenoCycler/CODEX, MIBI. All open or obtained from authors; no in-house data except the new USZ NSCLC cohort for downstream analysis.
- (paper) Paired H&E: 2,948 tissues (PhenoCycler, Orion allow same-section H&E; IMC does not). Extra H&E-only: 14,558 TCGA/GTEx WSIs, 29M crops, curated by UNI-embedding hierarchical clustering down to 2.95M crops.
- (paper) All images resized to 1 µm/px, 256² crops chosen by a greedy 95%-coverage tiling of ROIs, channel-wise 99th-percentile clipping, 80/20 patient-level split per cohort. TCGA/GTEx never used for evaluation.
- (my take) Cohort counts in the public [spora](https://spora.epfl.ch/docs/) release (13,546 images / 5,477 patients / 35 cohorts per its docs) differ from the paper (37 cohorts / 5,849 patients), so the open corpus is probably a subset. Add to [datasets](../03-data/datasets.md).
- (code) `example_data/` (20 MB) has 3 paired H&E/multiplex crops, ESM-2 embeddings for the example markers (76 KB), and per-channel q99 values.

## 5. Evaluation and results

(paper, numbers from the text)
- **Phenotyping/segmentation (Schürch cohort, registered, held out of decoder training)**: cell-instance F1 at IoU 0.5 = **0.650** multimodal vs 0.452 H&E-only vs 0.349 multiplex-only. Beats StarDist and InstanSeg in the H&E setting; matches them in multiplex-only. On a TNBC IMC cohort it matches VirTues on phenotypes.
- **H&E-only benchmarks**: first overall rank across nine external benchmarks, statistically comparable to larger models; colorectal tissue classification macro-F1 0.79 vs 0.75 for UNI2-H.
- **Multiplex**: roughly matches VirTues on most breast-cancer tasks, better on TNBC response (p = 0.006, 0.012).
- **NSCLC grading/subtyping (frozen encoder)**: joint beats H&E-only (p=3.4e-4), multiplex-only (p=5.0e-4), late fusion (p=0.027) on grading.
- **Survival (USZ NSCLC, 316 test patients)**: multiplex score C=0.634 (HR 2.55), H&E score C=0.642 (HR 2.96), combined C=0.646 (HR 3.09, p=5.1e-10). The two scores correlate only weakly (r=0.19). Baselines: demographic C=0.577, diagnostic 0.605, H&E morphology 0.553, immune ratio 0.570. External validation, Monkman cohort **n=39, 16 events**: multiplex C=0.645 (p=0.029), multimodal C=0.636 (p=0.039); H&E-only was not significant.
- **Marker selection (MAVIS + VirTues-M2)**: matches the full panel with 8 selected markers (paper says panels can be halved).
- **Scaling**: ViT-B (96M) to ViT-L improves; beyond ViT-L they saw no further gain (paper hypothesises more data or tuning is needed). Gains continue with more pretraining steps and data.
- Baselines in the paper's comparisons are other foundation models and an ImageNet ResNet-50 with channel-wise PCA. I did not find a plain mean-intensity/linear baseline for the multiplex classification tasks (my take: worth checking in the tables).

## 6. Critical analysis

- Limitations (paper): needs prospective multi-site validation; the survival validation cohort is small; molecular predictions need calibrated uncertainty; panel selection needs wet-lab validation; multimodal does not improve every endpoint.
- Weaknesses I see (my take):
  - The headline survival transfer rests on n=39 / 16 events; the CI on C=0.636 is wide, and the H&E-only failing in that cohort is weak evidence either way.
  - The combined survival gain (C 0.634/0.642 → 0.646) is small; "complementary" rests on r=0.19 between scores, not on a paired test of the C-index difference that I read.
  - The paper's robustness claim (tolerates varying panels) is plausible by design (marker subsets in augmentation, ESM-2 identity) but I did not see a controlled panel-removal curve against a non-learned baseline. This is the candidate for the experiment in `../04-experiments/`.
  - Hibou init plus ~3M curated TCGA/GTEx H&E crops means the H&E side is much stronger than multiplex-specific supervision, so "multiplex adds value" and "H&E init carries it" are entangled.
  - Open weights are CC BY-NC; the pretraining corpus mixes dataset licences; the paper is CC BY-NC-ND.
  - (code) the README example uses `force_download=True`, which re-downloads the 1.2 GB weights on every call. `virtuesm2/models/layers/multiplex_tokenizer/*_xformers.py` and the attention layers import xformers, and `pyproject.toml` pins CUDA builds (torch 2.6.0, xformers 0.0.29.post3), so running on a Mac (MPS/CPU) is not supported out of the box.
- What would change my mind: a panel-removal curve where the model loses more than a mean-intensity baseline; or the 316-patient result failing a bootstrap test of C-index difference vs the best unimodal score.

## 7. Relevance to my research

- Fits the Phase 5 tissue-scale line: a frozen encoder whose input channels are protein identities is a concrete instance of "virtual instrument" readouts across scales (see [causality across biological scales](../01-foundations/causality-across-biological-scales.md) for the cell-to-tissue loop question).
- Hypotheses worth testing:
  1. Panel robustness: linear-probe macro-F1 vs fraction of markers removed, against a mean-intensity baseline (planned as the experiment for this note).
  2. Does the multiplex token count independent of channels cost accuracy when panels are very small (<10 markers)?
  3. Does the CLS embedding of H&E alone predict marker-positive fractions better than UNI features (virtual staining as a linear probe)?

## 8. Related work

- [VirTues](./virtual-tissues-virtues.md): multiplex-only predecessor (marker attention, ESM-2 identity); M2 adds H&E and DINOv2 pretraining.
- [UNI](./uni-pathology-fm.md), Hibou-L (init), UNI2-H: H&E foundation models.
- KRONOS, Spatium (spatial proteomics FMs; see roadmap Phase 5), HEX (H&E to virtual spatial proteomics).
- DINOv2 / iBOT / KDE regulariser: the pretraining recipe, see [spatial proteomics and multimodal tissue models](../01-foundations/spatial-proteomics-and-multimodal-tissue-models.md).

## Resources

- Paper: https://arxiv.org/abs/2611.31451
- Code: https://github.com/bunnelab/virtues-m2 (notebooks `1_inference_PCAs`, `2_cell_segmentation`, `3_virtual_staining`)
- Weights: https://huggingface.co/bunnelab/virtues-m2 (revision `v2`)
- Data: https://spora.epfl.ch/docs/

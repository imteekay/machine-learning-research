# Spatia: multimodal generation and prediction of spatial cell phenotypes

> Kong, Boesen, Lin, Qiu, Yun, Chen, Kellis & Zitnik. *Spatia: Multimodal Generation and Prediction of Spatial Cell Phenotypes*. arXiv preprint 2507.04704 (v3); the page lists ICML as a keyword, venue not confirmed. · Code: [mims-harvard/SPATIA](https://github.com/mims-harvard/SPATIA/tree/main)
>
> PDF not downloaded into `../papers/`.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (arXiv HTML read through a summarising fetch, first ~100k of ~136k characters; numbers are as relayed, not checked against tables; repo not opened)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a cell-level, multi-scale model for image-based spatial transcriptomics that fuses morphology (ViT tokens) and gene tokens by cross-attention, adds niche and tissue transformers, and generates control-to-target cell morphology with confidence-weighted flow matching **(paper)**.
- **Why it matters for the virtual cell**: it is a generative spatial module that predicts morphology change without paired before/after cells, via weak optimal-transport pairing.
- **Main claim**: about 8% gain in generative fidelity and up to 3% in predictive accuracy across 12 tasks against 18 models; the authors call predictive gains "modest" **(paper)**.

## 2. Problem it solves

Image-based ST gives morphology, expression and position, but methods treat them separately or at patch/spot resolution. Perturbation-like morphology shifts have no paired measurements **(paper)**.

## 3. Method

- Hierarchy: cell (morphology + gene cross-attention), niche (256x256 px), tissue **(paper)**.
- Weak pairs: entropy-regularised OT (Sinkhorn) in PCA gene-expression space with spatial proximity constraints **(paper)**.
- Confidence-aware flow matching: OT coupling strength weights each pair **(paper)**.
- Condition-contrastive regularisation; sliced Wasserstein alignment in a frozen CellProfiler feature space **(paper)**.
- Needs pretrained gene (scPRINT) and image encoders; from-scratch training degrades **(paper)**.

## 4. Data

MIST, assembled from 74 sources: about 25.9M cell-gene pairs (MIST-C), 2M niche-gene pairs (MIST-N), 20K tissue entries (MIST-T); 17 tissues, 60 donors, four platforms; donor-disjoint 70/10/20 split **(paper)**. Log MIST in [datasets](../03-data/datasets.md) if used.

## 5. Evaluation and results

- Generation: FID 58.5 vs CellFlux 64.1 and GeneFlow 62.4; KS 0.65 vs 0.57 (CellFlux); baselines CellFlux, MorphDiff, GeneFlow **(paper)**.
- Clustering on Xenium ARI 0.735, NMI 0.806; on CosMx scFoundation has higher NMI (0.560 vs 0.490) **(paper)**.
- Biomarker status (BCNB): AUC 0.902/0.825/0.744 for ER/PR/HER2 vs UNI 0.891/0.820/0.732 **(paper)**.
- Also HEST-Bench gene prediction (top 50 HVGs), annotation tasks; pairing-noise robustness 10-40% (FID 59.2 to 63.8 at moderate noise) **(paper)**.
- Baselines for the predictive tasks are pathology and cell FMs; I did not see simple spatial-smoothing or ridge baselines listed.

## 6. Critical analysis

- Limitations (paper): predictive gains modest; weak OT pairing is noisy; generation is distributional, not reconstruction of a measured target cell; needs pretrained encoders.
- Weaknesses I see (my take): (a) the "perturbation" is a morphology transition between OT-paired cells, not an intervention, so it is not a causal virtual-cell claim; (b) pairing is built from expression, then the model is credited for predicting morphology from expression-conditioned pairs, which risks circularity; (c) FID/KID gains of a few points need seed intervals (the summary notes inconsistent seed counts, 3 vs 3-4); (d) gains of 0.5-1 AUC points over UNI are within plausible split noise.
- What would change my mind: a held-out real perturbation with paired morphology (e.g. a spatial Perturb-seq or Perturb-map style assay) where the OT-pair prediction beats a shuffled-pair control.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: relevant to the generative-plus-spatial module and to the question of whether cross-modality (image, expression) conditioning helps.
- Hypotheses worth testing:
  1. OT weak-pair quality: on a public Xenium breast section, pair control and target cells by Sinkhorn on PCA vs by random pairing within the same niche, train the same small flow-matching head, and compare KS on CellProfiler-style features. Falsified if random pairing is within 0.02 KS of OT pairing.
  2. Does expression conditioning help morphology prediction at all? Ridge regression from top-50 PCs to morphology features vs the full model on HEST-Bench breast. Falsified if ridge reaches 90% of the model's Pearson.
  3. Donor-disjoint vs random split gap on a 10-sample HEST subset with a ViT feature plus ridge: if the gap is under 0.02 Pearson, the benchmark's donor split is not what drives difficulty.

## 8. Related work

- Multi-scale spatial FM with similar hierarchy: [stofm](stofm.md); spatial FMs in the comparison: [nicheformer](nicheformer.md), [scgpt-spatial](scgpt-spatial.md).
- Why predictive gains over specialist models deserve scepticism: [simple-models-beat-scfms](simple-models-beat-scfms.md), [zero-shot-scfm-limitations](zero-shot-scfm-limitations.md).
- Lightweight spatial alternative: [sage-fm](sage-fm.md).

## Resources

- arXiv: https://arxiv.org/abs/2507.04704
- Code: https://github.com/mims-harvard/SPATIA/tree/main
- Project page: https://zitniklab.hms.harvard.edu/SPATIA/

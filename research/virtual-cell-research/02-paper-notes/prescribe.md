# PRESCRIBE: evidential uncertainty for single-cell response prediction

> Cheng J, Chi C, Zhou J, Xin H, Xia J. *PRESCRIBE: Predicting Single-Cell Responses with Bayesian Estimation*. arXiv 2510.07964 (v1, 2025-10; includes a NeurIPS checklist, acceptance not confirmed). Code: https://github.com/Bunnybeibei/PRESCRIBE

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Read via arXiv HTML (first ~100k of ~162k characters, model-extracted); repo not opened.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (summary-level)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: **(paper)** A multivariate deep evidential regression (extension of Natural Posterior Network) that outputs a response prediction plus a "pseudo E-distance" confidence score for unseen gene perturbations.
- **Why it matters for the virtual cell**: **(my take)** Uncertainty/calibration is what lets a virtual cell decide which in-silico predictions to trust in a closed loop.
- **Main claim**: **(paper)** Confidence correlates with accuracy, and dropping the least-confident 10% raises accuracy.

## 2. Problem it solves

**(paper)** Perturbation-prediction accuracy varies per perturbation, especially for genes functionally far from training genes; point predictors give no reliability signal.

## 3. Method

- **(paper)** Normal-Inverse-Wishart conjugate prior over expression; score = posterior evidence (normalizing flow over a latent perturbation space, epistemic proxy) combined with negative normalized predictive entropy (aleatoric proxy). scGPT gene embeddings by default; low evidence reverts toward the control profile.
- **(paper)** Losses: expected log-likelihood with entropy regularizer, a ListMLE ranking loss aligning predicted and reference E-distance order, and an uncertainty regularizer against vanishing gradients.

## 4. Data

**(paper)** Norman, Replogle2022 Rep1 and Replogle2022 K562.

## 5. Evaluation and results

- **(paper)** Baselines: AverageKnown, Linear, Linear-scGPT, CellOracle, samsVAE, GraphVCI, scFoundation, scGPT, GEARS, GEARS-Drop. Metrics: Pearson and directional accuracy on log-fold changes (all and top-20 DEGs); confidence-accuracy Pearson/Spearman; ECE in the appendix.
- **(paper)** Norman correlation 58.38 unfiltered, 64.32 after removing least-confident 10%, vs scGPT 61.48. Rep1 59.18 vs scGPT 50.32. K562 36.20 vs 32.72.
- **(paper)** Ablations: random filtering does not reproduce gains; removing the informative prior or ranking loss hurts calibration.
- **(my take)** Unfiltered PRESCRIBE does not beat scGPT on Norman, so headline gains rely on abstention; the reference "truth" for confidence is E-distance, so calibration is measured against that proxy.

## 6. Critical analysis

- Limitations (paper): uncertainty evaluation depends on the choice of reference state; assumes continuous data; appendix discusses embeddings and epistemic representation.
- Weaknesses I see (my take): no coverage guarantees (contrast with conformal methods); evaluated only on K562-like Perturb-seq; Pearson on raw deltas is inflated by the shared mean shift (see Systema).
- What would change my mind: calibration surviving centered metrics and a leave-cell-line-out split.

## 7. Relevance to my research

- How it relates to the proposal: **(my take)** supplies the abstention signal for Phase 4/6 active-learning loops (cf. IterPert).
- Hypotheses worth testing:
  1. Compute ECE and confidence-vs-error Spearman of PRESCRIBE vs a 5-seed GEARS ensemble on Norman: falsified if the ensemble is as well calibrated.
  2. Recompute accuracy-vs-coverage with Systema centered Pearson-delta: falsified if the 10%-filter gain vanishes.
  3. Add split-conformal intervals on a ridge baseline and compare coverage on Replogle K562: falsified if empirical coverage is not within 2 points of nominal 90%.

## 8. Related work

GEARS ([gears](gears.md)), scGPT, [systema](systema.md), [iterpert-active-learning-perturb-seq](iterpert-active-learning-perturb-seq.md), [pertadapt-closing-the-loop](pertadapt-closing-the-loop.md).

## Resources

- https://arxiv.org/abs/2510.07964 · https://github.com/Bunnybeibei/PRESCRIBE

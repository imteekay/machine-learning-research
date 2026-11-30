# Departures: Schrödinger-bridge transport for single-cell perturbation prediction

> Chi C, Huang Y, Xia J, Zheng J, Liu Y, Zang Z, Li SZ. *Departures: Distributional Transport for Single-Cell Perturbation Prediction with Neural Schrödinger Bridges*. arXiv 2511.13124 (v1, 2025-11-17; no peer-reviewed venue stated). Code: https://github.com/ChangxiChi/Departures

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Read via arXiv HTML through a model-extracted summary; the repo was not opened, so no (code) claims.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (summary-level; tables as extracted)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: **(paper)** A Schrödinger-bridge (entropy-regularized dynamic OT) model mapping control-cell distributions to perturbed-cell distributions, with minibatch-OT pairing, plus a discrete gene-activation model used as a mask.
- **Why it matters for the virtual cell**: **(my take)** Direct control-to-perturbed transport is the OT/bridge alternative to noise-to-data flow matching (scDFM, MapPFN) and predicts distributions, not means.
- **Main claim**: **(paper)** Lower E-distance and EMD than GraphVCI, scGPT, CPA, chemCPA, GEARS, GRAPE on Adamson and sci-Plex3.

## 2. Problem it solves

**(paper)** Sequencing is destructive, so control and perturbed cells are unpaired. Predict expression under unseen CRISPR knockouts or drugs as a distribution.

## 3. Method

- **(paper)** Bridge matching with Brownian-bridge endpoints, Euler-Maruyama sampling, predicts the endpoint x_T rather than velocity; loss only over genes expressed after perturbation.
- **(paper)** Pairing by minibatch Sinkhorn OT within each batch, replacing Iterative Markovian Fitting; authors argue the reverse (perturbed-to-control) process is ill-posed for conditional perturbation.
- **(paper)** Discrete CTMC over binary gene activation (cross-entropy); final output = continuous prediction x activation mask. Conditioning on cell type and perturbation, encoded with GRN priors from the authors' earlier work.
- **(paper)** AdamW, lr 1e-3, batch 64, 50 sampling steps, sigma 0.2, two A100s.

## 4. Data

**(paper)** Adamson (87 single-gene perturbations, one cell type, 5,000 genes, 70/30 split on perturbed genes); sci-Plex3 (187 compounds, 4 doses, 3 cell types, 2,000 genes). Log1p + HVGs.

## 5. Evaluation and results

- **(paper)** Metrics: E-distance and squared EMD on all genes, top-20, top-40 DE genes. Baselines: GraphVCI, scGPT, CPA, chemCPA, GEARS, GRAPE (GEARS/GRAPE deltas added to controls).
- **(paper)** Adamson all-genes E-dist 0.5955 vs 0.7905 (GRAPE); sci-Plex3 all-genes E-dist 0.5478 vs 0.7847 (chemCPA).
- **(paper)** Discrete model Pearson on activation probabilities 0.91-0.99, no baseline given.
- **(my take)** Baselines are not the strong ones (no mean/linear/PCA baseline listed), so the margin is hard to interpret; sci-Plex3 DE40 EMD std (0.0340) is close to its mean (0.0565).

## 6. Critical analysis

- Limitations (paper): minibatch OT only approximates the SB. No dedicated limitations section was found.
- Weaknesses I see (my take): ablation on Adamson only (one cell type); E-distance/EMD are the metrics most favourable to distribution-matching and can reward mean shift poorly; no unseen-cell-type split; GRN prior inherited from prior work.
- What would change my mind: beating a mean-of-training-perturbations and a ridge baseline under PerturBench/Systema-style splits.

## 7. Relevance to my research

- How it relates to the proposal: **(my take)** tests whether bridge/OT transport adds value over plain flow matching in the Phase 4 generative arm.
- Hypotheses worth testing:
  1. On Norman 2019 (public), Departures vs scDFM vs a ridge/mean baseline under Systema centered metrics: falsified if Departures does not beat the mean baseline on centered Pearson-delta.
  2. Ablate minibatch-OT pairing vs random pairing on Replogle K562: falsified if E-distance gap is within seed std (3 seeds).
  3. Remove the discrete activation mask: falsified if top-DE-gene EMD does not worsen.

## 8. Related work

CellOT, scDFM ([scdfm](scdfm.md)), PerturBench ([perturbench](perturbench.md)), Systema ([systema](systema.md)), GEARS ([gears](gears.md)), CPA ([cpa](cpa.md)).

## Resources

- https://arxiv.org/abs/2511.13124 · https://github.com/ChangxiChi/Departures

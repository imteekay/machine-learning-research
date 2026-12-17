# Sousa thesis: hybrid ODE–neural models for missing signaling dynamics

> Ronaldo Nogueira de Sousa. *Exploring Hybrid Modeling of Cell Signaling Pathways: Combining Neural Networks and ODEs to Tackle the Lack of Isolation Problem*. USP PhD thesis, 2025; public deposit 2026. Marcelo da Silva Reis (advisor), Ronaldo Fumio Hashimoto (co-advisor). [USP record](https://repositorio.usp.br/item/003290114) · [Full text and DOI](https://doi.org/10.11606/t.95.2025.tde-10022026-122908)

**(paper)** = thesis; **(my take)** = interpretation. All scores are author-reported.

- **Roadmap phase:** [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status:** read (targeted read of methods, §§5.2–5.3, Tables 5.1–5.3 and limitations in Chapter 6; figures not independently digitized).
- **Read on:** 2026-12-15

## 1. TL;DR

- **What:** preserve a partial ODE and learn a neural correction for missing dynamics. **(paper)**
- **Why it matters:** this separates a biologically motivated predictor from an unconstrained predictor without equating a good trajectory fit with a correct mechanism. **(my take)**
- **Main claim:** the hybrid improves trajectories over the truncated mechanistic model in simulations and gives varying accuracy on held-out AU565 treatment conditions. **(paper)**

## 2. Problem it solves

The assumed subsystem can exchange signals with unmodeled species or parallel pathways. An isolated ODE can then give the wrong trajectory even if its retained interactions are plausible. **(paper)**

## 3. Method

A universal differential equation combines mechanistic dynamics and a learned neural term. The training objective compares predicted and observed time series using MAE. In the breast cancer example, the model uses a Raf–MEK–ERK core, with pERK as a focal readout, and a neural component for unmodeled terms. Mechanistic and neural parameters can be optimized jointly. **(paper)**

## 4. Data

The thesis progresses from a synthetic network, to synthetic observations from an Iwamoto cell-cycle model, to experimental breast-cancer signaling data (§5.3). The time-course source is the [breast cancer signaling panel](tognetti-2021-breast-cancer-signaling.md); the primary paper identifies the time-course assay as mass cytometry, distinct from its separate baseline mass-spectrometry proteomics. For AU565, the thesis aggregates each sampled population to a median per marker and time point. Successive time points measure different cells. **(paper)**

## 5. Evaluation and results

- **Synthetic control (§5.2.1, Tables 5.1–5.2):** across ten held-out initial conditions, mean SMAPE is 24.6% for the hybrid and 58.5% for the partial mechanistic model. This compares trajectory prediction, not uniqueness of the learned correction. **(paper / my take)**
- **Cell-cycle simulation (§5.2.2):** mean test SMAPE is 8.77% for the hybrid. This uses simulated data from a mechanistically detailed model, not patient measurements. **(paper)**
- **AU565 (§5.3, Table 5.3):** retain two series from one treatment; train on other treatments; repeat across five treatments. SMAPE for the two series: EGF 1.82% and 2.32%; iPKC 1.56% and 1.56%; iEGFR 3.97% and 4.24%; iPI3K 5.75% and 2.49%; iMEK 8.73% and 7.40%. The table reports the hybrid, not a head-to-head comparison against a matched neural-only or mean-trajectory baseline on those same real-data splits. **(paper)**

## 6. Critical analysis

- The thesis explicitly cautions that missing biological inputs are unobserved, so predictive accuracy does not validate their recovered values. Population medians also discard heterogeneity. **(paper)**
- The reported real-data test is treatment transfer in one line, not cell-line or donor transfer. Before reproduction, verify which inputs are available at prediction time and whether marker selection, imputation and scaling are fitted inside each outer split. **(my take)**
- A matched-input ODE-only, neural-only and mean-trajectory comparison would tell us whether the mechanistic prior improves predictions. Even if it does, component recovery is a separate endpoint. **(my take)**

## 7. Relevance to my research

The narrow extension is to audit the panel for matching markers, treatments, time points and independent replicates across lines. If coverage is adequate, compare the hybrid with simpler baselines on held-out lines under the same information rules. Evaluate the pathway time course directly, not sensitivity or RNA prediction. This would complement, not replace, the [proposal's CD4+ donor test](../00-plan/proposals/causal-research-proposal.md). **(my take)**

## 8. Related work

[BSB 2023 chapter](sousa-2023-hybrid-identifiability.md) · [Tognetti et al.](tognetti-2021-breast-cancer-signaling.md)

## Resources

The external USP PDF is linked above; no local PDF or author implementation was added.

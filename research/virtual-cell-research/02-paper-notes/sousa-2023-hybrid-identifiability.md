# Sousa et al. (2023): hybrid models for partially known signaling dynamics

> Ronaldo N. Sousa, Cristiano G. S. Campos, Willian Wang, Ronaldo F. Hashimoto, Hugo A. Armelin, and Marcelo S. Reis. *Exploring Identifiability in Hybrid Models of Cell Signaling Pathways*. BSB 2023, Springer LNCS, pp. 148–159. [DOI](https://doi.org/10.1007/978-3-031-42715-2_14) · [SBC abstract](https://sol.sbc.org.br/index.php/bsb/article/view/26072) · [author repository](https://github.com/Dynamic-Systems-Biology/BSB-2023-Hybrid-modeling)

**(paper)** = conference abstract; **(my take)** = interpretation. Evidence from the later thesis is recorded separately.

- **Roadmap phase:** [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status:** skimmed (abstract only). Springer and SBC did not expose the manuscript body in the accessible versions; no local PDF.
- **Read on:** 2026-12-15

## 1. TL;DR

- **What:** a universal differential equation (UDE) combines a partial first-principles ODE with a feedforward neural correction. **(paper)**
- **Why it matters:** a mechanistic model can be wrong because the modeled subsystem is not isolated, even if its included reactions are reasonable. **(my take)**
- **Main claim:** the authors report preliminary evidence that the hybrid captures missing communication with the rest of the simulated network. **(paper)**

## 2. Problem it solves

Use what is known about a signaling subsystem while allowing data to correct its dynamics when interactions outside the subsystem are omitted. Calibration and identifiability are separate challenges. **(paper)**

## 3. Method

The abstract describes an incomplete ODE and a feedforward neural component calibrated against trajectories from the complete simulator. It does not specify enough to verify the loss, parameter constraints, or how the correction was scored. **(paper)**

## 4. Data

Synthetic trajectories from a network of 38 chemical species and 51 reactions. Twelve reactions form the partial model. No biological measurement is reported in the abstract. **(paper)**

## 5. Evaluation and results

The abstract reports preliminary recovery of missing communication, without numerical results. Splits, comparators, metrics, and whether the study directly scores the omitted term could not be verified from the chapter. The later thesis reports its own results; do not cite them as chapter results. **(paper / my take)**

## 6. Critical analysis

- A useful fitted correction need not uniquely identify the omitted reactions. Several latent mechanisms could yield the same observed trajectory. **(my take)**
- To assess mechanism recovery, score the correction against an independently known simulated term, separately from trajectory error, on operating conditions held out of model selection. **(my take)**

## 7. Relevance to my research

This motivates the synthetic control in the [causal proposal](../00-plan/proposals/causal-research-proposal.md), not a claim about identification in cancer. No separate POC: the later thesis already expands the synthetic setup, and repo [E4.9](../04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md) already illustrates that prediction and structural recovery can disagree. Neither substitutes for a direct correction-recovery test if that becomes a thesis endpoint. **(my take)**

## 8. Related work

[Sousa thesis](sousa-2025-hybrid-signaling-thesis.md) · [Tognetti et al.](tognetti-2021-breast-cancer-signaling.md)

## Resources

Use the DOI for the archival chapter. The linked author repository was not audited or executed.

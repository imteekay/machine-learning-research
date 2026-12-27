# CLAMP: a mechanistic probe of regulatory structure in single-cell foundation models

> Anonymous authors (double-blind). *A Mechanistic Probe of Regulatory Structure in Single-Cell Foundation Models*. Under review at ICLR 2027 (OpenReview id `bJ9SqZK1KQ`; not peer-reviewed, version as downloaded 2026-12-24). [PDF](../papers/a-mechanistic-probe-of-regulatory-structure-in-single-cell-foundation-models.pdf) · [OpenReview](https://openreview.net/forum?id=bJ9SqZK1KQ) · Code: "released upon acceptance" (not available).

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (main text, Appendices A, B and K; the other appendices, M and N included, were not read)
- **Read on**: 2026-12-24

## 1. TL;DR

- **What**: CLAMP fits one shared gene regulatory network (Hill-type steady-state ODE, one column per perturbed regulator) *through a frozen encoder*. The network predicts fold changes, those edit real control cells, and the encoder embeds them. The loss is the squared error between predicted and observed embedding shifts. Scoring happens in gene space, never in embedding space **(paper, §2)**.
- **Why it matters for the virtual cell**: it separates "the scFM lacks regulatory information" from "the downstream predictor is weak", which accuracy benchmarks cannot do. It also gives an inspectable network instead of a prediction.
- **Main claim**: through Identity the probe recovers 70–89% of an empirical ceiling. Through four scFMs (scGPT, scPRINT, Stack-Large, Tahoe-x1) recovery is generally below a 512-d random projection (all but 3 of 36 comparisons), and the deficit sits in regulator-specific (non-shared) response **(paper, §4.1)**.

## 2. Problem it solves

Perturbation benchmarks show scFMs losing to additive and mean baselines (Ahlmann-Eltze 2025, Wenteler 2025), but a poor score confounds the encoder with the trained predictor. CLAMP removes the learned predictor: the only thing fitted is a mechanistic network, so differences across encoders are attributable to the encoder **(paper, §1)**.

## 3. Method

- **Model**: dx_g/dt = b_g + Σ_k A_gk h(x_k) − γ x_g, Hill h with shared n, K, γ. The perturbed gene is clamped at its observed mean, and the steady state (Eq. 2) is solved by damped fixed-point iteration. Only columns of A for directly perturbed genes are learned **(paper, §2.1, §2.3)**.
- **Cell editing**: 32 anchor control cells, fold change applied to counts (thinning for decreases, proportional addition for increases) **(paper, §2.2, Appendix C)**.
- **Loss**: squared error of mean-embedding shifts (Eq. 4), plus a control-state anchor term and an ℓ1 penalty. Gradients pass through the frozen encoder and, by implicit differentiation, through the equilibrium (Appendix F) **(paper, §2.3–2.4)**.
- **Layerwise analysis**: refit at intermediate layers, refit through a local linear approximation (Jacobian at anchors), and two fit-free readouts: "separable interventions" (effective dimensionality of regulator-specific responses after removing the shared response) and per-direction transmission along the 48 leading response PCs **(paper, §2.5)**.
- **Assumptions (Appendix A)**: steady state under sustained CRISPRa/i (not drug time courses), one deterministic equilibrium per intervention (no cell-level variation or multistability), regulators restricted to perturbed genes, shared Hill scalars **(paper)**.

## 4. Data

- Norman 2019 (CRISPRa K562; 102 single-gene interventions fitted, 129 two-gene combinations held out for DGI), Replogle 2022 CRISPRi K562 (58) and RPE1 (67), X-Atlas/Orion CRISPRi HCT116 (100 strongest eligible). CRISPRi targets must be annotated TFs (Lambert 2018) with ≥25 cells and ≥30% knockdown. Gene panel: 2,500 most variable genes plus all perturbed genes. 20% of cells per intervention held out **(paper, §3)**.
- All four datasets are public. X-Atlas/Orion (HCT116) is not yet in [datasets](../03-data/datasets.md); I did not add it because nothing here uses it.

## 5. Evaluation and results

Metrics: SGI and DGI (Pearson across genes between predicted and observed change, targets excluded), Top-1 retrieval after subtracting the mean response across interventions. Mean ± SD over three seeds that vary the held-out cells **(paper, §3)**.

| Norman | SGI | DGI | Top-1 |
|---|---|---|---|
| Oracle (training-cell mean) | 0.83 | 0.90 | 0.91 |
| Identity | 0.72 | 0.78 | 0.63 |
| PCA (512) | 0.63 | 0.71 | 0.59 |
| Random projection (512) | 0.46 | 0.55 | 0.54 |
| Random projection (64) | 0.20 | 0.21 | 0.48 |
| scGPT / scPRINT | 0.27 / 0.27 | 0.35 / 0.35 | 0.11 / 0.24 |
| Stack-Large / Tahoe-x1 | 0.35 / 0.15 | 0.41 / 0.23 | 0.30 / 0.13 |
| scGPT shuffled labels / random weights | 0.04 / 0.00 | 0.05 / 0.00 | 0.01 / 0.00 |

Values copied from Table 1 **(paper)**. Other findings **(paper)**:

- Identity reaches 70–89% of the oracle across datasets. DGI is 87% of its ceiling without any two-gene fitting. Oracle SGI is low on the other datasets (0.28 K562, 0.53 RPE1, 0.30 HCT116), so a high percentage there rests on a small ceiling.
- A 64-d random projection has SGI 0.20 yet retrieves the right intervention for 48% on Norman. Three scFMs beat it on SGI (0.27–0.35) and none exceeds 30% Top-1. This is the "shared response vs specific response" asymmetry (§4.1).
- Layerwise (Fig. 2, Norman): Stack-Large DGI falls from about 0.52 (earliest block) to 0.41 (output). scGPT rises from about 0.22 to 0.35. Separable interventions: 8.4 in gene space, 6.3 after a 64-d random projection, 2.4–4.5 at scFM outputs, already reduced at the first block. Transmission of directions 16–48 is 61–69% of the leading five at scFM outputs, about uniform for the random projection. Whitening does not close the gap (Appendix J.10, not read).
- Structural validation (Fig. 3, Norman): of 19 TFs with a reference, 6 show significant enrichment in the observed K562 responses. Identity recovers 4 of those 6 in every seed (KLF1 erythroid, SPI1 monocyte, IRF1 interferon, CEBPA granulocyte). scGPT, scPRINT and Stack-Large validate about 2–3, Tahoe-x1 1 (matching the shuffled-label control). GRNBoost2, GENIE3 and SimiC on the same cells validate at most 3 of the 6.
- Compute: roughly 500 H200 GPU-hours reported, fits 5 min to 12.4 h each (Appendix K).

## 6. Critical analysis

- **Limitations (paper)**: steady-state assumption, one equilibrium per intervention, regulators limited to perturbed genes, shared Hill scalars (Appendix A). The authors call Identity "a recovery reference, not ground truth".
- **Weaknesses I see (my take)**:
  - The probe tests the *combination* of encoder, fixed mechanistic family, count-editing procedure and loss, not the encoder alone. A deficit could come from the encoder's sensitivity to count-edited inputs (edited cells are synthetic, off the encoder's training distribution), not only from missing regulatory information. The linearized-refit and transmission analyses partly address this but also use the same edited anchors.
  - "Recovery" is defined by agreement of predicted and observed gene-space responses via the encoder's gradient signal. Gradients through a deep nonlinear encoder at only 32 anchor cells can be noisy or saturated, so a lower score is not strictly "information absent". The negative controls (random weights, shuffled labels) show the pipeline can detect nothing, but there is no positive control showing it can detect a *good* encoder, other than the trivially linear ones.
  - Comparisons with random projections are partly a statement about linearity: a random linear map preserves distances and the Jacobian is constant, which favours an optimiser fitting shifts. PCA and random projection were never "pretrained on scale", so this is not evidence that pretraining is harmful in general.
  - Only perturbed-regulator columns are fitted and only 58–102 interventions are used per dataset, so the 19-TF structural test is small (6 TFs validated in observed data). Enrichment depends on K562-matched references.
  - The paper is anonymous, under review, with code not released and no independent replication. Appendices on controls, whitening and structural validation (J, M, N) were not read by me.
  - The headline prescription (contrastive pretraining objectives) is a suggestion, not tested by pretraining anything.
- **What would change my mind**: an encoder pretrained with an intervention-contrastive objective that does recover more specificity under the same probe; or evidence that the probe's score tracks held-out Perturb-seq prediction independent of the encoder family; or recovery that rises when the anchor edits are replaced by in-distribution perturbed cells.

## 7. Relevance to my research

- **Research proposal**: relevant to the Master's hypothesis (does added context beat RNA-only models on knockout response?) as a caution: a frozen scFM embedding may be a lossy channel for the regulator-specific part of the response, so an adapter on top of it inherits the loss. It supports preferring raw-expression or PCA inputs as strong baselines (I1, I19).
- **Consistency with existing repo evidence**: agrees with [attention-edges-no-value](./attention-edges-no-value.md) (edges add nothing beyond gene-level features), [E0.5](../04-experiments/perturbation-and-causality/E0.5-coexpression-vs-intervention/README.md) (co-expression barely ranks knockout targets) and [E2.3](../04-experiments/interpretability/E2.3-scfm-sae-pathways-vs-regulation/README.md) (regulation not recovered), and links to [Systema](./evaluating-perturbation-far-from-straightforward.md)-style findings that metrics reward the shared response.
- **Hypotheses worth testing**: (H-a) the shared-vs-specific asymmetry appears in simple frozen-feature regressions on Norman, with PCA and random projections of equal width; (H-b) intervention-contrastive fine-tuning raises the separable-interventions count. Neither is tested here (see the POC decision in the research log).

## 8. Related work

CellMNN, FLeCS, PerturbODE, PHOENIX, CellBox and Bicycle (regulatory-dynamics recovery); GEARS, CPA, AttentionPert (regression-style prediction); Systema (shared-response bias), Bendidi 2024 (PCA still rules), Kedzierska 2025 (zero-shot limits) **(paper, §1.1)**.

## Resources

- Paper PDF (local): [papers/a-mechanistic-probe-of-regulatory-structure-in-single-cell-foundation-models.pdf](../papers/a-mechanistic-probe-of-regulatory-structure-in-single-cell-foundation-models.pdf)
- Source: [OpenReview forum](https://openreview.net/forum?id=bJ9SqZK1KQ) (automated access was blocked; the PDF was saved manually from a browser).
- Code and configs: not released.

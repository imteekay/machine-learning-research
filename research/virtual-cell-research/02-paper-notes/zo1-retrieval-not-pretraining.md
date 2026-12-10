# Zo-1: retrieval plus a closed-form operator matches or beats pretrained perturbation models

> Brilli D., Georgila M. *Retrieval, not pretraining: Zo-1 sets the state of the art in single-cell perturbation prediction*. arXiv preprint (v1 2 Dec 2026, v2 4 Dec 2026; Zo Labs). [PDF v1](../papers/zo1-retrieval-not-pretraining.pdf) · [PDF v2](../papers/zo1-retrieval-not-pretraining-v2.pdf) · arXiv: [2612.04139](https://arxiv.org/abs/2612.04139) · Code: paper says https://github.com/Zo-Labs/zo-1; weights on Hugging Face `zolabs/zo1` (gated, manual access review, Apache-2.0 per the card)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md) (perturbation prediction); touches Phase 2 (are pretrained FMs needed?) and Phase 6 (selective prediction for screens)
- **Status**: read (full text, text extracted from the PDF; figures and appendix tables not inspected)
- **Read on**: 2026-12-06

No code was read: the repo is gated and I have no access. Everything below is **(paper)** or **(my take)**. All headline numbers are author-reported on a preprint, not independently reproduced.

## 1. TL;DR

- **What**: a perturbation-response model with four parts: (1) a kernel picks measured responses of related perturbations, (2) a closed-form reduced-rank operator carries them into the query cell context, (3) a recentred flow adds per-cell shape without moving the mean, (4) a decoder makes counts. Only the kernel changes between three tasks. A reliability head ranks queries before truth is known. **(paper)**
- **Why it matters for the virtual cell**: it is a cheap, strong baseline that says where the signal is: in transport of measured effects and in the condition mean, not in model scale. It fits the I1, I16, I17 and I19 picture and adds a usable abstention mechanism.
- **Main claim**: a 0.52M-parameter operator fitted in ~6 s on CPU, with no pretraining corpus, leads State on cross-context transfer (86 of 92 paired metrics), Tahoe-100M transport (32 of 42) and Tahoe zero-shot lines (0.756 vs 0.597 Pearson Δ), and leads published numbers on 14 of 16 Systema columns. **(paper)**

## 2. Problem it solves

Predict the post-perturbation profile of a (context, perturbation) pair that was not measured. The paper separates three tasks by what is held out: transport (perturbation measured in other contexts), unseen perturbation (measured nowhere), zero-shot context (the whole context is unseen except its controls). **(paper, Table 1)** It motivates this by prior work showing linear baselines match deep models and by the 2026 Virtual Cell Challenge, where the top three entries all carried measured responses across lines. **(paper)**

## 3. Method

- Condition-mean response δ(c,p) = mean log1p perturbed minus mean of the same object's non-targeting controls, over G = 2,000 genes (Eq. 1). **(paper)**
- Kernel weights w_i = K(p, p_i) pick analogues; x = Σ w_i δ(c_i, p_i); mean μ = A(φ_c) x + b(φ_c) (Eqs. 2-4).
- **Kernels.** Transport: identity kernel, uniform average over donor contexts (genes) or softmax of donor-target response correlation, T = 0.1 (drugs). Unseen perturbation: STRING v12 edges (experimental + database channels only, confidence ≥ 0.7, top-32 neighbours; text mining and co-expression excluded to avoid leakage), plus a CRISPRi-specific term that sets the perturbed gene's own level to control × median knockdown ratio. Zero-shot: no measured evidence at all. **(paper)**
- **Operator, closed form per target context.** Stage 1: per-gene diagonal ridge (µ = 0.1). Stage 2: reduced-rank (r = 128) ridge (λ = 10) on the residual. 0.518M parameters. Chemical transport uses λ = 0.1 with no rank term. Unseen-perturbation uses a single ridge in the rank-128 basis. **(paper)**
- **Zero-shot collapse (Eq. 11).** With nothing to fit, A reduces to diag((φ_c,g + ε)/(φ̄_g + ε))^γ: the training-panel average response, rescaled gene-wise by target control expression over average control expression. γ = 1 and ε were chosen on six development lines. **(paper)**
- **Flow.** OT conditional flow matching in a 64-d program latent, recentred so E[ŷ] = μ exactly (Eq. 10). Hence the flow cannot change any condition-mean metric. **(paper)**
- **Decoder.** Multiplicative decoder with geometric shrinkage g = 0.2 rescaled so the realised mean equals μ; hurdle decoder for zero-inflated drug data. **(paper)**
- **Reliability head.** Predicts the Pearson Δ each query will achieve, from agreement among donors, norm of the pooled analogue, norm of the prediction, donor cell counts and nearby fitted accuracy. 5-fold cross-fit, isotonic calibration. The norm of the predicted response alone gets Spearman 0.836 vs 0.867 for the full head. **(paper)**
- Optional neural variant with evidence dropout trained so one checkpoint serves different evidence availability. **(paper)**

## 4. Data

Replogle-Nadig CRISPRi (K562, RPE1, Jurkat, HepG2), Tahoe-100M drug-dose (State's few-shot and zero-shot splits; 733 held-out conditions per line, 5,682 for zero-shot), Systema datasets (Replogle RPE1 and K562, Adamson, Norman), seven scPerturBench genetic sets, STRING v12. All public. **(paper)** Tahoe-100M is CC0; add to [datasets](../03-data/datasets.md) if not present.

## 5. Evaluation and results

| Task | Result (paper) | Strongest baseline used |
|---|---|---|
| Cross-context transport, 4 held-out lines | Pearson Δ 0.445-0.615 vs State 0.320-0.482; wins 86/92 (83/1/8 after Holm) | State released per-line predictions, re-scored by the authors |
| Tahoe transport | Pearson Δ ~0.925 vs 0.909-0.920; Overlap@N +0.08 to +0.13; loses DE recall on every line | State gene-space and embed arms |
| Tahoe zero-shot | pooled 0.756 (with plate id) / 0.683 (controls only) vs State 0.597 / 0.382 | State embed and gene arms |
| Unseen perturbation (Systema) | Pearson Δ(pert) RPE1 0.391 vs 0.19, K562 0.309 vs 0.06 | GEARS, scGPT, perturbed mean (numbers read from published figures) |
| Reliability | top half by predicted reliability: Pearson Δ 0.503 → 0.732, failed queries 22.3% → 2.3% | none; ranking fails on Tahoe (ρ = 0.154) |

Methods that make the numbers more trustworthy **(paper)**: selection on validation perturbations only; competitor predictions re-scored through one pipeline with a gate on matching significant-gene counts; paired bootstrap with win rates and Holm correction; falsification controls (swapping in another line's control profile gives −0.395 Pearson Δ); the perturbed-mean reference arm reproduced to two decimals on all four Systema datasets.

## 6. Critical analysis

- **Limitations (paper)**:
  - Under-calls DE (DE recall lower on every Tahoe line).
  - Flow is invisible to mean metrics by construction.
  - Reliability ranking does not transfer to Tahoe.
  - Calibration is asymmetric (lowest bin predicts 0.20, realises 0.11).
  - Reliability analysis is a second look at the test set, and Tahoe was one declared look.
  - Not run on the Virtual Cell Challenge.
  - Systema competitor numbers are read from figures, with no paired test.
- **Weaknesses I see (my take)**:
  - **Transport is not generalisation to new biology.** The headline wins use the query perturbation measured in 3 other lines. The paper says so, but "state of the art" across tasks blurs it.
  - **The only genuinely unseen-perturbation evidence is the Systema table**, where the test is against numbers read from papers, not re-run.
  - **The zero-shot headline uses plate identity** (0.756); the controls-only arm is 0.683. Both beat State, but State is also handed a batch covariate, so the comparison is "who uses metadata better".
  - **Single comparison model.** "Foundation model" in most tables means State; the head-to-head with Stack, X-Cell or Tahoe-x1 is absent because weights were unreleased or not run.
  - **Pearson Δ near 0.92 on Tahoe is near ceiling** and mostly the drug mean; Overlap@N and the mean-removed metrics are the honest ones. The paper concedes this for the reliability head.
  - **Preprint, self-hosted release, gated weights.** I cannot reproduce it as released.
  - Hyperparameters per task (three operator settings) are selected on validation; I could not check that validation and test never share perturbations beyond the authors' statement.
- **What would change my mind**: a perturbation-referenced result (Pearson Δ(pert) or Systema-corrected) on an unseen-perturbation split that survives re-running GEARS and a ridge baseline in my own harness; or an independent reproduction of the 86/92 transport win against a linear donor-average baseline with the same donors.

## 7. Relevance to my research

- **Research proposal**: strongest support yet for the context-by-transport story (I16, I17): the line-specific component is mostly a rescaling of donor effects by control expression (Eq. 11), which is a testable mechanism and a baseline any ATAC or regulator-context model must beat.
- **Hypotheses worth testing**:
  1. *Eq. 11 control-rescaling*: does rescaling the donor-average response by (target control / mean control)^γ explain the line-specific gain on public CRISPRi data? Null: γ = 0 does as well.
  2. *Norm-as-reliability*: is the norm of a retrieved/predicted effect a good selective-prediction score for held-out perturbations? Null: Spearman with realised accuracy ≈ 0.
  3. *STRING-kernel retrieval vs ridge on unseen perturbations*, scored with the mean-removed metric (I2, I19).
  4. Does the donor-retrieval operator beat the per-drug / per-line priors of E4.7 (I19)?
  5. Does the reliability head's quartile ordering predict screening hit enrichment (E6.7, I20)?

## 8. Related work

State (Adduri 2026), Stack, X-Cell, SLIM (bilinear STRING model, closest to the mean head), Luan 2026 centred cross-context transfer, Systema (Viñas Torné 2026), Ahlmann-Eltze 2025 linear baselines, scPerturBench (Wei 2026), Gao 2026 (Delta Gap), Zhang 2026b (State decoder bottleneck). See [cellgemma](./cellgemma.md), [virtual-cell-challenge-2026](../01-foundations/virtual-cell-challenge-2026.md), [x-cell](./x-cell.md).

## Resources

- arXiv: https://arxiv.org/abs/2612.04139 · [PDF](../papers/zo1-retrieval-not-pretraining.pdf)
- Weights: https://huggingface.co/zolabs/zo1 (gated)
- Code: https://github.com/Zo-Labs/zo-1 (linked in the paper; not checked)
- Foundations: [insights-and-open-questions](../01-foundations/insights-and-open-questions.md) I22

## Version note (2026-12-10)

arXiv lists v1 (2026-12-02) and v2 (2026-12-04). This note and its numbers were written from **v1**. I extracted the text of both PDFs and compared them word by word: 14 differences, none in a number or table value. Substantive changes in v2 **(paper, my diff)**:
- The abstract no longer says the model is state of the art "against every method with released code or weights"; it now ends "genetic and chemical." with no such qualifier. The headline counts (86 of 92 paired comparisons, 32 of 42, 0.756 vs 0.597 Pearson Δ, 14 of 16 columns) are unchanged.
- The code link moves from github.com/Zo-Labs/zo-1 to huggingface.co/zolabs/zo1. Neither was opened here beyond what the earlier note recorded.
- The preprint date line changes (December 3 to December 7, 2026); the rest is layout.

Consequence **(my take)**: the E4.8 write-up, which used v1 numbers, is unaffected; the dropped "every method" qualifier is a reason to keep treating the "state of the art on every task" framing as the authors' claim, not a measured fact.

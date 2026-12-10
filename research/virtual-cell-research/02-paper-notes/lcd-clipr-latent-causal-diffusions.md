# LCD-CLIPR: latent causal diffusions for single-cell perturbation modeling, and direct effects from a linearization

> Lorch L, Zhang J, Bunne C, Krause A, Schölkopf B, Uhler C. *Latent causal diffusions for single-cell perturbation modeling*. PNAS 123(41):e2602630123 (2026; received 2026-01-23, accepted 2026-09-01, online 2026-10-08), open access (CC BY). DOI [10.1073/pnas.2602630123](https://doi.org/10.1073/pnas.2602630123) · PMID 42848419 · [PMC13663777](https://pmc.ncbi.nlm.nih.gov/articles/PMC13663777/) · Preprint: arXiv:2601.15341 v1 (2026-01-20; PMC12869406; license CC BY-NC-SA 4.0; not read) · Code: [larslorch/lcd-clipr](https://github.com/larslorch/lcd-clipr) (link from the paper; **not inspected, not run**).
>
> The Europe PMC record and the article XML disagree on the print date (October 2026 either way). I did not resolve this.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read. Full text of the main article (Results, Discussion, Materials and Methods) read from the PMC XML. **Not read**: the SI Appendix (proof of Theorem 1, GI definitions, Table S1, Figs. S1 to S13), the figures themselves (I used the text that describes them), and the preprint.
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a latent causal diffusion (LCD) models a cell's noiseless expression as a stationary stochastic differential equation observed through a zero-inflated Poisson count model, so biological and measurement noise are separated; perturbations shift a hidden state of a shared neural drift. CLIPR (causal linearization via perturbation responses) then reads direct gene-gene effects off the learned drift as A-hat = -V L^+ (regularized in practice). **(paper)**
- **Why it matters for the virtual cell**: it is a perturbation model with an explicit causal-effect readout, and it makes the difference between differential expression (total effects) and direct effects concrete. **(my take)**
- **Main claim**: LCDs predict unseen perturbation *combinations* better than SALT, PEPER, CPA and GEARS, and CLIPR identifies direct effects exactly when the true drift is linear and the perturbations are diverse enough. **(paper)**

## Research summary

- **Context**: deep perturbation models are often black-box or rely on prior gene networks; differential expression mixes direct effects with downstream cascades. **(paper)**
- **Gap**: a predictive and interpretable perturbation model with a principled noise model. **(paper)**
- **Approach**: two-stage inference (first the measurement model and each condition's state distribution, then the drift and perturbation embeddings), perturbation combinations as sums of embeddings, CLIPR on the learned drift. **(paper)**
- **Results**: see Section 5.
- **Implications**: direct-effect estimates are interpretable only as a linear approximation of a nonlinear drift, and small entries are not evidence of absent regulation. **(paper)**

## 2. Problem it solves

Predict full single-cell distributions for unseen perturbation combinations, and separate direct causal effects from differential expression, using perturbation snapshots at one time point. **(paper)**

## 3. Method

- **Model**: dx_g = [f(x)]_g dt + sigma dW_g, stationary, with a neural drift whose per-gene mechanisms share hidden parameters (this is what let it scale to 1,000 genes); counts follow a ZIP likelihood with per-gene dropout. **(paper)**
- **Perturbations**: learned embedding vectors shift the hidden state; combinations add embeddings. Hence it can only predict combinations of perturbations *seen individually in training* (the authors say this, like CPA). **(paper)**
- **CLIPR**: the initial response V (drift at the control state) and limit response L (the new fixed point, which corresponds to differential expression) give A-hat = -V L^+. Theorem 1: with a linear true drift and full-row-rank L (generic bias and at least d independent perturbation shifts), A is identified. In practice a Tikhonov-regularized form shrinks small effects. **(paper)** I did not read the proof.
- **Assumptions the authors state**: stationarity at the measurement time, perturbations measured near steady state, and a single time point. **(paper)**

## 4. Data

- **Combination benchmarks**: Norman et al. and Wessels et al.; train on controls, all singles and part of the doubles; 20 doubles for validation; the rest in 10 test folds so every double is predicted once. **(paper)**
- **Simulations**: ten random linear systems per setting, Erdős-Rényi and power-law structures, one-sparse shifts, 200 samples per perturbation. **(paper)**
- **K562 screen**: Replogle et al. genome-wide screen, but **1,000 highly variable genes** were modeled, chosen to prioritize perturbed genes and marker genes. **(paper)** The table's "genome-wide screens" refers to the assay; the model covers 1,000 genes.

## 5. Evaluation and results

Baselines: SALT (sum of single-perturbation effects) and PEPER (SALT plus a learned correction), CPA, GEARS. Primary metric MMD on the top-20 DE genes, plus RMSE and a centroid-adjusted Pearson on the change. **(paper)** All results below are the authors' own.

- **Combination prediction**: LCD has lower MMD than all other methods on "more than roughly 80%" of test perturbations in each dataset; only PEPER is comparable on Norman, where 98 singles are available vs 5 on Wessels. On mean-only metrics SALT and PEPER are more competitive. The gain is largest for neomorphic interactions; SALT matches LCD for redundant and epistatic ones. **(paper)** I did not see the exact per-method numbers (they are in the figures).
- **CLIPR in simulation (linear ground truth)**: median AUROC 0.74 to 0.84 (power-law) and 0.93 to 0.98 (Erdős-Rényi) once d perturbations are observed; estimates are denser than the truth. **(paper)**
- **K562**: top-50 predicted effects have accuracy 0.66 (95% CI 0.52 to 0.78) on whether perturbing the cause gives significant DE of the target, against a base DE rate of about 0.138; lift 4.78 (3.88 to 5.73). For 41 genes held out of training the effect is smaller (lift about 2.71, top 25 edges). Clusters of the estimated graph are enriched for GO terms and pathways. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: CLIPR is a linear approximation of a nonlinear drift; only combinations of observed perturbations can be predicted; a single stationary time point; simpler methods are competitive for additive or mean-predictable interactions.
- **Weaknesses I see (my take)**:
  - The identification guarantee and the simulation both use a *linear* true drift, so the nonlinear case, which is the real one, has no ground-truth test.
  - The K562 check is a necessary condition (a direct cause should show DE of its target when perturbed) evaluated on the same screen, and the authors note that larger CLIPR effects align with DE because L corresponds to DE. It is not independent validation of direct regulation, and it does not test the claim that direct effects differ from DE in the right way.
  - The 0.66 top-50 accuracy has a wide interval and the top edges are dominated by ribosomal-protein genes, which are also strong DE responders.
  - Benchmarks are two small combination screens in two cell lines; no donor, context or unseen-single-perturbation test.
  - Seeds and run-to-run variation for the neural model are not visible in the main text; I did not read the SI.
- **What would change my mind**: CLIPR recovering known direct edges on a nonlinear simulator (for example saturating or Hill-type drift) with ground truth, or a held-out knockdown of a downstream gene that CLIPR predicts is unaffected.

## 7. Relevance to my research

- It supports the point in [causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md) that cycles, time and noise structure matter: here time is a stationary SDE and cycles are allowed. **(my take)**
- Hypotheses worth testing **(my take, untested)**:
  - **H-a**: when the true drift is nonlinear (saturating), CLIPR's min-norm linearization misattributes direct effects to downstream genes more than a per-gene regression with perturbed-target covariates would. Null: equal error. Needs a simulator and a drift learner, so it would take the authors' code or a reimplementation; I have not run or inspected either.
  - **H-b**: filtering predicted edges by strength is what produces the K562 enrichment; a DE-based ranking of the same pairs gives the same 0.66 top-50 accuracy. Null: CLIPR beats DE on the same implication.

## 8. Related work

[causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md), [norman-2019-genetic-interactions](norman-2019-genetic-interactions.md), [replogle-2022-genome-scale-perturb-seq](replogle-2022-genome-scale-perturb-seq.md), [perturbdiff](perturbdiff.md).

## Resources

- [PNAS](https://doi.org/10.1073/pnas.2602630123) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13663777/) · [arXiv preprint](https://arxiv.org/abs/2601.15341v1)

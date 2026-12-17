# PerturbDiff: diffusion over distributions in Hilbert space

> Yuan X, Liu X, Zhang YS, Zhang Z, Guo H, Tang J. *PerturbDiff: Functional Diffusion for Single-Cell Perturbation Modeling*. arXiv:[2602.19685](https://arxiv.org/abs/2602.19685) (v1 only, 2026-02-23) · published in the Proceedings of the 43rd International Conference on Machine Learning, PMLR 306:151890-151937 (ICML 2026; [PMLR index](https://proceedings.mlr.press/v306/), [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yuan26d/yuan26d.pdf), 48 pages, not saved locally) · Code: [DeepGraphLearning/PerturbDiff](https://github.com/DeepGraphLearning/PerturbDiff) (MIT license; repository metadata checked 2026-12-10: created 2026-03-06, last push 2026-08-23; **contents not inspected, not run**)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim. Updated from the arXiv HTML full text (main text; appendix tables C.3 not read).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (arXiv HTML, first ~100k of 215k characters; appendix tables not read)
- **Read on**: 2026-11-25; checked against the ICML proceedings PDF on 2026-12-10 (see the verification note at the end)

## 1. TL;DR

- **What**: embed whole cell distributions as points in a Hilbert space and run diffusion over those points, so the model generates a *distribution of response distributions*. **(paper)**
- **Why it matters for the virtual cell**: explicitly models hidden-factor variability (microenvironment, batch) as uncertainty over response distributions — the latent context the thesis wants to make observable. **(my take)**
- **Main claim**: state-of-the-art response prediction and better generalization to unseen perturbations. **(paper)**

## Research summary

- **Context (already known)**: Perturbation models assume one fixed response distribution per context and perturbation, and mean, linear, CPA, STATE, CellFlow and Squidiff are common comparators. **(paper)**
- **Gap (not known)**: Whether hidden factors (microenvironment, batch) are better modeled as uncertainty over response distributions is not established. **(paper)**
- **Hypothesis / what they try to determine**: Treat the perturbed population as a random variable and model a distribution of distributions with diffusion in a Hilbert space. **(paper)**
- **Approach (how they investigated)**: Kernel mean embeddings of cell batches, DDPM-style diffusion with a hybrid MMD+MSE loss and an MM-DiT, optional pretraining on ~61M CellxGene cells; tested on PBMC, Tahoe100M and Replogle with STATE splits. **(paper)**
- **Results (what they found)**: Outperforms baselines on nearly all metrics on PBMC and Tahoe100M, second on Replogle (trails STATE); finetuning helps most in low-data regimes; largest model overfits. Appendix tables not read. **(paper)**
- **Implications (what it means)**: Distribution-level modeling helps DE metrics, but whether the learned variance is biological rather than batch is untested. **(my take)**

## 2. Problem it solves

Existing models assume one fixed response distribution per (context, perturbation); hidden factors make it a manifold of distributions. **(paper)**

## 3. Method

Kernel mean embedding of cell batches into an RKHS; DDPM-style forward process over embeddings; Gaussian RKHS noise approximated by per-cell Gaussian noise (first-order linearization); hybrid MMD + MSE loss; MM-DiT with joint attention over control and perturbed streams and AdaLN-Zero conditioning; deterministic DDIM sampling in cell space; optional pretraining on unperturbed cells (~61M CellxGene). Variants: From Scratch, Finetuned. **(paper)**

## 4. Data

PBMC cytokines (9.7M cells, 90 perturbations), Tahoe100M (101.2M cells, 1,137 drugs), Replogle CRISPRi (0.6M cells, 2,023 perturbations, ~300 cells each); top 2,000 HVGs; STATE splits; CellxGene 60.9M cells for pretraining. **(paper)**

## 5. Evaluation and results

Baselines: Mean, Linear, CPA, STATE, CellFlow, Squidiff; metrics via Cell-Eval (R2, Pearson delta, PDS, DE overlap/precision, AUROC, AUPRC and others). From Scratch beats all on nearly all metrics on PBMC and Tahoe100M (win rate vs STATE on DE metrics reported above 96-100%) and is second on Replogle; Finetuned matches STATE on Replogle and mainly improves DE metrics; with 1-5% PBMC data Finetuned clearly beats From Scratch; Linear collapses on Replogle (PDS ~0.5); the 114M model is best and 239M overfits; removing MMD hurts. Exact table values not read. **(paper)**

## 6. Critical analysis

- Limitations (paper): no dedicated section; finetuning mainly helps DE metrics not average accuracy, trails STATE on low-data Replogle, linearized RKHS noise approximation, non-monotonic scaling, code and data announced not released.
- Weaknesses I see (my take): hidden-factor variance may be mostly batch; measured context (ATAC) could explain part of it, making the functional diffusion less necessary. **(my take)**
- What would change my mind: showing the learned variance is biologically structured, not batch.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: connects to H1: if ATAC explains hidden variation, PerturbDiff's sample spread should shrink when conditioned on it. **(my take)**
- Hypotheses worth testing (each could become an experiment in `../04-experiments/`): (1) *H*: conditioning on ATAC reduces PerturbDiff's predictive variance across replicate-like contexts; falsified if unchanged. (2) *H* (E4.3): it beats scDFM on E-distance for heterogeneous responses.

## 8. Related work

scDFM ([note](scdfm.md)), Squidiff ([note](squidiff.md)), CellOT.

## Resources

- Project: https://katarinayuan.github.io/PerturbDiff-ProjectPage/

## Verification note (2026-12-10)

I extracted the text of the ICML 2026 proceedings PDF and checked the note against it. **(paper, proceedings version)**
- **Confirmed**: the dataset table (PBMC 9.7M cells / 90 perturbations / 18 cell types / 12 batches; Tahoe100M 101.2M / 1,137 / 50 / 14; Replogle 0.6M / 2,023 / 4 / 56; CellxGene 60.9M pretraining cells), "nearly all metrics" on PBMC and Tahoe100M and "second best" on Replogle, win rates "above 96-100%" on DE-related metrics, and the overfitting of the largest model (239M parameters) at larger compute.
- **Changed since the arXiv v1 abstract**: v1 says code and data "will be made publicly available"; the proceedings abstract says they "are publicly available". The repository now exists (MIT license), which supersedes the note's earlier "announced, not released". I did not open the repository, so I cannot say whether the released code reproduces the tables.
- **Additional analyses in the proceedings appendix** (I did not check whether they were in v1, whose appendix I never read): seed-wise variability (App. D.2.9, Fig. 27), described as run "in the feasible setting" with the conclusion that qualitative trends are stable across seeds, with no numbers in the text I read; and an explicit Nyström kernel-mean-embedding variant (App. D.3) that "improves most Replogle metrics" and is kept as a diagnostic because it does not scale to Tahoe100M and PBMC. The seed result therefore supports ranking stability only in a reduced setting, not the size of the margins.
- **Not read in detail**: the main results tables and the method derivations in the proceedings version.

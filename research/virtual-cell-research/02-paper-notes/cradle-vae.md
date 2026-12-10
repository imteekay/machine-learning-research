# CRADLE-VAE: counterfactual reasoning-based artifact disentanglement for perturbation prediction

> Baek S\*, Park S\*, Chok YT, Lee J, Park J, Gim M, Kang J. *CRADLE-VAE: Enhancing Single-Cell Gene Perturbation Modeling with Counterfactual Reasoning-based Artifact Disentanglement*. Proceedings of the AAAI Conference on Artificial Intelligence 39(15):15445-15452 (AAAI-25, 2025). DOI [10.1609/aaai.v39i15.33695](https://doi.org/10.1609/aaai.v39i15.33695) · [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/33695) · PDF at the AAAI site (9.5 MB, copyright AAAI; **not saved locally**) · Code: [dmis-lab/CRADLE-VAE](https://github.com/dmis-lab/CRADLE-VAE) (link from the paper; **not inspected, not run**).
>
> This is the model the research table lists as "Causal VAE (AAAI 2025)". That label comes from a figure caption in the Virtual Cell Lab tracker, not from the paper's title.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read, main text (8 pages: introduction, method, experiments, ablation, conclusion). I did not read Algorithms 2 and 3 in detail, the distribution-quality figures or the t-SNE analysis.
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a VAE in the SAMS-VAE family with three latent parts (basal state, sparse perturbation effect, and a global technical-artifact embedding gated by a binary QC-failure label) plus an auxiliary KL loss that aligns the counterfactual basal state of a QC-passed cell with a reference built from QC-failed cells under the same perturbation. **(paper)**
- **Why it matters for the virtual cell**: it keeps QC-failed cells as training signal instead of discarding them, and it adds a generation-quality metric. The "counterfactual" is a training device, not an identified causal quantity. **(my take)**
- **Main claim**: it beats other VAE-family models on treatment-effect correlation and a QC pass rate across four Perturb-seq datasets. **(paper)**

## Research summary

- **Context**: scRNA-seq contains technical artifacts (stressed or broken cells, empty droplets, doublets), and filtering them trades quality for training-set size. **(paper)**
- **Approach**: label each cell a_i = 1 if it fails six QC sub-criteria (UMI counts, features, % mitochondrial, % hemoglobin, % ribosomal reads, each by a scaled-MAD threshold at 3, 4 or 5 sigma, plus Scrublet doublets), then model the artifact as a global latent vector u that is added only when a_i = 1. **(paper)**
- **Results**: see Section 5.
- **Implications**: lower artifact influence on predictions in these four datasets; whether this helps real perturbation prediction beyond VAE baselines is not shown. **(my take)**

## 3. Method

Generative model with global sparse perturbation offsets (as in SAMS-VAE), a Gamma-Poisson likelihood, and the counterfactual alignment loss J2 between the encoded basal state with the artifact switched off and a reference basal state encoded from the median of QC-failed cells with the same perturbation (Algorithm 1). Trained by stochastic variational inference. **(paper)**

## 4. Data

Norman (111,255 cells, 19,018 genes, CRISPRa, singles and doubles), Dixit (103,420 cells, CRISPR-Cas9), Replogle (118,641 cells, 1,187 genes, 722 CRISPRi perturbations) and Adamson (62,623 cells, CRISPRi). Preprocessing follows earlier work for each. **(paper)**

## 5. Evaluation and results

Baselines: conditional VAE, CPA-VAE, SAMS-VAE, sVAE+ (all VAE-family models). Metrics: average-treatment-effect Pearson correlation (ATE-rho), ATE R-squared, Jaccard overlap of the top-50 DE genes, and QC pass rate (QCPR). Five random seeds, mean and standard deviation reported. All results are the authors' own. **(paper)**

- On the multi-gene datasets (test set: about 25% of possible combinations unseen in training), at the 3-sigma threshold: Norman ATE-rho 0.7119 vs the best baseline CPA-VAE 0.5391, Dixit 0.6520 vs CPA-VAE 0.3718. On the single-gene datasets the margin is smaller: Replogle 0.7192 vs conditional VAE 0.7022, Adamson 0.7529 vs 0.6335 (Table 2). QCPR is 84.8 to 97.3% for CRADLE-VAE vs about 69 to 77% for baselines at 3 sigma. **(paper)**
- Ablation (Table 3, Norman): removing the counterfactual loss lowers ATE-rho from 0.7119 to 0.6505 at 3 sigma; removing the distributional artifact prior lowers it to 0.7018 (a small drop at 3 sigma, a larger one at 5 sigma). **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: none stated in a separate section.
- **Weaknesses I see (my take)**:
  - **Circular metric.** QCPR counts generated cells that pass the same MAD-based QC thresholds that define the artifact labels the model is trained on, so a higher pass rate partly measures consistency with its own training labels.
  - **Baseline set.** Only VAE-family baselines; no training-mean, additive or linear baseline, which the roadmap treats as required ([deep-learning-vs-linear-baselines](deep-learning-vs-linear-baselines.md)), and no GEARS or scGen-style method. sVAE+ scores about 0.02 to 0.03 ATE-rho on Norman and Dixit, which looks like a misconfigured baseline on multi-gene data rather than a method result, and inflates the stated margin.
  - **Generalization claim.** The "strong generalizability in OOD perturbation" statement rests on unseen combinations in Norman and Dixit; for Replogle and Adamson the evaluation "emphasized... trends in the observed data", so no unseen-perturbation test.
  - **Artifact assumption.** The artifact embedding u is global and perturbation-independent, but QC failure can itself depend on the perturbation (for example stress or cell death from essential-gene knockdown), so the model may treat perturbation-driven biology as an artifact. This is my inference; the paper does not test it.
  - **"Causal."** The counterfactual is a latent alignment trick inherited from the SAMS-VAE sparse-mechanism-shift framing, with no identification result.
- **What would change my mind**: gains over a training-mean plus linear baseline on perturbation-referenced metrics (Systema-style) for unseen perturbations, and a QC-pass metric defined with thresholds not used in training.

## 7. Relevance to my research

- It is a concrete case of treating nuisance variation as a labelled latent variable, relevant to the batch-versus-biology question raised for [perturbdiff](perturbdiff.md) and [virtual-cells-need-context](virtual-cells-need-context.md). **(my take)**
- Hypothesis worth testing **(my take, untested)**: **H-a**, on perturbations known to cause stress or death (essential genes), QC-failure rate depends on the perturbation, so a perturbation-independent artifact embedding removes real signal. Null: QC-failure rates do not differ across perturbation groups. This can be checked from published QC metrics on existing data with no model training; not done.

## 8. Related work

[causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md), [norman-2019-genetic-interactions](norman-2019-genetic-interactions.md), [replogle-2022-genome-scale-perturb-seq](replogle-2022-genome-scale-perturb-seq.md), [perturbnet](perturbnet.md).

## Resources

- [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33695) · [code](https://github.com/dmis-lab/CRADLE-VAE)

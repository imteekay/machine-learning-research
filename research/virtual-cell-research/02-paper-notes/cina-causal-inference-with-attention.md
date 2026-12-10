# CInA: zero-shot treatment-effect estimation through the duality of optimal balancing and self-attention

> Zhang J, Jennings J, Hilmkil A, Pawlowski N, Zhang C, Ma C. *Towards Causal Foundation Model: on Duality between Optimal Balancing and Attention*. ICML 2024, PMLR 235:59042-59065. [PMLR](https://proceedings.mlr.press/v235/zhang24x.html) · [PDF](../papers/cina-causal-foundation-model-duality.pdf) · [OpenReview](https://openreview.net/forum?id=cFDaYtZR4u) · Code: [microsoft/causica, research_experiments/cina](https://github.com/microsoft/causica/tree/main/research_experiments/cina) (link from the paper; **not inspected**). PDF license not verified.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) (causal-inference track)
- **Status**: read, main text (abstract, Sections 1 to 6). **Not read**: the appendices (proof details, Appendix F data generation, G implementation, H cross-domain generalization). I did not verify the proofs. Figures were not viewed; I used their captions and the surrounding text.
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: CInA (Causal Inference with Attention) trains a transformer-type model on several unlabeled observational datasets with a self-supervised covariate-balancing loss, then estimates average treatment effects (ATE) on unseen datasets in a forward pass, without refitting. **(paper)**
- **Why it matters for the virtual cell**: it is a clean example of amortized causal inference, the same idea behind in-context perturbation models, but on tabular treatment-effect tasks under unconfoundedness, not on cells. **(my take)**
- **Main claim**: optimal covariate balancing is dual to (regularized) self-attention, so a trained self-attention layer finds optimal balancing weights, which supports zero-shot ATE estimation. **(paper)**

## Research summary

- **Context (already known)**: foundation models are weak at causal inference; causal datasets are mostly observational, so treatment effects are unlabeled. **(paper)**
- **Gap (not known)**: a self-supervised training signal for causal foundation models with theoretical guarantees. **(paper)**
- **Hypothesis**: covariate balancing can serve as the self-supervised task because of a primal-dual link to self-attention. **(paper)**
- **Approach**: derive the duality (a dual SVM for balancing weights equals a support-vector expansion that takes the form of self-attention, Eqs. 1 to 6), build a gradient-based transformer algorithm, extend it by amortization over multiple datasets (CInA ZS), and add an optional supervised term using known ATEs (ZS-S). **(paper)**
- **Results**: on synthetic and real tabular data it is "competitive and in certain cases better" than per-dataset baselines, with inference orders of magnitude faster. **(paper)**
- **Implications**: a first step toward causal foundation models, restricted to ATE estimation. **(paper)**

## 2. Problem it solves

Standard causal estimators re-optimize on each new dataset. CInA learns across datasets so that a new dataset needs only a forward pass. **(paper)**

## 3. Method

- **Setting**: potential outcomes with SUTVA and unconfoundedness; the estimand is the (sample) ATE, with weighted estimators built from balancing weights. **(paper)**
- **Duality**: the dual SVM for covariate balancing in a unit-ball RKHS has a primal classifier of the form of self-attention when attending over *units of a dataset* instead of words (Fig. 1); values correspond to balancing weights. With a penalized hinge loss, the optimal attention solves the primal SVM. **(paper)**
- **Zero-shot inference**: read the key-value tensors from the last layer during a forward pass on new data. **(paper)**
- **Variants**: CInA (single dataset), CInA (ZS) trained self-supervised over many datasets, CInA (ZS-S) with an extra loss on known ATEs of training datasets (Eq. 8, weight mu = 1 by default). **(paper)**

## 4. Data

- **Simulation A**: a fixed causal graph, following earlier balancing-simulation setups. **(paper)**
- **Simulation B (ER-5000)**: 5000 datasets from random Erdős-Rényi DAGs, split 60/20/20 into train, validation and test datasets. **(paper)**
- **Real data**: Twins, IHDP, IHDP-resampled, ACIC, LaLonde CPS and LaLonde PSID. Only IHDP-resampled and ACIC come as multiple datasets and so test zero-shot transfer; the others use the single-dataset version. **(paper)**
- No single-cell or other biological perturbation data. **(paper)**

## 5. Evaluation and results

- **Baselines**: per-dataset estimators trained on each test dataset, including DML variants (linear, kernel, causal forest), IPW, SVM balancing, plus a "mean prediction" control (mean ATE over training datasets) to check memorization on ER-5000. **(paper)**
- **Metric**: mean absolute error of the ATE, plus run time. **(paper)**
- **Results (authors' own runs)**: on ER-5000, CInA (ZS) reaches DML's performance with about 10^2 times faster inference (Fig. 6), and CInA (ZS-S) outperforms all per-dataset baselines (Fig. 4). On real data CInA has the best average rank (1.83 vs 2nd-best DML at 3), is beaten by DML on LaLonde PSID and by IPW on Twins, and CInA (ZS) gives the best result on ACIC (Fig. 5). I read these from the text and captions, not from the figures, and no seed counts or confidence intervals appear in the text I read. **(paper)**
- **Authors' own caveat**: performance "may be limited by the availability of dataset resources"; SVM did not work well on IHDP-resampled and ACIC, which the authors attribute to validation datasets that do not represent the test graphs. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: scope is ATE estimation; efficiency and large real-world or semi-synthetic training sets are listed as future work.
- **Weaknesses I see (my take)**:
  - It assumes unconfoundedness, so the guarantee does not cover latent confounders, which is the case that matters for single-cell data.
  - "Zero-shot" means unseen datasets from a similar generator family; the real-data zero-shot test uses only two multi-dataset benchmarks.
  - The abstract says it "matches or surpasses" baselines; the results text is more mixed (it loses on some real datasets).
  - Variance across seeds is not visible in the text I read.
- **What would change my mind**: zero-shot ATE error staying low when the test datasets come from a graph and noise family absent from training, with latent confounding.

## 7. Relevance to my research

- It is the cleanest reference for what "amortized" means in the causal-foundation-model rows of the table (TabPFN-CFM, AVICI). The same-generator-family caveat is the thing to test, not assume. **(my take)**
- Hypothesis worth testing **(my take, untested)**: **H-a**, amortized estimators trained on one SCM family lose accuracy relative to a per-dataset estimator when the test family adds latent confounding. Null: no relative loss. This can be tested on abstract synthetic SCMs only. Candidate for pre-registration with rows 10 and 17.

## 8. Related work

[causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md), [mappfn](mappfn.md) (in-context perturbation maps), [cellens](cellens.md).

## Resources

- [PMLR](https://proceedings.mlr.press/v235/zhang24x.html) · [local PDF](../papers/cina-causal-foundation-model-duality.pdf)

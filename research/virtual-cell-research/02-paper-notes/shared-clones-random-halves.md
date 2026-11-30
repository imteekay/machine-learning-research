# Shared clones make random cell halves look reproducible in pooled screens

> Huang X. (National University of Singapore). *Shared clones make random cell halves look reproducible in pooled screens*. arXiv 2610.32962v2 [q-bio.QM] (2026-10-26, preprint). · Code: https://github.com/xuanruihuang/random-halves-not-replicates (MIT; Zenodo 10.5281/zenodo.23476349)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Full text read (arXiv PDF, main text through the ceilings section and Methods grep; later results on transfer models and the supplement only skimmed; repo not opened).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: read (main text; supplement unread)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: shows that splitting a perturbation's cells into random halves (the standard noise-ceiling and reliability procedure) treats the halves as independent replicates, but in pooled lentiviral screens cells descend from few transduced cells, so halves share *clones*. This is pseudoreplication. **(paper)**
- **Why it matters for the virtual cell**: the ceiling that decides "how good can a model get" and the reliability labels that filter training data can be inflated by clonal structure, especially in primary-cell screens with uneven expansion.
- **Main claim**: in a genome-scale CRISPRi screen of primary CD4 T cells, null perturbations (should have no effect) point the same way between random halves 99% of the time but only 49% between independent sgRNA replicates (chance). Splitting by clone-free markers removes most of the excess. **(paper)**

## 2. Problem it solves

Three practices assume cells of one perturbation are independent samples: cell-eval's Spearman-Brown ceiling (described there as an unbiased upper bound), per-perturbation reliability labels ([Reliable perturbations](./reliable-perturbations-ceiling-efficiency.md)), and methods that split effects into common and context-specific parts, plus transfer-model scoring where input and answer come from the same transduction. Clones are unlabeled in low-MOI screens, so they cannot be modelled away as donors can. **(paper)**

## 3. Method

- **Null controls**: sgRNAs against genes not expressed in T cells (807 to 1,459 targets per donor) and non-targeting sgRNAs. **(paper)**
- **Comparisons**: random halves vs independent replicates (the two sgRNAs of one gene, different donors) and *direct clone tests* with halves that share the sgRNA but no clone: T-cell receptor beta constant region (TRBC) halves in CD4, and vector clone barcodes in brain organoids. Measured quantity: cross-half signal (half A dot half B of effect vectors), fraction positive vs chance 50%. **(paper)**
- **Model**: excess agreement = the clone-determined share of between-cell expression variation divided by the effective number of clones per perturbation (smaller with fewer transduced cells per guide and more uneven expansion). Estimated clone strength constant about 0.0096 (95% CI 0.0085 to 0.0109); about 1% of cell-to-cell expression differences. **(paper)**
- **Scale**: 16 screens in 6 system groups (primary CD4 T, organoid, T cells in mice, other primary in vitro, mouse brain in vivo, seven cell lines). **(paper)**

## 4. Data

Genome-scale CRISPRi primary human CD4+ T cell screen (4 donors, resting and stimulated), brain-organoid barcode screen, in-vivo and cell-line screens; all public, listed in the paper's data availability section. **(paper)**

## 5. Evaluation and results

- **Null perturbations**: random halves positive for 96 to 100% of unexpressed targets across donors and states; independent replicates 48 to 55% (one sgRNA per half). Non-targeting: 97 to 99% vs 49 to 50%. Cell lines: random halves 60 to 76%, lower than CD4. More cells do not remove the agreement. **(paper)**
- **Direct clone test**: constant-region halves drop to 54 to 61% (94 to 100% under random halves), keep 8 to 18% of the random-half cross-half signal; across 32 perturbations all lie below the diagonal (sign test p = 2e-10), 31% lower in total. **(paper)**
- **Real effects**: for expressed targets in CD4 the random-half signal is 10 to 25% reproduced by the other sgRNA, 4 to 10% sgRNA-specific and 66 to 85% present only between cells of one transduction. In the weakest third of targets by effect, at least 56% of the signal is clone-only. **(paper)**
- **Consequence**: benchmark ceilings and reliability labels are inflated, more in donors with fewer effective clones; cell-line CRISPRi upper bounds are small relative to real effects. For transfer models, scoring with input and answer from the same transduction lets published models score well even on null perturbations; for STATE, tested with the same guide from another transduction as the answer, the gain disappeared. **(paper)**
- **Recommendation**: judge reproducibility with cells from separate transductions (second guide, other donor); if none exist, use null perturbations to estimate how far random halves can be trusted. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: clones are not marked in most screens, so the effect size is bounded or modelled rather than measured; the strongest evidence is one primary T-cell screen (plus an organoid barcode screen); cell-line effects are small.
- **Weaknesses I see (my take)**:
  - Single author, preprint, one dominant dataset; the quantitative clone model is fit under a simple-clone assumption that I could not check against the supplement.
  - A guide-level split (sgRNA 1 vs sgRNA 2) throws away guide efficacy differences, so it estimates a *lower* bound on reproducibility; the truth is between random-half and guide-split.
  - The finding affects every ceiling in the harness (my E4.1 split-half ceiling on Perturb-Multiome included, if that screen is pooled; not checked).
- **What would change my mind**: a large pooled screen with clone barcodes showing that random-half and clone-free ceilings agree within noise.

## 7. Relevance to my research

- Harness rule: whenever a ceiling is reported, say whether it uses random halves, guide halves or donor halves, and, if more than one is available, report the lowest as the conservative ceiling.
- Falsifiable mini-experiments (public data):
  1. On the CD4 primary T-cell CRISPRi data (public download), compute cross-half signal for non-targeting guides under random halves vs two-guide halves. *Prediction: about 99% vs about 50%, as in the paper; fails if random halves are below 80% positive.*
  2. On Replogle K562/RPE1 (several guides per gene exist in raw data, not in processed), compute the split-half ceiling of centered Pearson for random vs guide halves. *Prediction: random-half ceiling is higher on every metric; a gap under 0.02 would mean cell-line clones matter little.*
  3. Score the E0.4 ridge/mean models against both ceilings. *Prediction: ceiling-normalized efficiency under the guide ceiling is higher than under the random-half ceiling by roughly the same ratio on every model, so the model ranking is unchanged and only absolute efficiency changes.*

## 8. Related work

[Reliable perturbations](./reliable-perturbations-ceiling-efficiency.md), [Systema](./systema.md), [calibrated metrics](./calibrated-metrics-dl-outperform.md) (technical duplicate positive control), [principled evaluation](./principled-evaluation-perturbation.md), [STATE](./state-arc.md), [genome-scale CD4 Perturb-seq](./genome-scale-perturbseq-primary-cd4-t.md).

## Resources

- https://arxiv.org/abs/2610.32962 · https://github.com/xuanruihuang/random-halves-not-replicates

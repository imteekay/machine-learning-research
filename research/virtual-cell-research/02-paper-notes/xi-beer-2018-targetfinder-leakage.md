# Xi & Beer 2018: random CV inflates TargetFinder enhancer-promoter prediction

> Xi W., Beer M.A. Re-analysis of TargetFinder (Whalen et al. 2016), PLOS Computational Biology (2018). [Article](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006625) (exact title not captured; see the page)

Conventions: **(paper)** = stated in the article; **(code)** = read from the repo; **(my take)** = my own inference. Full text read (short Perspective-type article).

- **Roadmap phase(s)**: [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: re-analysis of TargetFinder (Whalen 2016) showing its high F1 came from leakage between random CV folds.
- **Why it matters**: the canonical example of an entity-sharing split inflating a genomic ML result; same failure applies to any pair-level or locus-level task.
- **Main claim (paper)**: K562 F1 = 0.84 under random CV but 0.13 under chromosome-sorted CV; no configuration beat random under chromosome-sorted CV.

## 2. Problem it solves

Enhancer-promoter (EP) pairs share components. (paper) Over 92% of K562 and GM12878 training pairs share a promoter with another pair, with 2-fold or greater class imbalance; window features also overlap between pairs sharing an enhancer.

## 3. Method

(paper) Compare random CV, chromosome-sorted CV and promoter-segregated CV (all pairs of a promoter in one fold). Models: gradient boosting (4000 trees), random forest, RBF SVM, with sweeps over trees, C, gamma.

## 4. Data

K562 and GM12878 TargetFinder datasets (1:20 positive:negative ratio).

## 5. Evaluation and results

- Metric: F1 (AUROC and AUPRC in supplementary scans). Random-guess F1 at 1:20 is 1/11.
- K562, EPW features, gradient boosting: random CV 0.84 (matches the original report), chromosome-sorted 0.13. Original linear SVM about 0.2.
- Promoter-segregated CV still leaks through window features.

## 6. Critical analysis

- Limitations (paper): non-local features and different split granularity may be needed; local epigenomic features alone did not separate interacting from non-interacting pairs under proper splits.
- Weaknesses I see (my take): chromosome splits remove leakage of shared entities but not homology/paralog leakage; I did not check whether the authors report variance across folds.
- What would change my mind: n/a (clear, reproducible demonstration).

## 7. Relevance to my research

- Hypothesis worth testing: for any new benchmark, compare random vs entity-grouped (chromosome/promoter/locus) split and report the gap as a **leakage score**; a large gap means the task rewards memorisation. This is also the evidence for the "large train/test gap with many trees" warning sign.

## 8. Related work

[genomic-language-benchmarking-livingmodels](./genomic-language-benchmarking-livingmodels.md) (cites it), [sasse-2023-enformer-per-individual](./sasse-2023-enformer-per-individual.md), [sc-pretraining-contamination-scontam](./sc-pretraining-contamination-scontam.md).

## Resources

- [Article](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006625)

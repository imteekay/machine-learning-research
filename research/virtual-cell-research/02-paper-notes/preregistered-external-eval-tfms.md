# Pre-registered external evaluation of transcriptomic foundation models

> Mehrdad Shoeibi, Niloofar Yousefi. *Pre-Registered External Evaluation Yields a Consistent Partial-Replication Category across Three Transcriptomic Foundation Models*. arXiv preprint (2026-07). arXiv: 2608.26170 · Code: not confirmed (appendix truncated in my read)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (first ~100k of ~120k chars; end of appendix not read)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: (paper) An evaluation framework (not a model): locked outcome rule, seeds and target-gene-grouped splits, final test run once, applied to frozen Geneformer, scGPT and UCE embeddings.
- **Why it matters for the virtual cell**: (my take) A template for honest external validation of foundation-model embeddings.
- **Main claim**: (paper) All three models land in PARTIAL_EXTERNAL_REPLICATION on both RPE1 and K562: above Gaussian and Shuffle controls, not reliably above the expression baseline.

## 2. Problem it solves

(paper) Standard comparisons confound representation signal with capacity, row-identity artifacts, baseline gains and post-hoc outcome rules.

## 3. Method

(paper) Frozen embeddings (Geneformer 768-D, scGPT 512-D, UCE 1280-D) fed to a downstream regressor, compared against a strong expression baseline, a matched-capacity Gaussian control, a within-split Shuffle control and a MAG-only anchor. Five seeds; locked cascade INVALID > STRONG > CAPACITY_ONLY_OR_AMBIGUOUS > PARTIAL > NO. STRONG needs model-minus-baseline >= +0.020 in >= 4/5 seeds and model-minus-Gaussian >= +0.050 in >= 4/5 seeds. Only the Geneformer arm was pre-registered; scGPT and UCE are protocol-preserving extensions.

## 4. Data

(paper) Replogle 2022 CRISPRi: RPE1 (2,301 rows, 345 test) and K562 GWPS (10,439 rows, 1,565 test); 70/15/15 splits at target-gene level. Weak label: log mean k-sample Anderson-Darling statistic vs non-targeting reference (distributional shift magnitude, not a mechanistic phenotype).

## 5. Evaluation and results

(paper) Mean test R2, RPE1 / K562: Geneformer 0.8362 / 0.7944 (delta vs baseline +0.0051 / +0.0292); scGPT 0.8156 / 0.7387 (-0.0186 / -0.0220); UCE 0.8294 / 0.6819 (-0.0049 / -0.0788); baseline 0.8310 / 0.7652; MAG-only 0.7269 / 0.5778. Geneformer beats Gaussian by +0.1775 / +0.2521 (5/5 seeds). Geneformer K562 bootstrap CI [+0.0172, +0.0435] excludes zero; RPE1 CI [-0.0064, +0.0160] does not. No CIs for scGPT/UCE (predictions not saved). The expression baseline is strong and is not beaten reliably.

## 6. Critical analysis

- Limitations (paper): two related Replogle datasets; magnitude label may impose a ceiling (MAG-only already captures much); STRONG gate can disagree with bootstrap CIs; "external" refers to the downstream split, not pretraining overlap; cross-arm comparisons descriptive only.
- Weaknesses I see (my take): the task predicts magnitude of shift, not perturbation-specific response, so it says little about perturbation modeling; two of three arms not pre-registered; Delta of 0.02 is arbitrary.
- What would change my mind: the same protocol on a label that carries direction/identity (e.g. DE signatures) and on non-Replogle data.

## 7. Relevance to my research

- (my take) Relevant to Phase 2 claims that FM embeddings add value; the protocol is cheap to copy.
- Hypotheses worth testing:
  1. On Norman 2019, a ridge on frozen scGPT or Geneformer embeddings does not exceed a ridge on PCA of expression by >= 0.02 R2 in >= 4/5 seeds for predicting a per-perturbation DE-count label; falsified if it does.
  2. On Replogle K562 essential with target-gene-grouped splits, a MAG-only (magnitude) feature explains at least 90% of the baseline R2 for the AD-statistic label; falsified if below.
  3. A Shuffle control stays well below baseline for any embedding on a new dataset; falsified if it comes within 0.02 R2 (indicating leakage).

## 8. Related work

(paper) Geneformer, scGPT, scFoundation, UCE; GEARS, GPerturb; benchmarks finding FMs do not reliably beat simple baselines (Ahlmann-Eltze 2025, Bendidi 2024, Kedzierska 2025, Csendes 2025, Wenteler 2025); pre-registration in biomedical ML (Gallitto 2025).

## Resources

- https://arxiv.org/abs/2608.26170

# DNALLM-Mark: kingdom-spanning DNA language model leaderboard with a shared fine-tuning pipeline

> Zhang Tao lab. *DNALLM-Mark*. GitHub (active development). [Code](https://github.com/zhangtaolab/dnallmmark) · datasets on Zenodo record 19135551 (per README)

Conventions: **(paper)** = stated in the README; **(code)** = read from the repo; **(my take)** = my own inference. Only the README was read; the collapsed task list and leaderboard data were not visible.

- **Roadmap phase(s)**: [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: skimmed (README)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: a platform that fine-tunes every DNA LM on every dataset with one pipeline and publishes leaderboards split into animal, plant and microbe arenas.
- **Why it matters**: it is the closest thing to a common-protocol gLM benchmark; the blog post reports Botanic-1 ranking first on 47 of its tasks ([post note](./genomic-language-benchmarking-livingmodels.md)).
- **Main claim**: same pipeline and configuration for all models makes fine-tuned scores comparable, and a compute axis (PFLOPs) makes efficiency visible.

## 2. Problem it solves

Different gLM papers use different tasks, splits, heads and tuning budgets, so cross-paper numbers are not comparable.

## 3. Method

(code) Put a model in `pipeline/models/`, describe it in `models_info.json`, run `dnallmmark_pipeline.py`; results are per-dataset performance JSONs that feed a web leaderboard.

## 4. Data

Four task families named in the README (paper): core promoter (binary), histone modification (multi-label), gene expression (regression), splice site (binary or multi-class). 47 tasks total per the blog post. Split policy is not stated in the README (JSON example lists train/test/dev sizes).

## 5. Evaluation and results

- **Classification metrics**: accuracy, precision, recall, F1, MCC, AUROC, AUPRC. **Regression**: R², Pearson, Spearman, MSE, MAE. **Efficiency**: FLOPs, sum PFLOPs.
- **Aggregates offered**: rank score, sum MinMax, sum z-score, sum robust, average raw and rank, top-1/3/5/10 counts.
- No baselines or numbers in the README.

## 6. Critical analysis

- Limitations (paper): "under active development", APIs may change; 3 stars, 17 commits when read.
- Weaknesses I see (my take): no stated split policy (is it chromosome- or homology-grouped?); no trivial baseline rows (k-mer, random-init) visible; rank-sum aggregation depends on which models could run which tasks (the post notes some could not run all 47); fine-tuning with one shared configuration can favour models whose optimum is near that configuration.
- What would change my mind: published split protocol and a k-mer/CNN baseline row on every task.

## 7. Relevance to my research

- Reusable **metric menu and aggregate choices**: compare rank-sum, MinMax and z-score aggregation on the same results to see how often the top model changes (cheap analysis, no training).
- Hypothesis worth testing: ranking stability across the aggregates when one task is dropped (leave-one-task-out).

## 8. Related work

[genomic-language-benchmarking-livingmodels](./genomic-language-benchmarking-livingmodels.md), [survey-transformers-genome-language-models](./survey-transformers-genome-language-models.md), [unified-framework-benchmark-scfms](./unified-framework-benchmark-scfms.md).

## Resources

- [Repo](https://github.com/zhangtaolab/dnallmmark)

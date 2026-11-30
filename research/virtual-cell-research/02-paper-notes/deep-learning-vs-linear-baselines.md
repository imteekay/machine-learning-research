# Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines

> Ahlmann-Eltze C., Huber W., Anders S. *Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines*. Nature Methods 22(8):1657–1661 (2025), Brief Communication. DOI: 10.1038/s41592-025-02772-6 · PMC12328236 · Code: github.com/const-ae/linear_perturbation_prediction-Paper

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Nature page gated; summary from search excerpts (abstract, preprint description). Per-dataset numbers not read.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: foundation and deep models claim to predict transcriptome changes after perturbation. **(paper)**
- **Gap**: are they better than deliberately simple baselines? **(paper)**
- **Approach**: five foundation models and two other deep-learning models vs simple baselines for single and double perturbations. **(paper)**
- **Results**: none outperformed the baselines. For double perturbations the deep models did not beat an additive model (prediction errors substantially above it); for unseen single perturbations they did not beat the mean across training perturbations. A simple linear model did better when pre-trained on *another perturbation dataset*, suggesting observational pretraining data is a weak source. **(paper, from preprint)**
- **Implications**: the critique every thesis must answer (roadmap). **(my take)**

## 1. TL;DR

- **What**: a negative-result benchmark.
- **Why it matters for the virtual cell**: it defines the baseline stack: mean, additive, linear. Any model claim must beat them.
- **Main claim**: no deep model beat simple baselines. **(paper)**

## 2–5. Problem, method, data, results

Datasets: Norman (double), and single-perturbation sets (e.g. Replogle/Adamson) *(general knowledge of the preprint, not verified here)*.

## 6. Critical analysis

- Limitations: a PREreview commenter questioned using different linear models for single vs double perturbations and asked about learning-rate/batching details. **(secondary)**
- Weaknesses I see: metrics are reference-based, so [Systema](./systema.md) and [calibration work](./calibrated-metrics-dl-outperform.md) argue conclusions depend on the metric. **(my take)**
- What would change my mind: deep models beating additive on held-out synergistic pairs under calibrated metrics.

## 7. Relevance to my research

- E0.4 already uses mean-shift and ridge baselines; add an additive baseline for combinations.
- Hypotheses worth testing: *linear pretraining on another perturbation dataset beats observational scFM embeddings for unseen perturbations* (a test of the observational-vs-interventional pretraining claim).

## 8. Related work

[Systema](./systema.md), [one PCA still rules](./one-pca-still-rules-them-all.md), [PerturBench](./perturbench.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12328236/

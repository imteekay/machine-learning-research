# Deep-learning genetic perturbation models do outperform uninformative baselines on well-calibrated metrics

> Miller, Mejia, Leblanc, Wang, Swain, de Lima Camillo (Shift Bioscience). *Deep Learning-Based Genetic Perturbation Models Do Outperform Uninformative Baselines on Well-Calibrated Metrics*. bioRxiv 2025.10.20.683304 (2025-10-21). Authors declare Shift Bioscience employment.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only; no numbers.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: prior work says DL models don't beat uninformative baselines. **(paper)**
- **Gap**: attributed to poorly calibrated metrics (MSE, control-referenced Pearson). **(paper)**
- **Approach**: calibration framework with positive and negative controls; an "interpolated duplicate" positive baseline and "dynamic range fraction"; 14 datasets, 13 metrics. **(paper)**
- **Results**: under well-calibrated metrics DL models beat mean, control and linear baselines, and sometimes the additive baseline for combinations; weighted and rank-based metrics were more consistent. **(paper)**
- **Implications**: conclusions depend on metric calibration. **(my take)**

## 1. TL;DR

- **What**: a rebuttal via metric calibration.
- **Why it matters for the virtual cell**: tells you to *calibrate the metric first* with positive and negative controls, then compare models.
- **Main claim**: DL models do beat uninformative baselines when metrics are calibrated. **(paper)**

## 2–5. Problem, method, data, results

Abstract only.

## 6. Critical analysis

- Limitations: not read.
- Weaknesses I see: same group as [mode collapse](./diversity-by-design-mode-collapse.md) (shared interest in the framing); "uninformative baselines" is weaker than "linear/additive baselines". **(my take)**
- What would change my mind: independent replication.

## 7. Relevance to my research

- Add a technical-duplicate positive control to the E0.4 harness (ceiling) and a control-mean negative control.
- Hypotheses worth testing: *metric rankings flip between control-referenced Pearson and a weighted, mean-referenced metric*.

## 8. Related work

[Deep learning vs linear](./deep-learning-vs-linear-baselines.md), [Systema](./systema.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.10.20.683304v1

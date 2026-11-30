# Systema: evaluating genetic perturbation response prediction beyond systematic variation

> Viñas Torné R., Wiatrak M., Piran Z., Fan S., Jiang L., Teichmann S. A., Nitzan M., Brbić M. *Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation*. Nature Biotechnology (2025). DOI: 10.1038/s41587-025-02777-8

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Journal page gated; summary from the EPFL/HUJI abstract and news pages.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: perturbation-response methods report good scores. **(paper)**
- **Gap**: *systematic variation* (consistent perturbed-vs-control differences from selection bias or confounders) inflates reference-based metrics. **(paper)**
- **Approach**: quantify systematic variation in ten datasets (three technologies, five cell lines); show it correlates strongly with the performance scores of existing methods; Systema focuses on perturbation-specific effects and reads out the ability to reconstruct the perturbation landscape. **(paper)**
- **Results**: simple baselines perform comparably to existing methods; predicting unseen perturbations is substantially harder than standard metrics suggest. **(paper)**
- **Implications**: the E0.4 harness uses Systema-corrected metrics. **(my take)**

## 1. TL;DR

- **What**: a metric framework.
- **Why it matters for the virtual cell**: removes the generic-response shortcut.
- **Main claim**: metrics overstate performance because of systematic variation. **(paper)**

## 2–5. Problem, method, data, results

Not read in detail.

## 6. Critical analysis

- Limitations: not read.
- Weaknesses I see: centering on the perturbed mean removes real shared biology too (shared pathways); must be reported alongside uncorrected scores. **(my take)**
- What would change my mind: a model gaining under Systema and under distributional metrics.

## 7. Relevance to my research

- Used in [E0.4](../04-experiments/E0.4-minimal-virtual-cell/README.md); report both raw and Systema scores.
- Hypotheses worth testing: *the correlation between systematic-variation share and model score holds in the toy cell with a tunable shared stress program*.

## 8. Related work

[Deep learning vs linear](./deep-learning-vs-linear-baselines.md), [calibrated metrics](./calibrated-metrics-dl-outperform.md), [mode collapse](./diversity-by-design-mode-collapse.md).

## Tested in this repo (E4.1)

On Perturb-Multiome the same-context mean already reaches the split-half noise ceiling on top-50 Pearson (0.71 vs 0.70), so only centered scores separate models, as Systema argues. Learned models reach centered Pearson 0.10 to 0.12. See [E4.1](../04-experiments/E4.1-context-conditioned-perturbation/README.md).

## Resources

- https://doi.org/10.1038/s41587-025-02777-8 · https://brbiclab.epfl.ch/projects/systema

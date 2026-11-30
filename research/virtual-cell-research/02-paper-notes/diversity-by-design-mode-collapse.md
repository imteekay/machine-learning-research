# Diversity by Design: addressing mode collapse improves scRNA-seq perturbation modeling on well-calibrated metrics

> Mejia, Miller, Leblanc, Wang, Swain, de Lima Camillo (Shift Bioscience). *Diversity by Design: Addressing Mode Collapse Improves scRNA-seq Perturbation Modeling on Well-Calibrated Metrics*. arXiv 2506.22641 (2025-06).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read abstract + HTML §2–4.2 verbatim; rest summary-level.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (method-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: a mean-of-all-perturbations baseline matches or beats models on common metrics. **(paper)**
- **Gap**: metric artifacts, not only model failure. **(paper)**
- **Approach**: NB simulations + Norman19 and Replogle22; propose WMSE (DEG-weighted MSE) and Rw²(Δ) referenced to the all-perturbed mean; add negative (control mean) and positive (technical duplicate) baselines; retrain GEARS with WMSE. **(paper)**
- **Results**: Pearson(Δ) correlates with control bias β (r=0.54 simulation, 0.63 Norman19, 0.58 Replogle22); Norman19 GEARS with MSE median Rw² −0.068 (below null), with WMSE test WMSE down 2.5× and median Rw² 0.555 near the technical duplicate; Replogle22 gains smaller, only the top 5% most DEG-rich perturbations overtake the baseline. **(paper)**
- **Implications**: a DEG-aware loss reduces mode collapse. **(my take)**

## 1. TL;DR

- **What**: metric + loss fix.
- **Why it matters for the virtual cell**: models predict the mean because the loss rewards it; weight genes by DEG relevance.
- **Main claim**: mode collapse is partly a loss/metric artifact. **(paper)**

## 2–5. Problem, method, data, results

As above.

## 6. Critical analysis

- Limitations (from reading): one model (GEARS); Norman19 single-gene leakage may inflate gains; control bias reduced not removed; μall can look artificially good with few perturbations. **(paper/my take)**
- What would change my mind: the loss fix helping scGPT/CPA-style models and holding on held-out perturbations.

## 7. Relevance to my research

- Test WMSE in the E0.4 MLP: does it beat mean shift on top-20-gene MSE more?
- Hypotheses worth testing: *DEG-weighted loss raises Systema-corrected Pearson in the toy cell*.

## 8. Related work

[Calibrated metrics](./calibrated-metrics-dl-outperform.md), [GEARS](./gears.md), [Systema](./systema.md).

## Resources

- https://arxiv.org/abs/2506.22641

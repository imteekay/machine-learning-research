# Evaluating single-cell perturbation response models is far from straightforward

> Heidari, Karimpour, Srivatsa, Montazeri. *Evaluating Single-Cell Perturbation Response Models Is Far from Straightforward*. bioRxiv 2026.02.14.705879 (2026-02-17).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: correlation-based and distributional metrics are used to judge models. **(paper)**
- **Gap**: they can misrepresent performance. **(paper)**
- **Approach**: cross-splitting, controlled noise experiments, synthetic data on Kang (GSE96583), Datlinger (GSM5151370), Sciplex3 (via scPerturb). **(paper)**
- **Results**: Wasserstein distance fails in high-dimensional spaces under variance scaling; energy distance can miss disrupted gene–gene dependencies; complex DL models often underperform simple baselines on chemical perturbation datasets. **(paper)**
- **Implications**: scale, sparsity and dimensionality distort metrics. **(my take)**

## 1. TL;DR

- **What**: a metric-failure analysis.
- **Why it matters for the virtual cell**: the proposal's main metric is E-distance; this paper names its failure mode (missed gene–gene dependencies).
- **Main claim**: metrics mislead in specific ways. **(paper)**

## 2–5. Problem, method, data, results

Abstract only.

## 6. Critical analysis

- Limitations: not read.
- Weaknesses I see: three datasets; chemical data dominate the baseline claim. **(my take)**
- What would change my mind: failure modes persisting on genetic screens.

## 7. Relevance to my research

- Extends E0.3: add a case where the prediction matches marginals but breaks gene–gene correlation; check whether E-distance sees it.
- Hypotheses worth testing: *E-distance on PCA space cannot distinguish a correlation-destroying predictor from the truth at 50 PCs and 1,000 cells*.

## 8. Related work

[Principled evaluation](./principled-evaluation-perturbation.md), [Pertpy](./pertpy.md) (E-distance implementation).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.02.14.705879v1

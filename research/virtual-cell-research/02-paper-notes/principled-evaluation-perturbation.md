# Towards principled evaluation of single-cell perturbation prediction models (scPertEval)

> *Towards Principled Evaluation of Single-Cell Perturbation Prediction Models*. bioRxiv 2026.07.23.740433 (2026). Software: scPertEval.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Only a Sciety listing abstract was reachable (full text rate-limited).**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: lack of consensus on evaluation hampers progress; unclear which capabilities new models should prioritize. **(paper)**
- **Approach**: release the Python package scPertEval and use it to compare evaluation protocols on seven public single-cell perturbation datasets. **(paper)**
- **Results**: not read.
- **Implications**: a candidate shared evaluation implementation. **(my take)**

## 1. TL;DR

- **What**: evaluation-protocol comparison + package.
- **Why it matters for the virtual cell**: avoids metric drift between papers; complements [Systema](./systema.md) and [PerturBench](./perturbench.md).
- **Main claim**: not available beyond "consensus is lacking".

## 2–5. Problem, method, data, results

Not read.

## 6. Critical analysis

- Limitations: unknown.
- What would change my mind: n/a until read.

## 7. Relevance to my research

- Check whether scPertEval's protocol set includes noise ceilings and mean/additive baselines before adopting.
- Hypotheses worth testing: *protocol choice alone changes model rankings on at least one of the seven datasets*.

## 8. Related work

[Evaluating models is far from straightforward](./evaluating-perturbation-far-from-straightforward.md).

## Resources

- https://sciety.org/articles/activity/10.64898/2026.07.23.740433

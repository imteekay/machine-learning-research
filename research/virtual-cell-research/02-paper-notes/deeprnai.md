# DeepRNAi: predicting on- and off-target siRNA activity and establishing a benchmark

> *DeepRNAi: Predicting on- and off-target siRNA activity and establishing a benchmark*. bioRxiv 2026.11.12.766311 (2026). Authors not captured.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **UNREADABLE: the bioRxiv page was rate-limited (429) and search did not find the paper. Nothing about its content is known; the note holds only the roadmap description (sequence-level knockdown and off-target risk for siRNA design) and related work found by search.**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: siRNA knockdown efficacy and off-target effects drive therapeutic oligo design. (roadmap)
- **Approach**: Not available. Related, NOT this paper: OligoFormer (Bioinformatics 2024; transformer jointly predicting efficacy and off-target potential) and AttSiOff (2023; self-attention inhibition predictor + off-target filter; five Alnylam siRNA drugs).
- **Results**: Not available.
- **Implications**: Unknown. The roadmap links it to sequence-level knockdown and off-target risk as a perturbation-realism check.

## 1. TL;DR

- **What**: siRNA activity benchmark (per roadmap).
- **Why it matters for the virtual cell**: Knockdown efficiency and off-targets shape perturbation label noise; sequence-level predictors could model dose and escapers.
- **Main claim**: Unknown.

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: This note is a placeholder. **(my take)**
- What would change my mind: Retrieval of the abstract.

## 7. Relevance to my research

- Hypotheses worth testing: *predicted siRNA/sgRNA efficacy explains part of the escaper fraction in a Perturb-seq screen*.

## 8. Related work

[X-Atlas/Orion](./x-atlas-orion.md), [Pertpy](./pertpy.md) (Mixscape).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.11.12.766311v1

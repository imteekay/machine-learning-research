# Norman et al. 2019: genetic interaction manifolds from rich single-cell phenotypes (CRISPRa Perturb-seq)

> Norman T. M., Horlbeck M. A., Replogle J. M., Ge A. Y., Xu A., Jost M., Gilbert L. A., Weissman J. S. *Exploring genetic interaction manifolds constructed from rich single-cell phenotypes*. Science 365(6455):786–793 (2019). DOI: 10.1126/science.aax4438 · PMC6746554

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Science page blocked; summary from PubMed/PMC listings and search excerpts, not the full text.** Gene counts beyond the source are not asserted.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: genetic interactions (epistasis) reveal pathway structure but were measured by growth or a single phenotype. **(paper)**
- **Gap**: use rich single-cell RNA phenotypes to characterize interactions. **(paper)**
- **Approach**: Perturb-seq with CRISPRa in K562 cells on strong gene–gene interactions mined from a growth-based gain-of-function interaction map (28,680 unique sgRNA pairs in that library, two sgRNAs per gene); expression profiles of single and combined perturbations define an *interaction manifold*. **(paper)**
- **Results**: rich single-cell phenotypes reveal principles and mechanisms of genetic interactions (synergy, suppression, neomorphic effects) *(general description, details not read)*. **(paper)**
- **Implications**: the standard combinatorial benchmark. **(my take)**

## 1. TL;DR

- **What**: a combinatorial CRISPRa Perturb-seq dataset in K562.
- **Why it matters for the virtual cell**: unseen *combinations* are the hardest generalization task; GEARS, scGPT and CPA are all evaluated here. Its single-gene perturbations are mostly CRISPRa (activation), unlike the CRISPRi/KO screens elsewhere.
- **Main claim**: single-cell phenotypes classify interaction types mechanistically. **(paper)**

## 2–5. Problem, method, data, results

Details not read beyond the above. Used via Pertpy loaders in E0.2.

## 6. Critical analysis

- Limitations: one cell line, CRISPRa, a selected set of strong interactions (selection bias). **(my take)**
- Weaknesses I see: combinatorial test splits are small; much of the signal is the additive baseline, so models must beat additive and mean ([deep-learning vs linear baselines](./deep-learning-vs-linear-baselines.md)). **(my take)**
- What would change my mind: a model that beats the additive baseline on held-out *synergistic* pairs.

## 7. Relevance to my research

- Evaluate unseen-combination prediction against additive and mean baselines.
- Hypotheses worth testing: *error on held-out pairs is dominated by non-additive (interacting) pairs; additive baseline matches models on non-interacting pairs*.

## 8. Related work

[GEARS](./gears.md), [CPA](./cpa.md), [Replogle 2022](./replogle-2022-genome-scale-perturb-seq.md).

## Resources

- https://pmc.ncbi.nlm.nih.gov/articles/PMC6746554 · https://www.pubmed.gov/31395745/

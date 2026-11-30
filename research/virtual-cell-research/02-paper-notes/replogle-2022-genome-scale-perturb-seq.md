# Replogle et al. 2022: genome-scale Perturb-seq (K562 and RPE1 CRISPRi)

> Replogle J. M., Saunders R. A., Pogson A. N., et al., Weissman J. S., Nadig/Norman et al. *Mapping information-rich genotype–phenotype landscapes with genome-scale Perturb-seq*. Cell 185(14):2559–2575 (2022). DOI: 10.1016/j.cell.2022.05.013 · PMC9380471

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Cell page returned only a redirect stub; summary from PMC/MIT/search excerpts. Author list beyond the lead and some numbers not verified.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: Perturb-seq worked on dozens of genes. **(paper)**
- **Gap**: genome-scale, information-rich genotype–phenotype maps. **(paper)**
- **Approach**: compact multiplexed CRISPRi library, thousands of loss-of-function perturbations in K562 and RPE1, scRNA-seq readout; >2.5 million cells; screens target all expressed genes. **(paper)**
- **Results**: phenotypes from RNA splicing to differentiation to chromosomal instability; systematic identification of drivers and consequences of aneuploidy; stress-specific regulation of the mitochondrial genome. **(paper)**
- **Implications**: the standard single-gene knockdown benchmark; clusters of perturbations map functional complexes. **(my take)**

## 1. TL;DR

- **What**: genome-wide CRISPRi Perturb-seq.
- **Why it matters for the virtual cell**: the main training and evaluation source for single-gene perturbation models; K562 essential and RPE1 sets underlie most benchmarks.
- **Main claim**: rich expression phenotypes recover gene function at genome scale. **(paper)**

## 2–5. Problem, method, data, results

Not read in detail. Note "essential" screens mostly measure *essential-gene* knockdowns, which often cause a generic stress/proliferation response.

## 6. Critical analysis

- Limitations: two cell lines (one cancer, one immortalized); essential-gene bias. **(my take, general knowledge of the design)**
- Weaknesses I see: dominated by a generic response, which is why models "predict" it with the mean (the Systema critique). **(my take)**
- What would change my mind: model gains persisting after removing systematic variation.

## 7. Relevance to my research

- Used in E0.2; planned real-data step after the E0.4 harness.
- Hypotheses worth testing: *the share of perturbation-specific (non-generic) variance is small for most essential-gene knockdowns, so mean baselines look strong*.

## 8. Related work

[Norman 2019](./norman-2019-genetic-interactions.md), [Systema](./systema.md), [X-Atlas/Orion](./x-atlas-orion.md).

## Resources

- https://pmc.ncbi.nlm.nih.gov/articles/PMC9380471

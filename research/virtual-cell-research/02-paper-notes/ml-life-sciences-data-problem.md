# Machine Learning in the Life Sciences Has a Data Problem (blog)

> Cooper A. *Machine Learning in the Life Sciences Has a Data Problem*. aidancooper.co.uk, 2023-06-23. https://www.aidancooper.co.uk/ml-in-the-life-sciences

Conventions: **(paper)** = stated in the post; **(my take)** = my own inference. Full text read (via a fetch agent). Opinion piece; no experiments.

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: read
- **Read on**: 2026-11-30

## Research summary

- **Context**: ML success in biology (AlphaFold) is cited as proof ML works there. **(paper)**
- **Gap**: why the same success has not generalized. **(paper)**
- **Approach**: essay. AlphaFold rests on curated public structure databases (PDB, RCSB, EMBL-EBI); public literature is an inefficient ML source (unreported negatives, lost raw data); pharma data sits in manual workflows and outdated ELN/LIMS systems. **(paper)**
- **Results**: none quantitative; argues data quality and access, not opportunity, limit progress; calls for open, standardized, raw data sharing and lab automation. **(paper)**
- **Implications**: curation and standardization are the leverage points. **(my take)**

## 1. TL;DR

- **What**: a data-centric argument.
- **Why it matters for the virtual cell**: it states the thesis behind Phase 1: data programs (schema, raw counts, perturbation atlases) matter more than architecture.
- **Main claim**: life-science ML is limited by data. **(paper)**

## 2–5. Problem, method, data, results

Essay; no data or metrics.

## 6. Critical analysis

- Limitations (paper): 2023 opinion, no quantitative evidence.
- Weaknesses I see: untested for single-cell; [E1.2](../04-experiments/measurement-and-batch-effects/E1.2-curation-vs-size/README.md) found curation uniformity helped only within a chemistry while diversity helped across chemistries, so "better data" needs definition. **(my take)**
- What would change my mind: a controlled study varying curation quality at fixed size.

## 7. Relevance to my research

- Supports investing in the data policy before models; also in negative-result and perturbation data as the missing resource.
- Hypotheses worth testing: covered by E1.2.

## 8. Related work

[CELLxGENE](./cellxgene-discover.md), [scBaseCount](./scbasecount.md).

## Resources

- https://www.aidancooper.co.uk/ml-in-the-life-sciences

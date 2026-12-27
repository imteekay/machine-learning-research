# Private information leakage from single-cell count matrices

> Walker T. A., Li X., Chakravarthy A., Lounsbery-Scaife J., Choi Y., Singh S., Gürsoy G. *Private information leakage from single-cell count matrices*. Cell (2024-10-02). Code: github.com/G2Lab/scPrivacy

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Cell page blocked (403); summary from press releases, a GenomeWeb piece and the repository. No numbers read.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Cross-cutting: ethics and privacy](../00-plan/roadmap.md#ethics-privacy-and-regulation-in-healthcare)
- **Status**: skimmed (secondary sources)
- **Read on**: 2026-11-30

## Research summary

- **Context**: single-cell count matrices are shared as "anonymous". **(paper)**
- **Gap**: whether participants can be re-identified from expression alone. **(paper)**
- **Approach**: linking attacks that predict genotypes from count matrices using cell-type-specific eQTLs (GTEx as reference) and link individuals to genetic and phenotypic data; tested on a lupus dataset and OneK1K. A second attack works without an external eQTL reference by training on genotype + single-cell data from fewer individuals. **(paper, via press)**
- **Results**: individuals are re-identifiable and sensitive traits can be inferred; data are more exposed than assumed despite noise. **(paper, via press)**
- **Implications**: quantify risk before release and inform consent. **(paper)**

## 1. TL;DR

- **What**: demonstration of linking attacks on scRNA-seq.
- **Why it matters for the virtual cell**: patient-derived single-cell data (Phase 6) is identifiable; sharing, pretraining and release require governance.
- **Main claim**: count matrices leak genotype. **(paper)**

## 2. Problem it solves

Quantifies a risk previously assumed small.

## 3. Method

eQTL-based genotype prediction, then linkage to a genotype database; trained-model variant. Details not read.

## 4. Data

Lupus cohort, OneK1K, GTEx eQTLs.

## 5. Evaluation and results

Not read.

## 6. Critical analysis

- Limitations: not read.
- Weaknesses I see: attack success depends on cells per donor and reference genotype availability; practical risk varies. **(my take)**
- What would change my mind: a defense that cuts linking accuracy while preserving cell-type utility (tested in [E1.3](../04-experiments/measurement-and-batch-effects/E1.3-donor-reidentification/README.md)).

## 7. Relevance to my research

- Grounds E1.3 and the privacy checklist for Phase 6. Treat any patient scRNA-seq as identifiable personal data; share aggregated or federated outputs only.
- Hypotheses worth testing: *donor re-identification accuracy rises with cells per donor and falls after removing sex, HLA and high-eQTL genes with small cell-type F1 loss* (E1.3).

## 8. Related work

[FedscGen](./fedscgen.md), [CLIFTI-GPT](./clifti-gpt.md).

## Resources

- https://github.com/G2Lab/scPrivacy · https://www.eurekalert.org/news-releases/1059790

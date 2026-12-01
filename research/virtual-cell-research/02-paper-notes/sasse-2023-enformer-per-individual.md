# Sasse et al. 2023: Enformer fails to predict expression across individuals

> Sasse A. et al. Enformer per-individual expression analysis (bioRxiv preprint v4 on [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10055057/)). Companion critique: Huang et al. 2023, [Nature Genetics](https://www.nature.com/articles/s41588-023-01574-w) (not read). Title and author list not captured; verify before citing.

Conventions: **(paper)** = stated in the text read; **(code)** = read from the repo; **(my take)** = my own inference. Read about 60% of the page verbatim; any claim about the remainder is not recorded here.

- **Roadmap phase(s)**: [Evaluation Science](../00-plan/roadmap.md#evaluation-science) · [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (about 60%)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: tests whether Enformer's variant-driven predictions track real expression differences between people.
- **Why it matters**: genome-wide correlation looks strong while per-gene, across-individual prediction is near zero, and sometimes the wrong sign. The same gap (across-gene vs within-gene) exists for perturbation and cell-type-level evals.
- **Main claim (paper)**: mean per-gene across-individual Pearson R = 0.01.

## 2. Problem it solves

Enformer was benchmarked on across-gene and reference-genome tasks. Personal-genome prediction (direction of effect of variants) had not been tested at scale.

## 3. Method

(paper) 839 ROSMAP individuals with blood WGS and cortex RNA-seq. Enformer applied to each personal sequence. Significance by a gene-specific null (random normal SNV weights, 50 samples per gene, one-sided t-test, BH FDR 0.05).

## 4. Data

ROSMAP (not used to train Enformer or the PrediXcan model). Baselines: PrediXcan elastic net trained on GTEx cortex, applied without refitting; a simple CNN on 40 kb TSS-centred sequence trained on genes outside Enformer's test regions.

## 5. Evaluation and results

- Population-average expression: Enformer R = 0.58 on 13,397 genes (0.51 on 3,401 genes overlapping its test regions). A simple CNN reaches 0.57.
- Per-gene across individuals (6,825 genes): mean R = 0.01 (range -0.76 to 0.84); 598 significant at FDR 0.05, of which **195 (33%) are significantly anti-correlated** with observed expression. DDX11 (R = 0.85) is an exception.
- Over 1,570 genes: PrediXcan 921 significant (mean R 0.26) vs Enformer 162 (mean R 0.02).

## 6. Critical analysis

- Limitations (paper): the verbatim part I read does not list limitations.
- Weaknesses I see (my take): one tissue and one cohort; PrediXcan weights were trained on GTEx, a related-tissue domain; the rest of the paper (unread) may qualify these.
- What would change my mind: replication in a second cohort or tissue.

## 7. Relevance to my research

- Hypothesis worth testing: report **both** across-gene and within-gene (across-context or across-individual) correlation, plus the fraction of significant but wrong-sign genes, for any sequence-to-expression model. Check whether the CROP-1 style "median per-gene Pearson across contexts" metric would catch this.

## 8. Related work

[Borzoi](./borzoi.md), [AlphaGenome](./alphagenome.md), [genomic-language-benchmarking-livingmodels](./genomic-language-benchmarking-livingmodels.md), [xi-beer-2018-targetfinder-leakage](./xi-beer-2018-targetfinder-leakage.md).

## Resources

- [PMC preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC10055057/) · [Huang 2023](https://www.nature.com/articles/s41588-023-01574-w) (login redirect, unread)

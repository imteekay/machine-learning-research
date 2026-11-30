# Genome-scale Perturb-seq in primary human CD4+ T cells (Zhu, Dann et al.)

> Zhu R., Dann E., Yan J., Reyes Retana J., Goto R., Guitche R. C., Petersen L. K., Ota M., Pritchard J. K., Marson A. *Genome-scale perturb-seq in primary human CD4+ T cells maps context-specific regulators of T cell programs and human immune traits*. bioRxiv 10.64898/2025.12.23.696273 (2025-12-24); later in Cell (2026; per search result only, I did not open the journal version). [bioRxiv PDF](https://www.biorxiv.org/content/10.64898/2025.12.23.696273v1.full.pdf) · Code: https://github.com/emdann/GWT_perturbseq_analysis_2025 and https://github.com/emdann/pert2state_model

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. I read the bioRxiv preprint text (v1); did not open the repos.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (disease-genetics link)
- **Status**: read (preprint v1; skimmed the later sections)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: CRISPRi of all expressed genes plus transcription factors (12,748 genes) in about 22 million primary human CD4+ T cells from 4 donors, read out with probe-based 10x Flex at rest and 8 h / 48 h after restimulation. (paper)
- **Why it matters for the virtual cell**: First genome-scale Perturb-seq in primary, stimulable, multi-donor human cells; a context-dependence test set for models trained on cell lines (K562/RPE1/HCT116). (my take)
- **Main claim**: Active regulators and the programs they control change dramatically across stimulation conditions; perturbation signatures can model T cell states in population atlases and link to autoimmune disease risk. (paper)

## 2. Problem it solves

Prior genome-scale screens used immortalized lines; primary-cell screens were targeted or arrayed, biasing toward known biology. (paper)

## 3. Method

Naive CD4+ T cells from 4 donors, lentiviral CRISPRi library, 12 pools across 3 states, 10x Flex "superloading" in fewer than 80 lanes. Pseudobulk differential expression; a model (pert2state) predicts regulators of observed cell states from perturbation signatures. (paper)

## 4. Data

- 26,504 guides in library; 23,573 (88.9%) detected in at least 50 cells; on average 575 cells per perturbed gene per condition. 2 gRNAs per target. (paper)
- Median transcripts per cell per context about 10,000, comparable to cell-line screens, with about double the per-perturbation coverage; Tahoe-100M has more cells per perturbation but about an order of magnitude lower depth (1,780 median). (paper)
- 73% of 24,174 detected guides significantly reduced target expression; median cross-guide correlation 0.49 (Rest), 0.47 (Stim8hr), 0.52 (Stim48hr). (paper)
- Availability (paper): cell-level and pseudobulk matrices on CZI virtualcellmodels (genome-scale-tcell-perturb-seq); raw data SRA/GEO SRP643211 / GSE314342 ("will be made available"). Add to [datasets](../03-data/datasets.md).

## 5. Evaluation and results

Biology-oriented, not a model benchmark. No comparison to virtual-cell baselines reported in the portions I read.

## 6. Critical analysis

- Limitations (paper): only 2 gRNAs per target, so off-target effects need more guides; donor biology vs batch not separable; pseudobulk aggregation hides cell-level heterogeneity.
- Weaknesses I see (my take): only 4 donors; per-guide knockdown is moderate (73% significant) and cross-guide correlation about 0.5, so label noise is large for modeling; with escaping-cell dilution (see [escape-fraction-crispr-screens](escape-fraction-crispr-screens.md)) essential-gene effects will be shrunk; 1,780 vs 10,000 transcripts comparison is made against Tahoe by the authors.
- What would change my mind: if models trained on cell-line screens predict these T cell responses as well as within-T-cell models, context dependence is smaller than claimed.

## 7. Relevance to my research

- Relation (my take): a natural held-out cell-context test for Phase 4 and the "virtual cells need context" argument ([virtual-cells-need-context](virtual-cells-need-context.md)).
- Hypotheses worth testing:
  1. Train a mean/linear baseline and a published model (e.g. STATE) on K562/RPE1 Replogle, test zero-shot on Rest-state T cell pseudobulks for shared genes; falsifiable: Pearson delta is below 0.3 and below the mean-baseline of T cell data itself.
  2. Compare Stim8hr vs Rest effect vectors for the same genes; falsifiable: cosine similarity above 0.7 for most regulators (no strong context dependence); the paper claims otherwise.
  3. Down-sample cells per perturbation to 50/100/250 and track pseudobulk-effect reproducibility between guides; falsifiable: correlation saturates before 575 cells (power is sufficient).

## 8. Related work

[replogle-2022-genome-scale-perturb-seq](replogle-2022-genome-scale-perturb-seq.md); [x-atlas-orion](x-atlas-orion.md); [tahoe-100m](tahoe-100m.md); [state-arc](state-arc.md); [cytokine-dictionary-pbmc](cytokine-dictionary-pbmc.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2025.12.23.696273v1.full.pdf
- https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq

# TP53 deep mutagenesis scores predict cancer risk in Li-Fraumeni syndrome

> Penkert et al. *Deep CRISPR mutagenesis predicts cancer risk in Li-Fraumeni syndrome* (Research Letter). The American Journal of Human Genetics 113, 2456–2457 (2026). [PDF](../papers/Deep-CRISPR-mutagenesis-predicts-cancer-risk-in-Li.pdf) · DOI: 10.1016/j.ajhg.2026.09.016 · Code: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md) (perturbation ground truth), [Phase 6](../00-plan/roadmap.md) (clinical translation); touches [computational oncology](../01-foundations/computational-oncology.md).
- **Status**: read (two-page letter; the underlying score comes from Funk et al., Nat Genet 2025, which I have not read)
- **Read on**: 2026-12-04

*Note on the file name*: the title says Li-Fraumeni syndrome (a *TP53* germline cancer predisposition); the paper is not about liver cancer. The slug was chosen from the truncated PDF file name ("...in-Li") before reading.

## 1. TL;DR

- **What**: a saturation-mutagenesis functional score for *TP53* DNA-binding-domain variants (relative fitness score, RFS, from 9,225 variants introduced in a colorectal cancer cell line) is tested against human outcomes in 437 germline carriers (168 families) from a German registry. **(paper)**
- **Why it matters for the virtual cell**: it is a rare case where a **cell-line perturbation readout is validated against a patient-level outcome**. The in-vitro score stratified time to first cancer and Li-Fraumeni (LFS) vs. attenuated (aLFS) status. This is the translational claim Phase 6 wants a virtual cell to make, shown here with a simple scalar score.
- **Main claim**: carriers with RFS ≥ 0.673 develop cancer earlier (HR 0.41 for low vs. high, 95% CI 0.25–0.66, p = 0.0002). The effect holds without NULL variants (HR 0.43, 0.27–0.69, n = 407). Families with RFS ≥ 0.673 more often meet LFS criteria (110/148, 74.3%) than low-RFS families (3/20, 15%); RR 5.0 (1.7–14.1). **(paper)**

## 2. Problem it solves

Cancer risk varies widely among *TP53* pathogenic/likely pathogenic carriers, and surveillance should match the actual risk. Variant class alone (NULL vs. other) is a coarse predictor, since missense variants span a broad functional range.

## 3. Method

- Exposure: RFS per variant from the deep CRISPR mutagenesis screen (cells with benign variants die under TP53 activators, pathogenic ones survive; NGS counts give the score). Synonymous variants scored mostly benign, nonsense/frameshift/in-frame deletions mostly pathogenic, missense broad. **(paper)**
- Outcome: cancer-free survival (Kaplan–Meier, hazard ratio) and LFS vs. aLFS family classification. The RFS cut-point (0.673) was estimated as the optimal cut-point for time to first malignancy with `surv_cutpoint` (R, survminer). **(paper)**
- Sensitivity: NULL variants excluded; carriers pretreated with genotoxic therapy absent; sex had no effect (not shown). **(paper)**

## 4. Data

German Cancer Predisposition Syndrome Registry (DRKS00017382): 728 individuals / 248 families; 437 individuals / 168 families with variant, RFS and survival data. Variants were "proven or inferred through pedigree information". RFS covers only the DNA-binding domain.

## 5. Evaluation and results

Only the two results above (Kaplan–Meier by RFS group; family-level LFS classification). No comparison to existing variant predictors (e.g., AlphaMissense, CADD), no continuous-score model, no calibration, no external cohort. **(my take)**: so we cannot tell whether the experimental score adds anything over a computational predictor.

## 6. Critical analysis

- Limitations (paper): no independent cohort; the score comes from one colorectal line, so cell-type specificity is possible; no scores outside the DNA-binding domain.
- Weaknesses I see (my take): (1) the cut-point is optimised on the same data it is tested on, which inflates the HR and p-value; a continuous or pre-specified threshold, or cross-validation, is needed. (2) Relatives in the same family share a variant and genetic background, so individual-level survival curves are not independent unless the analysis is clustered by family; the letter does not say it is. (3) Age at registry enrolment can bias toward carriers who already had cancer (ascertainment). (4) The median-RFS sign in my extracted text was garbled; I rely on the letter's statement that benign variants score low and pathogenic high.
- What would change my mind: an external registry replication with a pre-specified threshold, and a head-to-head against AlphaMissense/REVEL on the same carriers.

## 7. Relevance to my research

- Proposal hypotheses: supports the premise that perturbation readouts in cell lines can carry clinically meaningful information, while the colorectal-line caveat is the same cell-type context problem the Master's hypothesis targets.
- Hypotheses worth testing (cheapest first):
  1. **(untested domain first)** Do TP53 deep-mutagenesis RFS values correlate with the transcriptional response in a TP53-variant Perturb-seq or expression dataset better than AlphaMissense does? Falsified if the correlation of AlphaMissense with RFS is as high as an expression-derived score's.
  2. Does a context-aware virtual cell predict RFS in a second cell type? Falsified if cross-cell-type RFS agreement is already near-perfect (no context effect to model).

## 8. Related work

Funk et al. 2025 (Nat Genet, the score); Rodriguez et al. 2026 (npj Genom Med; low-penetrance TP53 variants are mainly hypomorphic); Kratz et al. 2021 (Li-Fraumeni spectrum).

## Resources

- Primer: [human-genetics-and-variant-effects.md](../01-foundations/human-genetics-and-variant-effects.md)

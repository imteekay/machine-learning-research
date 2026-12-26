# Plasma proteins for cancer triage in non-specific symptoms (MEDECA / ALLVOS)

> Wannberg F, Bueno Álvez M, Qvick A, Pongracz T, Aguilera K, Adolfsson E, Essehorn L, Gordon M, Uhlén M, Helenius G, Hjalmar V, Åberg M, Rosell A, Thålin C. *Plasma protein profiling predicts cancer in patients with non-specific symptoms*. Nature Communications 17:151 (published 29 Dec 2025). DOI [10.1038/s41467-025-67688-3](https://doi.org/10.1038/s41467-025-67688-3) · PMID 41457066 · PMC12774938 · Code: https://github.com/buenoalvezm/MEDECA (Zenodo DOI 10.5281/zenodo.12792052)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical translation)
- **Status**: read (full text via PMC; supplements and repo not opened)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: a 29-protein lasso logistic model on Olink Explore 1536 plasma data to flag cancer among patients with non-specific symptoms, with an external replication cohort. **(paper)**
- **Why it matters**: it is a realistic symptomatic-triage setting (controls are sick non-cancer patients, not healthy people), with centre-level external validation. **(my take)**
- **Main claim**: AUC 0.80 (discovery test) and 0.82 (replication, no refitting reported); cancer separated from autoimmune, inflammatory and infectious disease. **(paper)**

## 2. Problem it solves

Patients with vague symptoms (fatigue, weight loss, unexplained pain) go through fast-track work-up; a blood model could prioritise them for PET-CT or biopsy. **(paper)**

## 3. Method

- Differential expression with limma (age and sex covariates, BH, adj. p < 0.05, logFC > 0.5): 28 proteins in discovery, 22 also up in replication. **(paper)**
- Model: glmnet lasso logistic regression, 70/30 split inside discovery, three univariate filters on the training set giving 29 proteins, 10-fold CV, stable over 50 seeds. Top proteins in the discussion: AGR2, KRT19, CEACAM5, RRM2, PARP1, PSIP1. **(paper)**

## 4. Data

- Platform: Olink Explore 1536 (four panels: Cardiometabolic, Inflammation, Oncology, Neurology), SciLifeLab Affinity Proteomics Uppsala, NovaSeq 6000, 3.7 uL EDTA plasma, NPX. QC: samples with over 50% failed proteins removed; plates randomized. **(paper)**
- Discovery MEDECA (Danderyd Hospital, Stockholm; Mar 2018-Sep 2020): 502 enrolled, 456 analysed (160 cancer, 296 non-cancer); 55% female, median age 71. Trial NCT06355245. **(paper)**
- Replication ALLVOS (Örebro University Hospital; Oct 2018-Dec 2022): 248 enrolled, 238 analysed (35 cancer, 203 non-cancer); 50% female, median age 72; excludes metastasis without a known primary, so fewer cancers. **(paper)**
- Inclusion: non-specific symptoms of under 6 months; organ-specific referrals excluded; 6-month follow-up for diagnosis. Haematological cancers 28% (discovery) and 20% (replication); metastatic disease in 102/115 solid tumours (discovery) and 12/26 (replication). **(paper)**
- Pre-analytics differ between cohorts (centrifugation 20 min at 2000 g vs 7 min at 2400 g; freezing time). **(paper)**
- Availability: NOT public. Pseudonymised data under GDPR/Swedish ethics; non-commercial research only under a data access agreement, requests to the corresponding author or the Danderyd Hospital DPO; no accession numbers. Code on GitHub/Zenodo. **(paper)**

## 5. Evaluation and results

- AUC discovery test 0.80, replication 0.82. By subgroup (discovery): no diagnosis 0.86, infectious 0.76, autoimmune 0.75, inflammatory 0.67; replication 0.82-0.84. **(paper)**
- Not reported: sensitivity, specificity, PPV/NPV, calibration, pre-specified cutoff, per-cancer-type results. No comparison with commercial pan-cancer tests. **(paper)**

## 6. Critical analysis

- Limitations (paper): mostly metastatic disease; lower prevalence in replication; pre-analytical sensitivity; no head-to-head with Galleri/Cancerguard; triage not screening; tertiary, high-prevalence populations; small subgroups and heterogeneous controls.
- Weaknesses I see (my take): the replication AUC is on 35 cancers, so the CI is wide (not reported in what I read); differential expression used both cohorts to pick the 22 up-regulated proteins, so the replication is not fully independent of feature choice (the text says 22 of 28 were also up in replication; I did not verify whether selection used replication data); no AUC against clinical-only variables, which is exactly the baseline the [UK Biobank study](multiomics-not-superior-clinical-pancancer-screening.md) says matters.
- What would change my mind: a clinical-variable baseline (age, CRP, haemoglobin, etc.) matching 0.80 AUC.

## 7. Relevance to the multimodal diagnostic proposal

See [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1**: a template for cohort holdout (train centre A, test centre B) with pre-analytic differences, and for choosing a symptomatic-control design instead of healthy controls.
- **E4**: informs transfer across centres (AUC held at 0.82 across hospitals), but not across cancer types (no per-type results).
- **E2**: the protein arm for fusion; the benchmark to beat is lasso on 29 proteins plus clinical variables.
- **E0, FW2, E3, FW3**: not informed. Access is by data agreement, so it is not usable for open benchmarking.
- Hypothesis: H: adding age/sex/routine labs to the 29-protein model raises AUC by less than 0.03 in ALLVOS. Null: it raises it by 0.05 or more (proteins add little).

## 8. Related work

[Pan-cancer Olink 2023](plasma-proteomics-pancancer-olink-natcomm-2023.md) (same group, same platform), [UK Biobank multiomics](multiomics-not-superior-clinical-pancancer-screening.md). Not read: citing critiques (not searched).

## Resources

- PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC12774938/ · PubMed: https://pubmed.ncbi.nlm.nih.gov/41457066/ (PubMed blocked automated fetch; bibliographic data from a PubMed E-utilities fetch and PMC)

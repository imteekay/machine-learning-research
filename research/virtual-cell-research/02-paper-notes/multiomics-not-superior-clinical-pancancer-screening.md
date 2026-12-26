# Multiomics biomarkers were not superior to clinical variables for pan-cancer screening (UK Biobank)

> Smelik M, Zhao Y, Mansour Aly D, Mahmud AF, Sysoev O, Li X, Benson M. *Multiomics biomarkers were not superior to clinical variables for pan-cancer screening*. Communications Medicine 4:234 (2024). DOI [10.1038/s43856-024-00671-z](https://doi.org/10.1038/s43856-024-00671-z) · PMID 39551871 · PMC11570627 · Code: https://github.com/SDTC-CPMed/Cancer_diagnostics (Zenodo DOI 10.5281/zenodo.13744775)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (evaluation discipline)
- **Status**: read (full text via PMC; supplementary data 1-5 and repo not opened)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: UK Biobank analysis of proteins, NMR metabolites, polygenic risk scores and clinical variables for diagnosing cancer, collectively and by type, plus CPTAC tumour-tissue proteomics as a "local" reference. **(paper)**
- **Why it matters**: a sober null for pan-cancer blood screening and a baseline discipline lesson: always include clinical variables. **(my take)**
- **Main claim**: pan-cancer, no blood layer beats clinical variables (proteomics 0.75 vs clinical 0.74 AUC against healthy controls); individual cancers near blood do better (AUC above 0.8). **(paper)**

## 2. Problem it solves

Asks whether molecular blood biomarkers add real screening value beyond routine clinical information, given debate over screening benefit. **(paper)**

## 3. Method

Drop variables with over 10% missing; kNN imputation; extremely randomized trees for feature ranking; top N (1-15) features; ridge logistic regression, 10-fold CV for the penalty; 70/30 train/hold-out split; AUC on hold-out only. PRS models use sex, age, scaled PRS and 3 genetic PCs (no feature selection). Two-sided t-tests, FDR. **(paper)**

## 4. Data

- UK Biobank, over 500,000 participants (blood 2006-2010); follow-up to 31 Oct 2022. 32,260 cancer patients across 86 cancers, median age 62, 59% female. Controls: healthy (no disease code) and non-cancer (other disease), both age/sex matched with MatchIt. Control counts and per-cancer n are in Supplementary Data 1 and 3 (not read). **(paper)**
- Layers: 2,923 proteins (the text I read does not name the platform; from my own background knowledge it is the UKB Olink Explore panel, not confirmed here), 325 NMR metabolites, about 90 M imputed variants (1,595 variants per cancer in PRS, PLINK 1.9, r2 0.5, 250 kb), 45 clinical variables. **(paper)**
- Tumour reference: CPTAC, 9 cancers, 1,038 tumours vs 673 normal-tissue samples, over 10,000 proteins restricted to those in UKB. **(paper)**
- Availability: UK Biobank data only for approved researchers via the UKB access protocol (the authors cite project ID 102162; they cannot share data). CPTAC via the Cancer Proteomic Data Server. Source data in Supplementary Data (xlsx). Code on GitHub/Zenodo. Interactive Shiny atlas: macd.shinyapps.io/CancerAtlas. **(paper)**

## 5. Evaluation and results

- Pan-cancer AUC vs healthy / vs non-cancer controls: proteomics 0.75 / 0.58; clinical 0.74 / 0.51; genomics 0.72 / 0.56; metabolomics 0.64 / 0.54. **(paper)**
- Per cancer (healthy baseline; needs at least 40 samples; 12 cancers): median AUC proteomics 0.76 (0.56-0.97), clinical 0.67 (0.52-0.88), metabolomics 0.64, genomics 0.57. Proteomics above 0.8: kidney 0.97, thyroid 0.89, leukaemia 0.88, lung 0.86. **(paper)**
- Tumour tissue vs normal: median AUC 1.00 (0.91-1.00) with one protein; 1.00 (0.97-1.00) with up to 15. **(paper)**

## 6. Critical analysis

- Limitations (paper): only 2,923 proteins and 325 metabolites; omics layers were not combined; UKB is not representative of other populations; unequal sample sizes by cancer.
- Weaknesses I see (my take): (a) the title says "multiomics" but layers were tested separately, so it says nothing about fusion (relevant to E2); (b) the healthy-control comparison inflates AUC; the non-cancer control drops proteomics to 0.58, which matters more for a diagnostic claim; (c) pre-diagnostic blood is mixed with prevalent cases at baseline, so time-to-diagnosis effects are not handled in what I read; (d) single hold-out split, no external cohort; (e) the tumour-tissue AUC near 1 compares tumour with normal tissue, a much easier task than blood screening.
- What would change my mind: a fused model (protein + clinical + PRS) beating clinical alone by a margin outside split-to-split variation.

## 7. Relevance to the multimodal diagnostic proposal

See [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1**: mandates a clinical-variable baseline and a non-cancer (not only healthy) control arm in the single-modality benchmark.
- **E2**: the paper explicitly did not test layer combinations, so fusion value remains open; the fusion experiment must beat clinical-only, not just single omics.
- **E4**: per-cancer variation (0.56 to 0.97) is a prior that transfer across cancer types will be uneven, favouring blood-adjacent cancers.
- **E0, FW2, E3, FW3**: not informed. Access is via a UK Biobank application, so it is a practical constraint for any reuse.
- Hypothesis: H: in UKB, a fusion of proteomics + clinical beats clinical alone by at least 0.03 pan-cancer AUC vs non-cancer controls. Null: under 0.01.

## 8. Related work

[Olink pan-cancer 2023](plasma-proteomics-pancancer-olink-natcomm-2023.md), [non-specific symptoms study](plasma-protein-nonspecific-symptoms-cancer.md). Not read: follow-up critiques (not searched). Competing interest: M.B. is the scientific founder of Mavatar, Inc. **(paper)**

## Resources

- PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC11570627/ · PubMed: https://pubmed.ncbi.nlm.nih.gov/39551871/

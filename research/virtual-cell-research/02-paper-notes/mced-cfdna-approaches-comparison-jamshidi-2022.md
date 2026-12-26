# Jamshidi 2022: ten cfDNA classifiers compared for MCED on the same CCGA samples; clinical limit of detection

> Jamshidi A, Liu MC, Klein EA, Venn O, Hubbell E, Beausang JF, Gross S, Melton C, Fields AP, Liu Q, Zhang N, Fung ET, Kurtzman KN, Amini H, Betts C, Civello D, Freese P, Calef R, Davydov K, Fayzullina S, Hou C, Jiang R, Jung B, Tang S, Demas V, Newman J, Sakarya O, Scott E, Shenoy A, Shojaee S, Steffen KK, Nicula V, Chien TC, Bagaria S, Hunkapiller N, Desai M, Dong Z, Richards DA, Yeatman TJ, Cohn AL, Thiel DD, Berry DA, Tummala MK, McIntyre K, Sekeres MA, Bryce A, Aravanis AM, Seiden MV, Swanton C. *Evaluation of cell-free DNA approaches for multi-cancer early detection*. Cancer Cell 40(12):1537-1549 (2022). DOI [10.1016/j.ccell.2022.10.022](https://doi.org/10.1016/j.ccell.2022.10.022) · PMID 36400018 · Open access, CC BY-NC-ND · [UCL PDF](https://discovery.ucl.ac.uk/10162940/1/PIIS153561082200513X-2.pdf) (not stored in repo) · Code/data: https://github.com/grailbio-publications/Jamshidi_CCGA1LOD_2022

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: read (full text extracted from the PDF; figures not inspected; the GitHub repo listing was read, the files were not)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: CCGA substudy 1. Ten classifiers (nine on different cfDNA features from three prototype assays, one on clinical data only), trained and independently validated on the same participants, compared at a fixed 98% specificity. **(paper)**
- **Why it matters**: it is the cleanest head-to-head of cfDNA feature families (methylation, SNV, copy number, fragment length, end points, allelic imbalance) on identical samples. **(paper)**
- **Main claim**: whole-genome (WG) methylation, SNV with paired WBC background removal, and a pan-feature combined classifier are best; WG methylation is "the most promising technology for MCED", and best for origin prediction. Circulating tumour allele fraction (cTAF) predicts detection better than stage or cancer type. **(paper)**

## 2. Problem it solves

Prior MCED claims used different cohorts, so features could not be compared. The paper adds a tumour-fraction-based "clinical limit of detection" (LOD) so that tests can be compared across populations with different stage mixes. **(paper)**

## 3. Method

- Assays: WGBS (30x) for WG methylation; targeted sequencing of 507 genes (3,000x unique depth) for SNV, with WBC sequencing for clonal-haematopoiesis (CH) removal; WGS (30x cfDNA and WBC) for SCNA, fragment lengths, fragment end points, allelic imbalance; clinical-only classifier (age, smoking, family history). **(paper, Table 2)**
- WG methylation classifier: keep "unusual fragments of extreme methylation" (UFXM; filtered with an order-3 Markov model fit on 108 non-cancer participants, at least 5 CpGs, mean methylation above 0.9 or below 0.1), score loci by log-ratio of fragment counts in cancer vs non-cancer, and use rank-based features (14 per sample, depth-adjusted). **(paper, Methods)**
- Pan-feature classifier is trained on the scores of the individual classifiers. **(paper)**
- Clinical LOD: the cTAF at which detection probability is at least 50% at 98% specificity. **(paper)**

## 4. Data

- 2,800 participants enrolled (1,628 cancer, 1,172 non-cancer); 2,261 analyzable (1,414 training, 847 validation). Randomized to training or validation in batches, age frequency-matched, one site capped at 40%. Early batches were women only. Controls from mammography, colonoscopy and general clinics, about 3 controls per 7 cancers per centre. **(paper)**
- Validation: 485 cancer + 362 non-cancer; training 560 non-cancer plus cancers (Table 1). Stage mix in cancers: I 34%, II 28-29%, III 15-19%, IV 18-19%. One-third diagnosed by screening. **(paper)**
- cTAF analysis: 409 participants with tumour tissue and SNVs shared by tissue and cfDNA. **(paper)**
- **Availability**: sequencing data **not deposited** ("personal and protected patient data"). Processed, de-identified summary data (14 TSVs: classifier scores, cTAF, LOD, assay summaries) and code are public on GitHub (MIT per the repo page; R 4.1.2, packrat). **(paper, code listing)** Trial NCT02889978.

## 5. Evaluation and results

Sensitivity at 98% specificity, validation (training in brackets), all cancers, all stages **(paper)**:

| Classifier | Validation | Training |
|---|---|---|
| Pan-feature | 36% | 40% |
| WG methylation | 34% | 39% |
| SNV + WBC removal | 33% | 36% |
| SCNA + WBC | 30% | not given in text |
| Fragment lengths | 29% | |
| SCNA | 27% | |
| Allelic imbalance | 22% | |
| Fragment end points | 18% | |
| SNV (no WBC) | 16% | |
| Clinical only | 3% | |

- Observed specificity 97.8% (validation) and 97.9% (training), so the 98% target was met. McNemar test: WG methylation significantly better (p<0.01) than all but pan-feature and SNV-WBC. **(paper)**
- Clinical LOD: WG methylation, SNV-WBC and pan-feature lowest and not significantly different. The later targeted-methylation test (CCGA substudy 2) had a clinical LOD of 3.1 cTAF at 99.3% specificity (units as printed in the text I read), about an order of magnitude better than WG methylation. **(paper)**
- Origin prediction on the 127 samples jointly detected by all three assays: WG methylation 75% (95/127), SCNA 41%, SNV-WBC 35%. **(paper)**
- cTAF explained 72% of the variance of WG-methylation scores and was the only significant predictor against cancer type and stage in a multivariate model. **(paper)**
- WBC-matched variants accounted for 97% of cfDNA SNVs in non-cancer and 69% in solid-cancer participants (CH). **(paper)**
- Top classifiers mostly detect the same cancers, but their false positives were almost entirely different, so combining could cut false positives. **(paper)**

Baselines: the clinical-only classifier (3%) is a sanity floor; there is no external-cohort or other-lab comparison. By-stage sensitivities are in supplementary Fig. S1 (not read). **(my take)**

## 6. Critical analysis

- Limitations (paper): cancers already diagnosed, so cTAF may differ from preclinical disease; sensitivity depends on the stage and type mix; non-cancer truth is a negative screening result without diagnostic work-up; small n for some cancers (hurts origin prediction); population is more female and white than the US; one-third screen-detected, but symptoms before the blood draw are unknown. **(paper)**
- Weaknesses I see (my take): industry authors (GRAIL) comparing against the assay they then commercialised; random train/validation split within one programme, no centre holdout; 98% specificity is "post hoc" as stated in the text; sequencing data are not shared, so the comparison cannot be reproduced from raw reads. Absolute sensitivity (34-36%) is far below later clinical results because this is a prototype WGBS test, so only relative ranking should be carried over.
- What would change my mind: the same ranking on an independent cohort with raw data.

## 7. Relevance to my research

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1**: gives the template for a single-modality benchmark on shared samples with a fixed-specificity metric, and shows that a "clinical only" floor and a CH-aware baseline belong in the table. Random CV caveat applies.
- **E2**: evidence that methylation, SNV-WBC and SCNA detect largely the **same** cancers but have **different false positives**: fusion helps specificity more than sensitivity. Testable hypothesis for E2.
- **E0**: cTAF/LOD is a ready-made axis for mixtures: plot detection probability against planted tumour fraction. Their finding that cTAF explains 72% of the score variance gives a concrete expected value to reproduce.
- **E3**: CH (WBC-derived variants making up 97% of non-cancer SNVs) is a built-in shortcut/confounder to probe.
- **E4, FW2, FW3**: not directly informed (no cross-centre or sequence-model analysis).

## 8. Related work

[CCGA programme note](ccga-methylation-mced.md), [cfMeDIP 2026 compendium](pancancer-cfmedip-resource-2026.md), [cfMeDIP-seq 2018](cfmedip-seq-shen-2018.md).

## Resources

- DOI: https://doi.org/10.1016/j.ccell.2022.10.022
- UCL PDF: https://discovery.ucl.ac.uk/10162940/1/PIIS153561082200513X-2.pdf
- Repo: https://github.com/grailbio-publications/Jamshidi_CCGA1LOD_2022
- Note: the Cancer Cell PII is S1535-6108(22)00513-X; the Europe PMC record lists the DOI above and `isOpenAccess: N`, while the PDF itself carries a CC BY-NC-ND open-access notice.

Not verified: the contents of the repo files; supplementary figures and tables.

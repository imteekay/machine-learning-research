# CCGA targeted-methylation MCED (Liu 2020, Klein 2021): detection and localization, then independent validation

> (1) Liu MC, Oxnard GR, Klein EA, Swanton C, Seiden MV, CCGA Consortium. *Sensitive and specific multi-cancer detection and localization using methylation signatures in cell-free DNA*. Annals of Oncology 31(6) (2020). DOI [10.1016/j.annonc.2020.02.011](https://doi.org/10.1016/j.annonc.2020.02.011) · PMID 33506766 · PMC8274402 (open). (2) Klein EA, Richards D, Cohn A, ..., Swanton C, Liu MC. *Clinical validation of a targeted methylation-based multi-cancer early detection test using an independent validation set*. Annals of Oncology 32(9):1167-1177 (2021). DOI [10.1016/j.annonc.2021.05.806](https://doi.org/10.1016/j.annonc.2021.05.806) · PMID 34176681 · Trial NCT02889978 · Funded by GRAIL · Code: none found for these two papers (the sibling [Jamshidi 2022](mced-cfdna-approaches-comparison-jamshidi-2022.md) has a repo)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (Liu via the PMC full text as processed by a summarizer; Klein via the Europe PMC abstract and a news summary; Klein's full text returned HTTP 403)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: the CCGA (Circulating Cell-free Genome Atlas) case-control programme. Substudy 1 compared assays (see Jamshidi note), substudy 2 (Liu 2020) built a targeted bisulfite methylation panel and classifier, substudy 3 (Klein 2021) validated the locked test. **(paper)**
- **Why it matters**: this is the largest clinical-grade methylation MCED benchmark, and the reference for what is achievable at about 99% specificity. **(my take)**
- **Main claim**: specificity about 99.3-99.5%, stage I-III sensitivity of about 41-44% over all cancers (about 67-68% in 12 prespecified cancers), and tissue/cancer-signal-origin accuracy 89-93%. **(paper)**

## Research summary

- **Context**: single-organ screens exist for few cancers and their false positives accumulate. **(paper)**
- **Gap**: a single blood test with <1% false positives and a localized origin for many cancer types. **(paper)**
- **Approach**: targeted methylation panel, locked classifier, independent validation. **(paper)**
- **Results**: see section 5. **(paper)**
- **Implications**: very high specificity is feasible, early-stage sensitivity is the weak point. **(my take)**

## 2. Problem it solves

Detect a shared cancer signal across >50 cancer types and name the likely origin, to guide diagnostic workup, at a false-positive rate below 1%. **(paper)**

## 3. Method

- Targeted bisulfite panel: 103,456 regions (17.2 Mb), 1,116,720 CpGs, Twist hybrid capture, NovaSeq 150-bp paired-end; median 113 million fragments, median unique on-target depth 139X. **(paper, Liu via summarizer)**
- Classifier: source models scoring regional methylation patterns, then two ensemble logistic regressions (cancer vs non-cancer; tissue of origin). Trained with cross-validation; analyses double-blinded and the classifier locked before validation data release. Training size reported as 11,154 samples from 5,854 participants in the summary I read, which does not obviously match the 4,720 training participants below (likely includes technical replicates or other data); **verify before citing**. **(paper, unverified)**

## 4. Data

- **Liu 2020 (substudy 2)**: 6,689 participants (CCGA training 3,133 = 1,742 cancer + 1,391 non-cancer; validation 1,354 = 740 + 614; plus STRIVE non-cancer controls 1,587 training and 615 validation; 354 reserved as a tumour-biopsy reference set). Primary analysis population 4,316 analyzable (training 3,052; validation 1,264 = 654 cancer + 610 non-cancer). More than 50 cancer types, 2,482 cancers in the abstract. **(paper)**
- **Klein 2021 (substudy 3)**: 4,077 participants (2,823 cancer; 1,254 non-cancer, cancer-free confirmed at 1-year follow-up); 55% of cancers stage I-II; parent CCGA enrolled 15,254. **(paper, abstract and ASCO Post summary)**
- Controls came from the same centres where possible; STRIVE controls are women from a single screening-mammography site. **(paper)**
- **Data availability**: Not verified. For the sibling Jamshidi paper the sequencing data were not deposited publicly ("personal and protected patient data") and only processed summary data and code were on GitHub. I could not read the data statements for Liu or Klein, so assume **controlled/not public** until verified. **(my take)**

## 5. Evaluation and results

| | Liu 2020 validation | Klein 2021 |
|---|---|---|
| n analyzed | 654 cancer, 610 non-cancer | 2,823 cancer, 1,254 non-cancer |
| Specificity | 99.3% (98.3-99.8) | 99.5% (99.0-99.8) |
| Sensitivity, stage I-IV, all cancers | 54.9% (51.0-58.8) | 51.9% (51.5% overall in abstract; the two figures appear in the sources I read) |
| Stage I-III, all cancers | 43.9% (39.4-48.5) | 40.7% (38.7-42.9) |
| Stage I-III, 12 prespecified cancers | 67.3% (60.7-73.3) | 67.6% (64.4-70.6) |
| By stage, all cancers | I 18, II 43, III 81, IV 93 | I 16.8, II 40.4, III 77.0, IV 90.1 |
| By stage, 12 prespecified | I 39, II 69, III 83, IV 92 | I-IV 76.3 |
| Origin accuracy | 93% (321/344 called; called in 96%) | 88.7% (87.0-90.2) in true positives |

All numbers **(paper)**. Klein also reported PPV 44.4% and NPV 99.4% adjusted to SEER incidence (ages 50-79), per the ASCO Post summary. The 12 prespecified cancers (anus, bladder, colorectal, oesophagus, head and neck, liver/bile duct, lung, lymphoma, ovary, pancreas, plasma cell neoplasm, stomach) are listed by that summary. **(paper via secondary source)**

Validation design: random assignment of participants to training/validation in batches within one programme, then a separate, larger locked-classifier validation (Klein). A post hoc analysis in Liu omitting a subset of sites from training gave sensitivity 53.6% (included sites) vs 50.0% (excluded sites), FPR 0.5% vs 0.4%; no pre-specified held-out-centre test was described. **(paper, via summarizer)**

## 6. Critical analysis

- Limitations (paper): not all cancer participants were asymptomatic; no mortality benefit assessed; incomplete 1-year follow-up for some controls (may overstate FPR); small n for some cancers; HPV-driven cancers confused in origin calls; aggregate sensitivity depends on stage and type mix. **(paper, Liu)**
- Weaknesses I see (my take): (a) cases are diagnosed, not pre-clinical, so sensitivity likely overstates screening sensitivity (Jamshidi notes this too); (b) industry-funded, with no public raw data, so nobody outside can test shortcuts such as site, age or batch; (c) stage I sensitivity is only 17-18% overall; (d) the training/validation split is within one programme, so it is not a cohort-transfer test.
- What would change my mind: external replication on a different assay platform and population.

## 7. Relevance to my research

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1**: provides the **target numbers** (sensitivity at 98-99.5% specificity, by stage) to report against; but the data are not public, so E1 cannot reuse them. Our report format should copy the sensitivity-at-fixed-specificity by stage table.
- **E4**: the site-omission post hoc analysis is the nearest thing to a centre-holdout here and it is weak; a strict centre holdout is a gap my work can fill.
- **E3**: origin classification confusion (HPV cancers) is a concrete failure mode for interpretability probes.
- **E2**: they use fixed-panel methylation only; no fusion.
- **E0, FW2, FW3**: not directly informed.

## 8. Related work

[Jamshidi 2022](mced-cfdna-approaches-comparison-jamshidi-2022.md), [cfMeDIP-seq 2018](cfmedip-seq-shen-2018.md), [2026 compendium](pancancer-cfmedip-resource-2026.md).

## Resources

- Liu 2020 PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC8274402/
- Klein 2021: https://doi.org/10.1016/j.annonc.2021.05.806 ; ASCO Post summary https://ascopost.com/articles/2021/07-july/assessment-of-targeted-methylation-based-multicancer-early-detection-test-in-independent-validation-cohort/
- Trial: NCT02889978

What I could not access: Klein full text (403), Liu/Klein data availability statements, per-cancer sensitivity tables, supplements.

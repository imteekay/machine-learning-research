# Fate-AI: knowledge-informed multimodal cfDNA (LPWGS fragmentomics + cfMeDIP methylation)

> De Falco A, Grisolia P, Giuffrida R, Iannarone C, Graziano C, Scrima M, Cossu AM, Tufano R, Yow MV, Brown CM, Bajaj P, Bocchetti M, Nuzzo PV, Morgillo F, Caraglia F, Delle Corte MC, Di Guida G, Troiani T, Ciardiello F, Rizzo MR, Fiorelli A, Giorgiano NM, Arcaniolo D, Della Rosa G, De Sio M, Covre A, Di Giacomo AM, Calabro L, Fontana P, Mare M, Landgren O, Green DJ, Lesokhin A, Coffey DG, Merchant N, Datta J, Forte S, Maio M, Caraglia M, Ceccarelli M (corresponding). *Knowledge-informed multimodal cfDNA analysis improves sensitivity and generalization in cancer detection*. bioRxiv preprint (2025-10-21), not peer reviewed. DOI [10.1101/2025.10.20.683167](https://doi.org/10.1101/2025.10.20.683167) · PMC [PMC12633305](https://pmc.ncbi.nlm.nih.gov/articles/PMC12633305/) · PMID 41278930 · License CC BY · Code: GitHub link garbled in the text I read (see section 4)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: not a virtual-cell paper; feeds the diagnostic proposal ([multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md)).
- **Status**: skimmed (bioRxiv full text read for the first ~184k characters via a summarizer; supplementary tables S1-S2 and repo not accessed; PMC page blocked by reCAPTCHA; the Weill Cornell VIVO link only redirects to a profile page with no publication data)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: a linear (elastic net / logistic) classifier on knowledge-selected features: within-sample contrasts of fragmentomics between recurrently amplified and deleted regions (Progenetix) from LPWGS, plus cancer-vs-plasma DMRs from cfMeDIP-seq. **(paper)**
- **Why it matters**: it tests whether prior knowledge (recurrent CNA regions, DMRs) improves cross-cohort generalization and low tumor fraction, which is E4/FW3-like logic. **(my take)**
- **Main claim**: higher AUC than IchorCNA, Griffin and DELFI in matched and cross-cohort settings; signal down to tumor fraction 1e-5 in an in vitro melanoma dilution. **(paper)**

## 2. Problem it solves

Low-tumor-fraction detection and batch/cohort generalization of cfDNA classifiers. **(paper)**

## 3. Method

- Fragment length, coverage and nucleosome bins (core 140-159, chromatosome 160-170, nucleosome 171-240 bp) in 3 Mb bins; Fragment Differential Distribution (FDD) contrasting amplified (eGCR) vs deleted (eLCR) regions per sample; summary features such as total variation and SD. **(paper)**
- Methylation (Fate-AI+Meth): tissue-specific DMRs from cfMeDIP-seq. **(paper)**
- "Knowledge-informed" = recurrent CNA regions from Progenetix chosen per cancer type by recurrence thresholds, and expected cancer-vs-plasma DMRs; within-sample contrasts intended to cancel batch effects. **(paper)**
- Model: text says elastic net via glmnet and also logistic regression; TOO is multinomial logistic regression. Training restricted to tumor samples with TF > 0.03 and controls with TF < 0.01. **(paper)** This is not a deep model.
- Pipeline: bwa-mem (Sentieon) on hg38, GC/length correction with GCparagon. LPWGS on NovaSeq 6000 2x150, mean coverage 2.49x (lung) to 19.9x (PDAC); cfMeDIP-seq with 33D 5mC antibody. **(paper)**

## 4. Data

- New cohort: 432 plasma samples (280 with both cfMeDIP-seq and LPWGS): breast 42, CRC 50, lung 29, melanoma 40, pleural mesothelioma 24, bladder 38, multiple myeloma 91, PDAC 49, healthy 69; from seven cancer centers; trials NCT02538198, NCT02608437, NCT02588131. **(paper)**
- Public: 787 stated (group counts sum to 786): CRC 228, lung 38, Ewing sarcoma 184, breast 15, prostate 32, melanoma 139, healthy 150 (Baca, Hallermayr, Widman, Peneder datasets). **(paper)**
- Abstract says ten cancer types; body lists eight plus controls. **(paper, inconsistent)**
- Availability: new raw data "will be deposited on EGA before acceptance" (not yet, as of the preprint); public WGS on EGA with several accessions I did not record; BED files on GEO GSE243474. Code: "available on GitHub" but the URL was garbled ("github.com/ceccare AI") in what I read; repo not verified. **(paper)**
- Funding listed: NCI P30 CA240139. **(paper)**

## 5. Evaluation and results

- Validation design: matched cohorts use 100 repetitions of 10-fold CV within a cohort (random split, so donor/batch leakage is possible); cross-cohort trains on one study and tests on another; in silico admixtures plus an in vitro dilution. **(paper)**
- New data, Fate-AI+Meth: breast AUC 0.89 (sens 0.88, spec 0.89); CRC 0.88 (0.86, 0.80); lung 0.90 (0.72, 0.97); six-type mean AUC 0.91 (0.84 bladder to 1.0 melanoma). Baseline mean AUC: IchorCNA 0.70, Griffin 0.84, DELFI 0.85. **(paper)**
- Baca matched mean (BC, CRC, lung, PRAD): 0.97 with methylation vs 0.91 without. **(paper)**
- Cross-cohort: melanoma (Widman) AUC 0.94 (DELFI 0.83, IchorCNA 0.73); CRC (Hallermayr) AUC 0.76, where IchorCNA (0.81) was better. **(paper)**
- Low TF (in silico, matched): AUC at 1e-3 CRC 0.95, lung 0.75, melanoma 0.82. In vitro melanoma dilution discriminates to 1e-5. **(paper)**
- Stage correlation Pearson r 0.45 CRC, 0.29 lung (not significant); no sensitivity at fixed specificity and no per-stage sensitivity in what I read. **(paper)**
- TOO: six types, multiclass AUC 0.84 (breast) to 0.97 (CRC). **(paper)**
- Longitudinal: small cohorts (e.g. MM 24 patients, PM n=20). **(paper)**

## 6. Critical analysis

- Limitations (paper): low-ctDNA or rare-event tumors remain hard; prospective, larger, diverse cohorts needed; several longitudinal results small-sample. Matched cohorts are small (e.g. melanoma n=14, healthy n=61).
- Weaknesses I see (my take): the new-cohort healthy controls (69) come from different sites/labs than cases, a classic batch-confound that within-sample contrasts only partly address; headline AUCs are random-split CV; the one clear cross-cohort CRC test is a loss to IchorCNA; thresholds restricted by TF at training; inconsistent counts and model description signal a preprint needing review.
- What would change my mind: EGA data released and a leave-one-center-out result with fixed-specificity sensitivity per stage.

## 7. Relevance to the multimodal diagnostic proposal

See the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E0 (mixtures)**: strongest precedent here; in silico admixtures down to 1e-6 and an in vitro dilution to 1e-5, with exclusion of source pairs to avoid leakage. Copy that design.
- **FW3 (single-cell/biological priors)**: "knowledge-informed" feature selection (Progenetix regions, DMRs) is a prior-injection baseline that a learned prior must beat.
- **E4 (transfer)**: cross-cohort results (win on melanoma, loss on CRC) are a calibrated expectation for transfer.
- **E2 (fusion)**: +0.06 mean AUC from adding methylation (Baca) is a fusion effect size, with a linear fusion baseline.
- **E1**: matched vs cross-cohort contrast mirrors the holdout design.

## 8. Related work

[SPOT-MAS](spot-mas-multimodal-cfdna.md), [UNITE](unite-cfdna-deep-learning-shallow-wgs.md), DELFI, Griffin, IchorCNA.

## Resources

- https://www.biorxiv.org/content/10.1101/2025.10.20.683167v1.full
- https://pmc.ncbi.nlm.nih.gov/articles/PMC12633305/
- https://vivo.weill.cornell.edu/display/pubid41278930

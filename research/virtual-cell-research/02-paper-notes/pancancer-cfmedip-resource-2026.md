# Pan-cancer cfMeDIP resource (Zeng 2026): 1,294 plasma cfDNA methylomes and fragmentomes

> Zeng Y, Abelman DD, Singhawansa A, Cheng N, Fang Y, Main SC, Bell E, Ye W, Luo P, Wilson SL, Stutheit-Zhao EY, Wong D, Znassi N, Chen K, Mohanraj S, Sanz-Garcia E, Notta F, Ghanekar A, Awadalla P, Lok BH, Hoffman MM, Kim RH, Zadeh G, De Carvalho DD, Bratman SV, Lupien M, Pugh TJ, He HH. *A pan-cancer compendium of 1,294 plasma cell-free DNA methylomes and fragmentomes enabling multicancer detection*. Nature Cancer 7:384-398 (2026). DOI [10.1038/s43018-026-01116-3](https://doi.org/10.1038/s43018-026-01116-3) · PMC12948677 · CC BY-NC-ND 4.0 · Code: https://github.com/HansenHeLab/cfMeDIP-seq_Data_Resource_Codes

(Author order from the PMC page. The requested attribution "De Carvalho et al." is not the first author: Zeng Y is first, De Carvalho DD is one of the senior authors. Some indexes list authors differently.)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: read (PMC full text, via a summarizer, covering the main text, Methods and the Data/Code availability sections; figures not inspected; the GitHub repo and Zenodo record were not opened)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: a harmonised compendium of 1,074 cfMeDIP-seq profiles from nine studies (11 cancer types, Li-Fraumeni syndrome (LFS) carriers, healthy controls) plus 220 validation samples, reprocessed with one pipeline (MEDIPIPE), with methylation (DMRs) and fragmentomic (5' end motifs, fragment ratios, insert size, nucleosome distances) features. **(paper)**
- **Why it matters**: it is the largest multi-study public-ish cfMeDIP collection and includes an independent validation cohort, so it can support cohort-holdout benchmarks (E1/E4). **(my take)**
- **Main claim**: 14,202 pan-cancer DMRs; combining methylation and fragmentome features improves detection and classification, and holds up in independent samples including three cancer types absent from the primary set. **(paper)**

## 2. Problem it solves

cfMeDIP-seq studies were small, single-centre and processed differently, so signals could not be pooled or compared. The resource harmonises them and tests whether pooled features generalise. **(paper)**

## 3. Method

- Assay: cfMeDIP-seq, MEDIPIPE v1.1.0 (21 QC metrics); median about 61M raw and 28M unique reads; QC thresholds GoGe above 1.7, relH above 3.0, maxEstCor above 0.9; 974 high-quality samples used (378 single-end, 596 paired-end). Analysis on 7,445,098 CpG-containing bins, autosomes only. **(paper)**
- Batch handling: ComBat-seq then DESeq2 within each study; single-end and paired-end analysed separately; DMRs from baseline samples only; in-silico depletion of leukocyte (PBL) signal using 20 healthy PBL samples. **(paper)**
- Models: seven ML algorithms benchmarked (names not in what I read), nested 10-fold CV repeated with down-sampling for balance. **(paper)**

## 4. Data

- **Nine studies** (sample totals, from a figure legend) **(paper)**: MCA 388, BCA 161, HNSC 56, PRAD 133, AML 15, SCLC 79, UM 46, HBC 28, LFS 168 = 1,074. Cancers n=753: brain 161, lung 141, prostate 133, AML 78, pancreatic 71, uveal melanoma 46, head and neck 35, breast 25, colorectal 23, bladder 20, renal 20. Healthy controls 153. LFS 168 (survivor 75, previvor 58, positive 35). 918 participants, 68 with repeated samples; sex 390 M / 305 F / 223 unrecorded; median age 64 (1-92), recorded for 674.
- **Validation**: 220 samples from INSPIRE (198 cancer: mixed 36, ovarian 35, breast 35, head and neck 41, melanoma 51) and HCC (22 healthy), plus 53 LFS samples. Only 95 baseline validation samples passed QC for the headline analysis (another figure cites n=140: inconsistent in what I read). Total 1,294 is my arithmetic: 1,074 + 220, consistent with the title. **(paper / my take)**
- **Availability (verified from the paper's Data availability section, as relayed by a summarizer; I did not open the EGA or Zenodo pages)**:
  - **Controlled (EGA, via UHN data access committee, dac@uhn.ca, data access agreement for qualified investigators)**: AML EGAS00001005069; PRAD EGAS00001005522; UM EGAD00001008998; HBC and LFS both listed as EGAS00001006539 (looks like a duplicate in the relay, verify); INSPIRE EGAD00001011312; HCC EGAD50000000652.
  - **By request to named investigators with a data access application**: MCA and BCA (contact De Carvalho), HNSC (Bratman), SCLC (Lok). So four of the nine primary studies, including the largest (MCA, 388), have no accession.
  - **Open**: Zenodo DOI [10.5281/zenodo.15191455](https://doi.org/10.5281/zenodo.15191455): source data for DMR/PCA/UMAP analyses and BED files of pan-cancer and cancer-specific DMRs and age/sex-associated regions. A PMC deposit for figure source data also exists. **Raw reads and per-sample count matrices are not open.**
  - cfMOS-DCC is thanked in the acknowledgements for facilitating access.
- **Article licence**: CC BY-NC-ND 4.0 (read freely; no derivatives, non-commercial). The article licence is not the data licence.
- **Code**: GitHub HansenHeLab/cfMeDIP-seq_Data_Resource_Codes; the analytical pipeline is promised for the CoBE platform (pmcobe.ca); fragmentomic scripts derive from pughlab repos (TGL48_Uveal_Melanoma, LFS-early-detection-ctdna). **(paper)** Not opened by me.
- A later medRxiv preprint (graph-based detection, PANGEM) reuses this dataset from Zenodo, which suggests that only the derived data are used downstream. **(my take, secondary)**

## 5. Evaluation and results

Cancer vs healthy, mAUC **(paper)**:

| Features | Primary paired-end | Validation PE |
|---|---|---|
| Methylation PCs | 0.986 | 0.674 |
| 5' end motifs | 0.930 | not given |
| Fragment ratios | 0.923 | 0.848 |
| Insert size | 0.748 | |
| Nucleosome distances | 0.689 | |
| Methylation + fragment ratios | 0.961 | 0.954 |

- Sensitivity at 99% specificity: primary methylation 94.9 +/- 8.7%, combined 89.6 +/- 8.6%; validation combined 76.6 +/- 4.0% vs methylation alone 63.3 +/- 1.9%. At 90% specificity, validation 84.3 +/- 5.7% (combined) vs 65.2 +/- 2.0%. **(paper)**
- Single-end set: validation (a 10% hold-out, not a separate cohort) mAUC 0.921-0.986. **(paper)**
- Cancer-type one-vs-rest: prostate 0.972, lung 0.968, brain 0.968; average combined mAUC 0.960, sensitivity 81% at 95% specificity. Subtypes: mCRPC vs primary prostate 0.996; LFS subtypes 0.817-0.849. **(paper)**
- **By stage: not reported** in what I read. Melanoma accuracy in validation 33.3% (n=9). **(paper)**

Validation design: nested CV on the primary data (random, so inflated); paired-end validation on an independent cohort; single-end validation on a 10% hold-out excluded from PCA, training and tuning. The key observation is that methylation-only mAUC falls from 0.986 (CV) to 0.674 (independent cohort), i.e. random CV overstates transfer, and fragment ratios carry the transfer. **(paper numbers; interpretation my take)**

## 6. Critical analysis

- Limitations (paper): age and sex missing for over 240 samples and not modelled; only baseline samples for DMRs; residual PBL contamination possible; cfMeDIP enrichment makes fragmentomics reflect methylation-dense regions; motif baselines differed in HCC healthy controls (protocol differences); validation set small (95 after QC). **(paper)**
- Weaknesses I see (my take): (a) cancer type is largely confounded with study (e.g. brain is only in some studies, healthy controls come from four studies), so ComBat-seq within study cannot separate batch from biology and a pooled classifier may learn the study; (b) healthy controls are only 153 against 753 cancers; (c) the primary-to-validation drop is large; (d) mixed single-end and paired-end data split the dataset; (e) no stage breakdown, so no sensitivity-by-stage claim for early detection is possible; (f) many samples are from late-stage or metastatic patients (inferred from the mCRPC comparison; not verified for all cohorts).
- What would change my mind: a leave-one-study-out result with healthy controls in every held-out study.

## 7. Relevance to my research

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

**Candidate-dataset verdict**: partly usable. The processed DMR/BED/source data on Zenodo are open (non-commercial licence of the article; check the Zenodo record's licence). The sample-level raw data are controlled (EGA via UHN DAC) or on-request, so an E1 benchmark on the actual samples needs a data access agreement, and any use with Brazilian partners needs a legal check. **(my take)**

- **E1**: the best fit. Leave-one-study-out is possible in principle (nine studies plus INSPIRE/HCC validation) and the primary-vs-validation methylation gap (0.986 to 0.674) is evidence for the proposal's claim that random CV overstates performance.
- **E4**: transfer across cancer types and centres: validation included three cancer types absent from the primary set; study-confounded design means careful holdout is needed.
- **E2**: methylation plus fragment ratios beat methylation alone in validation (0.954 vs 0.674): a within-assay fusion precedent.
- **E3**: a shortcut test is warranted given the study/cancer-type confounding, PBL contamination and age/sex gaps.
- **E0**: usable as a real-background source for spike-in mixtures only if raw counts are accessed.
- **FW2**: cfMeDIP gives bin-level counts, not sequence-resolution methylation; a sequence encoder would use the DMR/bin sequence only. **(my take)**
- **FW3**: not directly informed.

## 8. Related work

[cfMeDIP-seq 2018](cfmedip-seq-shen-2018.md); [CCGA](ccga-methylation-mced.md); [Jamshidi 2022](mced-cfdna-approaches-comparison-jamshidi-2022.md); the LFS cfDNA early detection study (Cancer Discovery 2024, found via search, not read).

## Resources

- Nature Cancer: https://www.nature.com/articles/s43018-026-01116-3
- PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC12948677/
- Oxford ORA record (CC BY-NC-ND 4.0): https://ora.ox.ac.uk/objects/uuid:fe0270d0-10d9-49f1-8948-ccf8f991b709
- Zenodo: https://doi.org/10.5281/zenodo.15191455
- Code: https://github.com/HansenHeLab/cfMeDIP-seq_Data_Resource_Codes

Not verified: the EGA accession pages and whether each study is currently accessible; the Zenodo record's licence and contents; the repo contents; the duplicate EGA ID for HBC/LFS; the validation n of 95 vs 140; the first 100,000 characters were read as relayed by a summarizer, so exact wording of Data availability is paraphrased.

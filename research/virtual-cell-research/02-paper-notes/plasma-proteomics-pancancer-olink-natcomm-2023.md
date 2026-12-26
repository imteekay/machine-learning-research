# Pan-cancer plasma proteomics (Olink): the Disease Blood Atlas, 1,477 patients, 12 cancers

> Álvez MB, Edfors F, von Feilitzen K, Zwahlen M, Mardinoglu A, Edqvist P-H, Sjöblom T, Lundin E, Rameika N, Enblad G, Lindman H, Höglund M, Hesselager G, Stålberg K, Enblad M, Simonson OE, Häggman M, Axelsson T, Åberg M, Nordlund J, Zhong W, Karlsson M, Gyllensten U, Pontén F, Fagerberg L, Uhlén M. *Next generation pan-cancer blood proteome profiling using proximity extension assay*. Nature Communications 14:4308 (2023). DOI [10.1038/s41467-023-39765-y](https://doi.org/10.1038/s41467-023-39765-y) · PMID 37463882 · PMC10354027 · Code: https://github.com/buenoalvezm/Pan-cancer-profiling (Zenodo DOI 10.5281/zenodo.8012430, cited in the paper's references)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical translation); background for the diagnostic proposal
- **Status**: read (full text via PMC, one fetch; the last ~2 kB, probably references, was not read; supplementary files, figures and the GitHub repo were not opened)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: Olink Explore 1536 plasma proteomics (1,463 proteins) in 1,477 treatment-naive patients with 12 cancer types, plus 74 healthy controls. Glmnet classifiers pick cancer-specific protein sets. **(paper)**
- **Why it matters for the virtual cell / diagnostics**: it is the most direct protein-only baseline for a "which cancer type" task, and its design flaws (small test sets, separate healthy cohort, threshold on test set) show what a fair benchmark must fix. **(my take)**
- **Main claim**: one-vs-other-cancers AUC 0.8-1; AML, CLL and myeloma reach 0.99-1. An 83-protein panel gives multiclass AUC 0.93-1 across the 12 cancers. **(paper)**

## 2. Problem it solves

Blood proteome signatures were only studied one cancer at a time. This study profiles many cancer types on one platform with one pre-analytical pipeline, so cancer-vs-cancer contrasts are possible. **(paper)**

## 3. Method

- Assay: Olink Explore 1536 proximity extension assay, NGS readout (NovaSeq), four 384-plex panels (cardiovascular, inflammation, neurology, oncology), under 3 uL plasma, NPX (log2). Intra-plate CV 13.3%, inter-plate CV 21.1%. **(paper)**
- Model: glmnet via R caret, 5-fold CV tuning, 70/30 train/test split, kNN imputation, limma batch correction for the healthy comparison, caret varImp for ranking. Binary cutoffs by Youden index. **(paper)**
- Panel construction: proteins with >50% importance, upregulated in DE, at least 3 per cancer (lung 18, prostate 14 contribute most) giving 83 proteins. **(paper)**

## 4. Data

- Cohort: 1,477 patients, U-CAN biobank (Uppsala), sampled at diagnosis before treatment. AML 50, CLL 48, DLBCL 55, myeloma 38, colorectal 221, lung 268, glioma 145, breast 152, cervical 102, endometrial 101, ovarian 134, prostate 163. **(paper)**
- Healthy controls: 74 (39 M / 35 F), Wellness study (S3WP/SCAPIS), described as aged 50-64. Exclusions: cancer in prior 5 years, arm-to-freezer time over 360 min. **(paper)**
- Availability (paper): Disease Blood Atlas on the Human Protein Atlas (v22.proteinatlas.org/humanproteome/disease); normalized U-CAN data on BioStudies **S-BSST935**; Wellness data via Swedish National Data Service (SND), restricted to validation purposes, request to snd@snd.gu.se, evaluated under Swedish law. Source data provided with the paper.
- Ethics: Swedish Ethical Review Authority EPM dnr 2019-00222 (cancer), Gothenburg 407-15 (Wellness); written consent. **(paper)**

## 5. Evaluation and results

- Metrics: AUC (pROC/multiROC), DeLong, sensitivity, specificity, PPV, NPV, F1. **(paper)**
- One-vs-other AUC 0.8-1; 83-protein panel multiclass AUC 0.93-1; the full protein set was only slightly better; the top-1 protein per cancer was worst. **(paper)**
- Cancer vs healthy: CLL AUC 1; colorectal, ovarian, lung above 0.83. Early-stage vs healthy: colorectal 0.80, lung 0.79, not significantly different from advanced stage. **(paper)**
- No external cohort; no neural/foundation baseline; baseline is a penalized linear model. **(paper)**

## 6. Critical analysis

- Limitations (paper): small test sets; need larger independent cohorts and a large non-diseased population for false-positive rates; need other platforms (sandwich immunoassay, MS, SOMAscan); healthy controls from a separate study so sample bias cannot be excluded; lung/colorectal overlap; glioma did not replicate earlier work; no causal claim for panel proteins.
- Weaknesses I see (my take): (a) cancer-vs-healthy confounds disease with cohort (batch correction by limma cannot fully separate them); (b) no age adjustment is described in the text I read (age/sex are in supplements); (c) the Youden cutoff is computed on test-set probabilities, which can inflate sensitivity/specificity; (d) one-vs-other-cancers is easy for haematological cancers, so headline AUCs overstate what a screening setting (cancer vs non-cancer symptomatic) would give (compare [the non-specific-symptoms study](plasma-protein-nonspecific-symptoms-cancer.md)); (e) single biobank, single region.
- What would change my mind: a cohort-held-out result (train U-CAN, test another centre) with similar multiclass AUC.

## 7. Relevance to the multimodal diagnostic proposal

See [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1 (single-modality benchmark / cohort holdout)**: the plasma-protein baseline (glmnet on NPX) and an obvious target for a cohort-holdout split (U-CAN vs another centre). Public normalized data (BioStudies S-BSST935) make this runnable without a data access application for the cancer side.
- **E2 (fusion)**: a protein modality to fuse with sequence-derived features; gain over protein-only must beat this strong linear baseline.
- **E4 (transfer across cancer types/centers)**: the paper itself lists lack of independent cohorts as its main gap.
- **E0 (mixtures)**: not informed. **FW2, E3, FW3**: not informed directly.
- Hypothesis: H: a glmnet on the public U-CAN data loses at least 0.05 AUC when tested on a different centre's Olink Explore data (e.g. the [MEDECA/ALLVOS cohorts](plasma-protein-nonspecific-symptoms-cancer.md), which are not public). Null: loss under 0.02.

## 8. Related work

[Non-specific symptoms study](plasma-protein-nonspecific-symptoms-cancer.md), [UK Biobank multiomics study](multiomics-not-superior-clinical-pancancer-screening.md). Not read: follow-up critiques or citing papers (I did not search for them).

## Resources

- Article: https://www.nature.com/articles/s41467-023-39765-y (the publisher page was not fetchable; text read through PMC https://pmc.ncbi.nlm.nih.gov/articles/PMC10354027/ and Europe PMC metadata)
- Disease Blood Atlas: https://v22.proteinatlas.org/humanproteome/disease
- BioStudies: S-BSST935

# SPOT-MAS: stacked multimodal cfDNA (methylation + fragmentomics + CNA) for 5 cancers

> Nguyen VTC, Nguyen TH, Doan NNT, et al. (about 67 authors; corresponding: Minh-Duy Phan, Le Son Tran). *Multimodal analysis of methylomics and fragmentomics in plasma cell-free DNA for multi-cancer early detection and localization*. eLife 12:RP89083 (2023). DOI [10.7554/eLife.89083](https://doi.org/10.7554/eLife.89083) · PMC [PMC10567114](https://pmc.ncbi.nlm.nih.gov/articles/PMC10567114/) · [reviewed preprint](https://elifesciences.org/reviewed-preprints/89083) · medRxiv 10.1101/2023.04.12.23288460 · Code: https://github.com/GS-ECD-Research/Multimodal_analysis_for_ECD

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: not a virtual-cell paper; feeds the diagnostic proposal ([multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md)).
- **Status**: read (full text read through the Methods and data statement; the final ~25k characters of the PMC page, including any prospective K-DETEK details and funding/competing-interest text, were not read; repo not opened)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: SPOT-MAS, a bisulfite cfDNA assay (targeted 450-region panel plus low-pass genome flow-through) giving 9 feature groups (methylation, CNA, fragment length, end motifs), combined by a stacking ensemble for detection and a graph CNN for tissue of origin (TOO). **(paper)**
- **Why it matters**: it is the closest published template for early fusion vs late fusion of cfDNA modalities with a held-out validation cohort. **(my take)**
- **Main claim**: AUC 0.95 (95% CI 0.93-0.96) in validation, sensitivity 72.4% at 97.0% specificity; TOO accuracy median 0.70. **(paper)**

## 2. Problem it solves

Multi-cancer early detection and localization from a single low-cost plasma assay, in a Vietnamese population. **(paper)**

## 3. Method

- Libraries: xGen Methyl-Seq bisulfite cfDNA from 10 mL blood (Streck tubes); hybrid capture of 450 regions (~18,000 CpG) at ~52x plus ~0.55x genome-wide flow-through; DNBSEQ-G400 100 bp PE, ~20M reads per fraction. **(paper)**
- Features: target methylation (TM), genome-wide methylation (GWM, 1 Mb bins), CNA (1 Mb), FLEN (100-250 bp), SHORT, LONG, TOTAL, RATIO (588 bins of 5 Mb), end motifs EM (256 4-mers). **(paper)**
- Detection: single-feature LR/RF/XGBoost with 20-fold CV on discovery; stacking ensemble (logistic regression over base-model probabilities) chosen by exhaustive search over 511 combinations; the best used 8 features (TM, GWM, CNA, FLEN, LONG, TOTAL, RATIO, EM). The Discussion says "seven"; the paper is internally inconsistent. Concatenating all 9 groups into one XGBoost gave discovery AUC 0.88. **(paper)**
- Localization: GCNN with three message-passing layers, hidden size 44, 4 heads, focal loss, Adam, 10-fold CV on discovery; compared with RF and CNN; GNNExplainer for importance. **(paper)**
- The detector is classical ML, not a deep net. **(paper)**
- Cutoff set at specificity >=95% on discovery (0.546). **(paper)**

## 4. Data

- 738 non-metastatic cancer patients (breast 223, CRC 159, gastric 98, liver 122, lung 136) and 1,550 healthy controls, enrolled May 2019 to Dec 2022 in Ho Chi Minh City and Hanoi. **(paper)**
- Discovery: 499 cancer + 1,076 healthy. Validation: 239 cancer (breast 67, CRC 53, gastric 31, liver 45, lung 43) + 474 healthy. Randomly assigned cohorts (same sites, so not a center holdout). **(paper)**
- Stage (discovery / validation): I 52 / 23; II 169 / 69; IIIA 150 / 77; unknown-but-non-metastatic 128 / 70. **(paper)**
- Age confound: cancer median 58 vs control 47 (discovery); 59 vs 48 (validation). **(paper)**
- Data availability: raw data (derived tables) on figshare https://doi.org/10.6084/m9.figshare.24145392.v1; FASTQ only on request with a data sharing agreement, contact the senior author (Le Son Tran), because of ethics-committee restrictions (University of Medicine and Pharmacy at Ho Chi Minh City). No public accession. **(paper)**
- Code: public GitHub repo above, archived at Software Heritage. **(paper)** I did not open the repo.

## 5. Evaluation and results

- Ensemble AUC 0.93 (0.92-0.95) discovery; 0.95 (0.93-0.96) validation. Discovery: 73.8% sensitivity at 95.1% specificity. Validation: 72.4% at 97.0%. **(paper)**
- Single features: best EM AUC 0.90; worst SHORT 0.71. **(paper)**
- Sensitivity by stage (abstract; cohort not specified in what I read): I 73.9%, II 62.3%, IIIA 88.3%. Validation AUC by stage: I 0.94, II 0.93, IIIA 0.98. **(paper)**
- Sensitivity by type (validation): liver 91.1%, lung 83.7%, CRC 83.0%, gastric 61.3%, breast 49.3%. **(paper)**
- TOO accuracy: median 0.73 (0.54-0.87) discovery; 0.70 (0.55-0.78) validation; by type 0.78 breast, 0.76 liver, 0.66 CRC, 0.63 lung, 0.55 gastric. **(paper)**
- Baselines: single-feature models and a concatenated model only; no external published assay (e.g. DELFI) was compared in what I read. **(my take)**

## 6. Critical analysis

- Limitations (paper): unbalanced types; 26.8% (198/738) missing stage; cancer patients older; benign lesions untested; only five cancers; multi-site pre-analytics; retrospective, prospective data interim only.
- Weaknesses I see (my take): stage I-II sensitivity is not stratified by cancer type; the 72-74% overall sensitivity is dominated by liver/lung/CRC and is 49% for breast; the ensemble selection (511 combinations) used discovery CV, and the cutoff came from discovery, which is fine, but the two cohorts share sites so batch effects are not tested; the age gap of ~11 years is a real confound for methylation; 8 vs 7 features inconsistency; the stacking-vs-concatenation gap (0.93 vs 0.88) may reflect XGBoost on ~thousands of correlated features with ~1.5k samples, not a fundamental fusion advantage.
- What would change my mind: a center-held-out cohort with age-matched controls keeping >65% sensitivity at 97% specificity.

## 7. Relevance to the multimodal diagnostic proposal

See the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1 (single-modality benchmark / cohort holdout)**: gives the per-feature AUC table to reproduce (EM 0.90 down to SHORT 0.71) and shows what a random-split "validation" looks like, which E1 should replace with center holdout.
- **E3 (fusion)**: best published example in this set of late fusion (stacking) beating early fusion (concatenation) by 0.05 AUC; a direct baseline for learned fusion.
- **E4 (interpretability)**: uses GNNExplainer on the TOO net; feature-group ablation via 511 combinations is a ready-made ablation design.
- **E5 (transfer across types/centers)**: only same-site random split, so it motivates E5 rather than answering it.
- **E0 (mixtures)**: no dilution experiments in what I read.

## 8. Related work

[Fate-AI](fate-ai-knowledge-informed-cfdna.md), [UNITE](unite-cfdna-deep-learning-shallow-wgs.md), [ACID](acid-cfdna-language-model.md).

## Resources

- https://pmc.ncbi.nlm.nih.gov/articles/PMC10567114/
- https://elifesciences.org/reviewed-preprints/89083
- https://doi.org/10.6084/m9.figshare.24145392.v1
- https://github.com/GS-ECD-Research/Multimodal_analysis_for_ECD

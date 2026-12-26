# Early-stage CRC from low-depth cfDNA WGS, with confounder-based cross-validation

> Wan N, Weinberg D, Liu TY, Niehaus K, Ariazi EA, Delubac D, Kannan A, White B, Bailey M, Bertin M, Boley N, Bowen D, Cregg J, Drake AM, Ennis R, Fransen S, Gafni E, Hansen L, Liu Y, Otte GL, Pecson J, Rice B, Sanderson GE, Sharma A, St John J, Tang C, Tzou A, Young L, Putcha G, Haque IS. *Machine learning enables detection of early-stage colorectal cancer by whole-genome sequencing of plasma cell-free DNA*. BMC Cancer 19:832 (2019). DOI [10.1186/s12885-019-6003-8](https://doi.org/10.1186/s12885-019-6003-8) · PMC6708173 · Code: none stated

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical translation; diagnostic side-track, anchor chosen by me)
- **Status**: read (main text via PMC; Additional file 1 / Supplementary Methods NOT read; the tool's page extraction, not the PDF, was my source)
- **Read on**: 2026-12-17

Note: the exact title is the one above; the bmccancer PDF URL given redirects to it.

## 1. TL;DR

- **What**: logistic regression/SVM on per-protein-coding-gene normalized fragment counts from ~9X WGS of plasma cfDNA, 546 CRC patients vs 271 non-cancer controls. **(paper)**
- **Why it matters**: it quantifies how much random k-fold CV overstates performance when confounders are present. **(my take)**
- **Main claim**: k-fold AUC 0.92 (95% CI 0.91-0.93), sensitivity 85% at 85% specificity, in a cohort ~80% stage I/II; under stricter confounder-matched CV, performance drops to AUC 0.83 and sensitivity 71% (balanced k-batch). **(paper)**

## Research summary

- **Approach**: five CV schemes: k-fold (k=5, label-stratified), binned-age, k-batch (k=5), balanced k-batch (batch folds, downsampled to stratify by institution), ordered k-batch (by lab processing date). **(paper)**
- **Results (Table 3)**: k-fold AUC 0.92 / sens 85%; binned-age 0.91 / 79% (73-87); k-batch 0.91 / 85% (80-89); ordered k-batch 0.90 (0.83-0.94) / 73% (53-88); balanced k-batch 0.83 (0.79-0.86) / 71% (63-76). Sensitivity at 85% specificity. **(paper)**
- **Confounder-only classifiers**: under k-fold, age gives AUC 0.71, batch 0.72, processing date 0.69, institution 0.87 (sens 74% at 85% spec). Under matched CV all collapse to ~0.50 (institution under balanced k-batch 0.51, CI 0.28-0.74). **(paper)**

## 2. Problem it solves

Retrospective case-control cfDNA studies mix cases and controls from different institutions/batches/ages; random CV can reward learning those. **(paper)**

## 3. Method

Aligned with BWA-MEM, fragment counts per protein-coding gene normalized for length, mappability, depth and GC (LOESS); outlier clipping at the 99th percentile, standardization; optional PCA/SVD; LR or SVM with random-search hyperparameters inside each training fold; selected model: SVM without dimensionality reduction. Tumor fraction via IchorCNA (50 kb bins; stated detection limit 0.8%). scikit-learn. **(paper)**

## 4. Data

- 546 CRC (stage I 172, II 266, III 98, IV 6, unknown 4) and 271 controls; samples from institutions and commercial biobanks in the US, Germany and Scotland; EDTA plasma at -80 C; median age 71 (CRC) vs 60 (controls); 48% vs 67% female. **(paper)** Note the age and sex imbalance between arms.
- Data availability: "Underlying raw sequencing data are not available due to privacy protection laws" **(paper)**: not open, no accession. Code: none stated in text I read.

## 5. Evaluation and results

See above. Over 99% of controls had TF below 0.8%; TF alone gave AUC 0.67 in the intended-use age range (50-84), below the ML model under all CV schemes; the model detected cases above chance even in the lowest TF bin. Per-stage sensitivity only in a figure (not read); text says similar sensitivity across stages I-III and stage IV (n=6) classified correctly. Balanced k-batch trained on fewer samples (mean 263.6 per fold vs 653.6), so part of its drop may be sample size, not only confounding. **(paper numbers; last inference my take)**

## 6. Critical analysis

- Limitations (paper): retrospective with possible custody/labeling errors; some controls showed CNVs (unfollowed); 0.8% TF detection limit; CV does not control all confounders at once, so an independent test set is still needed.
- Weaknesses I see (my take): no truly independent held-out cohort; institution is partly collinear with case/control status so balanced CV leaves few samples; only 6 stage IV; reported AUC CIs under CV folds are not true generalization intervals; controls are younger than cases.
- What would change my mind: a locked-model prospective or external-site test matching the balanced-CV 0.83 rather than 0.92.

## 7. Relevance to my research

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).
- **E1**: directly informs the validation design: report random CV and batch/institution-held-out CV side by side, and run confounder-only classifiers (age, batch, institution) as negative controls (they should be ~0.50 under matched CV).
- **E4**: the 0.92 to 0.83 gap is an empirical prior for expected cross-center degradation (single dataset, one modality).
- **E0**: suggests mixture/spike-in designs to separate TF from confounders (my take; the paper did not do mixtures).
- **E2/E3**: confounder-only baselines are a check that fused or interpretable features are not just batch proxies.
- Nothing for FW2, FW3.

## 8. Related work

[DELFI](delfi-cfdna-fragmentation.md) (random-CV style, institution mix unverified); [review](ai-ml-cfdna-diagnostics-review.md) discusses confounding and leakage; [Nat Med 2025](multidimensional-cfdna-fragmentomics-natmed-2025.md).

## Resources

- https://doi.org/10.1186/s12885-019-6003-8
- https://pmc.ncbi.nlm.nih.gov/articles/PMC6708173/

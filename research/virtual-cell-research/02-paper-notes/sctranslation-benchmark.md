# scTranslation: a comprehensive benchmark for single-cell multi-omics modality translation

> Cheng J., Zhou J., Xia J., Li C., Lei Z., Yu C., Li S. Z. *scTranslation: A Comprehensive Benchmark for Single-Cell Multi-Omics Modality Translation*. KDD '26 (Jeju, Aug 2026); arXiv 2606.03906 (2026-06-02, cs.AI). DOI 10.1145/3770855.3817464 · Code: github.com/Bunnybeibei/scTranslation (listed as "anonymously released")

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read from the arXiv PDF (13 pages): full main text and main result tables (Tables 2–3). The few result tables I only partially viewed are noted; the Feature selection/quality/few-shot results are stated only in prose (no numbers in the text).**

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (main text and main tables; no supplement)
- **Read on**: 2026-11-30

## Research summary

- **Context**: models translate between modalities (RNA, ATAC, protein) to impute missing measurements and augment legacy data. **(paper)**
- **Gap**: no systematic comparison across datasets, metrics and influencing factors. **(paper)**
- **Approach**: six methods (BABEL, scPair, JAMIE, scButterfly, multiDGD, scDiffusion-X) on eight datasets, three metric families (clustering, regression, distribution), three robustness factors (HVG count, feature sparsity, few-shot), stratified 5-fold CV. **(paper)**
- **Results**: no universally optimal model; metric families disagree and rankings are dataset-dependent. VAE-family methods (scButterfly, JAMIE) are more balanced; AE methods (BABEL, scPair) reach high PCC while having bad MSE or distribution scores. **(paper)**
- **Implications**: report all three metric families; single metrics (PCC, MSE) mislead. **(paper)**

## 1. TL;DR

- **What**: a benchmark for bidirectional RNA↔ATAC and RNA↔protein translation.
- **Why it matters for the virtual cell**: clinical and legacy data are often RNA-only, so predicting the missing modality is the entry point for multi-omic context.
- **Main claim**: "no universally optimal model"; performance is sensitive to feature-selection scale, sparsity and low-data regimes. **(paper)**

## 2. Problem it solves

Prior translation papers use different datasets and a single favorite metric. The authors define three metric families: clustering consistency (does the translated matrix keep cell-type structure), regression accuracy (per-feature values), distribution preservation (global and local similarity to real data). **(paper)**

## 3. Method

- Models: AE-based (BABEL, scPair with adversarial modality-invariance), VAE-based (JAMIE, scButterfly), distribution-based (multiDGD with GMM latent, scDiffusion-X latent diffusion). Original hyperparameters kept. multiDGD and scDiffusion-X were not designed for RNA→protein and were run with Gaussian assumptions there. **(paper)**
- Preprocessing: top 3,000 HVGs for RNA, ATAC peaks in under 0.5% of cells removed, all protein channels kept. 5-fold stratified CV, mean±std reported. One A100 80 GB. **(paper)**
- Metrics: NMI, ARI, AMI, HOM (clustering of translated data vs real labels); PCC, MSE (regression); MMD and LISI (distribution; LISI used as iLISI/cLISI-style mixing of predicted and real). **(paper)**

## 4. Data

Eight datasets: GSE126074 adult cortex SNARE-seq (10,309 cells), GSE126074 P0 cortex (5,081), sci-CAR HEK293T (4,825), human fetal Brain 10x Multiome (8,981), scCAT-seq human embryo CL (549 cells), PBMC 10x Multiome (9,631), CITE-seq BMMC (90,261 cells, 134 proteins), CITE-seq PBMC (10,849 cells, 14 proteins). Described as meeting "6M" criteria (techniques, species, organs, omics, scales, stages). **(paper)** For [datasets](../03-data/datasets.md).

## 5. Evaluation and results

- ATAC→RNA: scButterfly top on NMI/ARI/AMI/HOM for Brain and AdBrainCortex, lowest MSE (Brain 0.0510, AdBrainCortex 0.0113, P0 0.0075); JAMIE leads clustering and MMD on PBMC. BABEL and scPair give high PCC (Table 3, ATAC→RNA Brain: BABEL 93.04, scPair 93.69 vs scButterfly 71.71) but extreme MSE (BABEL 11.32, scPair 26.39 on Brain; 646–1091 on CL), so correlation does not imply amplitude or distribution accuracy. **(paper)**
- Protein→RNA: MSE spans near zero to the 10^6 scale; scPair has PCC near 95 on both CITE sets with very large MSE (10^6 level on C_BMMC), described as "trend agreement but severe scale mismatch". scButterfly collapses on RNA→protein distribution metrics (LISI near 0). JAMIE best balanced on RNA→protein. **(paper)**
- Within RNA→ATAC, some models are very unstable: multiDGD on Brain has NMI 3.64, scPair has std of about 21 NMI points on Brain; several models have LISI 0.00 on many datasets. **(paper)**
- Feature selection: clustering metrics rise then fall with HVG count (500–4,000); best near 3,000. Feature quality (20–80% masking): clustering and regression fall, but distribution metrics improve at high dropout because models regress to the global mean. Few-shot (train one fold, test four): most models degrade modestly; scDiffusion-X improves, attributed by the authors to implicit augmentation (untested). **(paper)**
- Baselines: only the six translation models; there is no cell-type-mean, PCA-regression or linear baseline.

## 6. Critical analysis

- Limitations (paper): the conclusion states only "no universally optimal model" and sensitivity to factors; no explicit limitations section.
- Weaknesses I see (my take): (a) no trivial baseline. The authors themselves observe that models at high dropout drift toward global averages and score better on distribution metrics, which shows mean-like predictions game MMD, and a cell-type-mean predictor would probably also score on NMI/ARI/HOM of the translated matrix (unverified). (b) Clustering metrics on translated data measure whether cell-type structure is recoverable from the prediction, which an upstream label-aware model or the type mean can supply without per-cell information. (c) CV is stratified within a dataset (cells from the same donors are in train and test), so there is no donor- or batch-held-out test. (d) MSE is scale-dependent and non-comparable across methods whose outputs live on different scales (values from 0.0000 to 10^6 in the tables), so some MSE columns are uninformative. (e) Several results (scPair std, multiDGD NMI 3.64 on Brain) look like training failures rather than method properties; no seeds/failure analysis.
- What would change my mind: a type-mean baseline scoring well below the best methods on per-cell regression and on within-type correlation across donors.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): E3.2/E3.3/E3.4 (RNA↔ATAC) need an evaluation that cannot be satisfied by cell-type means.
- Hypotheses worth testing:
  - **H1 (E3.4)**: on the PBMC 10x Multiome set, predicted RNA→ATAC from the best scTranslation method does not beat the cell-type-mean accessibility profile on within-cell-type per-cell correlation. Null: it beats it by more than 0.05 PCC.
  - **H2 (donor holdout)**: on CITE-seq BMMC (12 donors), donor-held-out PCC is more than 0.1 lower than stratified-CV PCC for the best model. Null: within 0.02.
  - **H3 (metric gaming)**: replacing predictions with the global mean profile gives MMD and LISI at least as good as the best model at 80% masking. If true, report mean-baseline-normalized distribution scores.

## 8. Related work

[scTranslator](./sctranslator.md), [scLinguist](./sclinguist.md), [SCMBench](./scmbench.md), [multitask benchmarking](./multitask-multimodal-benchmark.md).

## Resources

- https://arxiv.org/abs/2606.03906 · https://github.com/Bunnybeibei/scTranslation

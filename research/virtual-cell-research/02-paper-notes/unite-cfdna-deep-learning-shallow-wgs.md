# UNITE: tumor-naive cfDNA cancer detection from 0.1x shallow WGS

> Wang H, Mennea PD, McAndrew G, Sonmezler O, Shcherbo DS, Ditter E-J, Jensen SO, Buma AIG, Smith CG, Cheng Z, Harris C, Cutts RJ, Hrebien S, Crosbie PAJ, Corrie PG, van den Heuvel MM, Roshan A, McCaughan F, Rintoul RC, Markowetz F, Kaplan T, Cooper WN, Zhao H, Rosenfeld N. *A scalable deep-learning framework for cancer detection using cell-free DNA shallow whole-genome sequencing*. Science Advances 12(28):eady9432 (10 July 2026). DOI [10.1126/sciadv.ady9432](https://doi.org/10.1126/sciadv.ady9432) · [CRUK record](https://www.cruk.cam.ac.uk/publications/a-scalable-deeplearning-framework-for-cancer-detection-using-cellfree-dna-shallow-wholegenome-sequencing/) · Code: not found

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: not a virtual-cell paper; feeds the diagnostic proposal ([multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md)).
- **Status**: skimmed (ABSTRACT-LEVEL ONLY: the Science Advances full text returned HTTP 403; I read the CRUK bibliographic record, a Queen Mary press release, and a Chinese-language secondary summary. Methods, architecture, data and code statements were not read)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: a tumor-naive framework on "genomic bin x fragment length" matrices from 0.1x sWGS, combining fragment length, length variation across the genome, end sequences and copy-number features; two models, UNITE-XGB (XGBoost) and UNITE-CNN (convolutional). **(paper abstract; press release)**
- **Why it matters**: a CNN on a fragment-length matrix is a minimal "learned encoder" baseline against hand-built features, at very low cost. **(my take)**
- **Main claim**: stage I-II sensitivity 31% (XGB) and 21% (CNN) at 95% specificity. **(paper abstract)**

## 2. Problem it solves

Cancer detection without prior knowledge of the tumor (screening rather than monitoring), at low cost. **(press release)**

## 3. Method

Abstract-level only: bin-fragment-length matrices at 0.1x; XGB vs CNN compared across feature sets and stages. CNN layers, binning and training details not read. **(paper abstract)**

## 4. Data

- 2,063 plasma samples: 631 controls, 1,432 cases, 26 cancer types, 0.1x sWGS. **(paper abstract)**
- A secondary (Chinese-language, unverified) summary says public sWGS came from EGA and FinaleDB plus newly sequenced LUCID and OV04 samples. **(secondary, unverified)**
- Press release says it was also tested on a separate set of clinical samples not seen in training; the exact test-set size and whether it is a different center/cohort were not read. The same secondary summary says XGB did better on the unseen test set and CNN better on the full CV set (unverified).
- Data availability and code availability: NOT VERIFIED. Funding: mainly Cancer Research UK, plus Barts Charity and NIHR. **(press release)**

## 5. Evaluation and results

- Press release: at 95% specificity the best version detected 47% of all cancers, 31% of stage I-II, 60% of stage III, 59% of stage IV; it outperformed two established cfDNA models (not named in what I read). **(press release)**
- Abstract: stage I-II 31% (XGB) and 21% (CNN). **(paper abstract)**
- No per-cancer-type breakdown or AUC read.

## 6. Critical analysis

- Limitations (press release): proof of concept; misses many early-stage cancers; did not test tracking over time; not ready for clinical use. Planned: add methylation (also possibly for TOO) and dried blood spots.
- Weaknesses I see (my take): 26 cancer types over 1,432 cases means small per-type n; case and control sources likely differ across cohorts (public sources), a batch confound I could not check; the CNN underperforming XGB on stage I-II (21% vs 31%) is a useful warning that deep encoders do not automatically win at this sample size.
- What would change my mind: seeing the test-set design (center-held-out?) and per-type sensitivity.

## 7. Relevance to the multimodal diagnostic proposal

See the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1 (single-modality benchmark/holdout)**: gives a target number (31% stage I-II at 95% specificity, 0.1x) for a fragmentomics-only model.
- **FW2 (sequence encoder)**: CNN < XGB on stage I-II supports requiring a strong GBM baseline for any learned encoder.
- **E2 (fusion)**: its own next step is adding methylation, which is the proposal's fusion question.
- **E4**: multi-source 26-type data is the kind of cohort for transfer tests, pending data access.

## 8. Related work

[SPOT-MAS](spot-mas-multimodal-cfdna.md), [Fate-AI](fate-ai-knowledge-informed-cfdna.md), [ACID](acid-cfdna-language-model.md), DELFI.

## Resources

- https://www.cruk.cam.ac.uk/publications/a-scalable-deeplearning-framework-for-cancer-detection-using-cellfree-dna-shallow-wholegenome-sequencing/
- https://www.qmul.ac.uk/news/latest-news/2026/medicine-and-dentistry/fmd/ai-combines-multiple-dna-clues-to-improve-cancer-detection-from-blood.html
- https://doi.org/10.1126/sciadv.ady9432 (403 for me)

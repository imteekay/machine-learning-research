# ACID: an autoregressive language model on raw cfDNA reads

> Shen H, Liu J, Chen K, Li X. *Language model enables end-to-end accurate detection of cancer from cell-free DNA*. Briefings in Bioinformatics 25(2):bbae053 (2024). DOI [10.1093/bib/bbae053](https://doi.org/10.1093/bib/bbae053) · PMC [PMC10883418](https://pmc.ncbi.nlm.nih.gov/articles/PMC10883418) · PMID 38385880 · Code: https://github.com/deeplearningplus/ACID · Preprint: medRxiv 10.1101/2023.08.08.23293813 (title differs: "A deep learning approach for cancer diagnosis exclusively from raw sequencing fragments of bisulfite-treated plasma cell-free DNA"). Related follow-up: Molecular Oncology 2024, transformer plus multiple-instance learning (PMC11547222; blocked by reCAPTCHA, not read).

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: not a virtual-cell paper; feeds the diagnostic proposal ([multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md)).
- **Status**: read (full text via a summarizer; supplementary Table 1 not accessed; repo README read, not run)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: ACID, a transformer decoder (GPT/OPT-style) trained autoregressively on "sentences" of concatenated raw cfDNA reads plus an instruction prompt and a diagnostic label. **(paper)**
- **Why it matters**: the only sequence-encoder precedent that skips hand-crafted fragmentomics, relevant to a learned sequence encoder baseline. **(my take)**
- **Main claim**: WGS cancer-vs-control AUROC 0.924 vs 0.853 for the best benchmark; Cristiano dataset 0.939-0.945 vs DELFI 0.890. **(paper)** But validation is an internal 50/50 split.

## 2. Problem it solves

End-to-end cancer detection from raw reads without feature engineering (size profile, end coordinates, CNA). **(paper)**

## 3. Method

- Decoder-only transformer; variants ACID-base and ACID-large (parameter counts only in Supp. Table 1, not read). 49,152-token dictionary; reads concatenated after alphabetical sorting; prompt "Annotate the following sequence"; label appended. **(paper)**
- 30 epochs, lr 5e-5, batch 16, AdamW, weight decay 0.01, cosine schedule; PyTorch 1.13.1; 8x A100 40 GB. **(paper)**
- Training data points: 1,390,072 (1,007,866 WGS; 382,206 targeted bisulfite). **(paper)**
- Concatenating 100 or 200 reads gave comparable performance; performance plateaus around 20,000 reads per sample; 10,000 reads gives 82.5% accuracy (cancer) and 98.4% (HCC). **(paper)**

## 4. Data

- Reported 2,094 plasma samples, 50/50 train/test within each dataset (no donor-barcode overlap). Methods list sizes summing to ~4,617, and cohort sizes differ between Methods and Results (CRC-TBS 622 vs 1,822; HCC-TBS 1,140 vs 2,130; HCC-WGS 74+55 vs 63). The Methods say no extra QC was applied. **(paper, inconsistent)**
- CUHK WGS (Results): HCC 20, CRC 3, lung 6, NPC 6, HNSC 4, HBV 7, controls 17 (63 total). Cristiano WGS: 231 cancer (bile duct 25, breast 54, CRC 27, duodenal 1, gastric 27, lung 35, ovarian 28, pancreatic 34) + 246 healthy. **(paper)**
- Bisulfite: CUHK-WGBS n=31; CRC-TBS n=622; HCC-TBS n=1,140 (Results). **(paper)**
- Public accessions: EGA EGAS00001003409; SRA PRJNA574555 (CRC), PRJNA360288 (HCC). All data are public re-use; no new cohort. **(paper)**
- Code: repo public (18 commits, 4 stars, 6 forks at time of reading), README with tokenization and training steps, no LICENSE file seen, no pretrained weights (random-init script; prediction example references an unlisted local `opt-seq-125m`). **(code)**

## 5. Evaluation and results

- WGS cancer vs control (Table 1): ACID-large accuracy 0.889, sensitivity 0.872, specificity 0.917; best benchmark (MDS) accuracy 0.794, sensitivity 0.692, specificity 0.958. AUROC 0.924 vs 0.853 (the paper does not say which ACID variant). The test set is tiny (about half of 63 samples). **(paper)**
- HCC WGS: sensitivity 0.950 at specificity 1.000; AUROC 0.981 vs 0.917. **(paper)**
- Cristiano: AUROC 0.939 (base), 0.945 (large) vs DELFI 0.890, NMF 0.690, MDS 0.659. By stage (base/large): I 0.951/0.950, II 0.931/0.940, III 0.993/0.996, IV 0.973/0.991. Sensitivity at fixed specificity by stage not reported there. **(paper)**
- Bisulfite: CRC-TBS AUROC 0.996 (vs 0.896 original), HCC-TBS 0.999 (vs 0.944); one citation for the latter looks wrong. **(paper)**
- Runtime: ~7 min CPU / 1 min GPU vs DELFI ~83 min. **(paper)**

## 6. Critical analysis

- Limitations (paper): does not use known cfDNA features; quadratic attention cost; small data and model; subgroups tiny (CRC n=3, duodenal n=1); internal split rather than an external cohort; no QC.
- Weaknesses I see (my take): a single random 50/50 split with samples from public studies where cases and controls were often processed in different batches risks learning batch/lab signature, and raw reads are exactly where such signal lives; AUROC 0.99+ on bisulfite sets is suspicious without a cohort holdout; no age/sex control; the comparison to DELFI used the same split; weights absent and README unverified by running.
- What would change my mind: leave-one-study-out evaluation with ACID retaining AUROC >0.85, plus a batch-only control (predict dataset of origin from reads).

## 7. Relevance to the multimodal diagnostic proposal

See the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **FW2 (sequence encoder)**: direct precedent and baseline; also the cautionary tale: any read-level encoder must be tested with cohort holdout and read-count scaling (10k-20k reads plateau).
- **E1**: its random 50/50 split vs held-out cohort is exactly the contrast E1 should quantify using the same public data (EGAS00001003409, PRJNA574555, PRJNA360288).
- **E3 (interpretability)**: no attribution analysis read; raw-read models need a batch-leakage probe before any biological interpretation.
- **E4**: cross-dataset transfer was not tested; open question.
- **E2**: unimodal; could be one branch of a fusion model.

## 8. Related work

[SPOT-MAS](spot-mas-multimodal-cfdna.md), [UNITE](unite-cfdna-deep-learning-shallow-wgs.md), [Fate-AI](fate-ai-knowledge-informed-cfdna.md), DELFI (Cristiano et al.), DNABERT-style genomic language models.

## Resources

- https://pmc.ncbi.nlm.nih.gov/articles/PMC10883418
- https://github.com/deeplearningplus/ACID
- https://www.medrxiv.org/content/10.1101/2023.08.08.23293813.full.pdf

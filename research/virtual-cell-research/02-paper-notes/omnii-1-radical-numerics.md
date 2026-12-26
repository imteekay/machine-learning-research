# Omnii-1 (Radical Numerics): multimodal genome language model, vendor research preview

> Radical Numerics. *Introducing Omnii-1* (blog, 2026-10-20) https://www.radicalnumerics.ai/blog/omnii-1 · sub-posts /blog/omnii-genome, /blog/omnii-diagnostics (read); /omnii-genetics, -phage, -defense-api, -rare-earth, -antibody, -cancer-vaccines (not opened) · /tech (read) · Not a paper: no DOI, no preprint, no peer review · Code/weights: none

Conventions: **(paper)** = stated in the post; **(code)** = read from the repo; **(my take)** = my own inference.

- **Roadmap phase(s)**: see the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md)
- **Status**: skimmed (main post, /blog/omnii-genome, /blog/omnii-diagnostics, /tech via a text extraction tool; figures not seen)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: A "multimodal genome language model" pretrained natively on 28 modalities (DNA, RNA, protein, chromatin accessibility, TF binding, histone marks, methylation, splicing, expression, conditioned on cell type/tissue) with "trillions of tokens"; access by waitlist. **(paper)**
- **Why it matters**: If real, it is the single-model version of FW2 + FW3 (sequence plus multiomic tracks), and the Diagnostics post is a direct cfDNA use case. **(my take)**
- **Main claim**: SOTA on regulatory-track and variant-effect benchmarks; cfDNA diagnostics gains at 98% specificity; transfer to modalities absent in pretraining (5hmC). Evidence: blog text and figures; no paper. **(paper)**

## Exactly what is claimed (main post)

- Genome: SOTA vs AlphaGenome and Borzoi (no numbers on the main page); single-CpG methylation Pearson r 0.879.
- Phage: top-2 host recommendation contains an active phage for 92.1% of eligible held-out E. coli strains; designed phages given to one patient under compassionate use, no outcome reported.
- Genetics: functional variant in top 4 for 90% of about 1,800 credible sets; candidates for 4 of 5 unsolved myopathy cases and all 153 Parkinson GWAS signals.
- Diagnostics: 5hmC prediction Pearson 0.854 (vs -0.057 for WGS coverage), 250 QTLs, 32 patients; improved early-stage sensitivity at 98% specificity.
- Defense, rare earths (Spearman 0.340 vs ESM-C 6B 0.318, with LLNL), antibody (327 designs, Spearman 0.359/0.273), cancer vaccine (AUROC 0.750 vs BigMHC-IM 0.558). **(paper)**

## 3. Method

Not disclosed. /tech says only "shared representation space", "multi-scale architecture" for local and long-range (context "up to millions of base pairs"), "proprietary advances", a four-stage Align/Represent/Learn/Apply pipeline. Pretraining, mid-training and post-training stages; no parameter count, tokenizer, compute or layer design. **(paper)**

## 4. Data

- Pretraining sources and volume: not disclosed ("trillions of tokens"). **(paper)**
- Diagnostics: ClearNote Health cell-free WGS and 5hmC; 851 cancer patients, eight tissues (unnamed), stages I-IV; number of non-cancer controls not stated; 32 held-out patients for 5hmC reconstruction. Genotype imputation GLIMPSE2, tumor fraction ichorCNA. **(paper)**
- Genome post benchmarks: eQTL panel 21,948 variant-gene-tissue triples; sQTL 14,458 rows; caQTL African 26,042 / European 31,621 variants; K562 CRISPRi enhancer-gene 10,353 pairs. **(paper)**

## 5. Evaluation and results

- Genome post (the most detailed): eQTL AUROC Omnii-1 0.810 vs Borzoi 0.705 and AlphaGenome 0.713 zero-shot / 0.799 with supervised RF; sQTL 0.814 vs Pangolin 0.721, Borzoi 0.693; caQTL AUROC African 0.898 vs Borzoi 0.794, European 0.802 vs 0.710; distal enhancer-gene AUPRC 0.491 vs 0.439. The post states "all numbers are point estimates"; no CIs, no seeds, no significance tests. AlphaGenome numbers are copied from its paper because the authors say they cannot run it as a commercial entity. It is unclear whether Omnii-1 was zero-shot or task post-trained per benchmark. **(paper)**
- Diagnostics: sensitivity at 98% specificity, averaged one-vs-rest AUC over eight tissues, vs 5hmC alone and 5hmC + WGS, with regularized logistic regression; sensitivity/AUC numbers appear only in figures I did not see. No CIs or tests. Train/test scheme for the classifier, overlap of the 32 patients with the classifier cohort, and sample size of the low-tumor-fraction subgroup not stated. The "7,300 detections / 1,700 deaths averted per 1-point sensitivity" figure is an explicit illustrative extrapolation over about 110M US adults. **(paper)**
- Stated caveats: prospective screening needed; experimental validation of binders still to be done; defense edge deployment "additional work". **(paper)**

## 6. Critical analysis

- Missing (my take): architecture, size, data, weights, code, license, model card, safety/access policy for pathogen applications; any peer review or independent replication; uncertainty quantification; the definition of "most advanced"; leakage analysis (pretraining on genome tracks could overlap evaluation loci, chromosomes held out only for sQTL).
- Weaknesses: vendor-only evidence, point estimates, baselines partly from papers rather than rerun, comparison mixing zero-shot and supervised settings, and Diagnostics trained on one vendor's (ClearNote) dataset with no external cohort. A gain over "5hmC + WGS" with a regularized logistic regression is not a gain over stronger fragmentomic baselines.
- What would change my mind: a technical report with CIs, per-cancer/stage numbers, released weights or a reproducible API, and a held-out-center cfDNA result.

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **FW2 and FW3**: the claim that sequence + multiomic pretraining helps cfDNA is a hypothesis to test with open models (e.g., Borzoi-type or HyenaDNA features), not something to rely on.
- **E1/E4**: the Diagnostics claims have no cohort holdout; do not use as a benchmark target.
- **E2**: per-modality tokens in one shared model is a fusion design reference; undocumented.
- E0, E3: little. **(my take)**

## 8. Related work

AlphaGenome, Borzoi, Pangolin, ChromBPNet, ENCODE-rE2G; [cfDNA MIL](cfdna-mil-dna-foundation-embeddings.md); [Exai-1](exai-1-cfrna-language-model.md).

## Resources

- https://www.radicalnumerics.ai/blog/omnii-1 · https://www.radicalnumerics.ai/blog/omnii-genome · https://www.radicalnumerics.ai/blog/omnii-diagnostics · https://www.radicalnumerics.ai/tech
- Could not verify: genetics, phage, defense, rare-earth, antibody and cancer-vaccine sub-posts (not opened), figure values, any external critique.

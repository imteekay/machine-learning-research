# Botanic-1 causal-variant benchmark: zero-shot ranking of experimentally validated causal SNPs

> Living Models. *Causal variants* page of the Botanic-1 report. [Page](https://living-models-botanic1-report.static.hf.space/causal-variants.html) · linked from [genomic-language-benchmarking-livingmodels](./genomic-language-benchmarking-livingmodels.md). Dataset "to be released at PAG" (per the post).

Conventions: **(paper)** = stated on the page; **(code)** = read from the repo; **(my take)** = my own inference. Read the HTML page; the recall values live in JS-rendered charts and were **not** seen, so no results are recorded here.

- **Roadmap phase(s)**: [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: skimmed (design and caveats only)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: a zero-shot benchmark where each task asks a gLM to rank one documented causal SNP among population SNPs in a 100 kbp locus.
- **Why it matters**: ground truth is experimental (not allele frequency or variant class), which avoids the proxy-label problem the post warns about.
- **Main claim (paper)**: Botanic1-XL's lead over every non-Botanic model has a paired-difference CI that excludes zero at both endpoints.

## 2. Problem it solves

Variant-effect benchmarks usually inherit labels from tools or conservation. Here the positives are experimentally validated causal mutations.

## 3. Method

(paper) 545 loci across 14 species. Variant centred in the window; each gLM scored at min(4,096 bp, trained context); PlantCaduceus-l32 and GPN fixed at 512 bp. Score = log-likelihood ratio (LLR). Assumption: the causal SNP should rank among the least likely candidates.

## 4. Data

545 studies / 14 species (paper). 20 example studies shown; full set, candidate variants and curation audit "to be published later". Not yet in [datasets](../03-data/datasets.md) because it is unreleased.

## 5. Evaluation and results

- **Metric (paper)**: tie-aware recall at top 0.1% (about 6 SNPs) and top 1% (about 60 SNPs), R(0.001), R(0.01), with bootstrap 95% CIs and paired differences vs Botanic1-XL.
- **Baselines (paper)**: shuffled random ranking; Ensembl VEP (540 studies); PhyloP and PhastCons (471 of 545, need MSA + PlantRegMap coverage).
- **Findings in text (paper)**: VEP flags a median 10.4% of SNVs "high impact", so a top-1% shortlist is not achievable; PhyloP ties a median of 39 top variants in 89 studies; recall rises with context to 4,096 bp then plateaus.
- **Splits**: none; all models scored on the same studies.

## 6. Critical analysis

- Limitations (paper): SNPs only, 100 kbp search window; unlabelled functional variants could outrank the causal one (authors say this affects absolute, not relative, scores); only 20 studies public.
- Weaknesses I see (my take): benchmark authored by the model's authors and unreleased, so unverifiable today; "tie-aware" handling matters a lot when VEP/PhyloP give coarse ties, so how ties are credited decides the baseline comparison; fixed 512 bp for two models vs 4,096 bp for others mixes context length with model quality (the page does provide a context sweep).
- What would change my mind: released candidate sets and an independent re-run showing the same ranking.

## 7. Relevance to my research

- Good template for a **rank-the-causal-one** metric (recall@top-k%) that is robust to class imbalance, in contrast with AUROC over all variants.
- Hypothesis worth testing: recall@top-k% for a conservation-only baseline (PhyloP) vs a gLM on a human causal-variant set, with ties broken randomly vs credited fractionally.

## 8. Related work

[Borzoi](./borzoi.md) and [AlphaGenome](./alphagenome.md) variant-effect scoring; [plantcad2](./plantcad2.md) zero-shot LLR conservation tasks.

## Resources

- [Page](https://living-models-botanic1-report.static.hf.space/causal-variants.html) · [Botanic-1 report Space](https://huggingface.co/spaces/living-models/botanic1-report)

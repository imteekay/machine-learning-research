# Borzoi: predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation

> Linder J., Srivastava D., Yuan H., Agarwal V., Kelley D.R. *Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation*. Nature Genetics 57(4):949-961 (2025). DOI: [10.1038/s41588-024-02053-6](https://doi.org/10.1038/s41588-024-02053-6) · Code: [calico/borzoi](https://github.com/calico/borzoi) (my take: repo name from memory, not verified in this read)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (PMC full text, first ~100k of ~204k characters; code not read)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: (paper) A convolution + self-attention + U-net network that maps 524 kb of DNA to RNA-seq coverage in 32 bp bins, alongside CAGE, DNase, ATAC and ChIP tracks.
- **Why it matters for the virtual cell**: (my take) It is the sequence-side backbone that Decima and scooby (this folder) fine-tune; the cis-regulatory half of a virtual cell needs a sequence-to-expression prior.
- **Main claim**: (paper) Training on RNA-seq coverage (not only CAGE) gives a unified model that scores eQTLs, polyadenylation QTLs and splicing QTLs better than Enformer.

## 2. Problem it solves

(paper) Enformer-style models predicted CAGE-level expression but did not capture RNA processing (splicing, polyadenylation). Borzoi predicts full RNA-seq coverage so one model covers transcription and RNA processing.

## 3. Method

- (paper) Adapted from Enformer: max pooling instead of attention pooling, one convolution per tower block, 8 attention blocks instead of 11, central-mask relative position embeddings. Attention at 128 bp, U-net upsampling to 32 bp output.
- (paper) Multi-task over human and mouse with species-specific heads. Loss: Poisson plus a multinomial shape term weighted 5x. Four replicate models ensembled. About 25 days per model on 2 GPUs.

## 4. Data

(paper) About 866 human and 278 mouse ENCODE RNA-seq tracks (Results and Methods differ slightly), 2-3 replicates for each of 49 GTEx tissues (recount3), plus Enformer-style CAGE, DNase, ATAC and ChIP tracks. All bulk.

## 5. Evaluation and results

- (paper) Held-out bin-level Pearson R 0.74 (single), 0.75 (ensemble); gene-level R 0.87; residual quantile-normalized gene-level R 0.58.
- (paper) eQTL sign AUROC mean 0.794 vs Enformer 0.747; effect-size Spearman 0.334 vs 0.227.
- (paper) gnomAD singleton vs common variants: Borzoi and CADD both about 0.55 AUROC, 0.57 combined.
- (paper) Baselines include Enformer, APARENT2, Saluki, Pangolin, CADD, distance-to-TSS.

## 6. Critical analysis

- Limitations (paper): tissue-specific splicing poorly captured (predicts average coverage shape); 3' and GC coverage biases cause false positives; Pangolin slightly better for distant sQTLs; about 40 GB GPU memory per 524 kb input.
- Weaknesses I see (my take): bulk tissues only, so no cell-type resolution; cis only, no trans or perturbation inputs; variant evaluation includes training loci (authors argue acceptable).
- What would change my mind: held-out-chromosome variant evaluation showing the gain over Enformer vanishes.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: (my take) It is the cis prior that could be combined with a cell-state model (see [decima](decima.md), [scooby](scooby.md), [alphagenome](alphagenome.md)).
- Hypotheses worth testing:
  1. Zero-shot Borzoi variant-effect scores on public fine-mapped GTEx/OneK1K eQTLs: falsified if effect-size Spearman does not exceed a distance-to-TSS baseline within held-out chromosomes.
  2. Borzoi tissue-delta predictions vs. Perturb-seq/CRISPRi knockdown of a TF binding site on K562 public data: falsified if sign agreement is at chance.
  3. Correlate Borzoi predicted promoter-variant deltas with MPRA public data (e.g. Agarwal 2025 lentiMPRA): falsified if Spearman below a simple k-mer ridge model.

## 8. Related work

Enformer (predecessor), Pangolin and Saluki (splicing, stability), [decima](decima.md), [scooby](scooby.md), [alphagenome](alphagenome.md), [chrombert](chrombert.md).

## Resources

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11985352/

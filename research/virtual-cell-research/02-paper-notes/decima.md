# Decima: cell-type and disease-specific gene expression from DNA sequence

> Lal A., Karollus A., Gunsalus L., Garfield D., Nair S., Tseng A.M., Gordon M.G., Blischak J., van de Geijn B., Bhangale T., Collier J.L., Diamant N., Biancalani T., Corrada Bravo H., Scalia G., Eraslan G. *Decoding sequence determinants of gene expression in diverse cellular and disease states*. bioRxiv v2 (2024). DOI: [10.1101/2024.10.09.617507](https://doi.org/10.1101/2024.10.09.617507) · Code: [Genentech/decima](https://github.com/Genentech/decima)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (bioRxiv v2 full text, first ~100k of ~195k characters; code not read)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: (paper) Borzoi-initialized model predicting a gene's expression in each of 8,856 pseudobulks (cell type x tissue x disease) from 524 kb of surrounding sequence.
- **Why it matters for the virtual cell**: (my take) A sequence-grounded readout of cell-state-specific expression, plus in silico design of cell-type-biased regulatory elements.
- **Main claim**: (paper) Training on over 22M cells yields cell-type- and disease-resolved variant-effect prediction that beats Borzoi on single-cell eQTLs.
- Note: (my take) a search result says a version appeared in Nature Methods 2026; I did not verify that, so the venue above is the preprint.

## 2. Problem it solves

(paper) Bulk sequence models cannot resolve cell types or disease states; non-coding variant interpretation needs cell-type resolution.

## 3. Method

(paper) Borzoi init; final layer replaced by global mean pooling plus linear head giving 8,856 log(CPM+1) outputs per gene. Input 524,288 bp with at least 163,840 bp upstream of the TSS and a binary gene-body mask. Poisson loss on total expression plus multinomial loss across pseudobulks. Four replicates averaged.

## 4. Data

(paper) Over 22M cells from scRNA/snRNA atlases (SCimilarity, human brain, skin, adult retina) aggregated into 8,856 pseudobulks over 18,457 genes: 201 cell types, 271 tissues, 82 diseases.

## 5. Evaluation and results

- (paper) Held-out 1,811 genes: mean Pearson across pseudobulks 0.80; across cell populations per gene 0.58; cell-type specificity AUROC 0.82.
- (paper) OneK1K sc-eQTL (984 high-confidence variants): beats Borzoi in 19 of 21 cell types; effect direction correct in 87% of cases where an effect is predicted.
- (paper) GWAS variants (837, 39 traits): AUPRC 0.23 vs 0.14 distance baseline.
- (paper) Disease vs healthy log fold change: mean Pearson 0.24 over 565 pairs (Crohn's fibroblasts 0.52).
- (paper) In silico designed elements are computational predictions, not experimentally validated.

## 6. Critical analysis

- Limitations (paper): batch effects may create spurious signals; continuous states collapsed into discrete pseudobulks; individuals pooled so no between-person variation; cis only; no transfer to unseen contexts. I did not read the rest of the limitations.
- Weaknesses I see (my take): disease-vs-healthy fold-change 0.24 shows the model largely learns cell identity; labels are cell-type-level, not perturbation responses.
- What would change my mind: wet-lab validation of designed cell-type-biased enhancers.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: (my take) Candidate cis-regulatory prior for context-dependent response in [virtual-cells-need-context](virtual-cells-need-context.md).
- Hypotheses worth testing:
  1. Does Decima's per-pseudobulk prediction for TF genes predict which genes respond to that TF's CRISPRi in Perturb-seq (public K562/RPE1)? Falsified if predicted motif-attribution targets are no more enriched among DE genes than a random-gene control.
  2. Use Decima predictions as extra gene features in a linear perturbation baseline: falsified if Pearson-delta on held-out perturbations does not improve over the baseline without them.
  3. Decima vs Borzoi on public sc-eQTL from a second cohort not in training: falsified if the 19/21 advantage disappears.

## 8. Related work

[borzoi](borzoi.md), [scooby](scooby.md), [alphagenome](alphagenome.md), [scimilarity](scimilarity.md).

## Resources

- Paper: https://www.biorxiv.org/content/10.1101/2024.10.09.617507v2.full
- Weights (per search results): Zenodo and Hugging Face Genentech/decima-model

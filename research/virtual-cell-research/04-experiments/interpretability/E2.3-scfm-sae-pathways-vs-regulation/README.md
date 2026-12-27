# E2.3: Does the model know biology, or just expression patterns?

- **Roadmap phase**: [Phase 2](../../../00-plan/roadmap.md#phase-2-single-cell-foundation-models) · Hypothesis ladder rung: 2
- **Status**: done (H1 rejected; H2 supported)
- **Started / finished**: 2026-11-30 / 2026-11-30
- **Builds on**: [E2.3a](../E2.3a-glyph-mini-sae-concept-discovery/) (SAE toolkit on synthetic data), [E2.2](../../foundation-models/E2.2-finetune-vs-lora/) (real Geneformer V1-10M, PBMC pool), [E0.5](../../perturbation-and-causality/E0.5-coexpression-vs-intervention/) and [E0.2](../../perturbation-and-causality/E0.2-tf-knockout-targets/) (CollecTRI edges, co-expression)

## Hypothesis (pre-registered, written before any run)

- **H1 (pathways)**: sparse-autoencoder (SAE) features trained on frozen Geneformer cell embeddings are enriched for MSigDB Hallmark gene sets (BH q < 0.05 for the unit's top 100 associated genes) in a larger fraction of units than PCA components of the same embedding, PCA components of the expression, and random directions in the embedding. *Null*: no more than these controls.
- **H2 (regulation)**: the same units do **not** recover CollecTRI TF → target edges better than plain co-expression (AUPRC). *Null (for H2)*: SAE-derived scores beat co-expression with a CI that excludes 0.
- **Stricter version of H1**: repeat H1 after removing the cell-type × assay means from both the unit activations and the expression (within-group association). Pathways that only mark a cell type do not count.

## Why it moves the research forward

It tests "Explain" early. If the backbone holds pathway knowledge but not regulatory logic, the Master's model has to take regulation as an explicit input (ATAC, GRN priors), which is exactly what Phase 3 and E4.1 assume. If the within-group test erases H1, the pathway "knowledge" is cell-type identity and an SAE on a foundation model is a relabelling of cell types.

## Knowledge tested

- *Domain*: Hallmark gene sets (interferon response, TNFα/NF-κB, OXPHOS, MYC, E2F...) vs regulatory edges; what CollecTRI (curated, pooled across cell types) can and cannot say; why PBMC pathway signals follow cell type.
- *Technical*: top-k SAE, dead units, gene-unit association by correlation, hypergeometric enrichment with FDR, residualisation, AUPRC with a prevalence baseline, a GENIE3-style tree baseline, bootstrap over targets.

## Design

- **Data**: the E2.2 PBMC pool (E1.2 Census pool; 12,000 train cells for the SAE, 6,000 held-out test cells from other donors for all associations). 4,895 panel genes with Geneformer tokens.
- **Model**: frozen Geneformer V1-10M, mean-pooled last hidden state (256-d), no fine-tuning.
- **Unit sets (same association and enrichment code for all)**:
  1. SAE on Geneformer embeddings (dictionary 512, top-k 8, 3 seeds)
  2. PCA of Geneformer embeddings (all 100 PCs)
  3. random directions in the embedding (512)
  4. PCA of log-normalised expression (100 PCs)
  5. SAE on expression PCA-50 (control: does Geneformer add anything over what an SAE can find in expression?)
- **Association**: Pearson correlation of each unit's activation with each gene's log-normalised expression across the 6,000 test cells. A unit's gene list = top 100 genes (both signs for signed units, i.e. PCA and random).
- **Enrichment**: hypergeometric test against the 50 Hallmark sets (Enrichr `MSigDB_Hallmark_2020`), background = panel genes, BH across the 50 sets per unit.
- **GRN**: gene-gene score = cosine similarity of the gene's association profile across units; co-expression = Pearson of expression (and within-group); GENIE3-style ExtraTrees importance restricted to TFs. Ground truth = CollecTRI edges among panel genes (OmniPath). AUPRC against the prevalence baseline, bootstrap over targets.
- **Scale-down**: one small checkpoint (10M parameters), cell-level embeddings rather than gene-token activations, PBMC only.

## Metric and success criterion (decided before running)

- H1 holds if SAE-on-Geneformer has a larger fraction of enriched units than all three controls (1.1× or more, CI over seeds and units not overlapping 0) *and* the advantage over PCA of the embedding survives in the within-group version.
- H2 is "supported" (null of the claim "SAE recovers regulation") if SAE AUPRC ≤ co-expression AUPRC.
- Report dead-unit fraction and prevalence so the AUPRC can be read against chance.

## Results

12,000 train cells for the SAE, 6,000 test cells for all associations, 4,895 genes (41% of Hallmark genes are in the panel), 3 SAE seeds. SAE reconstruction R² 0.84 (Geneformer) and 0.82 (expression PCA-50). 147 TFs (≥ 8 CollecTRI targets in the panel), 600 targets, edge prevalence 0.031. Numbers: `results/e23.json`, `results/e23.log`.

**Deviation from the pre-registration.** The first (quick) run showed the specified test is saturated: with the pre-registered procedure **random directions in the embedding are "enriched" in 99.6% of units**, and PCA in 87 to 93%. Any dense direction correlates most strongly with well-measured, highly expressed genes, and Hallmark sets are biased toward such genes. I therefore added a correction applied identically to every unit set (each gene's association is z-scored across units, `colz`) and report both versions. The criterion below uses the corrected version; the uncorrected one is shown for transparency.

Fraction of units with a Hallmark at BH q < 0.05 (in brackets: within-group = cell-type × assay means removed from unit and expression):

| Unit set | n units | uncorrected | uncorrected, within-group | corrected (colz) | corrected, within-group | distinct Hallmarks (corrected) |
|---|---|---|---|---|---|---|
| SAE on Geneformer (3 seeds) | ~449 alive of 512 | 0.73 | 0.40 | **0.19** | **0.17** | 19 |
| SAE on expression PCA-50 | ~510 | 0.64 | 0.44 | 0.18 | 0.17 | 24 |
| PCA of Geneformer embedding | 100 | 0.87 | 0.87 | 0.43 | 0.38 | 15 |
| PCA of expression | 100 | 0.93 | 0.92 | 0.47 | 0.50 | 14 |
| random directions in embedding | 512 | 1.00 | 0.99 | **0.81** | **0.80** | 25 |

95% CIs over units are about ±0.02 for the SAE rows and ±0.1 for PCA.

- **H1 rejected.** SAE-on-Geneformer has a *smaller* enriched fraction than PCA and than random directions in every version, and is indistinguishable from an SAE on plain expression (0.19 vs 0.18). Removing cell-type × assay means cuts the uncorrected SAE fraction from 0.73 to 0.40 but barely changes the corrected one (0.19 to 0.17).
- The fraction of enriched units is not a measure of "knowing biology": random directions score 0.8. Sparse SAE units are active on few cells, so their gene correlations are noisier and the test has less power. The SAE does cover about as many distinct Hallmarks (19 of 50) as dense directions.

**GRN recovery (AUPRC, prevalence 0.031; CI by bootstrap over targets):**

| Score | AUPRC |
|---|---|
| co-expression | **0.046** [0.038, 0.055] |
| co-expression, within-group | 0.043 [0.036, 0.052] |
| GENIE3-style trees | 0.039 [0.034, 0.045] |
| SAE-Geneformer profile cosine (3 seeds) | 0.038 to 0.039 [0.034, 0.045] |
| SAE-expression profile cosine | 0.038 to 0.039 |
| PCA of Geneformer / random directions / PCA of expression | 0.035 to 0.037 |
| within-group versions of all unit-based scores | 0.029 to 0.034 (at or near chance) |

- **H2 supported**: no unit-based score beats co-expression, and all sit only 0.004 to 0.015 above the prevalence of 0.031. Trees do not beat co-expression either. Within-group scores fall to about chance, so what little signal there is comes from cell-type structure.

Limits: one 10M-parameter checkpoint; cell-level embeddings (not gene-token activations); PBMC only; CollecTRI is pooled across cell types and noisy (E0.2); the association-based gene lists are correlations, not causal effects. The fix for saturation was chosen after seeing the first run.

## Conclusion

- **Verdict**: H1 rejected; H2 supported (SAE-derived scores do not recover TF → target edges better than co-expression).
- **What I learned**: (1) a Hallmark-enrichment test on association gene lists needs a random-direction control and a gene-bias correction: otherwise random directions look 99.6% "biological". (2) After correction, SAE features on Geneformer carry no more pathway enrichment than an SAE on expression, and less than dense directions, so I found no evidence that this checkpoint holds pathway knowledge beyond what is in the expression. (3) Regulatory edges are not recovered by any representation (all near prevalence) and co-expression is the best, matching E0.5. (4) This motivates explicit regulatory input (ATAC, GRN priors), as the roadmap assumed, but with a weaker premise than hoped: the backbone is not shown to know pathways either.
- **Progress signal met?** Yes: a clear statement of what this backbone does not (demonstrably) know.
- **Next step**: gene-token activations (rather than cell embeddings) and a larger checkpoint; replace correlation gene lists with attribution (decoder-direction gene effects); pathway scores tested for *held-out* predictive value (E2.1-style) rather than enrichment counts.

## Learnings ledger

- *Biology*: top genes correlated with any direction in PBMC are dominated by well-measured, highly expressed genes, and Hallmark sets are enriched for those genes, so naive enrichment is nearly always significant. *New*.
- *Biology*: CollecTRI edges are recovered only slightly above prevalence by any expression-derived score (0.046 vs 0.031) and not at all after removing cell-type and assay structure. *Confirms E0.5 and E0.2*.
- *ML*: SAE on a 10M Geneformer embedding is no more "pathway-aligned" than an SAE on expression PCA (0.19 vs 0.18). *New*.
- *ML*: sparse units lose enrichment power (few active cells); report the enriched fraction together with a random-direction control and the number of distinct sets. *New*.
- *ML*: 12% of the 512 SAE units are dead at k = 8 (about 449 alive), expected for a 10M-parameter embedding of 256 dimensions. *New*.

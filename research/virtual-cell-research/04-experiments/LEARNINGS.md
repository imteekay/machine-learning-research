# Learnings ledger

Biology and ML lessons from every experiment, grouped by domain. Each experiment README has its own "Learnings ledger" section; copy its bullets here and tag each one *new*, *confirms Ex.y* or *contradicts Ex.y*.

## Biology

### Assay physics and count statistics
- Droplet (UMI) zeros are explained by depth plus NB overdispersion, with no excess dropout. ZINB gains < 0.13% of the LL. (E0.1, *new*)
- Most overdispersion of HVGs is cell-state heterogeneity: marginal θ ≈ 0.1, but θ ≈ 1 given the latent. (E0.1, *new*)
- Deeper chemistry (v3) makes overdispersion visible. At v2 depth most genes have 0/1 counts and every count model looks alike. (E0.1, *new*)

### Human genetics in RNA and privacy
- Donor identity is spread across hundreds of genes (sex, HLA, ribosomal, mitochondrial, known eQTLs). The 67 pre-registered sensitive genes alone link 28% of donors, and removing them cuts linkage only 6%. (E1.3, *new*)
- Some linkage is technical (handling and stress genes), so the figure is an upper bound on genetic identifiability. (E1.3, *new*)

### Cross-species biology
- Parenchymal and epithelial cell types (hepatocyte, acinar, goblet, endothelium) transfer from mouse to human, while immune cells barely transfer under any method. (E2.4, *new*)
- Species, atlas and assay shift cost about two thirds of the within-species F1 (0.85 → 0.28). (E2.4, *new*)
- Genes with no 1:1 ortholog still carry cell identity (18× chance with no ortholog genes at all), so protein sequence carries some conserved function. (E2.4, *new*)

### Gene regulation and perturbation
- A Cas9 knockout destroys the protein, not the mRNA, so the knocked-out gene's own mRNA barely changes. Knockdown QC needs CRISPRi data or a protein or indel readout. (E0.2, *new*)
- Annotated TF → target edges (CollecTRI) are pooled across cell types and often do not hold in K562. ETS1 is not expressed in K562 at all. (E0.2, *new*)
- Co-expression is symmetric, so it cannot tell a regulator from its target: P(Y|X) ≠ P(Y|do(X)). (E0.4, *new*)

- Co-expression with a TF in control K562 cells barely ranks which genes respond to its knockout (median AUROC 0.53, 2 of 9 TFs beat matched fake TFs) and carries no sign information (0.51). A shared cell-state program makes non-targets as co-expressed as targets. (E0.5, *confirms E0.4 mechanism on real data*; CollecTRI AUROC 0.50 *confirms E0.2*)

- Hallmark enrichment of the genes most correlated with a unit is nearly always significant: with the plain test random directions in a Geneformer embedding are "enriched" in 99.6% of units (PCA 87 to 93%), because well-measured genes correlate with everything and Hallmark sets favour them. A random-direction control and a per-gene offset correction are required (after it: random 0.81, PCA 0.43 to 0.47, SAE 0.19). (E2.3, *new*)
- TF → target edges (CollecTRI) are recovered by expression-derived scores only slightly above prevalence (co-expression AUPRC 0.046 vs 0.031) and at chance once cell-type × assay means are removed. (E2.3, *confirms E0.5, E0.2*)

### Essential-gene biology and phenotype-directed screening
- In K562, inducing the erythroid program follows DNA-replication perturbations (29 of 45 replication genes) and the BCR-ABL axis (BCR, GAB2), not general toxicity; suppressing the proliferation program follows translation, integrator, spliceosome and proteasome knockdowns and none of the replication genes. Essential complexes are not interchangeable: each phenotype has its own hit family. (E6.3, *new*)

### Pharmacology and dose-response
- In sci-Plex 3 most drug responses shift the whole population: the true spread equals the vehicle's and a true mean shift reproduces the distribution in 89% of active conditions. (E4.3, *new*)
- Subpopulation responses concentrate in epigenetic regulators (HDAC inhibitors: 62 of 86 heterogeneous conditions) and Aurora kinase inhibitors, and grow with dose (2.6% at 10 nM to 17% at 10 µM). (E4.3, *new*)
- A new dose of a known drug is easy to predict; a new drug from its MoA label alone is hard (mean-shift Pearson 0.53 vs 0.97 for the oracle). (E4.3, *new*)

### Technical variation: chemistry and QC
- A model trained on one chemistry (10x 3' v3) does best on that chemistry at 8k cells (T_v3 F1 0.887 vs 0.871 for a mixed corpus) but loses 0.03 on other chemistries. Chemistry shift is a real domain shift even for coarse blood cell types. (E1.2, *new*)
- Standard QC (≥ 500 genes, ≥ 1,000 counts; 84% of cells pass) changes annotation F1 by less than 0.01 at n ≥ 8k. Its gain is at 2k cells. (E1.2, *new*)

- In K562 genome-wide Perturb-seq, essential-gene knockouts share a large generic response: the mean of the other perturbations has a raw Pearson of 0.24 with a held-out perturbation, higher than any prior-based model (0.16), and a label-shuffled model still gets 0.14. (E4.4, *new*; confirms E0.4's mechanism on real data)
- Target-specific signal is concentrated in genes with a close relative among the training perturbations (same complexes): centered Pearson 0.02 → 0.10 from the lowest to the highest similarity quartile. Isolated genes are not predicted. (E4.4, *new*)

### Immunology and interferon signalling
- The type-I IFN (ISG) response happens in every cell type but with different strength: monocytes respond hardest. The shared ISG program explains 70–84% of every type's response. (E1.1, E4.5, *new* → *confirmed*)
- In Kang 2018, donors were multiplexed in the same lanes, so differences between donors are biology, not batch. (E1.1, *new*)

### Chromatin
- RNA and ATAC of the same cell can be matched across unseen donors and sites (top-10 for 30% of cells among 2,000). Matching resolves state within a cell type, and is easiest for dynamic states (progenitors, activated T cells) and hardest for quiescent or terminal ones (CD16+ monocytes, naive B). (E3.2, *new*)
- Lineage priming did not make progenitors harder to match. (E3.2, *new*)
- ATAC LSI has a large site offset: a global-mean imputation has R² of −0.18 on an unseen site. (E3.2, *new*)
- Housekeeping promoters stay open regardless of expression level, while lineage genes open and close with cell identity. Most nearby peaks do not regulate the gene. (E3.1, *new*)

- In primary erythroid Perturb-Multiome (GATA1, GFI1B, RUNX1, TAL1, 19 TFs), a per-cell knockout response is measurable (Cohen d ≥ 0.3) for only 4 TFs. Baseline accessibility of a TF's dependent sites in matched control cells does not predict it beyond random frequency-matched peaks (0 of 4 significant, median partial R² 0.01 vs null 0.004), while the same cell's own post-perturbation accessibility does (R² 0.10–0.16 for GATA1, GFI1B, NFE2): chromatin follows the perturbation. (E3.3, *new*; consistent with E3.2: RNA state already carries most chromatin information)

- In primary erythroid Perturb-Multiome, adding measured baseline ATAC context (6 PCs of NT pseudobulk per cell type × day) to an RNA-context ridge does not lower error for an unseen TF or an unseen cell state: it is slightly worse on MAE (+0.0006 to +0.0008, CI excludes 0) and on centered Pearson (-0.014 to -0.018). RNA state already encodes the chromatin state. (E4.1, *confirms E3.3*)
- The small ATAC gain, where it exists, is on non-lineage TFs (SPI1, IRF1, IRF9, FOSL1, ATF4, SNAI2: +0.011 to +0.015 centered Pearson) and negative for lineage TFs (GATA1, KLF1, TAL1) and progenitor regulators, the opposite of the "chromatin regulators benefit" prediction. Exploratory, 16 contexts. (E4.2, *new*)

- In pre-treatment melanoma CD45+ cells (19 patients), a 6-gene IFN-γ signature separates responders from non-responders (AUROC 0.77) as well as cell-state composition (0.78) or a mean Geneformer embedding (0.74), and therapy type alone has no signal (0.38). Post-treatment samples must be excluded: they carry the outcome. (E6.1, *new*)

### Spatial niches (mouse brain)
- Smoothing each cell's expression over its 15 nearest neighbours doubles niche recovery over the cell alone (NMI 0.31 vs 0.16); coarse cell-class composition does not (0.15), so niche identity lives in fine cell states. (E5.3, *new*)
- Niche recovery is limited by the test tissue, not the training tissue: the transfer matrix is flat by row and varies 5× by column (cerebellum below 0.1, thalamus and hippocampus 0.33). Niches generalise to another animal and cutting plane. (E5.3, *new*)

### Differentiation dynamics (erythroid time course)
- In primary erythroid differentiation (days 7 → 14) the shared differentiation program dominates the gene-level change (mean-change correlation 0.99 for any model that moves the population), so rollouts must be scored on the knockout-specific part (relative to NT at the same day). A recursive one-step map keeps KO-specific signal at day 14 (r 0.39 vs 0.09 for generic dynamics). (E6.4, *new*)

### Tissue and tumor microenvironment (TME)
- In Perturb-map Visium (mouse lung tumors), knockout lesions are tumor nodules, so only 2–10 non-tumor spots sit within 100 µm of a Tgfbr2 or Ifngr2 lesion. Neighbour effects at the transcriptome level are not transferable across sections (ring-1 Pearson 0.04 vs permutation null −0.001; worse than a no-effect model), while a TGF-β/stroma gene set rises around Tgfbr2 lesions (+0.29 at ring 1 to +0.12 at ring 4, uncorrected p = 0.04, absent in one of three sections). (E5.2, *new*; exploratory)
- IFN signalling is paracrine and short-range, and immune-excluded tumors produce border effects. Segmentation spillover is a real confound. (E5.1, *new*, synthetic)
- A Visium spot is a mixture of cells, and most variance sits within patients. H&E recovers composition-type biomarkers, not hidden cell-state programs. (E6.2, *new*, synthetic)

## ML and evaluation

- Closing the loop pays: ensemble-UCB finds half of the erythroid hits after 523 experiments vs 696 for random (25% fewer), on both programs, with a shuffled-feature control at random. The gain is from the predicted mean, not the uncertainty (UCB ≈ greedy; the ensemble's errors are 3.5× its spread and its 80% intervals cover 41%). Diversity-only selection can be worse than random. A weak overall ranking (Spearman 0.06 to 0.16) still finds hits fast because hits cluster in functional families. (E6.3, *new*)

- A learned niche encoder beats expression alone, an untrained network and a shuffled graph in every tissue but never beats hand-crafted neighbour smoothing (0.274 vs 0.331 NMI). A multi-tissue model did not beat one trained on a single section of the target (1 of 10 tissues). The gene basis explains at most 0.008 of the gap and the objective (SwAV vs InfoNCE) does not matter. Always report the 1- and 2-hop neighbour-mean baseline. (E5.3, *confirms E2.1*)

- Flow matching did not beat a mean-shift MLP (worse for unseen doses, +0.15; narrowly better for unseen drugs, −0.04; no gain on the 86 heterogeneous conditions). The mean-shift error dominates, so improve the mean first. A mean-oracle row separates mean error from shape error. (E4.3, *new*)
- Energy distance is dominated by the mean in high dimension: it detects a bimodal shape up to about 10 isotropic dimensions at n = 100, or about 50 with PCA-like variances, and MSE of the mean cannot see it at all (E0.3, answered in E4.3). A thresholded responder fraction cannot tell bimodal from shifted. (E4.3, *new*)
- CPA-style VAEs leak the condition into the latent unless an adversary and a tight bottleneck are used, and then collapse the spread. (E4.3, *new*)

- Contrastive RNA↔ATAC alignment beats gene-activity matching in 4 of 4 held-out sites (FOSCTTM 0.036 vs 0.118), with shuffled-pair and untrained controls at chance. Gromov–Wasserstein fails. (E3.2, *new*)
- A strict ">" top-k gives hard transport plans a free perfect score. Use tie-aware ranks. Pooled FOSCTTM is confounded by pool composition. (E3.2, *new*)
- Donors overlap across sites in the NeurIPS multiome data, so leave-one-site-out leaks donors unless the pool is restricted. (E3.2, *new*)
- The embedding that matches best does not impute best: RNA-kNN beats it in 3 of 4 sites (R² 0.587 vs 0.554). (E3.2, *new*)

- A mini UCE loses to ortholog PCA by 0.18 macro-F1 on mouse → human. Protein tokens add signal (+0.037 vs untrained, +0.079 vs random tokens) and make non-ortholog transfer possible. (E2.4, *confirms E2.1*)
- A within-species held-out set overstates cross-species skill 3× (0.85 vs 0.28). (E2.4, *new*)

- Gene removal is a weak privacy tool: dropping 1000 donor-specific genes cuts linkage 27% but costs 0.13 cell-type macro-F1. Matched-random removal is the control. (E1.3, *new*)

- Compare likelihoods in the same space. A Gaussian on log1p data turned into a count PMF is the worst and least stable model. (E0.1, *new*)
- Check that nuisance parameters converge: θ stuck at its init would have understated NB. (E0.1, *new*)
- At ~10⁷ test entries, pre-register an equivalence margin; "CI includes 0" alone is too strict. (E0.1, *new*)
- Modelling cell state (latent vs floor) matters 8–10× more than NB vs Poisson. (E0.1, *new*)
- Raw Δ Pearson rewards the mean shift. Use Systema or projected residuals and shuffled controls. (E0.4, E4.5, *confirmed*)
- Simple baselines (ridge, PCA, cell-type mean) are hard to beat: ridge beat the MLP in E0.4, and PCA beat scGPT-mini in E2.1. (E0.4, E2.1, E5.1, *confirmed*)
- A random-init transformer is an essential negative control, and a good pretraining loss does not mean a good embedding. (E2.1, *new*)
- What you condition on decides what you erase: conditioning on donor removed part of the disease signal. (E1.1, *new*)
- "ATAC helps" means nothing without a shuffled-feature control. (E3.1, *new*)
- Good means do not imply good distributions. Energy distance catches a decoder that smooths cells. (E4.5, *new*)
- SAEs: Matryoshka nesting costs ~2 R² points. Rare features need a minimum count and a null outcome. Odds ratios are non-collapsible. (E2.3a, *new*)
- Under patient-grouped CV a constant baseline is anti-correlated, not neutral. CLIP + kNN compresses differences between patients. (E6.2, *new*)
- Spatial block CV is required. What the model can explain is bounded by its receptive field. (E5.1, *new*)

- Always add a matched random-gene null: fake TFs of matched expression already reach AUROC 0.51–0.67 against a knockout's responders, because variable genes respond to everything. Rank-based fixed-size responder sets avoid the 0–1,364 swing of an FDR cutoff. (E0.5, *new*)

- Coarse annotation on unseen donors plateaus around 8k cells for one chemistry and 32k for a mixed corpus (PCA + LR / MLP, 7 classes). Past that, more of the same cells adds < 0.005 F1. Diversity (chemistries, datasets) is worth more than size. (E1.2, *new*; consistent with the scaling note in Phase 2)

- Pretraining matters but does not beat PCA: Geneformer V1-10M from scratch is 0.17–0.34 macro-F1 worse than pretrained, yet fine-tuned (full or LoRA) it stays 0.07–0.17 below HVG + PCA + LR at every budget from 100 to 8,000 labels. Only a frozen embedding + linear probe beats PCA, and only up to ~300 labels (+0.045 at 100). (E2.2, *new*; confirms E2.1 with a real model)
- Frozen and fine-tuned Geneformer both plateau near 0.75 F1 while PCA reaches 0.86: the ceiling is the representation (rank encoding on a 5,000-gene panel), not label count. (E2.2, *new*)
- LoRA with 51k trainable parameters (0.5%) matches full fine-tuning within 0.03 at every budget. (E2.2, *new*)
- Fixed-epoch fine-tuning at n = 100 means ~40 gradient steps, so under-training confounds the lowest budget; tune or fix steps rather than epochs. (E2.2, *new*)

- Heterogeneous-effect tests need a matched random-feature null and repeated sample splits: uncorrected per-TF p-values were different sets of TFs in each of three splits. Selecting features and evaluating on different halves avoids selection leakage. (E3.3, *new*)
- Silent dtype overflow (int16 counts → negative counts) corrupted expression until a NaN surfaced in one seed: assert count ranges after loading. (E3.3, *new*)

- Raw Δ-Pearson rewards the mean: report centered (Systema) Pearson, a shuffled-label control and a cross-context reference together. The same gene's knockout in another cell line (RPE1) is a useful headroom check: centered 0.18, top-50 0.49 vs 0.05 / 0.13 for a co-response prior. (E4.4, *new*)

- Spatial transfer of an average effect can be worse than the isolated (no-effect) model when the effect varies by section; counterfactual spatial evaluation needs a null from permuting perturbation labels within sections, a difference in differences against reference lesions, and enough bystander cells per ring (count them before modelling). (E5.2, *new*)

- A recursive one-step map trained on OT-matched pairs is a strong world-model baseline: energy distance 0.11 → 0.24 → 0.40 over 3 steps, 4× below generic-dynamics prediction at day 14, and better than it for 19 of 19 held-out knockouts. A small latent-prediction (JEPA-style) model without a reconstruction loss was worse at every horizon (0.83 → 2.8 → 8.3) and has a decode-encode floor (0.71) above the one-step map's entire error. (E6.4, *new*; limited to this untuned implementation)
- When day and replicate are the same variable, a time model also learns batch; check whether the baseline (NT shift) already captures the batch displacement. (E6.4, *new*)

- In Perturb-Multiome the mean Δ of the same cell-type × day context reaches top-50 Pearson 0.71, equal to the split-half noise ceiling after Spearman-Brown (0.70): the usual metric is saturated by the shared response. Only centered Pearson (≈ 0.10 to 0.12 for learned models) and MAE can separate models. (E4.1, *confirms E4.4*)
- An ablation of "same model ± feature" needs a context-level base term and a fallback for unseen contexts; without them the learned model lost to the context mean (0.44 vs 0.71) for the wrong reason. (E4.1, *new*)
- Per-pair relative E-distance is unstable when the no-change distance is tiny (values of 15 and negative); normalise by the median no-change distance. Adding the mean predicted shift to every NT cell is often worse than no change when many cells carry no effect (CRISPRi escape). (E4.1, *new*)
- Split-half reliability halves the sample size and so understates the full-data ceiling; apply Spearman-Brown. (E4.1, *new*)

- A top-k SAE (512 units, k = 8) on frozen Geneformer V1-10M embeddings is no more aligned with Hallmark pathways than an SAE on expression PCA (corrected enriched fraction 0.19 vs 0.18) and less than dense PCA or random directions; about 12% of units are dead. The enriched fraction is not a valid knowledge measure without a random control and sparse units lose power. GENIE3-style trees and all unit-based scores are no better than co-expression for CollecTRI edges. (E2.3, *new*)

- Pseudoreplication: on the same features and model, a cell-level random split gives patient-response AUROC 0.89 and a patient-level split 0.64. With 19 patients the label-permutation 95th percentile is already 0.63 to 0.80, so report it beside every AUROC. A patient-level ΔAUROC against a *below-chance* baseline is not evidence of value; compare against an established signature. (E6.1, *new*)

- Global Pearson ranges 0.986 to 0.998 across all methods on Norman doubles, including a no-change control (0.990) and a shuffled control (0.986); delta Pearson on top-20 DE spreads them 0 to 0.98. (E4.6, *confirms* E4.1 and the Delta Gap note)
- On Norman doubles the additive baseline (dA + dB) reaches top-20 delta Pearson 0.975 vs 0.79 for the mean of training doubles; a calibrated additive (+0.001, CI [-0.002, 0.004]) and kernel ridge (-0.039) did not beat it. This differs from Replogle, where the mean baseline wins: the best reference depends on whether single-perturbation information exists. (E4.6, *new*; contrasts E4.4)
- An interaction-residual metric needs a systematic-shrinkage reference: a no-change control scores 0.415 because doubles are sub-additive; kernel ridge adds only +0.17 over it. (E4.6, *new*)

- Frozen Geneformer V1-10M has only 3% less within-type assay leakage per unit of cell-type purity than PCA-50 (0.773 vs 0.800) and encodes sequencing depth more (R² 0.97 vs 0.83); a random-init network still carries assay structure (0.28). Report leakage per unit of purity, with random-init and shuffled controls. (E2.5, *new*; consistent with E2.2)
- kNN purity orderings flipped between a 1,500-cell pilot and the full 6,000 cells. (E2.5, *new*)

- A masked-spot GCN (SAGE-FM objective) equals neighbour-mean smoothing on random Visium holdouts (+0.003, CI [-0.001, 0.007]) and loses to tuned Gaussian smoothing by 0.030; its gain over a shuffled-graph control (+0.385) is entirely the graph. (E5.4, *confirms E5.3*)
- Contiguous-block holdouts cut held-out gene-wise Pearson from 0.35 to 0.39 down to 0.07 to 0.10, so random-spot masking mostly measures local smoothness. (E5.4, *new*)

- Posterior-variance selection with a cross-cell-line prior (the RPE1 profile of the same perturbation) reaches random selection's K562 accuracy (centered Pearson 0.53) with 200 labels instead of 550; a shuffled prior gives no gain. K-center diversity does equally well, so coverage of redundant response clusters (essential complexes) drives the saving, not uncertainty calibration. (E6.5, *new*; directionally matches ITERPERT)

- Across unseen sites and donors, ATAC gene-activity PCA-50 predicts within-cell-type RNA residuals with median per-gene Pearson 0.034 (shuffled -0.002, direct gene activity 0.023); adding it to the cell-type mean raises total correlation only from 0.219 to 0.226, and per-site centering adds just +0.009. ATAC's value for RNA is mostly cell identity. (E3.4, *new*; consistent with E4.1 and E3.3)

### Cell sentences and tokenization
- Top-300 rank sentences match HVG+PCA for 15 coarse lung classes (macro-F1 0.880 vs 0.880), top-1000 slightly exceed it (0.890), top-100 lose 0.066; gene membership carries most of the signal (set only 0.874, a random 1,000-gene panel 0.721). (E2.6, *new*)
- Gene symbols fragment into 3.5 to 3.9 tokens in GPT-2, Pythia and Gemma 4 tokenizers (99% multi-token), so gene-native tokens shorten a 1,000-gene sentence about 4x. (E2.6, *new*)

### Perturbation priors and split ladders
- On Tahoe pseudobulk the per-drug mean over other cell lines predicts a held-out line at Pearson-delta 0.83 (top-50 variable genes); the per-cell-line mean for an unseen drug gives 0.41 to 0.44. Difficulty is set by whether the drug was seen. (E4.7, *new*)
- A ridge on fingerprint and cell embeddings adds at most +0.015 over the right prior and nothing for unseen drugs or MoA; fitted without the prior it is 0.31 to 0.33 worse when the drug is seen. (E4.7, *new*)
- Check a source's numbers before pre-registering a direction: CellGemma's Tahoe gaps over mean-shift (+0.20, +0.30, +0.26, +0.14) are not monotone. (E4.7, *contradicts its own H premise*)

### Retrieval transport across cell lines (E4.8)
- Essential-gene knockdown responses transfer across K562, RPE1, HepG2 and Jurkat: the uniform donor average gives centered Pearson 0.37-0.47 on the held-out line vs ≈ 0-0.10 for shuffled donors. (E4.8, *new*; *consistent with E4.4's* K562-from-RPE1 0.183)
- A closed-form low-rank operator adds +0.06 to +0.13 over plain transport, from the rank-128 cross-gene term (the per-gene rescale alone adds ≈ 0), and nothing on shuffled donors. (E4.8, *new*)
- Prediction norm ranks accuracy (Spearman ~0.6, top-half gain +0.10) and beats donor agreement, but it is largely an effect-size proxy (partial Spearman 0.37-0.48) and carries no signal among the weakest perturbations. (E4.8, *new*)
- Raw Pearson Δ hides the effect: the constant mean reaches 0.29-0.58 raw and beats plain transport on RPE1. (E4.8, *confirms E4.4, I2*)
- Pseudobulk from 400k raw cells can be built by streaming a GEO h5ad into per-(perturbation, gem group) sums with no disk use. (E4.8, *new*)

### Virtual screens
- A ridge model that adds +0.015 Pearson over mean-shift (E4.7) has no screening value: top-20 enrichment for MHC-I program induction on held-out Tahoe drugs was 0.95x (drug split) and 0.86x (MoA split) vs random 1x; Tanimoto nearest neighbours 1.3 to 1.5x; the oracle from other lines 3.0 to 3.2x. (E6.7, *new*)
- Report a random arm and an oracle ceiling with any enrichment; random runs moved by 0.1 between code revisions. (E6.7, *new*)

### Graph-edit selection and unseen intervention targets (E4.9)

- Across 160 abstract DAGs, held-out observational likelihood selected edits with lower test effect RMSE than ranking on four independent validation intervention targets (0.0941 vs. 0.1240; paired 95% CI for the gap 0.0202–0.0399). Keep the observational baseline even when intervention data are available. ([E4.9](./perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md), *new*)
- Intervention ranking improved prediction over no edits (0.1240 vs. 0.1327) while worsening structural recovery (mean distance 2.31 vs. 1.99). Do not use response accuracy as a substitute for edge validation. ([E4.9](./perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md), *new*)

## Open domains (next wave)

| Domain | Experiment |
|---|---|

## E5.5 additions (VirTues-M2 marker-panel robustness)

- Biology: with correlated lineage markers (CD45/CD45RO, CD3/CD4/CD8), a held-out marker is largely predictable from its relatives, so panel reduction hurts less than the marker count suggests. (E5.5, *new*)
- ML: frozen VirTues-M2 tokens lose less marker-completion accuracy than raw mean intensities when 75% of markers are removed (2 of 3 crops), but a raw-intensity ridge is as good or better on the full panel. Small data (3 crops). (E5.5, *new*)
- ML: a pure-torch xformers stand-in runs the 0.3B model on CPU in a few seconds per crop. HF xet downloads can need about 2x the file size on disk. (E5.5, *new*)

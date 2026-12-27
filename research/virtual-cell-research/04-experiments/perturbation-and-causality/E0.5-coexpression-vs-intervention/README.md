# E0.5: Does observational co-expression predict interventional effects?

- **Roadmap phase**: [Phase 0](../../../00-plan/roadmap.md#phase-0-foundations) · Hypothesis ladder rung: 0
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis

- **H**: in the Dixit 2016 K562 TF screen, a gene's co-expression with a TF in control cells ranks the genes that respond to that TF's knockout above chance (AUROC > 0.6 in most TFs, beating matched random "fake TFs"), but it **cannot** tell the direction of the effect (sign agreement on responders ≤ 0.6) and its top hits are mostly non-responders (precision@50 below 0.5). I.e. P(Y|X) carries some of P(Y|do(X)), but not the part a virtual cell needs.
- **Null**: co-expression ranks responders no better than the matched random fake TFs (AUROC ≈ null), or it predicts sign and top hits as well as the intervention does.

## Why it moves the research forward

Atlases are observational and Perturb-seq is interventional (Phase 0 causal concepts). This measures on real data how much an atlas-trained model can learn about knockouts from co-expression alone. If it is large, co-expression embeddings (used in E0.4) are a fair prior for unseen perturbations. If not, Phase 4 models need interventional data or regulatory priors (ATAC, GRN).

## Knowledge tested

- *Domain*: Cas9 KO leaves the TF mRNA intact (E0.2), direct vs indirect targets, confounding by shared programs (cell cycle, stress, erythroid state).
- *Technical*: observational vs interventional contrasts, depth residualization, Welch t + BH FDR, matched-null AUROC, Wilcoxon across TFs.

## Design

- **Data**: Dixit 2016 K562 TF screen, GSM2396858 (as E0.2). CollecTRI for a prior comparison.
- **Per TF (≥ 50 single-guide KO cells, TF detected)**: observational = Pearson(TF, gene) over control-only (intergenic) cells after regressing out log UMI and detected genes. Interventional = KO vs control Welch t over all genes, responders at BH q < 0.05 (TF itself excluded).
- **Null**: 300 random genes from the same expression decile as the TF used as fake TFs against the same responder set.
- **Baselines**: CollecTRI target membership as a predictor of responders (TFs with ≥ 10 targets).
- **Code**: `scripts/run_e05.py`, package `coexp_mini`, ground-truth confounder simulation in `tests/`.

## Metric and success criterion (set before running)

Over analysed TFs (**deviation, see Results**: originally those with ≥ 20 responders at q < 0.05): median AUROC(|corr| → responders) > 0.6 with Wilcoxon p < 0.05 vs 0.5 and ≥ 50% of TFs with empirical p < 0.05 against the fake-TF null; median sign agreement ≤ 0.6; median precision@50 < 0.5. H needs all of these. Spearman(corr, Δ) and the CollecTRI AUROC are reported as context.

## Results

**Deviation from the pre-registration.** The quick run showed only 9 TFs in this dataset have ≥ 50 single-guide knockout cells, and the q < 0.05 responder set ranged from 0 to 1,364 genes (2 TFs had ≥ 20). The responder set was changed *after seeing this, before the confirmatory run* to a fixed size: the top 200 genes by |Welch t| (base rate 2.1%). All 9 TFs are analysed. n = 9 TFs is small.

| Quantity (median over 9 TFs) | Value | Reference |
|---|---|---|
| AUROC of \|corr\| for responders | **0.534** (Wilcoxon vs 0.5 p = 0.004) | needed > 0.6 |
| TFs with AUROC > 0.6 / empirical p < 0.05 vs fake TFs | 1 of 9 (YY1, 0.70) / 2 of 9 (ELF1, ELK1) | needed ≥ 50% |
| Matched fake-TF null AUROC | 0.51 – 0.67 per TF (mean of means ≈ 0.55) | |
| Sign agreement on responders | 0.51 | chance 0.5 |
| Spearman(corr, Δ) over all genes | −0.005 | |
| Precision@50 of co-expression hits | 0.04 | base rate 0.021 |
| CollecTRI target membership AUROC | 0.504 | consistent with E0.2 |

Per-TF numbers: `results/per_tf.csv`, `results/summary.json`. Synthetic SCM (`tests/`): with a hidden confounder, confounded genes look *more* co-expressed than real targets (0.68 vs 0.57), while the knockout recovers the targets (> 90%) and not the confounded genes (< 20%).

## Conclusion

- **Verdict**: H rejected on its main criterion (median AUROC 0.53 < 0.6; 2 of 9 TFs beat the null), supported on its second part (no sign information: 0.51; precision@50 0.04).
- **What I learned**: in this screen co-expression in control cells barely ranks which genes respond to a TF knockout, and says nothing about direction. Random genes of matched expression do almost as well (null 0.51–0.67), i.e. what little signal there is is a generic "highly variable genes respond to everything" effect, so the matched null is required. YY1 (broad housekeeping-like regulator) is the exception. The simulation shows the mechanism: a shared latent state makes non-targets as co-expressed as targets.
- **Caveats**: 9 TFs; Cas9 KO leaves the TF mRNA intact, so the TF's own expression is a noisy proxy for its activity and the responder set depends on knockdown efficiency (not QC'd here); cells of one line and one time point; responder cutoff changed after the quick run.
- **Progress signal met?** Partly: you can say on real data that atlas-style co-expression is a weak prior for knockouts. A fair test would use CRISPRi data with more TFs (Replogle).
- **Next step**: E0.4's co-expression embedding is only a prior of ranking quality 0.53 here; E4.4 tests the real-data version, and E3.3 asks whether chromatin adds the missing regulatory information.

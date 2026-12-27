# E2.2: Does fine-tuning a pretrained scFM beat simple baselines, and at what label budget?

- **Roadmap phase**: [Phase 2](../../../00-plan/roadmap.md#phase-2-single-cell-foundation-models) · Hypothesis ladder rung: 2
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis

- **H**: a fine-tuned pretrained Geneformer (full or LoRA) beats HVG + PCA + logistic regression mostly in the low-label regime (≤ 300 labeled cells: ≥ +0.02 macro-F1 with a CI that excludes 0), and the advantage disappears with abundant labels (8,000 cells: difference ≤ +0.02). The gain comes from pretraining: the same network trained from scratch does not show it. *Null*: no label budget at which fine-tuning wins.

## Why it moves the research forward

Clinical cohorts are small. This tells you whether an scFM backbone is worth its cost for patient data (Phase 6) and gives a written rule for when to use a pretrained backbone. E2.1 showed a toy scGPT loses to PCA when frozen; this uses a real pretrained model and adds adaptation.

## Knowledge tested

- *Domain*: rank-value encoding, what 30M-cell pretraining can transfer to PBMC annotation, rare cell classes (DC, "other T") at low label counts.
- *Technical*: learning curves, full fine-tuning vs LoRA (parameter-efficient adaptation), random-init control, frozen-embedding probe, overfitting control without tuning on test.

## Design

- **Model**: real Geneformer V1-10M (6 layers, 256-d, 30M-cell pretraining) from the Hugging Face repo `ctheodoris/Geneformer`; tokens by Geneformer's rank-value encoding (depth-normalised, divided by the gene's pretraining median, top 512). **Deviation**: only the 5,000-gene panel of E1.2 is available (4,895 have tokens), not the full transcriptome, so ranks are computed on that panel and the model sees a restricted view.
- **Data**: the E1.2 Census blood pool (7 coarse classes). Labeled pool: 12,000 cells from training donors. Test: 6,000 cells from 20% held-out donors (mixed chemistries).
- **Budgets**: n = 100, 300, 1,000, 3,000, 8,000 (random draws of the labeled pool, natural class imbalance). 3 seeds for n ≤ 1,000, 2 seeds above.
- **Methods**: (1) HVG(2000) + PCA(50) + LR (the E1.2 annotator); (2) frozen Geneformer mean-pooled embedding + LR; (3) full fine-tune (10.3M parameters, lr 1e-4); (4) LoRA r = 8 on query and value + classifier head (51k parameters, lr 1e-3); (5) the same architecture from random init, full fine-tune (control). Epochs fixed a priori by budget (10, 10, 8, 4, 2). No hyperparameter tuning on the test set and no early stopping.
- **Code**: package `peft_mini`, `scripts/prepare.py`, `scripts/run_e22.py`.

## Metric and success criterion (set before running)

Macro-F1 on the test donors. H holds if (a) best-of(full, LoRA) − PCA-LR ≥ +0.02 at n = 100 and n = 300 (mean over seeds, donor-bootstrap 95% CI excludes 0 at n = 100), (b) the difference at n = 8,000 is ≤ +0.02, and (c) full fine-tune − scratch > 0 at n ≤ 300. The crossover budget (the smallest n where PCA-LR is within 0.02 of the best adapted model) is the headline result.

## Results

Mean macro-F1 on 6,000 test cells from unseen donors (`results/summary.csv`, `learning_curves.csv`, 3 seeds for n ≤ 1,000, 2 above; ±sd over seeds is ≤ 0.08 and mostly ≤ 0.02):

| n labeled | PCA + LR | frozen Geneformer + LR | full fine-tune | LoRA (51k params) | scratch |
|---|---|---|---|---|---|
| 100 | 0.541 | **0.587** | 0.373 | 0.378 | 0.117 |
| 300 | 0.640 | **0.657** | 0.564 | 0.567 | 0.228 |
| 1,000 | **0.749** | 0.719 | 0.623 | 0.650 | 0.449 |
| 3,000 | **0.830** | 0.746 | 0.719 | 0.732 | 0.531 |
| 8,000 | **0.859** | 0.756 | 0.752 | 0.748 | 0.582 |

Differences with donor-bootstrap 95% CIs (mean over seeds):
- full fine-tune − PCA-LR: n = 100 −0.169 [−0.178, −0.159]; 300 −0.076; 1,000 −0.126; 3,000 −0.111; 8,000 −0.106 [−0.122, −0.090]. LoRA is within 0.03 of full at every n and slightly better at n = 1,000 (+0.027).
- full − scratch: +0.26 (n = 100), +0.34 (300), +0.17 (1,000), +0.19 (3,000), +0.17 (8,000), all CIs well above 0.
- frozen probe − PCA-LR: +0.045 [0.038, 0.054] at n = 100, +0.017 [0.003, 0.031] at n = 300, then −0.03, −0.08, −0.10.

Criterion: (a) fails (best adapted − PCA is −0.16 at n = 100 and −0.07 at n = 300, required ≥ +0.02); (b) holds trivially (negative at 8,000); (c) holds (pretraining gives +0.26 / +0.34 over scratch). **H fails.** The crossover is not an adaptation budget: only the frozen embedding beats PCA, and only up to ~300 labels.

Deviations and limits: hyperparameters are fixed and untuned (10 epochs at n = 100 is only ~40 gradient steps, so the fine-tuned models are probably under-trained at the lowest budgets); the model sees only a 5,000-gene panel of ranks (top 512 tokens), not the full transcriptome; 2 seeds at the two largest budgets; 7 coarse labels.

## Conclusion

- **Verdict**: H rejected. Fine-tuning and LoRA never beat HVG + PCA + LR; the gap shrinks from −0.17 to about −0.11 and does not close.
- **What I learned**: (1) pretraining is real: the same network from scratch is 0.17–0.34 worse, so the 30M-cell weights carry transferable structure. (2) That structure is not more useful than PCA for coarse annotation: the frozen embedding plateaus at 0.756 even with 8,000 labels, and fine-tuning converges to the same ceiling (0.75), while PCA keeps climbing to 0.86. The ceiling looks like information lost by rank encoding on a restricted panel (magnitudes and the depth-normalised signal that PCA keeps), not a data-size limit. (3) LoRA with 0.5% of the parameters matches full fine-tuning, so parameter-efficient adaptation is a free cost saving here. (4) In the lowest-label regime the cheap option is the frozen embedding + a linear probe, not fine-tuning.
- **Rule for the Master's pipeline**: use a frozen pretrained embedding with a linear probe when ≤ 300 labels, PCA/HVG baselines otherwise, and use LoRA instead of full fine-tuning if adapting; always report the scratch and PCA controls.
- **Progress signal met?** Yes: a written rule for when to use a pretrained backbone, with the caveat that it was measured on a restricted panel with untuned hyperparameters.
- **Next step**: rerun with the full transcriptome tokenisation, tuned learning rates, and a harder task (rare disease-specific states) where PCA is weaker; add scGPT (value binning) to separate rank encoding from pretraining.

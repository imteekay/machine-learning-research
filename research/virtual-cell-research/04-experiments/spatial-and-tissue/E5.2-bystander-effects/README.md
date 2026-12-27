# E5.2: Do knockout lesions change their unperturbed neighbours?

- **Roadmap phase**: [Phase 5](../../../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling) · Hypothesis ladder rung: 5
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis

- **H**: in real Perturb-map spatial transcriptomics (GSE193460: mouse lung tumors, 4 Visium sections, lesions of Tgfbr2, Ifngr2 and Jak2 knockout cells plus control lesions), a knockout lesion changes the expression of *unperturbed non-tumor neighbour spots*, and this bystander effect is predictable across sections: the ring-wise effect profile learned from KO lesions in other sections predicts the held-out section's effect at ring 1 (≤ 100 µm from the lesion) with a Pearson over genes above a label-permutation null (p < 0.05), reduces squared error compared with the "no neighbour effect" isolated-cell model (skill > 0), and the advantage decays with distance (ring 1 > ring 3). *Null*: no better than permuting KO/control labels, or no decay with distance.

## Why it moves the research forward

This is the PhD hypothesis: a virtual cell that ignores neighbours predicts "no change" for every unperturbed cell. If bystander effects are real and predictable, the isolated virtual cell is structurally wrong at tissue borders and the PhD moves to a spatial model (kernels, GNN). If they are not predictable across sections, the effect range and the missing ingredients (signaling kernel, time) must come first.

## Knowledge tested

- *Domain*: TGF-β signalling (Tgfbr2 loss in tumor cells raises available TGF-β, activating stroma and excluding T cells), IFN-γ signalling (Ifngr2, Jak2), paracrine range, immune exclusion, tumor borders.
- *Technical*: counterfactual evaluation in space, ring (distance) strata, difference-in-differences against far-field and control lesions, leave-one-section-out generalisation, label-permutation nulls.

## Design

- **Data**: GSE193460, four Visium sections (KP_1 to KP_4) from 3 mice; per-spot lesion annotations (`phenotypes`: KO lesions such as Tgfbr2_1, Ifngr2_3, Jak2_1; KP_x-y lesions; periphery) from Pro-Code imaging on a serial section; spot class `kmeans` (normal / tumor). Lesion spots = spots with a lesion label (excluding `periphery`). **Assumption**: KP_x-y lesions are used as reference (control) lesions; the series does not state which barcode they carry.
- **Rings**: distance of each non-lesion spot to the nearest spot of a lesion in µm (pixel distance × 55 µm / spot diameter); ring r = ((r − 1) × 100, r × 100] µm. Far field: ≥ 700 µm from any lesion.
- **Bystanders**: primary = non-lesion spots of class `normal` (non-tumor tissue and stroma); secondary = class `tumor` spots outside lesions.
- **Effect per lesion group and ring**: mean log-CP10k of the ring's bystanders minus the section's far-field mean of the same class. Section effect of a KO gene = KO-lesion effect − control-lesion effect (difference in differences within the section).
- **Prediction (spatial model)**: the section effect averaged over the *other* sections (leave-one-section-out). **Isolated model**: predicts zero effect (no neighbour influence).
- **Genes**: 2,000 most variable genes, and a TGF-β / stroma set (Col1a1, Col1a2, Col3a1, Fn1, Serpine1, Ccn2, Acta2, Tgfb1, Tgfbi, Postn, Lum, Dcn, Timp1, Sparc).
- **Null**: permute KO / control lesion labels within sections (1,000 permutations), recompute the whole pipeline.
- **Code**: package `bystander_mini`; tests on a simulated tissue with a planted effect range.

## Metric and success criterion (set before running)

Per KO gene with ≥ 2 sections (Tgfbr2: sections 1, 2, 4; Ifngr2: sections 2, 3), mean over held-out sections: Pearson over the 2,000 genes between predicted and observed ring-1 effect; skill = 1 − Σ(obs − pred)² / Σ obs² against the isolated model. H holds if, for Tgfbr2, ring-1 Pearson is above the permutation null (p < 0.05), mean skill > 0, and Pearson at ring 1 > ring 3. The same for Ifngr2 is reported. Jak2 has one lesion and cannot be held out.

## Results

Sections: KP_1 (Tgfbr2, Jak2 and 3 reference lesions), KP_2 (Tgfbr2, Ifngr2, 3 reference), KP_3 (Ifngr2, 3 reference), KP_4 (2 Tgfbr2 lesions, 4 reference). 1,000 label permutations (`results/summary.json`, `loso_scores.csv`).

**Power first.** KO lesions are small nodules surrounded by tumor, not normal tissue: a Tgfbr2 lesion has only 4 to 10 non-tumor ("normal") spots within 100 µm (ring 1) and Ifngr2 lesions 2 to 3 (reference KP lesions have 20 to 95). Ring-1 effects rest on a handful of spots. Ifngr2 ring-1 and ring-3 transcriptome scores could not be evaluated (too few spots); Jak2 has one lesion.

**Primary criterion (Tgfbr2, normal-tissue bystanders, leave-one-section-out over sections 1, 2, 4):**
- ring-1 Pearson over 2,000 genes between predicted and observed effect: **0.037**, permutation null mean −0.001, p = 0.29.
- skill against the isolated (zero-effect) model: **−0.54**: the transferred spatial effect is *worse* than predicting no neighbour effect (per section −0.84, −0.57, −0.22).
- decay: ring 1 − ring 3 Pearson = 0.042 (0.037 vs −0.005), permutation p = 0.34.
- Tumor-class bystanders: too few spots outside the lesions to evaluate beyond ring 1 (ring-1 Pearson 0.105 in two sections, skill < 0).
- **H not supported**: all three parts fail.

**Exploratory (not pre-registered, so hypothesis-generating): the known TGF-β/stroma axis.** Mean effect of 14 TGF-β / stroma genes (Col1a1, Col1a2, Col3a1, Fn1, Serpine1, Ccn2, Acta2, Tgfb1, Tgfbi, Postn, Lum, Dcn, Timp1, Sparc) in normal-tissue bystanders around Tgfbr2 lesions relative to reference lesions:

| Ring (µm from the lesion) | 1 (0–100) | 2 | 3 | 4 |
|---|---|---|---|---|
| mean effect (log-CP10k, 3 sections) | +0.29 | +0.23 | +0.17 | +0.12 |
| KP_1 / KP_2 / KP_4, ring 1 | 0.24 / 0.00 / 0.62 | | | |

Rings 1–2 average +0.26 against a permutation null mean of 0.003 (one-sided p = 0.039, uncorrected; the effect declines monotonically with distance but is driven by sections 1 and 4: section 2 shows none). Ifngr2: +0.12, p = 0.038, from one usable section (KP_3), no a-priori expectation for this gene set, so not interpreted.

Deviations and limits: the KP_x-y lesions are assumed to be reference lesions (the series does not say which barcode they carry); Visium spots mix cell types at 55 µm and are separated by 100 µm so rings are coarse; 4 sections from 3 mice and 3 distinct KO genes, so batch (section, mouse) is confounded with lesion identity; ring 1 may include partial lesion spots; no cell-type deconvolution.

## Conclusion

- **Verdict**: H not supported (primary). Transcriptome-wide, a bystander effect learned from Tgfbr2 lesions in other sections does not predict the held-out section better than "no neighbour effect", and there is no significant distance decay. The only signal is a directional, exploratory one on the TGF-β/stroma set, in 2 of 3 sections.
- **What I learned**: (1) in this dataset the bystander question is limited by geometry: KO lesions are tumor nodules, so the non-tumor neighbours at ≤ 100 µm are 2–10 spots, and a genome-wide ring-1 effect from a handful of Visium spots is dominated by noise and section effects. (2) A pathway-level readout (TGF-β/stroma activation around Tgfbr2 lesions, decaying over ~400 µm) matches the paper's biology and is the right unit for a spatial virtual cell, not per-gene transfer. (3) A spatial model that transfers an average effect across sections can be worse than the isolated model when the effect is heterogeneous (section 2 shows none): effect sizes need a covariate (lesion size, stroma density, mouse), not a constant kernel.
- **Progress signal met?** Partly: the harness (ring strata, difference in differences against reference lesions, leave-one-section-out, label-permutation null) is reusable, and the proposal's "patch and border" tasks now have a measured baseline: no transcriptome-wide gain, a pathway-level hint. The PhD hypothesis is neither confirmed nor refuted: it needs single-cell-resolution spatial perturbation data (Perturb-map with Xenium/CosMx, in-situ screens) with many more bystander cells.
- **Next step**: pathway-level (not gene-level) targets; cell-type deconvolution of ring spots; add lesion size and section as covariates; request or find higher-resolution spatial perturbation data (E5.2 on in-situ screens).

# E4.4: Are we learning the target or the shortcut?

- **Roadmap phase**: [Phase 4](../../../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) · Hypothesis ladder rung: 4
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis

- **H**: on real genome-wide Perturb-seq (Replogle K562 GWPS, ~2,700 active perturbations), (a) a mean-of-training-perturbations baseline already reaches at least 70% of the raw Pearson of a response-embedding model, i.e. most apparent skill is systematic variation; and (b) after Systema-style centering (subtracting the training-perturbation mean from prediction and truth), the embedding models still beat a label-shuffled control (median difference in centered Pearson ≥ 0.05, paired Wilcoxon p < 0.01 across held-out perturbations), so some target-specific skill remains. *Null*: all apparent skill is systematic (centered skill equals the shuffled control).

## Why it moves the research forward

It is the hardest honest test: passing it is what makes a virtual cell usable for target discovery, and failing it says exactly what is missing. E0.4 ran it on a toy world; here the same harness runs on real data. The result also sets the reference level (mean, linear, shuffled, cross-cell-line) that any later model (E4.1) must beat.

## Knowledge tested

- *Domain*: generic stress / proliferation programs vs target-specific programs; essential-gene complexes (ribosome, proteasome, mediator) producing near-identical profiles; knockdown strength.
- *Technical*: residualisation by the perturbed centroid, label-shuffled and cross-context negative controls, perturbation-level cross-validation, kernel ridge / kNN priors, paired nonparametric tests.

## Design

- **Data**: Replogle et al. 2022, K562 genome-wide pseudobulk (z-normalised against non-targeting controls, 11,258 perturbation rows × 8,248 genes; figshare 20029387). *Active* perturbations: energy-test p ≤ 0.001 and ≥ 25 cells, target gene among the measured genes (genes with several guides pairs are averaged). Cross-line reference: RPE1 essential pseudobulk (same release).
- **Prior (perturbation embedding)**: the response embedding of a perturbation is the vector of effects of all *training* perturbations on its target gene (how that gene reacts to other knockouts). It never uses the held-out perturbation's own effect. The train gene's self-entry (its own knockdown) is zeroed.
- **Models**: (1) mean of training perturbations; (2) kernel ridge on the response embedding; (3) kNN (k = 10, cosine) on the embedding; (4) the same ridge with shuffled train embeddings (negative control); (5) cross-line: the RPE1 effect of the same gene, on genes measured in both (reference for a strong external prior).
- **Splits**: 5-fold cross-validation over perturbations (unseen perturbation), 3 repetitions.
- **Code**: package `shortcut_mini`; test on a simulated world with a known generic response and low-rank target-specific signal.

## Metric and success criterion (set before running)

Per held-out perturbation, excluding its own target gene: raw Pearson over genes; centered Pearson (prediction and truth minus the training mean); centered Pearson on the 50 genes with the largest centered effect. H holds if (a) mean-baseline raw Pearson ≥ 0.7 × best model's raw Pearson, and (b) median(centered_ridge − centered_shuffled) ≥ 0.05 with Wilcoxon p < 0.01, and the same for kNN or ridge. Secondary: centered skill by the nearest-neighbour similarity (tests that the skill sits in perturbations with close relatives, e.g. same complex) and by perturbation strength.

## Results

2,737 active K562 perturbations (of 3,062 passing the activity filter; 2,755 with a measured target gene, duplicates averaged), 5-fold × 3 repeats over perturbations; medians over perturbations (`results/summary.json`, `per_perturbation.csv`). 6,881 non-finite entries in the normalised matrix were set to 0.

| Model | raw Pearson | centered Pearson | centered, top-50 genes |
|---|---|---|---|
| mean of training perturbations | **0.237** | 0 (by construction) | 0 |
| kernel ridge, response embedding | 0.158 | 0.049 | 0.126 |
| kNN (k = 10), response embedding | 0.165 | 0.050 | 0.136 |
| label-shuffled ridge (control) | 0.141 | −0.004 | −0.010 |
| cross-line: RPE1 effect of the same gene (1,374 shared perturbations) | 0.250 | 0.183 | 0.486 |

- **(a)** The mean baseline's raw Pearson is 1.44× the best model's (0.237 vs 0.165): all of the raw skill, and more, is the shared generic response. Even the label-shuffled model reaches 0.141 raw. ✔ (criterion ≥ 0.7×).
- **(b)** Centered ridge − shuffled: +0.054 (Wilcoxon p ≈ 10⁻¹⁰⁴); kNN − shuffled: +0.055 (p ≈ 10⁻⁹⁹). ✔ (criterion ≥ 0.05, p < 0.01). Only 36% (kNN) and 34% (ridge) of perturbations have centered Pearson > 0.1.
- **Where the skill sits**: centered kNN Pearson rises from 0.023 (lowest quartile of similarity to the closest training perturbation, cosine ≤ 0.175) to 0.098 (top quartile, ≥ 0.362); top-50 from 0.064 to 0.231. It does not follow perturbation strength (0.076, 0.055, 0.043, 0.033 from weakest to strongest quartile for kNN; ridge is non-monotonic).
- **Ceiling reference**: the same gene's knockout in another cell line gives centered 0.183 (top-50: 0.486), 3.7× the model's centered skill.
- **H holds** on both criteria.

Deviations and limits: the "model" is a simple prior (response embedding + kernel ridge or kNN), not GEARS or an scFM; one cell line and a bulk (pseudobulk) readout; the activity filter keeps only perturbations with a clear transcriptional phenotype (strong, essential-gene-heavy); the response embedding exists only for target genes that are among the 8,248 measured genes; no control cells, so no energy-distance evaluation.

## Conclusion

- **Verdict**: H supported, with a small effect: target-specific skill exists (centered Pearson 0.05 over the shuffled control, 0.10 for perturbations with a close relative) but raw metrics say nothing about it, because the mean baseline beats every model on raw Pearson.
- **What I learned**: (1) On real genome-wide data, raw Pearson of the Δ is a measure of the generic response: even a label-shuffled model scores 0.14, and the mean scores 0.24. Any model comparison on raw Δ-Pearson rewards the mean. (2) After centering, a simple co-response prior captures a little real, target-specific signal, concentrated in perturbations whose genes behave like a training gene (complex members). For isolated genes it is near zero, which is what "unseen" in a virtual cell means. (3) A good prior is worth a lot: the same gene's effect in another line gets centered 0.18 and 0.49 on the top-50 genes, so the headroom for context-aware models (E4.1) is large and measurable with this harness.
- **Progress signal met?** Yes: `scripts/run_e44.py` is a harness that scores any predictor on raw and centered metrics with shuffled and cross-line controls; a new model plugs in as one function (`fit_predict`).
- **Next step**: plug GEARS/scFM predictions (and a GenePT-style text prior) into the harness; evaluate with distributional metrics on single cells; split by complex membership to separate "unseen gene with a relative" from "isolated gene".

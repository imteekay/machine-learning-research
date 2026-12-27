# Systema: evaluating genetic perturbation response prediction beyond systematic variation

> Viñas Torné R., Wiatrak M., Piran Z., Fan S., Jiang L., Teichmann S. A., Nitzan M., Brbić M. *Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation*. Nature Biotechnology 44:1050-1059 (June 2026; online 2025-08-25). DOI: 10.1038/s41587-025-02777-8 · Code: https://github.com/mlbio-epfl/systema

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim. Full text read (publisher PDF, main text + Methods; Supplementary Figures not read).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: read
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a diagnosis plus an evaluation framework. It quantifies "systematic variation" (a consistent perturbed-vs-control shift shared by all perturbations in a panel), shows it inflates control-referenced metrics, and proposes re-referencing to the perturbed centroid plus a retrieval-style "centroid accuracy". **(paper)**
- **Why it matters for the virtual cell**: a model that predicts only the average perturbation effect scores high on PearsonΔ. Any claim of "predicts unseen perturbations" needs a metric that cannot be won by the perturbed mean.
- **Main claim**: current methods (CPA, GEARS, scGPT) barely beat a perturbed-mean baseline; scores track the dataset's systematic variation (r = 0.91 to 0.95), and after re-referencing, correlations are low for everyone. **(paper)**

## 2. Problem it solves

- Reports of CPA/GEARS/scGPT success rely on PearsonΔ and PearsonΔ20, both computed against control cells. **(paper)**
- Perturbation panels are not random: Adamson targets ER homeostasis genes, Norman targets cell-cycle/growth genes, and in RPE1 perturbed cells pile up in G1 (46% vs 25% of controls; JS divergence 0.16, chi-squared = 196.35). The shared shift (stress, death, arrest) is predictable without knowing which gene was hit. **(paper)**
- Question: how much of the score is perturbation biology versus panel-wide shift?

## 3. Method

- **Baselines**: *perturbed mean* (average of all training perturbed cells) and *matching mean* for pairs X+Y (average of X and Y centroids; an unseen gene is replaced by the perturbed mean). For singles the two coincide. **(paper)**
- **Systematic variation measure**: average cosine between each perturbation's shift (vs control) and the average perturbation shift. **(paper)**
- **Re-referencing**: replace the control centroid by the *perturbed centroid* O_pert (mean of training perturbation centroids) when forming delta vectors; the reference is configurable (control, origin, perturbed cells). With control reference the mean cosine is 0.41 ± 0.18 across datasets (Adamson 0.76, Norman 0.50, Replogle K562 0.32); with the perturbed centroid it is about -0.06. **(paper)**
- **Centroid accuracy**: for test perturbation X, the fraction of other perturbations Y whose true centroid is farther (Euclidean) from the predicted centroid than X's own true centroid. 1 means the prediction retrieves its own perturbation; compare against the perturbed mean. Also usable with coarse class centroids (low vs high chromosomal instability). **(paper)**
- **Insensitive metrics**: RMSE does not depend on the reference (the reference cancels), so it is not inflated; harder to interpret. **(paper)**
- **Split**: GEARS-style, 25% of perturbations held out, 3 random seeds; Norman two-gene tests split into 0/1/2 seen. **(paper)**

## 4. Data

Ten datasets, three technologies, five cell lines: Adamson, Norman, Replogle K562 genome-wide, Replogle RPE1, Tian CRISPRa and CRISPRi, Xu, three Frangieh conditions (control, co-culture, IFN-gamma). Perturbation counts after processing: Adamson 81, Norman 276, Replogle K562 1,813, RPE1 1,410, Tian 97/181, Xu 198, Frangieh 167 each. GEARS preprocessing (top 5,000 HVGs plus perturbed genes); Replogle subset to the 1,973 strong perturbations, 100 cells per perturbation, 2,500 controls. **(paper)** All are already public (Replogle and Norman are in the repo's dataset list).

## 5. Evaluation and results

- **Simple baselines match deep models (PearsonΔ, unseen single genes)**: the perturbed mean beats everything on every dataset; on PearsonΔ20 it is equal or better everywhere except Frangieh (scGPT wins there). Fig. 1c gives per-dataset tables (CPA is near zero on several datasets); I do not quote cell values because the panel-to-dataset mapping was ambiguous in the extracted text. **(paper, Fig. 1c)**
- **Combinations (Norman, 0 seen)**: matching mean beats all by a wide margin (+11% PearsonΔ over GEARS); scores rise with the number of seen single genes. **(paper)**
- **Score vs systematic variation**: dataset-level correlation of mean cosine with PearsonΔ is 0.91 (fine-tuned scGPT) and 0.95 (GEARS). Subsampling test perturbations by how much systematic shift they carry gives monotonically decreasing PearsonΔ. RMSE shows no such trend. Downsampling RPE1 perturbed cells to match control cell-cycle phase lowered PearsonΔ significantly. **(paper)**
- **After re-referencing**: all baselines get low correlations; scGPT is marginally ahead; on Norman 0/2-seen only GEARS and scGPT are non-negative. Correlation of the new scores with systematic variation drops to 0.21. **(paper)**
- **Centroid accuracy**: averages barely exceed the perturbed mean; fine-tuned scGPT is best overall (Adamson, Norman, Replogle K562). On K562 it better predicts translation-related perturbations. For low-vs-high chromosomal-instability classification, only fine-tuned scGPT is above chance (AUC 0.73). **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: reference-sensitive metrics are noisy for weak perturbations (a few cells flip the shift direction), invariant to effect magnitude, depend on the reference, and Pearson is undefined if a centroid overlaps the reference. Only three methods were benchmarked. Gene-panel heterogeneity is called essential for future data.
- **Weaknesses I see (my take)**:
  - Subtracting the perturbed centroid also removes real shared biology (a pathway truly hit by many perturbations). Report raw and re-referenced scores together.
  - The perturbed mean is estimated from the same training perturbations, so a larger panel changes the reference and the scores; it is not a fixed yardstick.
  - No noise ceiling: low re-referenced correlations conflate "model is bad" with "the measurement cannot support a higher number". See [Reliable perturbations](./reliable-perturbations-ceiling-efficiency.md) and [Shared clones](./shared-clones-random-halves.md); weak perturbations are exactly where the limitation above bites.
  - Mostly immortalized cancer or engineered lines (K562, RPE1, HEK293, iPSC, Ma-Me); generality to primary cells is untested here.
- **What would change my mind**: a model that wins on centroid accuracy and re-referenced Pearson on a panel with low systematic variation (Frangieh) and also beats a noise-ceiling-normalized reference.

## 7. Relevance to my research

- Used in [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md); report raw and re-referenced scores. [E4.1](../04-experiments/perturbation-and-causality/E4.1-context-conditioned-perturbation/README.md) already shows (my result) that on Perturb-Multiome the same-context mean reaches the split-half ceiling on top-50 Pearson (0.71 vs 0.70), so only centered scores separate models, which is Systema's argument seen from the ceiling side.
- Falsifiable mini-experiments (public data):
  1. On Replogle K562 essential plus Norman, compute mean cosine systematic variation per dataset and PearsonΔ of the perturbed mean. *Prediction: PearsonΔ of the mean baseline rises monotonically with systematic variation; fails if rank correlation across the datasets (at least 6) is below 0.6.*
  2. Re-reference with the perturbed centroid and compute centroid accuracy for a ridge/PCA baseline and the perturbed mean on Replogle RPE1 and K562. *Prediction: ridge on a gene embedding exceeds the mean's centroid accuracy; if it does not, the "model beats mean" claim fails at the retrieval level.*
  3. Cell-cycle matching: reproduce the RPE1 downsampling (match G1/S/G2M fractions) and check the PearsonΔ drop for the mean baseline. *Prediction: drop is larger than between two random subsamples of equal size.*

## 8. Related work

[Deep learning vs linear](./deep-learning-vs-linear-baselines.md), [calibrated metrics](./calibrated-metrics-dl-outperform.md) (counter-argument: weighted metrics rescue DL), [PerturBench](./perturbench.md) (rank metric = retrieval idea), [principled evaluation](./principled-evaluation-perturbation.md) (retrieval metrics separate best), [PEREGGRN](./peregrn-expression-forecasting-benchmark.md), [mode collapse](./diversity-by-design-mode-collapse.md).

## Resources

- https://doi.org/10.1038/s41587-025-02777-8 · https://github.com/mlbio-epfl/systema · https://brbiclab.epfl.ch/projects/systema

# Tognetti et al. (2021): breast cancer signaling and drug sensitivity

> Marco Tognetti et al. *Deciphering the signaling network of breast cancer improves drug sensitivity prediction*. Cell Systems (2021), version of record. [DOI](https://doi.org/10.1016/j.cels.2021.04.002) · [Publisher full text](https://www.cell.com/cell-systems/fulltext/S2405-4712(21)00111-3) · [Cytometry data](https://doi.org/10.17632/gvh2vtg86r.1)

**(paper)** = stated in the paper; **(my take)** = interpretation. All scores are author-reported.

- **Roadmap phase:** [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status:** read (main text and STAR Methods for assay and sensitivity evaluation; selected figures and captions, not the full supplement).
- **Read on:** 2026-12-15

## 1. TL;DR

- **What:** measure early signaling dynamics in a breast cancer cell-line panel, fit line-specific signaling models and test whether signaling features predict drug sensitivity. **(paper)**
- **Why it matters:** this is a public perturbation dataset for testing context-specific protein responses, with a different measurement target from Perturb-seq. **(my take)**
- **Main claim:** RNA is the broader sensitivity predictor; dynamic signaling features add predictive value for selected drugs, especially in the modeled pathways. **(paper)**

## 2. Problem it solves

Static abundance can miss how different cell lines respond to the same stimulus. The paper asks whether measured and model-derived features of early signaling help predict independent drug-sensitivity measurements. **(paper)**

## 3. Method

Line-specific dynamic logic-based models summarize signaling. Sensitivity predictors include a modeled edge flux (activity transmitted along a model edge), marker medians and single-cell variability. Static comparators include RNA levels, protein abundance and fitted model parameters. The paper uses Macau, a Bayesian factorization approach, for sensitivity prediction, not a UDE. **(paper)**

## 4. Data

Mass cytometry covers 62 breast cancer lines and five non-tumor breast lines, 34 reported markers, and more than 80 million cells. The panel measures responses over a 60-minute time course following EGF stimulation, with or without kinase inhibitors. Samples at different times do not track the same cell. A separate baseline mass-spectrometry dataset is deposited at [PRIDE PXD017199](https://www.ebi.ac.uk/pride/archive/projects/PXD017199). Drug sensitivity is an independent GDSC readout for 48 overlapping lines. **(paper)**

## 5. Evaluation and results

- **Endpoint:** measured GDSC IC50 across lines for each drug (modeled as negative log IC50 in STAR Methods), not prediction of an unseen signaling trajectory. The sensitivity cross-validation holds out cell lines from training the sensitivity predictor. Dynamic features for the held-out lines come from their measured signaling; this is not prediction without target-line assays. **(paper / my take)**
- **Metric:** Pearson correlation between held-out predictions and measured sensitivity, with a reported success threshold of correlation > 0.3 and FDR < 15% (Figure 4). **(paper)**
- **Breadth versus specificity:** RNA predicted sensitivity for 149 drugs under that threshold; variability, edge flux and marker median individually predicted 19, 9 and 6, respectively. Dynamic predictors were enriched for drugs targeting parts of the modeled network; for example, the authors report that edge flux predicted pictilisib sensitivity where RNA did not reach significance. **(paper)**

## 6. Critical analysis

- A model-derived flux is not a directly measured molecular interaction. A favorable association with IC50 does not identify a causal mediator or validate a patient-level recommendation. **(my take)**
- A held-out IC50 label does not mean the underlying signaling measurements are held out. When testing transfer of the time-course model, exclude treated time series for the target line, rather than copying the sensitivity evaluation. **(my take)**
- The dataset size in cells does not increase the number of independent lines for uncertainty estimation. **(my take)**

## 7. Relevance to my research

Use the [dataset entry](../03-data/datasets.md#tognetti-breast-cancer-signaling) to scope a possible protein-level extension to the [causal proposal](../00-plan/proposals/causal-research-proposal.md). First inventory pretreatment inputs and matched conditions across lines. A new experiment would predict held-out trajectory changes; reproducing the paper's IC50 task would answer a different question. **(my take)**

## 8. Related work

[Sousa thesis](sousa-2025-hybrid-signaling-thesis.md) uses this resource for a pERK-focused case study in AU565. [E6.4](../04-experiments/closed-loop-and-translation/E6.4-multistep-rollouts/README.md) is a repo example of separating perturbation-specific dynamics from shared trends in another assay.

## Resources

[Processed and raw cytometry](https://doi.org/10.17632/gvh2vtg86r.1) · [Synapse release](https://www.synapse.org/Synapse:syn20825065). Dataset files were not downloaded, and availability of individual contrasts has not been audited.

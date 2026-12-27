# Harmonised benchmarking: six single-cell and spatial FMs under one framework

> Chen, Zahedi, Chhuo, Nguyen, BaghGolshani, Beheshti, Grosser, Yang, Farbehi, Lovell, Argha, Porntaveetusm, Vafaee, Ye & Alinejad-Rokny. *Harmonised benchmarking of foundation models for single-cell and spatial transcriptomics reveals context-dependent generalisation*. arXiv preprint (2026; v1 19 Jul, v2 17 Sep). DOI/arXiv: 2607.17227 · Code: [iced-soda/FM-benchmark](https://github.com/iced-soda/FM-benchmark)
>
> PDF not downloaded into `../papers/`.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: read (full text extracted from the PDF; supplementary tables and the repo not opened)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a benchmark of six FMs (Nicheformer, CellPLM, scGPT-spatial, GenePT, scELMo, Novae) on scRNA-seq, spatial transcriptomics and Perturb-seq, covering zero-shot and continually pretrained clustering, supervised annotation, marker-gene concordance and perturbation prediction **(paper)**.
- **Why it matters for the virtual cell**: it is a direct test of whether one representation serves cell identity, tissue structure and perturbation response. It shows these are separate axes of performance.
- **Main claim**: no model dominates; rankings flip with modality, preprocessing, tokenisation, prior, domain shift and metric. Expression-trained cell-level transformers lead on cell identity, spatial/graph-aware models on tissue structure, language-derived gene embeddings on some perturbation metrics **(paper)**.

## 2. Problem it solves

Prior evaluations cover one model, one modality or one task (perturbation, label transfer, annotation), so there is little guidance on which models generalise across both scRNA-seq and spatial data **(paper)**. The authors want a shared preprocessing and metric framework to separate effects of pretraining data, tokenisation unit and spatial inductive bias **(paper)**.

## 3. Method

- Model panel chosen to span design principles: language-derived (GenePT, scELMo), expression-trained transformers (CellPLM, scGPT-spatial), spatial (Nicheformer, Novae) **(paper)**.
- Zero-shot: embeddings, then matched Leiden clustering with resolution tuned so cluster count equals the number of labels; ARI, NMI, silhouette **(paper)**.
- Continual pretraining: two self-supervised epochs per dataset with each model's default objective, then re-cluster **(paper)**.
- Supervised annotation: fine-tune/adapt on labels, shared stratified held-out test set; accuracy, macro F1, PR-AUC, ROC-AUC, confusion matrices **(paper)**.
- Marker concordance: top 20 Wilcoxon DE genes per cluster vs per ground-truth domain; overlap counts and Jaccard **(paper)**.
- Perturbation: GEARS-style scGPT evaluation; GenePT-w and scELMo gene embeddings fed into a shared GEARS decoder; CellPLM and scGPT-spatial also evaluated. Nicheformer and Novae excluded (no comparable workflow) **(paper)**. Pearson Delta DE treated as the primary biological readout **(paper)**.

## 4. Data

- scRNA-seq: ATAA (aortic wall), HS (dendritic-cell states, 7 labels), BMMC (45 haematopoietic populations) **(paper)**.
- Spatial: HBCA1 breast cancer, MHPC hippocampus, MOSTA E9.5 embryo; SEAAD MERFISH brain atlas for supervised annotation **(paper)**.
- Perturb-seq (K562): Adamson, Norman, Replogle genome-scale CRISPRi **(paper)**.
- All are existing public datasets, so nothing to add to [datasets](../03-data/datasets.md) beyond checking the SEAAD and MHPC entries.

## 5. Evaluation and results

- Zero-shot ATAA: scGPT-spatial ARI 0.87, CellPLM 0.82, GenePT-w 0.50. HS: scGPT-spatial 0.47, CellPLM 0.41, Nicheformer and GenePT-w 0.21. BMMC: scELMo best ARI (0.50), CellPLM best NMI (0.69), GenePT-w ARI 0.12 **(paper)**.
- Spatial zero-shot: scELMo best ARI on HBCA1 (0.35), Novae best NMI (0.46); MHPC agreement low for all (best ARI 0.13, CellPLM); MOSTA best ARI 0.26 (CellPLM) **(paper)**.
- Continual pretraining is selective: scGPT-spatial HS ARI 0.47 to 0.68; Nicheformer HS ARI 0.21 to 0.14; CellPLM BMMC drops slightly **(paper)**.
- Annotation: ATAA saturated (Nicheformer, CellPLM, scGPT-spatial all 0.97 accuracy). BMMC CellPLM 0.86 accuracy and 0.73 macro F1. Novae on SEAAD 0.30 accuracy, 0.03 macro F1 (representation scale mismatch) **(paper)**.
- Perturbation: global Pearson about 0.98-0.99 for every model, so it does not discriminate. Pearson Delta DE on Norman: GenePT-w 0.7389, scELMo 0.7032. Replogle is hardest, best Pearson Delta DE 0.4604 (CellPLM) **(paper)**.
- Baselines: the paper reports no PCA/HVG baseline for clustering and no mean/additive/linear baseline for perturbation in the text I read **(my take, from absence in the text)**.

## 6. Critical analysis

- Limitations (paper): conventional clustering metrics penalise anatomically plausible continuous structure (hippocampus); DEG concordance depends on tissue size and annotation granularity; Novae's annotation failure is framed as a task/scale mismatch, not a model failure.
- Weaknesses I see (my take): (a) the panel excludes the strongest simple baselines, so "model X beats model Y" does not tell us whether either beats PCA or an additive model; this is exactly the gap [simple-models-beat-scfms](simple-models-beat-scfms.md) and [zero-shot-scfm-limitations](zero-shot-scfm-limitations.md) flag. (b) Global Pearson of 0.98-0.99 across all models shows the metric is dominated by the control mean. (c) Two epochs of continual pretraining is one fixed protocol, so "Nicheformer degrades" may be a protocol artefact. (d) Matching Leiden cluster count to label count favours models whose geometry already agrees with the labels. (e) Few datasets per regime (three and three), so rankings may not be stable.
- What would change my mind: adding PCA/HVG and additive/mean baselines and finding the FMs still lead on the same tasks; or seed/bootstrap intervals showing the rank flips are within noise.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: supports the premise that the generative and spatial modules need different representations rather than one generic encoder, and that perturbation evaluation must use delta metrics.
- Hypotheses worth testing:
  1. On Norman and Adamson, an additive/mean-delta baseline reaches within 0.05 of GenePT-w on Pearson Delta DE. Falsified if the gap is larger. Public data, GEARS preprocessing; metrics via [perteval-scfm](perteval-scfm.md) conventions.
  2. On ATAA/HS/BMMC (CELLxGENE), HVG+PCA with Leiden matched to label count scores within 0.05 ARI of CellPLM and scGPT-spatial zero-shot. Falsified if FMs beat PCA by more than that on HS (fine states).
  3. The Nicheformer drop under continual pretraining is protocol-dependent: repeating on HS with 1, 2 and 5 epochs and a lower learning rate. Falsified if ARI stays below zero-shot at all settings.
  4. A spatial-smoothing baseline (average PCA over k nearest spots) matches Novae NMI on MOSTA E9.5. Falsified if Novae wins by more than 0.05.

## 8. Related work

- Zero-shot weaknesses of scFMs: [zero-shot-scfm-limitations](zero-shot-scfm-limitations.md); simple baselines: [simple-models-beat-scfms](simple-models-beat-scfms.md); perturbation metric design: [perteval-scfm](perteval-scfm.md).
- Spatial multi-scale FM: [stofm](stofm.md); models benchmarked here: [nicheformer](nicheformer.md), [novae](novae.md), [scgpt-spatial](scgpt-spatial.md); decoder used: [gears](gears.md).
- Companion benchmark with a pipeline focus: [unified-framework-benchmark-scfms](unified-framework-benchmark-scfms.md).

## Resources

- arXiv: https://arxiv.org/abs/2607.17227
- Code: https://github.com/iced-soda/FM-benchmark
- Data availability docs: https://benchmarkst-reproducibility.readthedocs.io/en/latest/Data%20availability

## Tested in E2.5

[E2.5](../04-experiments/measurement-and-batch-effects/E2.5-zero-shot-batch-leakage/README.md): frozen Geneformer V1-10M has leakage per purity 0.773 vs 0.800 for PCA, no real batch robustness.

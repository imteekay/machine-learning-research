# geneRNIB: a living benchmark for gene regulatory network inference without a true network

> Nourisa J., Passemiers A., Kalfon J., Stock M., Zeller-Plumhoff B., Cannoodt R., Arnold C., Tong A., Hartford J., Netea M. G., Scialdone A., Cantini L., Moreau Y., Raimondi D., Li Y., Luecken M. D. *geneRNIB: a living benchmark for gene regulatory network inference*. bioRxiv 2025.02.25.640181 (first posted 2025-03-01; the version I read is a later revision, figure paths dated May 2026; preprint, not peer reviewed). DOI: 10.1101/2025.02.25.640181 · Code: openproblems-bio/task_grn_inference (MIT), janursa/genernbi_supp

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read through the fetch tool's extraction of the bioRxiv full text: characters 0 to 200,000 of about 317,000 (main text, most Methods and early supplementary notes). The last ~117,000 characters (later supplementary notes) were not read. Numbers quoted are from the extraction, not cross-checked against the PDF.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models) (attention-based GRNs from scFMs), [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (about 63% of the text; remainder is supplementary notes)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a continuously updated benchmark on Open Problems that scores inferred TF-to-gene networks with eight metric groups (11 metrics) over 11 perturbation datasets, without requiring a gold-standard network. **(paper)**
- **Why it matters for the virtual cell**: "does the model know regulation" needs a test; this gives predictive and orthogonal metrics plus controls and applicability screens, so a GRN extracted from an scFM can be scored credibly against classical baselines.
- **Main claim**: simple expression-only methods (GRNBoost2, plain Pearson correlation) generally match or beat multi-omic methods and foundation models. **(paper)**

## 2. Problem it solves

No ground-truth regulatory network exists, proxies (ChIP-seq, curated databases) overlap little (ChIP-seq TF-target overlap across sources 0.06 to 0.15), and prior benchmarks were simulation-based, small-gene-set or sensitive to metric choice. geneRNIB evaluates context-specifically: inference and evaluation data come from non-overlapping perturbations or time points of the same biological context. **(paper)**

## 3. Method

- Predictive metrics: Regression (do the GRN's regulators predict target expression), SEM (structural equation model of steady-state expression, new), Virtual cell (GRN structure inside a neural network predicting unseen perturbation pairs, new). Orthogonal: Wasserstein distance of target-expression shift after TF perturbation, TF recovery (identify the perturbed TF from downstream effects), Replicate consistency (new), TF binding (ChIP-seq agreement), Gene set recovery (pathway enrichment among targets). **(paper)**
- Quality control per dataset-metric pair: Positive Control must beat Negative Control, the coefficient of variation across methods must exceed 0.2, and the best score must beat the negative control and a metric-family minimum. Regression and gene set recovery passed in all 11 datasets; Virtual cell passed in 3. **(paper)**
- Controls: Positive Control = top 50,000 Pearson edges among known TFs computed on the evaluation data (an upper bound that leaks by design); baseline = same from inference data; Negative Control = random binary edges at 0.98 sparsity with matched TF count. Scores are rank-normalized, so they are relative. **(paper)**
- Methods (12): Positive/Negative control, Pearson; transcriptomic GRNBoost2, SCENIC, Portia, PPCOR, scPRINT, Geneformer, scGPT; multiome SCENIC+, CellOracle, GRaNIE, scGLUE, FigR. FM networks come from attention matrices: final layer for scGPT, layer-averaged for Geneformer and scPRINT; scPRINT only on OPSCA, Norman, Replogle (needs raw counts). **(paper)**

## 4. Data

Eleven datasets, about 13 million cells: nine transcriptomic (Replogle, Nakatake, Norman, Xaira-HEK293T, Xaira-HCT116, 300BCG, SoundLife, SoundLife:Vaccine, ParseBioscience) and two multiome (OPSCA, MSCIC); perturbations include knockouts/knockdowns/overexpression, drugs, cytokines, bacterial stimulation, vaccination. Mostly cell lines or primary cells; only the multiple myeloma precursor (MMP) case study is primary tissue. **(paper)** For [datasets](../03-data/datasets.md): Norman and Replogle are already used in this project's Phase 4.

## 5. Evaluation and results

- Overall: GRNBoost2, Pearson correlation, Portia and SCENIC+ rank highest (excluding the positive control); GRNBoost2 first in 10 of 11 datasets. Pearson leads WS distance and TF recovery; GRNBoost2 leads SEM and gene set recovery; CellOracle leads TF binding. **(paper)**
- Foundation models: Geneformer highest among FMs and intermediate overall; scGPT and scPRINT scores were not in the text I read. Expression-only methods match or beat multiome methods (SCENIC and SCENIC+ below GRNBoost2; GRaNIE and FigR below Pearson). **(paper)**
- Metric validity: Regression favored Pearson only because it produces denser networks and the advantage vanished after standardization. Gene-wise scores correlate 0.57 to 0.89 across models but TF-wise scores only 0 to 0.44. Permuting edges lowers scores, while permuting sign or weight barely does. **(paper)**
- Preprocessing: pseudobulking per group consistently hurts; KNN imputation generally hurts; metacells and MAGIC are dataset-dependent. **(paper)**
- Cost: Pearson under 30 min; GRNBoost2 6.7 h and 28.9 GB; SCENIC+ 16 h and 776 GB. **(paper)**
- MMP case: GRNBoost2 recovered all 45 curated TFs; SCENIC+ missed 9, CellOracle 2, GRaNIE 21. **(paper)**
- Baselines: Pearson correlation and positive/negative controls; strong and appropriate.

## 6. Critical analysis

- Limitations (paper): except TF binding, metrics do not separate direct regulation from indirect cascades; sign and confidence of regulation poorly captured; SEM and Virtual cell struggle with out-of-distribution genetic perturbations; assumes GRNs transfer across perturbations (may fail for drugs); multiome analysis assumes accessibility is constant between inference and evaluation; single GRN per dataset misses cell-type-specific structure; motif/skeleton filtering helps TF-binding metric circularly; CellOracle gives promoter-only edges here.
- Weaknesses I see (my take): (a) predictive metrics reward co-expression-like networks that predict target expression, i.e. correlation, which is exactly what GRNBoost2/Pearson learn, while causal regulation is not separated (compare [SAEs on scFMs](./scfm-sparse-autoencoders.md) finding little regulatory logic); (b) attention matrices are a debated GRN readout ([attention edges have no value](./attention-edges-no-value.md)), so FM failure may reflect the readout, not the model; (c) rank normalization hides absolute performance; (d) I did not read the final supplementary notes, so extra robustness analyses may exist.
- What would change my mind: an intervention-anchored metric (held-out CRISPR knockout of the TF) on which FM-derived GRNs beat Pearson.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): E0.2 (TF-knockout targets), E0.5 (co-expression vs intervention) and E2.3 (scFM SAE: pathways vs regulation). geneRNIB provides a ready scorer and controls.
- Hypotheses worth testing (public: Replogle K562 essential, Norman):
  - **H1 (E0.5)**: on Replogle K562, a plain Pearson-correlation GRN scores within 10% of GRNBoost2 on the TF-recovery metric, and a scGPT attention-derived GRN scores below Pearson. Null: the FM network beats Pearson by more than 10%.
  - **H2 (density confound)**: matching edge counts (top-k equal across methods) removes Pearson's regression advantage. Null: advantage remains, so it is not density.
  - **H3 (E2.3 link)**: SAE-feature-derived TF-target lists from Geneformer score above random but below Pearson on gene set recovery, and at chance on TF recovery. Null: they match Pearson on TF recovery.

## 8. Related work

[SAEs on scFMs](./scfm-sparse-autoencoders.md), [attention edges have no value](./attention-edges-no-value.md), [CellOracle](./celloracle.md), [SCENIC+](./scenic-plus.md), [Norman 2019](./norman-2019-genetic-interactions.md), [Replogle 2022](./replogle-2022-genome-scale-perturb-seq.md), [perturbation evaluation: principled](./principled-evaluation-perturbation.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.02.25.640181 · https://github.com/openproblems-bio/task_grn_inference · https://openproblems.bio/

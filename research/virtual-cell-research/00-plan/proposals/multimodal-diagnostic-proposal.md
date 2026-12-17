# Master's research proposal: Multimodal blood-based models for early cancer detection, and what they encode

**Research question.** Does a multimodal model over blood-derived molecular data (cell-free DNA methylation, fragmentation and sequence, plus cfRNA and plasma proteins where paired data exist) detect early-stage cancer better than the best single modality and clinical variables in held-out cohorts, and do its internal features correspond to tumor biology rather than to batch, age or center?

Status: draft for discussion, nothing sent or registered. Conventions: **(paper)** = stated by the source; **(search)** = seen only in a web-search snippet or abstract, not read in full, verify before citing; **(my take)** = my inference.

This proposal is an alternative to [research-proposal.md](research-proposal.md), [causal-research-proposal.md](causal-research-proposal.md) and [unified-masters-proposal.md](unified-masters-proposal.md). It keeps their protocol habits (unit of analysis, coverage audit, negative controls, held-out units, predeclared decision rules) and the modular idea of the unified proposal, and changes the target: a clinical label instead of a perturbation response.

## Motivation and contribution

**Why a diagnostic target.** The central difficulty of virtual-cell work is that "the model learned biology" is hard to confirm: scores can rise through shortcuts, and the repo's own results show this. A clinical label gives an external check that a perturbation benchmark lacks: either a model separates early cancer from healthy in a cohort it never saw, or it does not. A model that does so for the right reasons has encoded something real about tumor biology. That makes diagnosis a controlled first step toward the larger goal, a virtual cell built from modules that each encode a layer of biology (sequence, chromatin, expression, protein, perturbation).

**Why a blood sample.** A plasma draw carries several readouts of cells elsewhere in the body **(my take, general knowledge)**: cell-free DNA (mutations, methylation, fragment lengths, end motifs, nucleosome footprints), cell-free RNA, circulating proteins, and, from the cellular fraction, blood-cell RNA. Two corrections to keep the design honest:

- Methylation, fragmentomics, end motifs and copy number all come from **the same cfDNA sequencing**, so they are paired by construction. This is the realistic "multimodal" core for a Master's.
- DNA, RNA and protein from one patient need different tubes and assays. Paired cohorts are rare and small, and the best ones are often held by companies. Protein and RNA are an extension that depends on a collaborator.

**What the literature and this repo suggest about expectations.**

- cfDNA methylation was the most promising single feature class in a head-to-head comparison of MCED approaches (Jamshidi et al., Cancer Cell 2022) **(search)**. Early-stage sensitivity is the weak point: one 2026 deep-learning study on shallow WGS of 2,063 plasma samples reports stage I–II sensitivity at 95% specificity of 31% (XGBoost) and 21% (CNN) **(search)**.
- Multi-omics biomarkers were not superior to clinical variables for pan-cancer screening in UK Biobank **(search)**. So clinical variables are a mandatory baseline.
- Random cross-validation can overstate performance when batch, center or processing date correlates with the label **(search)**: a colorectal cfDNA study reran evaluation by age, batch and processing date.
- In this repo, scFM features did not beat a simple IFN-γ score for patient response in a 19-patient cohort ([E6.1](../../04-experiments/E6.1-clinical-value-of-cell-features/README.md)), and a published evaluation also found little advantage of scFMs for cancer outcomes ([note](../../02-paper-notes/scfm-cancer-outcomes-evaluation.md)). SAEs on scFMs found organized biology but only 3 of 48 TFs with regulatory responses ([note](../../02-paper-notes/scfm-sparse-autoencoders.md), [E2.3](../../04-experiments/E2.3-scfm-sae-pathways-vs-regulation/README.md)).

**Proposed contribution.** (1) A leave-one-cohort-out evaluation protocol that separates tumor signal from batch, age and center, for cfDNA-based models. (2) A test of whether adding biological encoders (DNA language-model embeddings, tissue-of-origin or chromatin priors) improves early detection beyond hand-crafted features. (3) An interpretability analysis that distinguishes *decodable* from *used*: features are accepted as biology only if they align with annotation, change the output when intervened on, and are not explained by confounders. A null result is useful: it says which encoder not to build into a virtual cell and where the data cannot tell.

## What is already being researched

External work, from web searches this session (most items read at abstract level; verify details before relying on them). Links are in the reading list below.

| Area | State | Evidence level |
|---|---|---|
| **cfDNA fragmentomics** | DELFI (Cristiano 2019): 236 patients, 7 cancer types, 245 healthy; sensitivities 57% to >99% at 98% specificity; tissue-of-origin narrowed in 75% of cases (paper abstract). A 2025 Nature Medicine paper on multidimensional fragmentomics for multi-cancer detection | read abstract |
| **cfDNA methylation** | cfMeDIP-seq (Shen 2018) and the CCGA program; WGBS outperformed WGS and targeted sequencing in the first CCGA substudy; a 2026 Nature Cancer pan-cancer cfMeDIP resource of 1,294 samples from nine studies | search |
| **Multimodal cfDNA** | SPOT-MAS (methylation + fragmentomics + CNV + end motifs; 5 cancers, 738 patients, 1,550 controls; sensitivity 72.4% at 97.0% specificity); Fate-AI (knowledge-informed fragmentomics + methylation, claims better generalization) | search |
| **Foundation-model approaches** | cfRNA FM on raw reads (~2.5B parameters, medRxiv, early-stage AUCs ~88-91% for four cancers, RNA only); Exai-1, a multimodal small-cfRNA generative model (>13,000 samples); cfDNA with DNA-FM embeddings and attention-based multiple-instance learning (ICML 2026, 4,394 samples); ACID, a language model on raw cfDNA reads (2024) | search |
| **Proteomics** | Pan-cancer plasma proteomics, 1,477 patients, 12 cancers (Nature Communications); 29 proteins linked to new cancer diagnoses in 456 symptomatic patients; multi-omics not superior to clinical variables in UK Biobank | search |
| **Industry** | Omnii-1 (Radical Numerics, Oct 2026): multimodal genome language model; reports 5hmC cfDNA variant-effect agreement r=0.854 across 250 QTLs in 32 held-out patients; **no confidence intervals, no paper, weights not released** | read vendor page |
| **Interpretability of genomic models** | Evo 2 SAE features track exon-intron boundaries and prophage regions; Nair et al. (ICML 2026): SAE features beat raw embeddings in 42 of 55 genomic-concept evaluations; SAEs on small gene LMs recover TF motifs | search |
| **Evaluation pitfalls** | Genomic models are hard to compare (GENEB, 40 models, 100 tasks); blind spots in Evo 2 variant effects; Enformer fails to predict expression across individuals (repo note) | search + repo |

**Possible gaps (my take, from limited search; needs a systematic literature search before claiming novelty):**
- I did not find a study that puts cfDNA, cfRNA and proteins into one foundation model.
- I did not find interpretability work applied to cfDNA diagnostic models with causal intervention and confounder tests.
- Confounder-aware, leave-one-cohort-out reporting seems uncommon in the papers I saw.

**Already in this repo** (reuse, do not redo): [multimodal FMs in cell biology](../../02-paper-notes/multimodal-foundation-models-cell-biology.md), [multimodal transformers for genomics](../../02-paper-notes/survey-multimodal-transformers-genomics.md), [compositional FMs](../../02-paper-notes/survey-compositional-fm-cell-biology.md), [AlphaGenome](../../02-paper-notes/alphagenome.md), [Borzoi](../../02-paper-notes/borzoi.md), [genomic benchmarking](../../02-paper-notes/genomic-language-benchmarking-livingmodels.md), [DNALLM-Mark](../../02-paper-notes/dnallmmark.md), [Enformer across individuals](../../02-paper-notes/sasse-2023-enformer-per-individual.md), [pretraining contamination](../../02-paper-notes/sc-pretraining-contamination-scontam.md), [SAEs on scFMs](../../02-paper-notes/scfm-sparse-autoencoders.md), experiments E2.3, E2.3a, E4.4 (target or shortcut), E6.1. cfDNA and liquid biopsy are a domain not yet tested in the repo.

## Shared protocol

- **Unit and splits.** The unit is the patient (or sample, where one sample per patient). Hold out whole **cohorts or centers** (leave-one-cohort-out) as the primary split. Never place samples from one patient on both sides. Report random k-fold only as a contrast, to show how much it overstates.
- **Coverage audit before training.** Map `cohort × center × assay × modality × cancer type × stage × age × sex × smoking × batch × collection date`. Identify confounding between label and batch, and modalities with no paired controls. Set inclusion rules from metadata, not from test performance.
- **Baselines (always).** Clinical variables alone (age, sex, smoking, others available); each single modality alone with a regularized linear model and gradient boosting; best-of-single; late fusion (stacked); a published-method reimplementation where code exists. A model must beat the **best of these**, not a weak one.
- **Negative controls.** Label shuffling; a **batch-only classifier** (predict the label from center, date and processing variables alone: if it works, the data leak the label); an **age-only classifier**; a modality ablation with the feature view shuffled across patients.
- **Foundation-model modules.** Frozen encoders plus a trained fusion head, since labeled early-stage data are too few to pretrain. A checkpoint with uncertain pretraining overlap with the test cohort cannot support a generalization claim; audit first and exclude if needed.
- **Metrics and decision rules.** Fixed before inspecting test cohorts: sensitivity at 95% and 99% specificity, by stage (I–II reported separately from III–IV); AUROC as secondary; positive predictive value at a stated screening prevalence; calibration; tissue-of-origin accuracy where labeled. Uncertainty by bootstrapping over patients, reported per held-out cohort, not pooled into one number. Thresholds are set on training data only. A gain smaller than the interval, or present only in one cohort, does not count.
- **Interpretability protocol ("decodable is not used").** (1) Probes against known biology: tissue of origin, nucleosome/chromatin footprints, tumor-hypomethylated regions, TF motifs. (2) Sparse-autoencoder features on selected layers, annotated against external resources, following the concept-F1 approach of recent genomic-SAE work. (3) **Interventions**: ablate or steer a feature and check that the output changes in the direction biology predicts. (4) **Shortcut test**: how well do the same features predict age, sex, batch or center. **Claim rule:** a feature or set counts as encoding tumor biology only if it aligns with annotation in a held-out cohort **and** its intervention changes the output as predicted **and** it is not better explained by a confounder.
- **Data governance.** Public, de-identified data first. Patient-level clinical data need ethics approval and LGPD handling through the partner institution; no names, IDs or other identifiers in files. Ethics lead time is unknown: start the process in the first months if a collaborator cohort is planned.

## Experiments

### E0 — Controlled mixtures: Do the protocol and the interpretability recover a planted tumor signal?

- **Why:** without a known answer, a good score cannot be told from a shortcut, and an interpretability method cannot be validated.
- **Design (my take, needs checking):** build semi-synthetic samples by mixing tumor-derived profiles (methylation, fragment-length distributions) into real healthy cfDNA profiles at known fractions, from a small fraction up to a large one, with and without an injected age or batch effect that correlates with the label in training and reverses in a test cohort.
- **Hypothesis:** fusing two views helps only where each single view is near its detection limit and their errors are independent; with a reversed batch effect, models that rely on the batch lose performance while models using the planted signal do not.
- **Expected outcome:** the fusion gain appears in a band of intermediate tumor fractions and disappears when views are correlated; the interpretability analysis flags batch-tracking features in the reversed setting.
- **Metrics and decision rule:** sensitivity at fixed specificity against tumor fraction per view and for fusion; recovery of the planted signature by probes. **Refuted if** fusion never beats the best single view, or if the interpretability protocol cannot separate planted signal from injected batch. This checks the protocol under known conditions; it does not show learning of real biology.

### E1 — Single-modality benchmark: How much does random CV overstate cross-cohort performance?

- **Why:** this sets the bar and tests the premise that confounding inflates reported results.
- **Design:** public cfDNA methylation and fragmentomics cohorts (to be audited; candidates include the pan-cancer cfMeDIP resource). Single-view models and clinical baseline, evaluated by random k-fold, confounder-stratified CV and leave-one-cohort-out.
- **Hypothesis:** performance falls from random CV to leave-one-cohort-out, and a batch-only or age-only classifier performs above chance.
- **Expected outcome:** a clear gap between random and cohort-held-out estimates; methylation at least as good as fragmentomics, in line with the published comparison.
- **Metrics and decision rule:** sensitivity at 95%/99% specificity by stage, per held-out cohort. **Refuted if** the gap is within the interval across cohorts (then the cohorts are well harmonized and the premise does not hold for these data), which is a useful finding in its own right.
- **Progress signal:** a reproducible harness that evaluates any model on the three split types.

### E2 — Does a sequence encoder add information beyond hand-crafted features?

- **Why:** this isolates the contribution of a biological encoder, the thing a foundation-model route would add.
- **Design:** represent cfDNA fragments with frozen DNA language-model embeddings, aggregate with attention-based multiple-instance learning (the approach in the ICML 2026 cfDNA work **(search)**), and compare with hand-crafted features (fragment length, end motifs, methylation) under the same splits and capacity. Open-weight models only; check licensing and pretraining overlap first.
- **Hypothesis:** embeddings add early-stage signal beyond hand-crafted features, mostly at low tumor fractions.
- **Expected outcome:** a small or no gain at stage I–II, given how strong simple fragment features are. A null result is plausible.
- **Metrics and decision rule:** paired difference in sensitivity at fixed specificity over hand-crafted features, per held-out cohort. **Refuted if** the embedding model does not beat gradient boosting on hand-crafted features, or only does so when batch is preserved.

### E3 — Multimodal fusion: Does combining views beat the best single view in a new cohort?

- **Why:** this is the main hypothesis: multimodal encodings carry complementary biology.
- **Design:** modular encoders (methylation, fragmentomics, sequence embedding; protein and cfRNA modules only if a paired cohort is available) with a trained fusion head. Compare early fusion, late fusion and cross-attention fusion against best-of-single and clinical baseline. If paired protein/RNA data are not accessible, restrict to the cfDNA views (paired by construction) and treat proteins/RNA as an extension.
- **Hypothesis:** fusion beats the best single view at stage I–II and 95% specificity in a held-out cohort, and the gain is not removed by the batch-only control.
- **Expected outcome:** a modest gain; the gain shrinks under leave-one-cohort-out. Given the UK Biobank finding that multi-omics did not beat clinical variables **(search)**, the clinical baseline may close part of the gap.
- **Metrics and decision rule:** paired sensitivity difference per held-out cohort, with intervals over patients. **Refuted if** fusion ≤ best single view or clinical baseline in the held-out cohorts.

### E4 — Interpretability: What does the fusion model encode, and is it used?

- **Why:** the core of the thesis. Accuracy alone does not show that biology was encoded.
- **Design:** apply the interpretability protocol to the E3 model: probes, SAE features on intermediate layers, ablation/steering, and the shortcut test against age, sex, batch and center.
- **Hypotheses:** H4a, some features align with known biology (tissue-of-origin markers, nucleosome and chromatin footprints, TF motifs). H4b, intervening on these features changes the output in the predicted direction. H4c, some high-attribution features track age or batch instead.
- **Expected outcome:** partial support, as in the repo's scFM SAE results (organized biology, little regulatory logic) and the genomic-SAE literature (motifs and gene structure recovered) **(search)**: features align with annotation but only a minority pass the intervention test, and some high-attribution features are confounded.
- **Metrics and decision rule:** concept-annotation F1 per feature; effect of ablation on the output logit; fraction of top features predicted by confounders better than by tumor status. Apply the claim rule. **Refuted (for "the model encodes tumor biology") if** no feature passes all three conditions in a held-out cohort.

### E5 — Transfer across cancer types and centers (the OOD test)

- **Why:** ties the thesis to the transfer ladder of the unified proposal. If the model encoded shared tumor biology, detection should carry to a cancer type it did not see.
- **Design:** train on some cancer types and test on a held-out type (cancer versus healthy), and leave one center out. Compare shared-signal features (for example global methylation or fragment-size shifts) against type-specific features.
- **Hypothesis:** shared-signal features transfer to unseen types; type-specific features do not.
- **Expected outcome:** partial transfer, strongest for cancers with large tumor fractions.
- **Metrics and decision rule:** sensitivity at fixed specificity on the unseen type, by feature group. **Refuted if** performance on unseen types is at chance for all feature groups, or equals the within-type result (then the test is not discriminating).

### E6 (optional) — Virtual-cell bridge: Do single-cell references improve tissue-of-origin?

- **Why:** cfDNA carries the footprint of the cells it came from, so tissue-of-origin is an inverse problem over cell states. This links the diagnostic work to the virtual-cell models of the repo.
- **Design (my take, needs checking):** test whether adding single-cell chromatin or expression references as priors (or embeddings from the repo's single-cell models) improves tissue-of-origin prediction over a methylation atlas alone, in a held-out cohort.
- **Hypothesis:** single-cell priors improve tissue-of-origin for cell types poorly covered by bulk atlases.
- **Refuted if** there is no gain over the methylation atlas baseline.

### E7 (optional) — External or prospective-style validation with a clinical partner

A collaborator provides an independent cohort or runs an assay on a small set of samples. Included only if a partner offers it; costly and slow.

**Optional extensions.** A modality-ladder analysis (add one view at a time) as a design rule for multimodal models; protein and cfRNA modules if a paired cohort is secured. These become formal experiments only after their targets, hypotheses and decision rules are specified.

## What this gives the virtual-cell goal

- A **protocol** for deciding whether any module encodes real biology: held-out units, shortcut controls, intervention tests, and a claim rule.
- A **comparative answer** about which encoders (sequence embedding, chromatin prior, hand-crafted features) are worth putting into a multimodal core, with a negative result as a valid outcome.
- A **modular template**: frozen encoders plus a fusion head with measured contribution per module, reusable for perturbation and spatial modules later.
- A **bridge** to the transfer ladder (E5) and, optionally, to single-cell references (E6).

## Timeline within the 48-month ceiling

Rules from `usp-masters-prep/requirements.md`: deposit within 48 months, no extension; qualification registration within 15 months and exam within 90 days; English proficiency within 21 months; 96 credits. Target defense around month 36 (to confirm; 48 is the ceiling, not the plan).

| Months | Work | Deliverable |
|---|---|---|
| 1–12 | Coursework; systematic literature search; data inventory and coverage audit; start ethics process if a partner cohort is planned; E0 harness; E1 pilot | Results for qualification |
| 12–18 | Qualification (register by month 15) | E0 done, E1 on public cohorts |
| 14–26 | E1 full, E2, E3 | Cross-cohort benchmark, encoder and fusion results |
| 24–32 | E4, E5 | Interpretability and transfer results |
| 30–36 | E6/E7 if feasible; synthesis; writing; paper submitted | Defense about month 36 |
| 37–48 | Buffer, no planned work | Hard ceiling |

## Alignment with advisors

All fit statements rest on titles, abstracts and public pages. **None of the advisors profiled lists cfDNA or liquid-biopsy work in the sources I read.** Lattes pages were not opened.

| Advisor | Where this proposal touches their work | Gap | Role |
|---|---|---|---|
| **Hashimoto** (IME-USP) | Co-coordinates the AI-for-diagnosis-and-prediction module of INCT-OPTIT (precision oncology); deep learning with graphs for cancer pathway interactions; HPC at Santos Dumont; interest in logic-based, extractable models (Boolean rules could serve interpretation) | Methods are Boolean networks and imaging, not multi-omics or foundation models; IME director 2025–2026, availability from 2027 unknown | Strongest fit for the clinical-AI side; candidate primary |
| **Chiavegatto** (FSP-USP) | ML for health prediction, dataset shift, multicenter generalization, fairness; his 2025 review on detecting and mitigating dataset shift matches the protocol (leave-one-cohort-out, calibration, prevalence) | No omics | Strongest fit for evaluation; collaborator or co-advisor |
| **Fujita** (IME-USP) | Statistics, confounding, causal inference, network comparison; health cohorts | No cfDNA or foundation-model work found; recent focus is graph statistics and finance | Fit for E0, E4 (shortcut and causal tests); candidate primary or co-advisor |
| **Soler** (IME-USP) | Statistical genetics, mixed models, family and cohort data | No modern ML found | Collaborator for batch/center effects and variance components |
| Clinical and genomics partners (to explore) | Galante (Sírio-Libanês) and Tojal da Silva (A.C.Camargo) work in cancer genomics inside cancer hospitals; Nakaya in systems immunology | Cohort access is a hypothesis, not verified | Possible source of cohorts and biological review |

Only one advisor can be formal. Whether the program accepts a formal co-advisor is unverified; ask the secretariat. Accreditation and slots must be confirmed before any commitment.

## Papers to read

Priority 1 is the minimum for the first months. Items marked **(search)** were seen only as snippets or abstracts.

### Priority 1: early detection from cfDNA and multimodal methods
- Cristiano et al. (2019), *Genome-wide cell-free DNA fragmentation in patients with cancer*, Nature (DELFI): [PMC](https://pmc.ncbi.nlm.nih.gov/articles/6774252)
- Jamshidi et al. (2022), comparison of cfDNA approaches for multi-cancer detection, Cancer Cell **(search; authorship and exact title to verify)**: [PDF](https://discovery.ucl.ac.uk/10162940/1/PIIS153561082200513X-2.pdf)
- SPOT-MAS: *Multimodal analysis of methylomics and fragmentomics in plasma cell-free DNA for multi-cancer early detection and localization*, eLife 2023: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10567114/)
- *Early detection of multiple cancer types using multidimensional cell-free DNA fragmentomics*, Nature Medicine 2025: [PubMed](https://pubmed.ncbi.nlm.nih.gov/40425843/)
- Shen et al. (2018), cfMeDIP-seq methylome profiling, Nature **(search; to locate)**, and the Circulating Cell-free Genome Atlas papers by Liu et al. and Klein et al. **(search; to locate)**
- De Carvalho et al. (2026), pan-cancer cfDNA resource of 1,294 samples, Nature Cancer **(search; to locate, candidate dataset)**
- Review: *Artificial intelligence and machine learning in cell-free-DNA-based diagnostics*, Genome Research: [link](https://genome.cshlp.org/content/35/1/1.full)

### Priority 1: pitfalls and evaluation
- Confounder-aware evaluation in a colorectal cfDNA model, BMC Cancer 2019: [link](https://bmccancer.biomedcentral.com/track/pdf/10.1186/s12885-019-6003-8)
- *Multiomics biomarkers were not superior to clinical variables for pan-cancer screening*, Communications Medicine 2024: [PubMed](https://pubmed.ncbi.nlm.nih.gov/39551871/)
- GENEB: *Why Genomic Models Are Hard to Compare* (2026): [arXiv](https://arxiv.org/abs/2606.04525)
- Repo notes: [Enformer across individuals](../../02-paper-notes/sasse-2023-enformer-per-individual.md), [pretraining contamination](../../02-paper-notes/sc-pretraining-contamination-scontam.md), [scFM cancer outcomes](../../02-paper-notes/scfm-cancer-outcomes-evaluation.md)

### Priority 2: foundation-model approaches in liquid biopsy
- cfDNA with DNA-FM embeddings and multiple-instance learning, ICML 2026: [page](https://icml.cc/virtual/2026/72092)
- *Knowledge-informed multimodal cfDNA analysis improves sensitivity and generalization in cancer detection* (Fate-AI): [record](https://vivo.weill.cornell.edu/display/pubid41278930)
- *Beyond Annotation: Leveraging Raw RNA-seq Reads via Foundation Models for Multi-Cancer Early Detection*, medRxiv 2025: [PDF](https://www.medrxiv.org/content/10.64898/2025.12.17.25342371.full.pdf)
- *A multi-modal cell-free RNA language model for liquid biopsy applications* (Exai-1), bioRxiv 2025: [PDF](https://www.biorxiv.org/content/10.1101/2025.03.26.645557.full.pdf)
- *A scalable deep-learning framework for cancer detection using cell-free DNA shallow whole-genome sequencing*, Science Advances 2026 (UNITE): [record](https://www.cruk.cam.ac.uk/publications/a-scalable-deeplearning-framework-for-cancer-detection-using-cellfree-dna-shallow-wholegenome-sequencing/)
- ACID, language model for cfDNA reads, Briefings in Bioinformatics 2024 **(search; to locate)**
- Omnii-1 research preview (vendor page, not peer reviewed; use as context, not evidence): [page](https://www.radicalnumerics.ai/blog/omnii-1)

### Priority 2: proteomics
- Pan-cancer plasma proteomics, 1,477 patients, 12 cancers, Nature Communications: [article](https://www.nature.com/articles/s41467-023-39765-y)
- *Plasma protein profiling predicts cancer in patients with non-specific symptoms*: [PubMed](https://pubmed.ncbi.nlm.nih.gov/41457066/)

### Priority 2: interpretability of genomic models
- Nair et al. (2026), *Interpreting Genomic Language Models using Sparse Autoencoders*, ICML: [PMLR](https://proceedings.mlr.press/v306/nair26a.html)
- *Sparse Autoencoders Reveal Interpretable Structure in Small Gene Language Models*: [arXiv](https://arxiv.org/abs/2507.07486)
- Evo 2 technical report: [PDF](https://arcinstitute.org/manuscripts/Evo2.pdf)
- *Benchmarking DNA Foundation Models: Biological Blind Spots in Evo2 Variant-Effect Predictions*, NeurIPS 2026: [page](https://neurips.cc/virtual/2026/169439)
- Repo notes: [SAEs on scFMs](../../02-paper-notes/scfm-sparse-autoencoders.md), [AlphaGenome](../../02-paper-notes/alphagenome.md), [Borzoi](../../02-paper-notes/borzoi.md)

### Priority 3: big-picture
- [Multimodal foundation models in molecular cell biology](../../02-paper-notes/multimodal-foundation-models-cell-biology.md), [multimodal transformers for genomics](../../02-paper-notes/survey-multimodal-transformers-genomics.md), [compositional foundation models](../../02-paper-notes/survey-compositional-fm-cell-biology.md)

## Interpretation, risks, and deliverables

A good score on a held-out cohort shows that something in the data separates early cancer from healthy. It shows that the model encoded tumor biology only if the features pass the claim rule (annotation, intervention, shortcut test). Even then, agreement with annotation does not establish a causal mechanism, and inflammation or other conditions may mimic tumor signal.

- **Data access is the main risk.** Public cohorts may be too small, heterogeneous or poorly annotated for stage I–II claims; patient cohorts need ethics approval and LGPD handling, with a lead time I could not verify. Mitigation: E0 and E1 run on public or simulated data; E3 can fall back to cfDNA views that are paired by construction; protein and RNA are an extension.
- **Confounding and inflated estimates.** Mitigation: leave-one-cohort-out as the primary split, batch-only and age-only controls, clinical baseline.
- **Early-stage signal may be too weak** for any model; the result is then a documented detection limit (E0), not a failure.
- **Foundation-model cost, licensing and contamination.** Frozen open-weight encoders only, with an overlap audit.
- **Screening prevalence.** At realistic prevalence, positive predictive value can be low even at high specificity; report it explicitly.
- **Scope.** E6 and E7 are cuttable; the thesis stands with E0–E5.
- **Dual use and clinical claims.** This is a computational study; no clinical benefit is claimed, and nothing here replaces prospective validation.

**Deliverables:** a coverage inventory and reproducible split definitions; a leave-one-cohort-out evaluation harness with baselines and negative controls; per-experiment reports; an interpretability report with the claim rule applied; and a synthesis of what generalizes, what encodes biology, and where the data cannot distinguish the two.

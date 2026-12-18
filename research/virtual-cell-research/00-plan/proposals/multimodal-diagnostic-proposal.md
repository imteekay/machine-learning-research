# Master's research proposal: Multimodal blood-based models for early cancer detection, and what they encode

**Research question.** Does a multimodal model over blood-derived molecular data (cell-free DNA methylation, fragmentation and sequence, plus cfRNA and plasma proteins where paired data exist) detect early-stage cancer better than the best single modality and clinical variables in held-out cohorts, and do its internal features correspond to tumor biology rather than to batch, age or center?

Status: draft for discussion, nothing sent. Revised 2026-12-17 after 24 paper notes and two dataset searches. Conventions: **(paper)** = stated by the source; **(note)** = taken from the repo paper note, which records what was and was not read; **(my take)** = my inference. Most notes were written from abstracts or summarized pages because Nature, PubMed and several PMC pages blocked automated reads; each note lists what it could not access. Verify a number in the source before citing it.

This proposal is an alternative to [research-proposal.md](research-proposal.md), [causal-research-proposal.md](causal-research-proposal.md) and [unified-masters-proposal.md](unified-masters-proposal.md). It keeps their protocol habits (unit of analysis, coverage audit, negative controls, held-out units, predeclared decision rules) and the modular idea of the unified proposal, and changes the target: a clinical label instead of a perturbation response.

## Motivation and contribution

**Why a diagnostic target.** The central difficulty of virtual-cell work is that "the model learned biology" is hard to confirm: scores can rise through shortcuts, and the repo's own results show this. A clinical label gives an external check that a perturbation benchmark lacks: either a model separates early cancer from healthy in a cohort it never saw, or it does not. A model that does so for the right reasons has encoded something real about tumor biology. That makes diagnosis a controlled first step toward the larger goal, a virtual cell built from modules that each encode a layer of biology (sequence, chromatin, expression, protein, perturbation).

**Why a blood sample.** A plasma draw carries several readouts of cells elsewhere in the body **(my take, general knowledge)**: cell-free DNA (mutations, methylation, fragment lengths, end motifs, nucleosome footprints), cell-free RNA, circulating proteins, and, from the cellular fraction, blood-cell RNA. Two corrections to keep the design honest:

- Methylation, fragmentomics, end motifs and copy number come from **the same cfDNA sequencing**, so they are paired by construction. This is the realistic "multimodal" core for a Master's. The best verified open example is the Zeng et al. cfMeDIP compendium, where methylation and fragment features come from the same libraries ([note](../../02-paper-notes/pancancer-cfmedip-resource-2026.md)).
- DNA, RNA and protein from one patient need different tubes and assays. The only public paired cfDNA + cfRNA set I verified is a single-center cohort of 161 people (Tao et al., GEO [GSE186607](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186607)); I found **no public cohort pairing cfDNA, cfRNA and plasma protein**. Protein and RNA modules therefore depend on a partner cohort.

**What the evidence says about expectations** (from the notes, so subject to the reading limits above):

- **Reported performance depends on how it is validated.** In the Zeng compendium, methylation-only mean AUC fell from 0.986 in nested cross-validation to 0.674 in an independent paired-end validation cohort; adding fragment ratios reached 0.954 there ([note](../../02-paper-notes/pancancer-cfmedip-resource-2026.md)). In a colorectal cfDNA study, AUC was 0.92 under random k-fold and 0.83 with institution-balanced folds, and a classifier using **institution alone** reached AUC 0.87 under random k-fold but about 0.50 under matched validation ([note](../../02-paper-notes/cfdna-crc-confounder-aware-validation.md)).
- **Early-stage sensitivity is the weak point.** In the CCGA validation, sensitivity by stage I to IV was 16.8/40.4/77.0/90.1% at 99.5% specificity ([note](../../02-paper-notes/ccga-methylation-mced.md)). One 2026 deep-learning study on shallow WGS reports 31% (XGBoost) and 21% (CNN) for stage I–II at 95% specificity, from the abstract only ([note](../../02-paper-notes/unite-cfdna-deep-learning-shallow-wgs.md)).
- **Views make different mistakes.** In the CCGA comparison, the top classifiers (methylation, SNV, pan-feature) detect largely the same cancers but have almost entirely different false positives; circulating tumor allele fraction explained 72% of the variance in the whole-genome methylation score; a clinical-data-only classifier reached 3% sensitivity ([note](../../02-paper-notes/mced-cfdna-approaches-comparison-jamshidi-2022.md)). So fusion may help mainly specificity, and a **tumor-fraction estimate is a baseline the model must beat**.
- **Simple combinations are strong.** In SPOT-MAS, a stacking ensemble of classical models over feature groups beat one XGBoost on all groups concatenated (discovery AUC 0.93 vs 0.88), and cancer patients were about 11 years older than controls ([note](../../02-paper-notes/spot-mas-multimodal-cfdna.md)). In the Fate-AI preprint, a linear model on knowledge-selected features had mean AUC 0.91 but on a cross-cohort colorectal test an older copy-number method beat it (0.81 vs 0.76) ([note](../../02-paper-notes/fate-ai-knowledge-informed-cfdna.md)).
- **Clinical variables are a real baseline.** In UK Biobank (32,260 cases, 86 cancers), against healthy controls proteomics reached AUC 0.75 and clinical variables 0.74; against non-cancer controls they fell to 0.58 and 0.51. The layers were never combined, despite the title ([note](../../02-paper-notes/multiomics-not-superior-clinical-pancancer-screening.md)). My earlier wording, "multi-omics did not beat clinical variables", overstated this: the paper compares layers separately.
- **In this repo**, scFM features did not beat a simple IFN-γ score for patient response in a 19-patient cohort ([E6.1](../../04-experiments/E6.1-clinical-value-of-cell-features/README.md)), another evaluation found little scFM advantage for cancer outcomes ([note](../../02-paper-notes/scfm-cancer-outcomes-evaluation.md)), and SAEs on scFMs found organized biology but only 3 of 48 TFs with regulatory responses ([note](../../02-paper-notes/scfm-sparse-autoencoders.md), [E2.3](../../04-experiments/E2.3-scfm-sae-pathways-vs-regulation/README.md)).

**Proposed contribution.** (1) A leave-one-cohort-out and leave-one-cancer-type-out evaluation protocol with confounder controls for cfDNA-based models. (2) A test of whether biological encoders (sequence embeddings, chromatin or tissue-of-origin priors) improve early detection beyond hand-crafted features and a tumor-fraction baseline. (3) An interpretability analysis that distinguishes *decodable* from *used*. A null result is useful: it says which encoder not to build into a virtual cell and where the data cannot tell.

## What is already being researched

Verified figures come from the repo notes (each states what was read). Where a note was abstract-level, the row says so.

| Area | State of the art | Notes |
|---|---|---|
| **cfDNA fragmentomics** | DELFI: 236 patients (7 cancers) and 245 healthy in the abstract, sensitivity 57% to >99% at 98% specificity, AUC 0.94; counts differ from another source (208/215), unreconciled. Bao et al. 2025 (Nature Medicine): independent validation 87.4% sensitivity at 97.8% specificity, 82.4% tissue-of-origin accuracy; asymptomatic cohort (3,724) 53.5% at 98.1%; abstract-level | [DELFI](../../02-paper-notes/delfi-cfdna-fragmentation.md), [Nat Med 2025](../../02-paper-notes/multidimensional-cfdna-fragmentomics-natmed-2025.md) |
| **cfDNA methylation** | cfMeDIP-seq (Shen 2018), small cohort (about 20-28 per cancer type, 24 healthy) with a cell-line dilution series; CCGA (Liu 2020, Klein 2021): locked validation 2,823 cancers vs 1,254 non-cancer, specificity 99.5%; Jamshidi 2022 comparison (847 validation participants, sensitivity 33-36% at 98% specificity); Zeng 2026 compendium (1,074 profiles from 9 studies: 753 cancers, 153 healthy, 168 Li-Fraumeni; 220-sample validation) | [Shen](../../02-paper-notes/cfmedip-seq-shen-2018.md), [CCGA](../../02-paper-notes/ccga-methylation-mced.md), [Jamshidi](../../02-paper-notes/mced-cfdna-approaches-comparison-jamshidi-2022.md), [Zeng](../../02-paper-notes/pancancer-cfmedip-resource-2026.md) |
| **Multimodal cfDNA** | SPOT-MAS (738 cancers, 1,550 controls; 72.4% at 97.0% specificity; random split from the same sites); Fate-AI (preprint); UNITE (2,063 shallow-WGS samples, 26 cancer types; abstract-level) | [SPOT-MAS](../../02-paper-notes/spot-mas-multimodal-cfdna.md), [Fate-AI](../../02-paper-notes/fate-ai-knowledge-informed-cfdna.md), [UNITE](../../02-paper-notes/unite-cfdna-deep-learning-shallow-wgs.md) |
| **Sequence and language models on cfDNA/cfRNA** | ACID: decoder-only transformer on raw cfDNA reads, AUROC 0.924 vs 0.853, but a single random 50/50 split per public dataset; cfDNA multiple-instance learning with a HyenaDNA embedding (ICML 2026 workshop poster; abstract only, 4,394 training samples); a 2.5B-parameter cfRNA model on raw reads (early-stage AUROC about 88-91%, internal validation only, two GEO cohorts); Exai-1 (3.6M parameters, 13,014 in-house samples; plasma-trained AUROC fell from 0.74 on plasma to 0.56 on serum) | [ACID](../../02-paper-notes/acid-cfdna-language-model.md), [MIL cfDNA](../../02-paper-notes/cfdna-mil-dna-foundation-embeddings.md), [cfRNA FM](../../02-paper-notes/cfrna-raw-reads-foundation-model-mced.md), [Exai-1](../../02-paper-notes/exai-1-cfrna-language-model.md) |
| **Proteomics** | Olink pan-cancer (1,477 patients, 12 cancers; 74 healthy from a different cohort; cutoff chosen on the test set); non-specific symptoms (AUC 0.80 discovery, 0.82 replication, no sensitivity, calibration or clinical baseline); UK Biobank layers compared separately (above) | [Olink](../../02-paper-notes/plasma-proteomics-pancancer-olink-natcomm-2023.md), [symptoms](../../02-paper-notes/plasma-protein-nonspecific-symptoms-cancer.md), [UK Biobank](../../02-paper-notes/multiomics-not-superior-clinical-pancancer-screening.md) |
| **Industry** | Omnii-1 (Radical Numerics, 2026-10-20): architecture, size, training data and license undisclosed; weights not released; point estimates only; 5hmC prediction r=0.854 on 32 held-out patients; context, not evidence | [Omnii-1](../../02-paper-notes/omnii-1-radical-numerics.md) |
| **Genomic models and interpretability** | Evo 2 (open, Apache-2.0; SAE features track exon-intron boundaries and prophage regions); SAEs beat raw embedding dimensions in 42 of 55 concepts but no ablation or steering was done; SAE on HyenaDNA layer 3 finds TF motifs, no PWM baseline; a small preprint reports Evo 2 blind spots; GENEB (40 models, 100 tasks, no cancer or cfDNA tasks) shows rankings change with protocol | [Evo 2](../../02-paper-notes/evo2.md), [Nair SAEs](../../02-paper-notes/genomic-lm-sparse-autoencoders-nair-2026.md), [small-model SAEs](../../02-paper-notes/sae-small-gene-language-models.md), [blind spots](../../02-paper-notes/evo2-variant-effect-blind-spots.md), [GENEB](../../02-paper-notes/geneb-genomic-model-comparison.md) |
| **Evaluation pitfalls** | Confounder-aware validation (above); a 2025 Genome Research review of AI/ML in cfDNA diagnostics covering confounding and leakage (read partially) | [CRC confounders](../../02-paper-notes/cfdna-crc-confounder-aware-validation.md), [review](../../02-paper-notes/ai-ml-cfdna-diagnostics-review.md) |

**Possible gaps (my take, from a limited search; needs a systematic literature search before claiming novelty):**
- I found no study that combines cfDNA, cfRNA and proteins in one foundation model.
- I found no interpretability work on cfDNA diagnostic models with causal intervention and confounder tests.
- Leave-one-cohort-out reporting appears uncommon in the papers read; the highest reported numbers mostly come from within-cohort validation.
- Most "foundation model" results in liquid biopsy are preprints or workshop posters with internal validation.

**Already in this repo** (reuse): [multimodal FMs in cell biology](../../02-paper-notes/multimodal-foundation-models-cell-biology.md), [multimodal transformers for genomics](../../02-paper-notes/survey-multimodal-transformers-genomics.md), [compositional FMs](../../02-paper-notes/survey-compositional-fm-cell-biology.md), [AlphaGenome](../../02-paper-notes/alphagenome.md), [Borzoi](../../02-paper-notes/borzoi.md), [genomic benchmarking](../../02-paper-notes/genomic-language-benchmarking-livingmodels.md), [DNALLM-Mark](../../02-paper-notes/dnallmmark.md), [Enformer across individuals](../../02-paper-notes/sasse-2023-enformer-per-individual.md), [pretraining contamination](../../02-paper-notes/sc-pretraining-contamination-scontam.md), experiments E2.3, E2.3a, E4.4, E6.1. cfDNA and liquid biopsy are a domain not yet tested in the repo.

## Shared protocol

- **Unit and splits.** The unit is the patient. Hold out whole **cohorts or centers** as the primary split where the data allow it, and **leave-one-cancer-type-out** as a second split (see the data caveat below: in several public sets the cohort and the cancer type coincide). Never place samples from one patient on both sides. Report random k-fold only as a contrast, to show how much it overstates.
- **Coverage audit before training.** Map `cohort × center × lab × assay × modality × cancer type × stage × age × sex × smoking × batch × collection date`. Identify confounding between label and batch, and modalities with no paired controls. Set inclusion rules from metadata, not from test performance.
- **Baselines (always).** Clinical variables alone; each single modality alone with a regularized linear model and gradient boosting; best-of-single; late fusion by stacking **and** early fusion by concatenation (SPOT-MAS shows these differ); a **tumor-fraction estimate** (for example a copy-number-based estimator), since it explains much of the methylation signal and beat a newer method in one cross-cohort test; a published-method reimplementation where code exists. A model must beat the **best of these**.
- **Negative controls.** Label shuffling; a **batch-only classifier** and a **center/lab-only classifier** (if they work, the data leak the label); an **age-only classifier**; a view shuffled across patients; for sequence encoders, a **flank or position invariance control** (modeled on the Evo 2 blind-spots preprint).
- **Foundation-model modules.** Frozen encoders plus a trained fusion head, since labeled early-stage data are too few to pretrain. Prefer small open-weight models (HyenaDNA, BSD-3, about 4M parameters; Caduceus, Apache-2.0, about 7.7M); Evo 2 is open (Apache-2.0) but its 1B, 20B and 40B checkpoints need FP8 on NVIDIA Hopper GPUs, it was not trained on fragments of 100-200 bp, and I found no use of it on cfDNA ([note](../../02-paper-notes/evo2.md)). Some other DNA models carry non-commercial licenses. A checkpoint with uncertain pretraining overlap with the test cohort cannot support a generalization claim.
- **Metrics and decision rules.** Fixed before inspecting test cohorts: sensitivity at 95% and 99% specificity, by stage (I–II reported separately from III–IV); AUROC as secondary; positive predictive value at a stated screening prevalence; calibration; tissue-of-origin accuracy where labeled. Uncertainty by bootstrapping over patients, per held-out cohort, not pooled. Thresholds set on training data only (one proteomics study chose its cutoff on the test set; do not repeat this). A gain smaller than the interval, or present only in one cohort, does not count.
- **Interpretability protocol ("decodable is not used").** (1) Probes against known biology: tissue of origin, nucleosome and chromatin footprints, tumor-hypomethylated regions, TF motifs, **with a simple baseline such as a motif scan** (the small-model SAE study had none). (2) Sparse-autoencoder features on intermediate layers (they were the most interpretable in the Nair study), annotated against external resources. (3) **Interventions**: ablate or steer a feature and check that the output changes as biology predicts; the genomic SAE literature read here shows alignment but did not test use. (4) **Shortcut test**: how well the same features predict age, sex, batch or center. **Claim rule:** a feature or set counts as encoding tumor biology only if it aligns with annotation in a held-out cohort **and** its intervention changes the output as predicted **and** it is not better explained by a confounder.
- **Data governance.** Public, de-identified data first. Patient-level clinical data need ethics approval and LGPD handling through the partner institution; controlled-access sets (EGA, dbGaP) need a data-access agreement and may restrict secondary use; no names or identifiers in files. Application lead times for EGA, dbGaP and UK Biobank were not verified.

## Experiments

Each experiment lists the evidence so far (from the notes), the data that can test it, and what is feasible with public data only. Hypotheses were revised after the evidence review; changes are marked.

### E0: Controlled mixtures. Do the protocol and interpretability recover a planted tumor signal?

- **Why:** without a known answer, a good score cannot be told from a shortcut, and an interpretability method cannot be validated.
- **Evidence so far:** tumor allele fraction explained 72% of the variance in whole-genome methylation scores (Jamshidi); the cfMeDIP assay was validated with a cell-line dilution series (Shen); a methylation-atlas study ran in-vitro and plasma mixing experiments with known fractions (Moss 2018, small, arrays). I found **no public benchmark of tumor-fraction mixtures**; it must be built.
- **Design (my take, to check):** mix tumor-derived profiles (methylation, fragment-length distributions) into real healthy cfDNA profiles at known fractions, with and without an age or batch effect that correlates with the label in training and reverses in a test cohort.
- **Hypothesis (unchanged):** fusion helps only where each view is near its detection limit and their errors are independent; with a reversed batch effect, models relying on batch lose performance and models using the planted signal do not.
- **Expected outcome:** the fusion gain appears in a band of intermediate tumor fractions and disappears when views are correlated; the interpretability analysis flags batch-tracking features in the reversed setting.
- **Metrics and decision rule:** sensitivity at fixed specificity against tumor fraction per view and for fusion; recovery of the planted signature by probes. **Refuted if** fusion never beats the best single view, or the protocol cannot separate planted signal from injected batch. This checks the protocol under known conditions; it does not show learning of real biology.
- **Datasets:** feasible now with public data. Real healthy cfDNA backgrounds: FinaleDB healthy samples (open fragment tables) and Snyder 2016 ([GSE71378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE71378)). Tumor signal to mix in: DMR BED files and source data of the Zeng compendium (Zenodo [10.5281/zenodo.15191455](https://doi.org/10.5281/zenodo.15191455)), TCGA tumor methylation via GDC (access tier unverified), the Loyfer cell-type atlas ([GSE186458](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186458)). Known-fraction references: Moss 2018 ([GSE122126](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122126), real mixing experiments, tiny, arrays) and the Shen 2018 cell-line dilution ([GSE79838](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79838)). No public tumor-fraction mixture benchmark exists. **Brazil:** none; a Brazilian whole-blood methylation background could come from the small SABE EPIC set (23 older adults, accession unverified), only as a check that the simulated background is not specific to non-Brazilian donors.

### E1: Cross-cohort benchmark. How much does random validation overstate performance?

- **Why:** this sets the bar and tests the premise that confounding inflates reported results.
- **Evidence so far:** strong and direct. Zeng et al. report 0.986 (nested CV) vs 0.674 (independent validation); the colorectal study reports 0.92 vs 0.83 and a center-only classifier at 0.87 under random folds.
- **Design:** single-view and clinical baselines, plus the tumor-fraction baseline, under random k-fold, confounder-stratified CV and leave-one-cohort-out (where possible) or leave-one-lab-out.
- **Hypothesis (revised):** performance falls from random CV to held-out-cohort evaluation by more than the bootstrap interval, and a center-only or age-only classifier beats chance under random folds but not under matched folds. The earlier version only said "the gap exists"; now the claim is that the gap is explained by the confounder classifiers.
- **Expected outcome:** a clear gap; methylation at least as strong as fragmentomics, in line with the published comparison.
- **Metrics and decision rule:** sensitivity at 95%/99% specificity by stage, per held-out cohort. **Refuted if** the gap is within the interval across cohorts, which would mean these cohorts are well harmonized.
- **Data caveat:** in the Zeng compendium each cancer type comes from one study and controls come from separate studies, so leave-one-cohort-out is partly degenerate there; combine it with E5. A cleaner cross-lab test needs a multi-site set (see the data section).
- **Datasets:** Zeng compendium (open Zenodo source data; raw reads via EGA/UHN or on request), FinaleDB fragment tables (8 studies, open, license unchecked), Shen 2018 processed matrices (Zenodo [10.5281/zenodo.1490920](https://doi.org/10.5281/zenodo.1490920), CC BY 4.0), Jamshidi 2022 processed tables (GitHub). Multi-site staged cohorts need applications: DELFI (route unresolved), Foda 2023 liver ([EGAS00001005340](https://ega-archive.org/studies/EGAS00001005340), restricted, on request). **Brazil:** no public cfDNA cohort found. The only deposits are a 52-patient colorectal targeted panel ([EGAS50000000471](https://ega-archive.org/studies/EGAS50000000471), controlled) and a 55-woman breast-cancer variant table (Zenodo [10.5281/zenodo.5504037](https://doi.org/10.5281/zenodo.5504037), CC BY 4.0); neither can carry E1.

### E2: Does a sequence encoder add information beyond hand-crafted features? (conditional; revised)

- **Why:** this isolates the contribution of a biological encoder, the thing a foundation-model route would add.
- **Evidence so far:** a Hopfield-attention cfDNA model with a HyenaDNA embedding and a transformer on raw reads (ACID) both claim gains, with weak validation (abstract-only, or a single random 50/50 split). No cfDNA evidence for Evo 2. Genomic-model rankings shift with evaluation protocol (GENEB).
- **Revision (feasibility):** open data mostly lacks the **bases**: raw reads sit behind EGA/dbGaP access agreements or on request, and the open fragment tables (FinaleDB) hold coordinates and lengths without sequence. The experiment is therefore **conditional on obtaining read-level data**. With public data only, the fallback is a fragment-level comparison of hand-crafted versus learned fragment representations without a DNA language model.
- **Design (if reads are obtained):** frozen small DNA-model embeddings (HyenaDNA or Caduceus) per fragment, attention-based multiple-instance aggregation, against hand-crafted features (fragment length, end motifs, methylation) under identical splits and capacity, with the flank-invariance control.
- **Hypothesis:** embeddings add early-stage signal beyond hand-crafted features, mostly at low tumor fractions.
- **Expected outcome:** small or no gain at stage I–II. A null result is plausible.
- **Metrics and decision rule:** paired sensitivity difference at fixed specificity over gradient boosting on hand-crafted features, per held-out cohort. **Refuted if** no gain, or the gain appears only when batch is preserved or disappears under the flank-invariance control.
- **Datasets:** read-level cfDNA is controlled (DELFI; the public sets ACID re-used, [EGAS00001003409](https://ega-archive.org/studies/EGAS00001003409) and SRA [PRJNA574555](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA574555) and [PRJNA360288](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA360288), not yet checked for openness); FinaleDB has no bases. Fallback with public data: fragment-length and coordinate representations from FinaleDB. **Brazil:** none.

### E3: Multimodal fusion. Does combining views beat the best single view in a new cohort?

- **Why:** this is the main hypothesis: multimodal encodings carry complementary biology.
- **Evidence so far:** adding fragment ratios to methylation raised held-out AUC from 0.674 to 0.954 and sensitivity at 99% specificity from 63.3% to 76.6% (Zeng); top classifiers share true positives but have different false positives (Jamshidi); stacking beat concatenation (SPOT-MAS); a linear model with knowledge-selected features lost to a copy-number method on a cross-cohort test (Fate-AI).
- **Design:** modular encoders (methylation, fragmentomics, optionally sequence embedding; cfRNA where the paired set allows; protein only with a partner cohort) with a trained fusion head; compare stacking, concatenation and cross-attention against best-of-single, the clinical baseline and the tumor-fraction baseline.
- **Hypothesis (revised):** fusion beats the best single view at stage I–II and 95% specificity in a held-out cohort, **mainly by lowering false positives**, and the gain survives the batch-only control. The earlier version did not say where the gain should come from.
- **Expected outcome:** a modest gain, smaller under cohort holdout, with stacking at least as good as deeper fusion.
- **Metrics and decision rule:** paired sensitivity and false-positive differences per held-out cohort with patient-level intervals. **Refuted if** fusion ≤ best single view, clinical baseline or tumor-fraction baseline in the held-out cohorts.
- **Datasets:** cfDNA views from the Zeng compendium and the derived tables of SPOT-MAS (figshare [10.6084/m9.figshare.24145392.v1](https://doi.org/10.6084/m9.figshare.24145392.v1); FASTQ on request); a paired cfDNA + cfRNA pilot on Tao et al. ([GSE186607](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186607), 161 people, one center). Protein: UK Biobank PPP (application, platform-bound) and the Olink pan-cancer data (BioStudies [S-BSST935](https://www.ebi.ac.uk/biostudies/studies/S-BSST935), healthy controls restricted) support protein-only side analyses; no public set pairs protein with cfDNA. **Brazil:** none public; ancestry-diverse covariates could come from [EGAS00001008408](https://ega-archive.org/studies/EGAS00001008408) (controlled, no blood methylation or cfDNA).

### E4: Interpretability. What does the fusion model encode, and is it used?

- **Why:** the core of the thesis. Accuracy alone does not show that biology was encoded.
- **Evidence so far:** SAE features on genomic models align with annotation in 42 of 55 concepts at intermediate layers but no study read here tested whether the model **uses** them; SAEs on scFMs recover pathways but little regulatory logic; an SAE on a small DNA model recovers a few motifs with no motif-scan baseline; a preprint on Evo 2 blind spots uses null manipulations as controls.
- **Design:** apply the interpretability protocol to the E3 model (probes against a motif-scan baseline, SAE features, ablation/steering, shortcut test against age, sex, batch and center), plus null manipulations (permuted positions, swapped flanks).
- **Hypotheses:** H4a, some features align with known biology (tissue-of-origin markers, nucleosome footprints, TF motifs). H4b, intervening on these features changes the output in the predicted direction. H4c, some high-attribution features track age or batch instead.
- **Expected outcome:** partial support: features align with annotation, only a minority pass the intervention test, and some high-attribution features are confounded.
- **Metrics and decision rule:** concept-annotation F1 per feature; effect of ablation on the output logit; fraction of top features predicted by confounders better than by tumor status. **Refuted (for "the model encodes tumor biology") if** no feature passes all three conditions in a held-out cohort.
- **Datasets:** annotation resources are open: JASPAR 2026 and CollecTRI (verified); HOCOMOCO, MSigDB Hallmark and Roadmap chromatin states (unverified). Tissue-of-origin and nucleosome probes: Loyfer atlas, Moss 2018, Snyder 2016 nucleosome maps, Zeng DMRs. The probes run on the E3 data. **Brazil:** none needed.

### E5: Transfer across cancer types and centers (the OOD test)

- **Why:** ties the thesis to the transfer ladder of the unified proposal. If the model encoded shared tumor biology, detection should carry to a cancer type it did not see.
- **Evidence so far:** the Zeng validation set includes three cancer types absent from the primary set; the DELFI and fragment-table sources cover several types; no study read here reports leave-one-cancer-type-out as the primary result.
- **Design:** train on some cancer types and test on a held-out type (cancer vs healthy), and leave one center or lab out where possible. Compare shared-signal features (global methylation shifts, fragment-size shifts) against type-specific features.
- **Hypothesis:** shared-signal features transfer to unseen types; type-specific features do not.
- **Expected outcome:** partial transfer, strongest for cancers with large tumor fractions.
- **Metrics and decision rule:** sensitivity at fixed specificity on the unseen type, by feature group. **Refuted if** performance on unseen types is at chance for all groups, or equals the within-type result.
- **Datasets:** Zeng (the three held-out cancer types in its validation set), FinaleDB (several conditions across 8 studies), Tao (colorectal vs stomach), DELFI (7 cancers, controlled). Healthy controls often come from different studies than the cancers, which is a confound to test, not hide. **Brazil, ancestry shift:** the ABraOM SABE-1171 WGS portal (77.2M variants from 1,171 older adults, open portal, license not stated) and the Brazilian GWAS biorepository [EGAS00001008408](https://ega-archive.org/studies/EGAS00001008408) (4,062 enrolled, controlled) allow checking how Brazilian germline background differs from the reference populations used by the models, which is a dataset-shift check, not cfDNA.

### E6 (optional): Virtual-cell bridge. Do single-cell references improve tissue-of-origin?

- **Why:** cfDNA carries the footprint of the cells it came from, so tissue-of-origin is an inverse problem over cell states. This links the diagnostic work to the repo's virtual-cell models.
- **Design (my take, to check):** test whether single-cell chromatin or expression references (or embeddings from the repo's single-cell models) improve tissue-of-origin over a methylation atlas alone, in a held-out cohort. Expression and methylation need an explicit mapping.
- **Hypothesis:** single-cell priors help for cell types poorly covered by bulk atlases. **Refuted if** there is no gain over the methylation-atlas baseline.
- **Datasets:** Loyfer 2023 ([GSE186458](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186458)), Moss 2018 ([GSE122126](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122126)), Tabula Sapiens v2 (figshare [10.6084/m9.figshare.27921984](https://doi.org/10.6084/m9.figshare.27921984)), CELLxGENE Census; all open (raw WGBS of Loyfer unverified). **Brazil:** none.

### E7 (optional): External validation with a clinical partner
A collaborator provides an independent cohort or runs an assay on a small set of samples. Included only if a partner offers it.
- **Datasets / leads (Brazil):** no public cohort. Partner leads, none verified as willing: the Barretos Cancer Hospital biobank (more than 250,000 samples from about 45,000 participants over 2006-2019 per a search snippet, no public data-sharing route found); the investigators behind the 52-patient colorectal cfDNA panel ([EGAS50000000471](https://ega-archive.org/studies/EGAS50000000471), controlled); Onco-Genomas Brasil (ClinicalTrials.gov [NCT05306600](https://clinicaltrials.gov/study/NCT05306600), 882 HER2-positive breast cancer patients with tumor and germline sequencing; whether plasma was collected is unverified); Genomas Brasil. Any use needs CEP/CONEP approval and a data-use agreement.

### E8 (optional, side analysis): Brazilian context. Does stage at diagnosis and its data quality differ across regions?

- **Why:** early detection only matters where cancers are found late, and positive predictive value depends on prevalence. The model work uses non-Brazilian cohorts, so this analysis checks how the clinical setting differs, and gives Chiavegatto-style dataset-shift and fairness questions a concrete public target. It does not train a detection model.
- **Evidence so far:** none read in the notes. The ONCO-360 pipeline and the DATASUS Painel-Oncologia carry a stage variable, age, sex, topography and region for SUS oncology cases from 2013 ([sources below](#brazilian-public-data-what-exists)).
- **Design:** from Painel-Oncologia (aggregated TabNet query, or the ONCO-360 consolidated tables), tabulate stage at diagnosis (0 to IV, "ignored", "not applicable") by cancer topography, age band, sex and macroregion; add population denominators from IBGE for rates; use SIM for mortality.
- **Hypothesis:** the share of stage III–IV diagnoses and the share of unknown stage differ across macroregions by more than sampling noise, so a test's benefit at a fixed sensitivity-by-stage differs by region.
- **Expected outcome:** regional differences in both the stage mix and the share of missing stage, with unknown stage large enough to limit any stage-specific claim.
- **Metrics and decision rule:** stage distribution with confidence intervals per macroregion; missing-stage rate; chi-square or a mixed model across regions. **Refuted if** the differences are within sampling noise. Caveats: Painel covers SUS-treated cases only (not the whole population), stage completeness is unverified, and it has no controls, so it cannot give incidence or pre-test probability alone.
- **Datasets:** Painel-Oncologia (DATASUS TabNet, 2013-2026, stage variable verified on the query form); ONCO-360 pipeline and Kaggle dataset; SIM mortality (1996 onward under CID-10) via DATASUS or PySUS; IBGE population estimates for denominators ([SIDRA table 6579](https://sidra.ibge.gov.br/tabela/6579), cited by a PySUS doc, not opened). **Privacy:** the ONCO-360 Painel dictionary keeps date of birth and exact diagnosis and treatment dates, which with sex, municipality and facility are quasi-identifiers; whether the public Kaggle file contains them is unverified. Use the aggregated TabNet output, or drop and coarsen those columns, and ask the DPO before storing or sharing record-level files.

**Optional extensions.** A modality ladder (add one view at a time) as a design rule; protein and cfRNA modules if a paired cohort is secured; a proteomics-only side analysis on UK Biobank (the only large pre-diagnostic cohort found). These become formal experiments only after their targets, hypotheses and decision rules are specified.

## Datasets by experiment

Compiled from two dataset searches (2026-12-17). "Verified" means the accession or fact appeared on a fetched page or quoted full text; GEO, PubMed and Nature pages were blocked for the searching agents, so several GEO accessions were confirmed through mirrors or papers only. Sizes and access terms need re-checking at download time. No dataset below was downloaded.

| Dataset | Content | Access | Experiments | Main risk |
|---|---|---|---|---|
| **Zeng et al. 2026 compendium** (Nature Cancer; Zenodo [10.5281/zenodo.15191455](https://doi.org/10.5281/zenodo.15191455); code [GitHub HansenHeLab](https://github.com/HansenHeLab/cfMeDIP-seq_Data_Resource_Codes)) | 1,074 cfMeDIP profiles from 9 studies plus a 220-sample validation set; methylation and fragment features from the same libraries | Zenodo: source data and DMR BED files open. Raw reads: EGA via the UHN data-access committee (accessions in the note) or on request to authors | E1, E3, E4, E5 | Cohort equals cancer type; controls from separate studies; one network of labs; per-sample matrices in Zenodo not confirmed |
| **[FinaleDB](https://finaledb.research.cchmc.org/)** (fragment tables) | 2,579 paired-end WGS datasets (2,505 samples) from 8 studies, 23 conditions; coordinates and lengths, no bases | Open; license not stated on the page | E0 (healthy backgrounds), E1, E5; E2 only at fragment level | Heterogeneous cohorts, strong batch confounding, stage must be taken from original papers, no age |
| **Tao et al. 2023** (GEO [GSE186607](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186607)) | Paired cfWGS, cfMeDIP, total and small cfRNA; 161 individuals (44 colorectal, 36 stomach, 81 healthy), 51 of 80 patients stage I/II | Open (FASTQ on GEO) | E3 pilot, E4, E5 (colorectal vs stomach) | Single center, small, internal inconsistencies in counts |
| **Shen 2018 processed data** (Zenodo [10.5281/zenodo.1490920](https://doi.org/10.5281/zenodo.1490920), CC BY 4.0) | Processed cfMeDIP matrices and models (1.7 GB); cell-line dilution data [GSE79838](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79838) | Open; patient FASTQ on request | E0, E1 pilot | Single lab, older assay |
| **Jamshidi 2022 processed tables** ([GitHub grailbio-publications](https://github.com/grailbio-publications/Jamshidi_CCGA1LOD_2022)) | 14 summary TSVs and code; sequencing data not deposited | Open (processed only) | E1 reference values, E0 design | No raw data; company-held cohort |
| **DELFI** (Cristiano 2019) | Shallow WGS, 7 cancer types; stage I–IV; code on [GitHub](https://github.com/cancer-genomics/delfi_scripts) | Controlled. **Unresolved:** one source lists EGA [EGAS00001003611](https://ega-archive.org/studies/EGAS00001003611), another dbGaP study 34536; the paper's data statement was not read in the DELFI note | E1, E3, E5 | Access route and lead time unverified; single study |
| **Foda et al. 2023** (liver; [EGAS00001005340](https://ega-archive.org/studies/EGAS00001005340)) | 724 people, US/EU discovery and Hong Kong validation | EGA, partly restricted by IRB, on request | E1 (a genuine two-region split) | Single cancer; access |
| **SPOT-MAS** (eLife 2023; [code](https://github.com/GS-ECD-Research/Multimodal_analysis_for_ECD); figshare [10.6084/m9.figshare.24145392.v1](https://doi.org/10.6084/m9.figshare.24145392.v1)) | 738 cancers, 1,550 controls; methylation, fragmentomics, end motifs, CNV from the same sample | Derived tables on figshare; FASTQ on request with a data-sharing agreement | E3 | Single country, random split, age imbalance; industry ties |
| **Snyder 2016** ([GSE71378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE71378)) | 60 samples, deep healthy WGS, nucleosome footprints | Open (via mirror; GEO page not opened) | E0, E4 | Few cancers |
| **Moss 2018** ([GSE122126](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122126); code [meth_atlas](https://github.com/nloyfer/meth_atlas)) | Methylation arrays: 25-cell-type reference, healthy plasma, mixing experiments with known fractions | Open; some references on request | E0, E4, E6 | Tiny n, arrays, patent on deconvolution |
| **Loyfer 2023** (GEO [GSE186458](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186458); EGA [EGAS00001006791](https://ega-archive.org/studies/EGAS00001006791)) | Deep WGBS of 39 sorted cell types, 205 samples | Raw openness unverified; processed likely open | E4, E6, E0 | Healthy adult tissue only |
| **TCGA via [GDC](https://portal.gdc.cancer.gov/)** | Tumor methylation (450K/EPIC), expression | Access tier of beta-value files unverified | E0, E4, E6 | Tissue, not plasma |
| **Tabula Sapiens v2; [CELLxGENE Census](https://registry.opendata.aws/biohub-cellxgene-census)** | Single-cell references (1.1M cells, 28 tissues; Census about 100M+ cells) | Open | E6 | Expression is not methylation |
| **Plasma proteomics** (Olink pan-cancer, BioStudies [S-BSST935](https://www.ebi.ac.uk/biostudies/studies/S-BSST935); symptoms cohort; **[UK Biobank PPP](https://www.ukbiobank.ac.uk/)**) | Olink Explore 1536 in 1,477 patients (12 cancers; healthy from a separate, restricted cohort); 456 + 238 symptomatic patients; 54,306 UK Biobank participants with incident cancers | Pan-cancer: BioStudies normalized data (healthy controls restricted); symptoms: data-access agreement; UK Biobank: application, fee-based, platform-bound | Protein side analyses | No pairing with cfDNA in any public set; healthy controls from another cohort |
| **cfRNA** (Chen 2022 eLife, probably [GSE174302](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174302); other GEO sets) | Plasma cfRNA-seq, several cancers and healthy | Open on GEO as far as seen | E3 pilot (with Tao), cross-cohort cfRNA check | Accession not confirmed; low-input batch effects |
| **Annotations for probes** | [JASPAR 2026](https://jaspar.elixir.no/), [CollecTRI](https://github.com/saezlab/CollecTRI) (43,175 signed TF-gene links) verified; HOCOMOCO, MSigDB Hallmark, Roadmap states unverified | Open | E4 | Version and license checks |

**Not publicly available (a partner cohort is needed):** cfDNA + cfRNA + plasma protein from the same patients; the Exai-1 13,014-sample cfRNA set (in-house); CCGA/GRAIL patient-level data (company-held); the symptomatic Olink cohort without an agreement; patient-level cfMeDIP from Shen 2018 beyond on-request access; any **stage I–II cohort with healthy controls from a second center** large enough for a clean leave-one-cohort-out test, except possibly parts of the Zeng compendium (unconfirmed); and **Brazilian or Latin American** cfDNA, cfRNA, fragmentomics or proteomics. For Brazil, see the next subsection: public data are administrative and germline resources, not cfDNA, cfRNA or protein. This reflects the limits of my search, not proof that none exist. A partner would need CEP/CONEP approval and LGPD handling.

### Brazilian public data (what exists)

Searched 2026-12-17; sources as read by the searching agents, several only at search-snippet level.

| Resource | What it is | Access | Use here | Caveat |
|---|---|---|---|---|
| **ONCO-360** ([GitHub](https://github.com/rafa-trindade/onco-360-foundation); [Kaggle](https://www.kaggle.com/datasets/rafatrindade/onco-360)) | A **data-engineering pipeline**, not a foundation model: no architecture, weights or results. It consolidates public Brazilian cancer data: CNES, SIM (cancer deaths), Painel de Oncologia (2013 on), SIASUS (2008 on), SISCAN (aggregated, 2013 on), PNS/IBGE microdata, INCA RCBP and RHC (static snapshots), SINAN (work-related cancer), a municipality-to-macroregion file. Last commit 2026-11-30. Code GPL-3.0; Kaggle data stated CC0 | Open code; Kaggle page did not render for the reader, so row counts, columns and the license line are unverified | E8; context for prevalence and stage; regional dataset-shift questions | Painel dictionary has stage, age, sex, geography, topography and treatment but **no outcome, no molecular data and no controls**; it keeps date of birth and exact dates (privacy check needed) |
| **[PySUS](https://github.com/AlertaDengue/PySUS)** | Python library to download DATASUS data (SIM, SIH, SIA, SINAN, SINASC, CNES, PNI, IBGE geography and others), convert `.dbc` to Parquet; by default reads the project's S3/Parquet mirror, `source="origin"` for DATASUS FTP | GPL-3.0; open data | E8 (SIM cancer mortality, SIH/SIA oncology records, IBGE geography) | **Cancer registries (RHC, SISCAN, Painel) are not on its supported list**; no stage field in SIM/SIH/SIA; identifiers (CEP, CNS) may appear in some tables; last-commit date not verified |
| **[Painel-Oncologia](http://tabnet.datasus.gov.br/cgi/dhdat.exe?PAINEL_ONCO/PAINEL_ONCOLOGIABR.def)** (DATASUS TabNet) | Aggregated case counts, 2013-2026, with stage (Estadiamento), age, sex, topography, region, modality, time to treatment | Online query; download options not verified | E8 | Source system and stage completeness unverified; counts, not rates |
| **SIM**, SISCOLO/SISMAMA, SISCAN | Mortality since 1996 (CID-10); screening systems (SISCAN page returned an error, not read) | Open via DATASUS | E8 (mortality) | Not verified for oncology fields |
| **[ABraOM](https://abraom.ib.usp.br/) SABE-1171 WGS** (hg38) and SABE-609 WES (hg19) | Variants and allele frequencies from 1,171 and 609 unrelated older adults in São Paulo; 77.2M variants | Open web portal; license not stated; cite Naslavsky et al. 2022; contact abraom@ib.usp.br | E5 ancestry shift check | Germline only; do not merge the two sets (574 overlapping individuals); individual-level data unverified |
| **[EGAS00001008408](https://ega-archive.org/studies/EGAS00001008408)** | Brazilian GWAS biorepository (colorectal, breast, cervical cancer): 4,062 enrolled, 2,844 genotyped on an array, cases and controls | Controlled (EGA); committee and terms not on the page | E5 ancestry covariates, E1 confounder audit | No blood methylation or cfDNA |
| **SABE EPIC methylation** (Welsh et al. 2025) | Whole-blood EPIC at two time points in 23 older Brazilians | Accession unverified | E0 background check | Tiny |
| **[EGAS50000000471](https://ega-archive.org/studies/EGAS50000000471)** | Plasma cfDNA, Oncomine Colon targeted panel, 52 Brazilian patients (no lesion, precursor, colorectal cancer) | Controlled (EGA) | Partner lead for E7 | Mutation panel only; no methylation or fragment data |
| **Zenodo [10.5281/zenodo.5504037](https://doi.org/10.5281/zenodo.5504037)** | 168-gene liquid-biopsy variant tables, 55 women with breast cancer and 35 dogs | Open, CC BY 4.0 | Not usable for modeling | Variant tables only |

**Bottom line for Brazil.** I found **no public Brazilian cfDNA, cfRNA, fragmentomics or plasma-proteomics data** that could carry E1 to E5. What is public is (1) administrative and clinical data that support the epidemiological context (E8) and (2) germline and ancestry references that support a dataset-shift check. Brazilian molecular data for the main experiments would come through a partner. **Legal frame** (from search snippets; read the primary texts): Resolução CNS 738/2024 on research data banks (identifiers removed before deposit unless there is consent approved by CEP/CONEP), CNS 466/2012, and LGPD art. 13 (health research data kept in a controlled, secure environment).

**Feasibility summary.**

| Experiment | Public data only | Needs access application | Needs partner |
|---|---|---|---|
| E0 mixtures | Yes | – | – |
| E1 cross-cohort | Partial (processed features) | EGA/dbGaP for raw and more cohorts | Cleaner multi-site stage I–II data |
| E2 sequence encoder | No (fragment-level fallback only) | EGA/dbGaP reads | – |
| E3 fusion | cfDNA views and a small cfDNA + cfRNA pilot | Raw reads, UK Biobank for protein | Paired protein/RNA |
| E4 interpretability | Yes | – | Biological review |
| E5 transfer | Partial | EGA/dbGaP | – |
| E6 single-cell priors | Yes | – | – |
| E7 validation | – | – | Yes |
| E8 Brazilian context | Yes (Painel-Oncologia, ONCO-360, SIM, IBGE; privacy check on record-level files) | – | – |

## What this gives the virtual-cell goal

- A **protocol** for deciding whether any module encodes real biology: held-out units, shortcut controls, intervention tests, and a claim rule.
- A **comparative answer** about which encoders (sequence embedding, chromatin prior, hand-crafted features, tumor-fraction estimate) are worth putting into a multimodal core, with a negative result as a valid outcome.
- A **modular template**: frozen encoders plus a fusion head with measured contribution per module, reusable for perturbation and spatial modules later.
- A **bridge** to the transfer ladder (E5) and, optionally, to single-cell references (E6).

## Timeline within the 48-month ceiling

Rules from `usp-masters-prep/requirements.md`: deposit within 48 months, no extension; qualification registration within 15 months and exam within 90 days; English proficiency within 21 months; 96 credits. Target defense around month 36 (to confirm; 48 is the ceiling, not the plan).

| Months | Work | Deliverable |
|---|---|---|
| 1–12 | Coursework; systematic literature search; data inventory and coverage audit; **start data-access applications (EGA/dbGaP, UK Biobank if used) and the ethics process if a partner cohort is planned**; E0 harness; E1 pilot on open processed data | Results for qualification |
| 12–18 | Qualification (register by month 15) | E0 done, E1 on open cohorts |
| 14–26 | E1 full, E3 (cfDNA views, small cfDNA + cfRNA pilot), E2 only if reads were obtained | Cross-cohort benchmark, fusion results |
| 24–32 | E4, E5 | Interpretability and transfer results |
| 30–36 | E6/E7 if feasible; synthesis; writing; paper submitted | Defense about month 36 |
| 37–48 | Buffer, no planned work | Hard ceiling |

## Alignment with advisors

All fit statements rest on titles, abstracts and public pages. **None of the advisors profiled lists cfDNA or liquid-biopsy work in the sources I read.** Lattes pages were not opened.

| Advisor | Where this proposal touches their work | Gap | Role |
|---|---|---|---|
| **Hashimoto** (IME-USP) | Co-coordinates the AI-for-diagnosis-and-prediction module of INCT-OPTIT (precision oncology); deep learning with graphs for cancer-pathway interactions; HPC at Santos Dumont; logic-based, extractable models (Boolean rules could serve interpretation) | Methods are Boolean networks and imaging, not multi-omics or foundation models; IME director 2025–2026, availability from 2027 unknown | Strongest fit for the clinical-AI side; candidate primary |
| **Chiavegatto** (FSP-USP) | ML for health prediction, dataset shift, multicenter generalization, fairness; his 2025 review on dataset shift matches E1 and E5 (leave-one-cohort-out, calibration, prevalence) | No omics | Strongest fit for evaluation; collaborator or co-advisor |
| **Fujita** (IME-USP) | Statistics, confounding, causal inference, network comparison; health cohorts | No cfDNA or foundation-model work found; recent focus is graph statistics and finance | Fit for E0, E4 (shortcut and causal tests); candidate primary or co-advisor |
| **Soler** (IME-USP) | Statistical genetics, mixed models, family and cohort data | No modern ML found | Collaborator for batch and center effects |
| Clinical and genomics partners (to explore) | Galante (Sírio-Libanês) and Tojal da Silva (A.C.Camargo) work in cancer genomics inside cancer hospitals; Nakaya in systems immunology | Cohort access is a hypothesis, not verified | Possible source of cohorts and biological review |

Only one advisor can be formal. Whether the program accepts a formal co-advisor is unverified; ask the secretariat. Accreditation and slots must be confirmed before any commitment.

## Papers to read

Notes exist in `02-paper-notes/` for every item marked (note); the note says what was and was not read.

### Priority 1: early detection from cfDNA and pitfalls
- Zeng et al. 2026, pan-cancer cfMeDIP resource, Nature Cancer 7:384-398 ([note](../../02-paper-notes/pancancer-cfmedip-resource-2026.md)); doi 10.1038/s43018-026-01116-3
- Jamshidi et al. 2022, *Evaluation of cell-free DNA approaches for multi-cancer early detection*, Cancer Cell 40(12):1537-1549 ([note](../../02-paper-notes/mced-cfdna-approaches-comparison-jamshidi-2022.md)); doi 10.1016/j.ccell.2022.10.022
- Wan et al. 2019, *Machine learning enables detection of early-stage colorectal cancer by whole-genome sequencing of plasma cell-free DNA*, BMC Cancer 19:832 ([note](../../02-paper-notes/cfdna-crc-confounder-aware-validation.md)); doi 10.1186/s12885-019-6003-8
- Cristiano et al. 2019, DELFI, Nature ([note](../../02-paper-notes/delfi-cfdna-fragmentation.md))
- Klein et al. 2021 and Liu et al. 2020, CCGA ([note](../../02-paper-notes/ccga-methylation-mced.md))
- SPOT-MAS, eLife 2023 ([note](../../02-paper-notes/spot-mas-multimodal-cfdna.md)); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10567114/)
- Tsui et al. 2025, *Artificial intelligence and machine learning in cell-free-DNA-based diagnostics*, Genome Research 35(1):1-19 ([note](../../02-paper-notes/ai-ml-cfdna-diagnostics-review.md)); [PMC11789496](https://pmc.ncbi.nlm.nih.gov/articles/PMC11789496/)
- Shen et al. 2018, cfMeDIP-seq, Nature 563:579 ([note](../../02-paper-notes/cfmedip-seq-shen-2018.md))
- Bao et al. 2025, multidimensional fragmentomics, Nature Medicine 31:2737 ([note](../../02-paper-notes/multidimensional-cfdna-fragmentomics-natmed-2025.md))

### Priority 2: foundation-model and deep-learning approaches in liquid biopsy
- Fate-AI preprint ([note](../../02-paper-notes/fate-ai-knowledge-informed-cfdna.md)); doi 10.1101/2025.10.20.683167
- UNITE, Science Advances 2026 ([note](../../02-paper-notes/unite-cfdna-deep-learning-shallow-wgs.md)); doi 10.1126/sciadv.ady9432
- ACID, Briefings in Bioinformatics 25(2):bbae053 ([note](../../02-paper-notes/acid-cfdna-language-model.md)); doi 10.1093/bib/bbae053
- Widrich et al., *Detecting Sparse Colorectal Cancer Signals from Multi-Modal cfDNA Representations Using Modern Hopfield Attention*, ICML 2026 workshop ([note](../../02-paper-notes/cfdna-mil-dna-foundation-embeddings.md)); [page](https://icml.cc/virtual/2026/72092). Note: arXiv 2606.20174, which appeared in a search, is an unrelated review.
- cfRNA foundation model on raw reads, medRxiv 2025 ([note](../../02-paper-notes/cfrna-raw-reads-foundation-model-mced.md)); Exai-1, bioRxiv 2025 ([note](../../02-paper-notes/exai-1-cfrna-language-model.md))
- Omnii-1 (vendor page, not peer reviewed; context only) ([note](../../02-paper-notes/omnii-1-radical-numerics.md))

### Priority 2: proteomics
- Bueno Alvez et al. 2023, pan-cancer plasma proteomics, Nature Communications ([note](../../02-paper-notes/plasma-proteomics-pancancer-olink-natcomm-2023.md))
- Wannberg et al., plasma proteins in non-specific symptoms, Nature Communications 17:151 ([note](../../02-paper-notes/plasma-protein-nonspecific-symptoms-cancer.md))
- Smelik et al. 2024, Communications Medicine 4:234 ([note](../../02-paper-notes/multiomics-not-superior-clinical-pancancer-screening.md))

### Priority 2: interpretability and evaluation of genomic models
- Nair et al. 2026, *Interpreting Genomic Language Models using Sparse Autoencoders*, ICML ([note](../../02-paper-notes/genomic-lm-sparse-autoencoders-nair-2026.md))
- Evo 2 technical report ([note](../../02-paper-notes/evo2.md))
- *Sparse Autoencoders Reveal Interpretable Structure in Small Gene Language Models*, arXiv 2507.07486 ([note](../../02-paper-notes/sae-small-gene-language-models.md))
- Mathur and Sachidanandam, Evo 2 variant-effect blind spots, bioRxiv preprint ([note](../../02-paper-notes/evo2-variant-effect-blind-spots.md))
- GENEB, arXiv 2606.04525 ([note](../../02-paper-notes/geneb-genomic-model-comparison.md))
- Repo notes: [Enformer across individuals](../../02-paper-notes/sasse-2023-enformer-per-individual.md), [pretraining contamination](../../02-paper-notes/sc-pretraining-contamination-scontam.md), [scFM cancer outcomes](../../02-paper-notes/scfm-cancer-outcomes-evaluation.md), [SAEs on scFMs](../../02-paper-notes/scfm-sparse-autoencoders.md)

### Priority 3: big-picture
- [Multimodal foundation models in molecular cell biology](../../02-paper-notes/multimodal-foundation-models-cell-biology.md), [multimodal transformers for genomics](../../02-paper-notes/survey-multimodal-transformers-genomics.md), [compositional foundation models](../../02-paper-notes/survey-compositional-fm-cell-biology.md)

## Interpretation, risks, and deliverables

A good score on a held-out cohort shows that something in the data separates early cancer from healthy. It shows that the model encoded tumor biology only if the features pass the claim rule (annotation, intervention, shortcut test). Even then, agreement with annotation does not establish a causal mechanism, and inflammation or other conditions may mimic tumor signal.

- **Data access is the main risk.** Open data are mostly processed features; raw reads, stage-rich multi-site cohorts and anything paired across DNA, RNA and protein sit behind agreements or partners. Mitigation: E0, E1 and E4 run on open data; E3 can fall back to cfDNA views that are paired by construction; E2 and protein modules are conditional; start applications in the first months.
- **Cohort and cancer type are confounded in several public sets**, which makes cohort holdout weaker than it looks. Mitigation: report leave-one-cancer-type-out as well, and state the confound.
- **Confounding and inflated estimates.** Mitigation: held-out evaluation as the primary split, batch-, center- and age-only controls, clinical and tumor-fraction baselines.
- **Early-stage signal may be too weak** for any model; the result is then a documented detection limit (E0), not a failure.
- **Foundation-model cost, licensing and contamination.** Small open-weight encoders, license checks, overlap audit.
- **Source quality.** Several key sources are preprints, workshop posters or vendor pages with internal validation; the notes flag this, and any claim built on them needs the primary paper.
- **Screening prevalence.** At realistic prevalence, positive predictive value can be low even at high specificity; report it explicitly.
- **Scope.** E2 (conditional), E6 and E7 are cuttable; the thesis stands with E0, E1, E3, E4 and E5.
- **Clinical claims.** This is a computational study; no clinical benefit is claimed, and nothing here replaces prospective validation.

**Deliverables:** a coverage inventory and reproducible split definitions; a held-out-cohort evaluation harness with baselines (including clinical and tumor-fraction) and negative controls; per-experiment reports; an interpretability report with the claim rule applied; and a synthesis of what generalizes, what encodes biology, and where the data cannot distinguish the two.

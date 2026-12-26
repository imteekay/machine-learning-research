# Thesis core: what each experiment does, how to test it, and what to expect

A reading guide to the five core experiments (E0–E4) of the [proposal](./proposal.md). The proposal is the official source; this file explains each experiment in plain terms, with an example, a step-by-step procedure and the expected result.

**A note on numbers.** Every example number (sample sizes, fractions, sensitivities) is **made up to illustrate**. Only numbers marked "from the literature" come from the paper notes. The designs here are drafts and will be fixed at pre-registration, before any held-out cohort is opened.

## The general idea

A blood test looks for cell-free DNA (cfDNA) shed by a tumor. AI models for this usually do very well on the data they were trained on. The question is whether the model sees the **tumor** or has just memorized the **hospital, the sequencing batch or the age** of the patients. The thesis core tests this in five steps:

| Step | One-line question |
|---|---|
| **E0** | Do the tools work when the right answer is known? |
| **E1** | How much does ordinary validation overstate performance? |
| **E2** | Does combining the views of the test really help? |
| **E3** | Does the model use the tumor or a shortcut? |
| **E4** | Does it work on a cancer type it has never seen? |

**Prediction target in all of them:** cancer vs. no cancer (binary). The main metric is **sensitivity at 95% and 99% specificity**, split by stage when possible.

## Rules common to all experiments

- **The unit is the patient.** Never put samples from the same patient on both the training and the test side.
- **Threshold set on training data only.** Never pick the cutoff by looking at the test set.
- **Uncertainty by bootstrapping patients, per held-out cohort**, without pooling cohorts.
- **Negative controls always:** shuffled labels; a classifier that sees only batch; only center; only age; one view shuffled across patients.
- **Two evaluation layers.** *Layer A:* all stages, across cohorts, on open data. *Layer B:* stage I–II only, restricted to cohorts whose stage was verified at the month-6 gate.
- **Three-outcome rule** for any Layer B claim: *supported* (lower bound of the interval above a pre-registered floor), *refuted* (upper bound below the reference performance) or *inconclusive* (interval too wide).
- **Pre-registration:** hypotheses, metrics and decision rules are frozen before any held-out cohort is opened.

---

## E0: Training with a known answer

**Goal.** Test the protocol and the interpretability tools in a setting where the right answer is known. It is the only place where "did the model get it right for the right reason?" has an answer key.

**What to understand first.**
- **"Healthy" sample (label 0):** a cfDNA sample from a healthy person, left unchanged.
- **"Cancer" sample (label 1):** a healthy sample into which you **inject tumor signal by software**, at a known fraction. There is no real patient here.
- **The label is known by construction.** The label means "this sample received injected tumor signal (1) or not (0)". It is the thing the model is trained to predict, and there is no clinical doubt about it, because you built both groups.
- **Tumor fraction is a separate quantity.** It says how much signal was injected (0.5%, 1%, 5%...). It exists only for label-1 samples and is not what the model predicts. It is used afterwards to find the detection limit: below which fraction does the model stop recognizing the label-1 samples?
- **"Using the tumor":** the prediction depends on the traces a tumor leaves in the DNA (shorter fragments, less methylated regions). If you raise the tumor fraction, the model becomes more confident; if you shuffle those traces, performance drops.
- **"Shortcut":** a trait that accompanies the label in training without being related to the tumor (for example, the batch).

**Data.**
- Healthy background: healthy samples from FinaleDB, from different studies (each study acts as a "batch").
- Tumor signal: differentially methylated regions and fragment-length profiles from the Zeng compendium, plus the Loyfer cell-type atlas.
- Real mixture references at known fractions: the Shen 2018 cell-line dilution and the Moss 2018 mixing experiments.

**How to do it (example with made-up numbers).**

1. Take 200 healthy samples: 100 from study X (batch A) and 100 from study Y (batch B).
2. Split them into "healthy" (left intact) and "cancer". In the "cancer" samples, inject tumor signal at a known fraction (0.5%, 1%, 2% or 5%, one per sample).
3. Build three sets, each with 50 cancer and 50 healthy samples, with no sample shared between training and test:

| Set | Cancer samples come from | Healthy samples come from | What the "batch" shortcut says |
|---|---|---|---|
| **Training** | 90% batch A, 10% batch B | 10% batch A, 90% batch B | "batch A ⇒ cancer" works |
| **Reversed test** | 10% batch A, 90% batch B | 90% batch A, 10% batch B | "batch A ⇒ cancer" is almost always wrong |
| **Unreversed test** (control) | 50% / 50% | 50% / 50% | batch does not help |

4. Train each view alone (fragment length; methylation) and then the views together. Also train a reference version in which batch and label are independent (50/50).
5. Run the E3 tools (probes, ablation) and check whether they point to the batch as the culprit in the models that use it.

**Why reverse it in the test.** In training, "looking at the tumor" and "looking at the batch" give the same answer, so performance cannot tell them apart. Only when the two cues **disagree** do you learn which one the model followed. In the reversed test, the batch cue points to the wrong label and the tumor cue still points to the right one.

**Possible results (hypothetical).** Sensitivity at 95% specificity:

| Model | Training | Reversed test | Unreversed test |
|---|---|---|---|
| Batch only (negative control) | 0.80 | 0.05 | 0.05 |
| Model that uses the tumor | 0.75 | 0.72 | 0.74 |
| Model that uses the batch | 0.82 | 0.10 | 0.15 |

**What is expected.**
- The batch-only classifier collapses in the reversed test (this confirms that the shortcut exists and can be learned).
- The gain from fusion appears in an **intermediate band** of tumor fraction and disappears when the views are highly correlated.
- The E3 tools flag features that follow the batch in the reversed setting.
- The **detection limit** of each view can be estimated (the fraction at which it stops seeing the tumor).

**When it is refuted.** If fusion never beats the best single view, or if the protocol cannot separate the planted signal from the injected batch.

**What E0 does not show.** That the model learns real tumor biology: the tumor here is synthetic. It shows only that the protocol and the tools work when the answer is known. If it fails, the claims of the later experiments must be scaled back before touching real data.

---

## E1: How much ordinary validation overstates performance

**Goal.** Measure how much reported performance is inflated by random validation, and fix the **floor** that every later model has to beat.

**Reference figures from the literature (from the paper notes).** In the Zeng compendium, methylation alone went from AUC 0.986 in internal cross-validation to 0.674 in an independent cohort. In a colorectal cancer study, AUC was 0.92 with random validation and 0.83 with institution-balanced folds, and a classifier that saw only the institution reached 0.87 under random validation and about 0.50 under matched validation.

**Data.** The Zeng compendium (open source data on Zenodo), FinaleDB fragment tables, Shen 2018 processed matrices and Jamshidi 2022 processed tables. Multi-site cohorts with stage (DELFI, Foda) depend on an access request.

**How to do it.**

1. **Baseline models**, each with regularized regression and gradient boosting: (a) clinical variables only; (b) each view alone (methylation, fragments, end motifs, copy number); (c) a **copy-number-based tumor-fraction estimator**, which is the hardest baseline because tumor fraction explains a large part of the signal.
2. **Three ways of evaluating**, using the same samples:
   - random cross-validation (to show the inflation);
   - confounder-stratified validation (center, batch, library type);
   - **leaving a whole cohort out** (or a whole lab, when each cancer type comes from a single study).
3. **Leakage classifiers:** one that sees only center, one that sees only batch (including single-end vs. paired-end and read length), one that sees only age. If they work, the data leak the label.
4. Stratify fragment features by library type (single-end vs. paired-end) and read length. Also report specificity against non-neoplastic controls where they exist.
5. Report sensitivity at 95% and 99% specificity per held-out cohort, in both layers (A: all stages; B: stage I–II where verified).

**Example reading (hypothetical).**

| Evaluation | Methylation | Center only | Age only |
|---|---|---|---|
| Random validation | 0.95 | 0.85 | 0.70 |
| Center-balanced folds | 0.85 | 0.55 | 0.55 |
| Whole cohort held out | 0.70 | 0.50 | 0.52 |

**What is expected.** A clear drop from random validation to a held-out cohort, **explained** by the center-only and age-only classifiers, which do well under random validation and return to chance once the confounder is matched. Methylation is expected to be at least as strong as fragmentomics.

**When it is refuted.** If the drop is within the confidence interval in every cohort, which would mean these cohorts are well harmonized and that "random validation is enough here".

**Data limit.** In the Zeng compendium each cancer type comes from a single study and controls come from separate studies, so "leave one cohort out" is partly degenerate (it is combined with E4). Zeng mixes single-end (378) and paired-end (596) libraries, analysed separately, and its single-end validation is a 10% hold-out, not an independent cohort. Stage-specific sensitivity needs other cohorts.

**Deliverable.** The evaluation harness itself (code, splits, controls), reused in every later experiment.

---

## E2: Does combining the views help?

**Goal.** See whether combining the views of the same test (methylation, fragment length, end motifs, nucleosomes, copy number) detects cancer better than the **best single view**, the **clinical data** and the **tumor fraction**, in a new cohort.

**Why these views.** They all come from the same sequencing run, so they are paired by construction. Each view makes different mistakes: in the CCGA comparison, the best classifiers detect almost the same cancers but have almost entirely different false positives. So the gain from fusion should show up mainly as **fewer false positives**.

**Data.** cfDNA views from the Zeng compendium and the derived SPOT-MAS tables (figshare). cfRNA and protein are not part of this experiment.

**How to do it.**

1. Same splits and the same held-out cohorts as E1.
2. Compare four ways of combining, with controlled capacity:
   - a regularized linear model on the concatenated views;
   - gradient boosting on the concatenated views;
   - **stacking** (one model per view, then a model that combines their outputs);
   - a **compact neural network** (which will also be the object analysed in E3). No deep cross-attention, because the number of patients is small.
3. **Learning curves:** repeat with growing subsets of patients (for example 20%, 40%, 60%, 80%, 100%) to see how each model evolves and to estimate **how many patients the neural network would need** to beat the classical models.
4. Run the shortcut controls (batch, center, age, library type) on the network's outputs as well.
5. Compare sensitivity and the **number of false positives**, as a paired difference per held-out cohort, with patient-level bootstrap intervals.

**Example reading (hypothetical).** Sensitivity at 95% specificity in a held-out cohort:

| Model | Sensitivity | False positives |
|---|---|---|
| Best single view (fragments) | 0.50 | 25 |
| Clinical data | 0.10 | 25 |
| Tumor-fraction estimator | 0.45 | 25 |
| Stacking | 0.58 | 18 |
| Compact network | 0.57 | 20 |

**What is expected.** A modest gain, smaller in the held-out cohort than in internal validation, coming mainly from **fewer false positives**. Stacking is expected to be at least as good as deeper fusion. A result in which the simple model ties is a valid finding, pre-registered as such.

**When it is refuted.** If fusion is no better than the best single view, the clinical data or the tumor-fraction estimator in the held-out cohorts.

**Caveat.** In the literature read, simple combinations held up well (stacking beat concatenated gradient boosting in SPOT-MAS; a linear or copy-number method stayed competitive in Fate-AI). But in Zeng, adding fragment ratios raised methylation from AUC 0.674 to 0.954 in validation. So "deep fusion adds nothing" is a hypothesis to test, not a rule.

---

## E3: Does the model use the tumor or a shortcut?

**Goal.** Open the compact neural network from E2 and check **what it actually uses**, applying the "*decodable is not used*" rule: a piece of information can be present in the internal layers (decodable) without the model depending on it.

**Claim rule.** A feature counts as "encodes tumor biology" only if it passes **all three** tests, in a held-out cohort:

1. **Alignment:** it agrees with known biological annotation;
2. **Intervention:** when switched off or altered, the model's output changes in the predicted direction;
3. **Shortcut:** it is not better explained by age, sex, batch or center than by the tumor.

**Data.** Open annotations (JASPAR 2026 and CollecTRI verified; HOCOMOCO, MSigDB Hallmark and Roadmap chromatin states still to be verified), the Loyfer cell-type atlas, Moss 2018 (tissue of origin), differentially methylated regions from Zeng, and the Snyder 2016 nucleosome maps (used only as a reference, nothing is trained on them).

**How to do it.**

1. Extract the features of the intermediate layer of the E2 network (a light autoencoder or sparse dictionary on that layer; no heavy SAEs). For the classical models, use attribution by **feature group**.
2. **Alignment:** compare each feature with region-level annotations (bins and methylated regions mapped to the reference genome): tissue of origin, tumor-hypomethylated regions, nucleosome signatures and, where it makes sense, a motif scan. The motif scan must be compared with a **simple baseline** (without it, "found a motif" means nothing).
3. **Intervention:** switch the feature off or alter it and check whether the output moves as predicted. Null controls:
   - switching off random features of the **same cardinality and activation norm**;
   - using **mean-ablation or resampling** instead of zeroing, so that a drop in the output is not just the effect of pushing the activation off the data distribution;
   - permuting or ablating **groups of annotated input features**.
4. **Shortcut:** check whether the same feature predicts age, sex, batch, center or library type better than it predicts the tumor.
5. Count how many features pass all three tests, in a held-out cohort.

**Example (hypothetical).** A feature seems to detect "tumor-hypomethylated regions".

| Test | Result | Passes? |
|---|---|---|
| Alignment | 70% of its strongest regions are hypomethylated in tumors | Yes |
| Intervention | Switching it off lowers the cancer score by more than switching off 100 random features of the same size | Yes |
| Shortcut | It predicts age (AUC 0.75) better than it predicts the tumor (AUC 0.62) | **No** |

Outcome: the feature is **decodable** (it aligns and has an effect) but is explained by age. It does **not** count as tumor biology.

**Hypotheses (and what is expected).**
- **H3a:** some features align with known biology (tissue of origin, nucleosomes, transcription-factor motifs).
- **H3b:** intervening on them changes the output in the predicted direction.
- **H3c:** some high-attribution features track age or batch.
- **Expected:** partial support. Many align, only a minority pass the intervention test, and some are confounded.

**When it is refuted** (the claim "the model encodes tumor biology"). If no feature passes all three conditions in a held-out cohort.

**Role of E0.** The same protocol is tested first in E0, where the batch is known to be the shortcut. If it does not point to the batch there, the result here cannot be trusted.

**Caveat.** Agreeing with an annotation does not prove a causal mechanism, and inflammation or other conditions can mimic tumor signal. Sequence-level controls (permuted positions, swapped flanks) apply only to the future sequence-encoder experiment (FW2), not to this network on aggregated features.

---

## E4: Does it work on a cancer type it has never seen?

**Goal.** Find out whether the model learned something **general** about tumors or just memorized each type. If there is a shared signal, it should transfer to a cancer type left out of training.

**Data.** The Zeng compendium (including the three cancer types in its validation set that are absent from the primary set), FinaleDB (several conditions across 8 studies), Tao (colorectal vs. stomach, single center) and DELFI (7 cancers, controlled access). Caution: in several public sets the cancer type coincides with the study, and healthy controls come from other studies. This is a confounder to be tested, not hidden.

**How to do it.**

1. **Leave one cancer type out:** train on some types (each against healthy controls) and test on the missing type. Repeat leaving each type out once. When there is more than one center, also leave one center or lab out.
2. Split the features into two groups:
   - **shared signal:** global loss of methylation, general shortening of fragments;
   - **type-specific signal:** regions or patterns typical of each cancer.
3. Train and test each group separately and compare which one transfers better.
4. Compare with the **within-type** performance (trained and tested on the same cancer), which is the ceiling.
5. Report sensitivity at 95% specificity on the new type, by feature group, and test the confounder "controls from another study".

**Example (hypothetical).** Train on colorectal, lung and breast, test on stomach:

| Feature group | Sensitivity on the new type | Within type (ceiling) |
|---|---|---|
| Shared signal | 0.40 | 0.50 |
| Specific signal | 0.05 | 0.55 |
| All | 0.30 | 0.58 |

**What is expected.** **Partial** transfer: the shared signal transfers and the specific one does not, strongest for cancers that shed a lot of tumor DNA into the blood.

**When it is refuted.** If performance on the new type is at chance for all groups, or if it equals the within-type performance (which would point to leakage, not transfer).

**Why it matters.** If it transfers, part of what the model learns is a general property of tumor DNA, which matters for pan-cancer screening. If it does not, each cancer needs its own labeled data, and pooling rare types does not solve it.

---

## How the five fit together

```
E0  do the tools work with a known answer?      (calibrates everything after it)
 └─ E1  what is the honest performance floor?   (sets the yardstick and the evaluation code)
     └─ E2  does fusing the views beat that floor?   (builds the model, including the compact network)
         └─ E3  does the model use the tumor or a shortcut?   (audits the E2 model)
             └─ E4  is what it learned general?   (test on a cancer type never seen)
```

If E0 fails, the E3 results cannot be trusted. If E1 shows no drop between random validation and a held-out cohort, that is also a result (the cohorts are well harmonized). If E2 does not beat the simple models, E3 still works on the classical models through group attribution, and the conclusion is that the neural network is not justified in this regime of few patients.

## Outside the core (for reference)

- **C1, Brazilian context:** describes stage at diagnosis, missing stage by region and the positive predictive value expected in the SUS, from public data. It uses no model.
- **FW1, FW2, FW3:** external validation with a partner hospital, a sequence encoder and a bridge to single cells. These are future experiments, described in the [proposal](./proposal.md).

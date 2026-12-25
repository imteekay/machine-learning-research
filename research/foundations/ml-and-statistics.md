# ML and statistics foundations for the multimodal cfDNA thesis

Starting level: solid classical ML and deep learning, models shipped to production, exploratory analysis, metrics, basic statistics. So this file does **not** re-teach models. It covers what the thesis needs and production ML rarely trains: inference with far more features than samples, honest evaluation of diagnostic tests, confounding and shortcut learning, simulation of planted signals, sequence models for DNA, and interpretability that can be falsified. How the graph was derived and how to study a node: [README](./README.md).

**Cold audit first.** For each node, answer its recall questions closed-book before reading anything. At 85% or more, skip the learning part and keep only the build task.

## Contents

- [The graph and the schedule](#the-graph-and-the-schedule)
- [M1 High-dimensional statistics and honest uncertainty](#m1-high-dimensional-statistics-and-honest-uncertainty)
- [M2 Evaluating diagnostic models](#m2-evaluating-diagnostic-models)
- [M3 Confounding, batch effects and shortcut learning](#m3-confounding-batch-effects-and-shortcut-learning)
- [M4 Fusion and ensembling baselines](#m4-fusion-and-ensembling-baselines)
- [M5 Mixtures, tumor fraction and simulation](#m5-mixtures-tumor-fraction-and-simulation)
- [M6 Sequence models for DNA and multiple-instance learning](#m6-sequence-models-for-dna-and-multiple-instance-learning)
- [M7 Interpretability you can falsify](#m7-interpretability-you-can-falsify)
- [M8 Causal inference and experimental design (deferred)](#m8-causal-inference-and-experimental-design-deferred)
- [Progress](#progress)

## The graph and the schedule

Ordered by when the thesis needs each node, not by textbook order.

| Order | Node | Needed for | Hours (guess) |
| --- | --- | --- | --- |
| 1 | M2 Diagnostic evaluation | E0, E1 harness | 10 |
| 2 | M3 Confounding and shortcuts | E0, E1, E5 | 8 |
| 3 | M1 High-dimensional statistics | E0, E1 intervals | 8 |
| 4 | M5 Mixtures and simulation | E0, E6 | 8 |
| 5 | M4 Fusion baselines | E3 | 6 |
| 6 | M6 DNA sequence models and MIL | E2 | 12 |
| 7 | M7 Interpretability | E4 | 12 |
| 8 | M8 Causal inference | later (virtual cell) | 10 |

About 64 hours for M1 to M7 (about 32 weeks at 2h a week), or about 75 hours with M8; alongside biology this fits the proposal's first two years. Recalibrate after the first nodes. If your cold audit clears a node, the time drops.

Repo resources used throughout: [`books/practical-statistics-for-data-scientists`](../../books/practical-statistics-for-data-scientists), [`books/an-introduction-to-statistical-learning-wtih-applications-in-python`](../../books/an-introduction-to-statistical-learning-wtih-applications-in-python), [`books/mathematics-for-machine-learning`](../../books/mathematics-for-machine-learning/README.md), [`books/understanding-deep-learning`](../../books/understanding-deep-learning/README.md), [`books/causal-inference-with-python`](../../books/causal-inference-with-python/README.md), [`courses/multimodal-machine-learning`](../../courses/multimodal-machine-learning/README.md), [`courses/attention-in-transformers`](../../courses/attention-in-transformers/README.md).

External sources below are from my general knowledge; check availability.

---

## M1 High-dimensional statistics and honest uncertainty

**Your edge and the gap.** You know regularization and cross-validation. The gap is how things break when there are 10^4 to 10^6 features and a few hundred patients, and how to put intervals on results when samples are not independent.

**Why.** E0 and E1 report sensitivity at fixed specificity with intervals per held-out cohort. A wrong interval or a leaked feature selection invalidates the headline.

**Prerequisites.** Basic statistics.

**Learn from.** *The Elements of Statistical Learning* (Hastie, Tibshirani, Friedman): chapters on linear methods, model assessment (including the section on the wrong and right way to do cross-validation), high-dimensional problems; *Statistical Learning with Sparsity* (Hastie, Tibshirani, Wainwright); repo ISL and Practical Statistics.

**You can.**
- Explain why ordinary least squares fails when p > n, and choose between ridge, lasso and elastic net.
- Run a bootstrap that resamples **patients**, not samples, and know what it estimates.
- Control the false-discovery rate across thousands of tests.
- Do feature selection **inside** cross-validation folds, and show the leak when it is not.
- Compare two models on the same patients with a paired interval, not two overlapping intervals.
- Choose the permutation unit for a null that preserves the confounder structure.

### Recall

<details><summary>1. Why does ordinary least squares fail when there are more features than samples?</summary>

The design matrix is rank-deficient, so infinitely many solutions fit the training data perfectly. A penalty (or dimension reduction) picks one and controls variance.
</details>

<details><summary>2. Lasso vs ridge vs elastic net: what does each do and when would you choose it?</summary>

Ridge shrinks all coefficients and keeps them; lasso (L1) sets many to exactly zero, giving a sparse model but picking arbitrarily among correlated features; elastic net blends both and handles groups of correlated features better. Omics features are highly correlated, so elastic net is common.
</details>

<details><summary>3. Why bootstrap patients rather than individual samples or fragments?</summary>

Observations from one patient are not independent; resampling them separately gives too-narrow intervals. The patient is the unit of generalization, so it is the unit to resample (cluster bootstrap).
</details>

<details><summary>4. You test 20,000 features at alpha = 0.05 with no true effects. How many hits? What does Benjamini-Hochberg control?</summary>

About 1,000 false hits. BH controls the expected proportion of false discoveries among the features you call significant, not the chance of any false positive.
</details>

<details><summary>5. Why does selecting the top features on the whole dataset and then cross-validating give optimistic results?</summary>

The selection used labels from the test folds, so test information leaked into training. On pure-noise data this can give strong apparent accuracy. Selection must be redone inside each training fold (nested).
</details>

<details><summary>6. Two models' 95% intervals overlap on the same cohort. Can you conclude they do not differ?</summary>

No. The models are evaluated on the same patients, so their errors are correlated, and the interval of the *paired difference* is typically much narrower than either interval alone (when their errors are positively correlated, which is the usual case). Test the difference directly.
</details>

<details><summary>7. What is permuted in a permutation test for a classifier trained across cohorts?</summary>

Labels, but *within* strata such as cohort or center, so the permutation preserves confounder structure and tests only the label-feature relationship.
</details>

<details><summary>8. What does a 95% confidence interval mean?</summary>

That an interval-building procedure covers the true value 95% of the time over repeated samples, not that the true value has a 95% chance of lying in this particular interval.
</details>

**Build.**
1. Generate p = 20,000 pure-noise features for n = 100 patients and random labels. Select the top 50 features by correlation on all data and cross-validate a logistic model. *Predict* the AUC. Redo with selection inside folds; the AUC should fall to about 0.5.
2. Simulate 40 patients with 5 correlated samples each. Compare the coverage of a naive bootstrap interval and a patient-level bootstrap over many repeats. *Predict* which under-covers.

**Transfer.** In the [Jamshidi note](../virtual-cell-research/02-paper-notes/mced-cfdna-approaches-comparison-jamshidi-2022.md), identify where uncertainty was or was not reported, and what unit was resampled.

**Bridge.** Write the proposal's "Metrics and decision rules" paragraph as pseudocode: which resampling unit, which interval, which paired test.

**Card seeds.** *Motivation:* "Why must feature selection be inside the cross-validation loop?" *Comparison:* "Lasso vs elastic net." *Condition reversal:* "A naive bootstrap is valid only if ... "

---

## M2 Evaluating diagnostic models

**Your edge and the gap.** You know ROC AUC, precision and recall. The gap is the clinical-test frame: sensitivity at a fixed specificity, predictive value at screening prevalence, calibration, sample size, and the study-design biases specific to diagnostics.

**Why.** Every claim in the thesis is a diagnostic claim. The proposal sets metrics and decision rules in advance; you have to defend them.

**Prerequisites.** M1 is helpful but not required.

**Learn from.**
- Pepe, *The Statistical Evaluation of Medical Tests for Classification and Prediction*.
- Steyerberg, *Clinical Prediction Models*.
- Riley et al. 2020, "Calculating the sample size required for developing a clinical prediction model", BMJ.
- Van Calster et al. 2019, "Calibration: the Achilles heel of predictive analytics", BMC Medicine.
- Kapoor and Narayanan 2023, "Leakage and the reproducibility crisis in machine-learning-based science", Patterns.
- TRIPOD and TRIPOD+AI reporting guidance; Vickers and Elkin 2006 on decision curves.

**You can.**
- Compute PPV and NPV from sensitivity, specificity and prevalence, and say why a high-specificity test can still have a low PPV for a rare disease.
- Choose an operating threshold on **training** controls only and report held-out sensitivity at that threshold.
- Judge when AUC hides poor performance in the high-specificity region (partial AUC).
- Put correct intervals (for example Wilson or Clopper-Pearson) on a sensitivity based on a small number of cases.
- Read and draw a calibration plot, and recalibrate.
- Name the study-design biases (spectrum bias, case-control sampling, verification bias, lead-time and length bias) and the standard leakage routes.

### Recall

<details><summary>1. A test has sensitivity 50%, specificity 99.5%. In a screening population with 1% prevalence, what is the PPV?</summary>

PPV = (0.5 × 0.01) / (0.5 × 0.01 + 0.005 × 0.99) = 0.005 / (0.005 + 0.00495) ≈ 0.50. About half of positive results are false, even at 99.5% specificity.
</details>

<details><summary>2. Why does a case-control study overstate performance relative to screening?</summary>

Cases are often clearly diseased and controls clearly healthy (spectrum bias), and the prevalence differs from screening. Sensitivity and specificity may look good while PPV in the real population is much lower.
</details>

<details><summary>3. You need sensitivity at 99% specificity from 200 control samples. Why is the threshold unstable?</summary>

The 99th percentile of 200 controls is set by about the top 2 controls. Adding or removing a few controls moves the threshold a lot. Use more controls, report the uncertainty of the threshold (bootstrap controls), or state that the estimate is noisy.
</details>

<details><summary>4. Why is a threshold chosen on the test set a problem?</summary>

It tunes the operating point to the test data, so the reported sensitivity and specificity are optimistic. Thresholds are set on training (or validation) data and applied unchanged to held-out cohorts.
</details>

<details><summary>5. A calibration plot shows predicted 0.8 but observed 0.5. What does that say and how can it be fixed?</summary>

The model over-predicts risk (overconfident, if the slope is also too steep). Recalibration (Platt scaling or isotonic regression fit on held-out data, or a recalibration intercept and slope) can fix it, but only if the shift is stable; calibration may break across cohorts.
</details>

<details><summary>6. Give three leakage routes in a diagnostic ML study.</summary>

Same patient in train and test; preprocessing or feature selection fit on all data before splitting; test-set tuning (thresholds, hyperparameters); batch or center correlated with the label; features that encode the outcome (post-diagnosis information).
</details>

<details><summary>7. Sensitivity is 4 of 20 stage I cancers. Is that "20% sensitivity"? What should you report?</summary>

20% is the point estimate, with a very wide interval (roughly 6% to 44% with an exact method). Report the count and an exact or Wilson interval, and be careful about comparing it with another stage's value.
</details>

<details><summary>8. What does a decision curve show?</summary>

The net benefit of acting on the model's predictions across threshold probabilities, compared with treating everyone or no one. It ties performance to a clinical decision.
</details>

**Build.**
1. Plot PPV versus prevalence for several sensitivity and specificity pairs; mark the prevalences of common screening scenarios you can source.
2. *Predict first*, then simulate: with 200 controls, how much does sensitivity at a 99%-specificity threshold vary across resamples of controls? Repeat with 2,000 controls.
3. Compute an exact interval for 4/20.

**Transfer.** In the proposal's CCGA row (sensitivity by stage 16.8/40.4/77.0/90.1 at 99.5%), say what extra information you need to judge how precise each number is.

**Bridge.** Write the E1 metrics section as a pre-registration: thresholds from training only, stage-specific intervals, PPV at a stated prevalence.

**Card seeds.** *Short proof:* "Write PPV from sensitivity, specificity, prevalence." *Condition reversal:* "Sensitivity at 99% specificity is stable only if ..." *Definition:* "Spectrum bias."

---

## M3 Confounding, batch effects and shortcut learning

**Your edge and the gap.** You have seen distribution shift in production. The gap is a formal view of confounding, batch correction and its limits, and how to design controls that expose shortcuts before claiming biology.

**Why.** The proposal's evidence says random folds are inflated by center, age and batch, and E0/E1 are built to measure that.

**Prerequisites.** M2.

**Learn from.**
- Repo: [`books/causal-inference-with-python`](../../books/causal-inference-with-python/README.md) for DAGs and confounding.
- Geirhos et al. 2020, "Shortcut learning in deep neural networks", Nature Machine Intelligence.
- Leek et al. 2010, "Tackling the widespread and critical impact of batch effects in high-throughput data", Nature Reviews Genetics.
- Johnson et al. 2007 (ComBat) for the method and its assumptions.
- Repo notes: [CRC confounders](../virtual-cell-research/02-paper-notes/cfdna-crc-confounder-aware-validation.md), [AI/ML in cfDNA review](../virtual-cell-research/02-paper-notes/ai-ml-cfdna-diagnostics-review.md).

**You can.**
- Draw a DAG with label, features, batch, center and age; say which paths a classifier can exploit.
- Explain why batch correction can remove real signal or fail when batch is confounded with the label.
- Design negative controls: label shuffling, batch-only, center-only and age-only classifiers, and a view shuffled across patients.
- Interpret "performance falls under matched validation" as evidence about the shortcut.
- Distinguish random, grouped, cohort-held-out and leave-one-cancer-type-out splits and say what each estimates.

### Recall

<details><summary>1. A center-only classifier gets AUC 0.87 under random k-fold. What does that tell you?</summary>

Center is strongly associated with the label in the sample (different cases and controls per center), so any feature that tracks center can look predictive. Random folds let the model learn center; performance should collapse to about 0.5 when folds are matched on center.
</details>

<details><summary>2. Why can batch correction fail when batch and label are confounded?</summary>

If a batch contains mainly one class, removing batch effects also removes class differences, or leaves both mixed up. The correction cannot tell which variation is technical.
</details>

<details><summary>3. What do leave-one-cohort-out and leave-one-cancer-type-out each estimate?</summary>

Leave-one-cohort-out: generalization to a new center, lab, population. Leave-one-cancer-type-out: transfer to a different disease. They answer different questions, and in several public sets cohort and cancer type coincide.
</details>

<details><summary>4. What is a negative control, and name two for a cfDNA classifier.</summary>

A test where the true answer is no signal, to expose shortcuts. Examples: label shuffling (should give chance), a classifier from batch or age alone, or a view shuffled across patients.
</details>

<details><summary>5. What is shortcut learning?</summary>

A model uses an easy feature that correlates with the label in the training data (such as site, scanner, tube, age) instead of the intended signal, and fails when the correlation changes.
</details>

<details><summary>6. If cancer patients are on average 11 years older than controls, what do you do?</summary>

Treat age as a confounder: report an age-only baseline, match or stratify by age, include age as a covariate where appropriate, and check that performance survives within age strata.
</details>

<details><summary>7. In E0, why add a batch effect that is correlated with the label in training and reversed in test?</summary>

If the model uses batch, performance drops (or inverts) under the reversal; if it uses the planted signal, it holds. It creates a case where the truth is known.
</details>

<details><summary>8. When is adjusting for a variable harmful?</summary>

When it is a collider or lies on the causal path from exposure to outcome (mediator), adjustment can introduce or remove real association. Adjusting for a confounder is right; adjusting for everything is not.
</details>

**Build.** Simulate two centers with different class ratios and a center-specific feature offset. Train a classifier with random splits and with center-held-out splits. *Predict* the AUC gap, then verify. Add a center-only classifier and a label-shuffle control. Try batch correction and see when it helps or hurts as you change how confounded center and label are.

**Transfer.** From the CRC confounders note, extract the AUCs under random and matched validation and write what each control would have shown.

**Bridge.** Draw the DAG for E1 and list each negative control next to the path it blocks.

**Card seeds.** *Motivation:* "Why must a model be tested on a held-out center?" *Condition reversal:* "Batch correction is safe only if ... " *Comparison:* "Confounder vs mediator vs collider."

---

## M4 Fusion and ensembling baselines

**Your edge and the gap.** You know gradient boosting and neural networks. The gap is fusing views with different sizes, noise and missingness, and doing stacking without leakage on small data.

**Why.** E3's hypothesis is that fusion beats the best single view; the proposal's evidence says a stacking ensemble beat concatenation, so the baselines have to be built correctly.

**Prerequisites.** M1, M2.

**Learn from.** *ESL* chapters on ensembles and stacking; the Kaggle book in the repo (stacking and validation chapters); repo [`courses/multimodal-machine-learning`](../../courses/multimodal-machine-learning/README.md); [SPOT-MAS note](../virtual-cell-research/02-paper-notes/spot-mas-multimodal-cfdna.md).

**You can.**
- Distinguish early (concatenation), late (stacking) and intermediate (cross-attention) fusion.
- Build stacking with out-of-fold predictions in a nested scheme and explain the leak when you do not.
- Handle a missing modality (modality dropout, imputation, per-view models).
- Choose view-specific regularized linear models as the strong default for small n.
- Compare fusion to the best single view with a paired test.

### Recall

<details><summary>1. Why must stacking use out-of-fold predictions for the meta-model?</summary>

Base models' predictions on their own training data are overfit, so a meta-model trained on them learns to trust them too much. Out-of-fold predictions mimic the predictions on new data.
</details>

<details><summary>2. Early vs late fusion: when does each tend to win?</summary>

Early fusion (concatenation) can capture interactions but suffers when views are high-dimensional with few samples. Late fusion (stacking) is robust with small n and handles views of different scale and missingness. The proposal's evidence says stacking beat concatenation in one study.
</details>

<details><summary>3. Why can fusion help specificity more than sensitivity?</summary>

If views detect largely the same cancers but make different false positives, requiring agreement removes false positives without losing true ones. That matches the pattern reported for the compared classifiers.
</details>

<details><summary>4. How can a model handle a patient with no cfRNA data?</summary>

Train with modality dropout so the fusion head works without the view, or keep separate per-view models and combine only the available ones.
</details>

<details><summary>5. A deep fusion model beats concatenated GBDT by 1 AUC point in one cohort. Enough?</summary>

Not on its own: check paired intervals per held-out cohort, compare to the best single view and the tumor-fraction baseline, and check the batch-only control. A gain smaller than the interval or in only one cohort does not count (the proposal's rule).
</details>

<details><summary>6. What is the risk of feature selection per view before fusion?</summary>

Selection on all data leaks labels. Do it inside the training folds of the outer loop.
</details>

**Build.** Simulate three views of different noise with a shared signal and partly independent errors. Compare best-single, concatenation, stacking (out-of-fold) and stacking with leaky in-fold predictions. *Predict* the ranking, and the size of the leak's inflation, then check.

**Transfer.** In the SPOT-MAS note, identify the stacking design and say what leak it must avoid.

**Bridge.** Write the E3 baseline ladder in a table: best-single, late fusion, early fusion, cross-attention, tumor-fraction baseline, with the comparison test for each.

**Card seeds.** *Short proof:* "Why does in-fold stacking overfit?" *Comparison:* "Early vs late fusion." *Condition reversal:* "Fusion helps specificity only if ... "

---

## M5 Mixtures, tumor fraction and simulation

**Your edge and the gap.** You can fit models. The gap is building a simulator with known ground truth, reasoning about detection limits from counts, and deconvolution.

**Why.** E0 *is* a simulator: tumor signal mixed into healthy cfDNA at known fractions. E6 and B8 use deconvolution.

**Prerequisites.** M1, B3, B4.

**Learn from.** Moss et al. 2018 (methylation atlas deconvolution by non-negative least squares); Newman et al. 2015 (CIBERSORT); Adalsteinsson et al. 2017 (ichorCNA, a hidden Markov model estimating tumor fraction from copy number); Durbin et al., *Biological Sequence Analysis*, for HMMs; repo [`mathematics-for-machine-learning`](../../books/mathematics-for-machine-learning/README.md) for constrained optimization.

**You can.**
- Write a generative model for methylation counts (beta-binomial) and fragment counts (Poisson or negative binomial).
- Mix two profiles at a known fraction and compute the expected number of tumor-derived molecules at a locus.
- Reason about the detection limit as a function of depth, tumor fraction and number of informative loci.
- Solve a deconvolution problem with non-negative least squares and say when it fails.
- Explain what a hidden Markov model adds to thresholding when estimating copy number.
- Design a simulation that has a planted signal, a batch effect, and a reversal in the test set.

### Recall

<details><summary>1. A sample has 30 million fragments and tumor fraction 0.1%. About how many tumor-derived fragments are there overall? What does that mean per locus?</summary>

About 30,000 overall. Spread over the genome, a single locus gets a tiny share; so single-locus detection is hopeless and methods must aggregate across many informative regions or features.
</details>

<details><summary>2. How do you model methylation read counts at a CpG for a given methylation rate?</summary>

Counts of methylated reads out of total reads follow a binomial; across samples the rate varies, which gives a beta-binomial (overdispersion). The mixing rule: expected rate = (1 − f)·healthy rate + f·tumor rate for tumor fraction f.
</details>

<details><summary>3. Write the deconvolution problem and its constraint.</summary>

Minimize ||y − Xw||² with w ≥ 0 (and often Σw = 1), where X holds cell-type reference profiles. Non-negative least squares is a simple solver.
</details>

<details><summary>4. A deconvolution returns 12% for a cell type that should be absent. Name two causes.</summary>

A truly missing reference type absorbed by a similar one, or near-collinear references that cannot be separated; also batch or platform mismatch between reference and sample.
</details>

<details><summary>5. What does ichorCNA's hidden Markov model add over thresholding copy-number segments?</summary>

It models copy-number states and their transitions together with tumor fraction and ploidy, so noisy bins borrow strength from neighbors and the tumor fraction is estimated jointly. Detection still has a lower limit (a few percent per the paper).
</details>

<details><summary>6. Why simulate before touching real cohorts?</summary>

Only in a simulation is the true signal known, so you can verify that the evaluation protocol and the interpretability tools recover it, and calibrate how weak a signal each can detect.
</details>

<details><summary>7. What makes a simulated batch effect realistic enough to be a test?</summary>

It should affect the same features as the real signal at a similar scale, correlate with the label in training, and reverse in the test set. A trivially separable batch effect tests nothing.
</details>

**Build.** Implement E0 in miniature: healthy methylation profiles from a beta-binomial, a tumor profile with shifted rates at 100 regions, mixtures at f from 0.1% to 10%, a reversed batch effect, and a regularized classifier. *Predict* the tumor fraction at which sensitivity at 95% specificity reaches 50%, then compute it and vary depth. Then run NNLS deconvolution on 5 cell types.

**Transfer.** Read the proposal's E0 design and list every simulation parameter you need to choose and what would justify each.

**Bridge.** Write the E0 simulator specification as a one-page design the proposal can cite.

**Card seeds.** *Short proof:* "Expected tumor molecules per locus." *Definition:* "Beta-binomial." *Condition reversal:* "NNLS recovers fractions only if ... "

---

## M6 Sequence models for DNA and multiple-instance learning

**Your edge and the gap.** You know transformers. The gap is what changes for DNA: a 4-letter alphabet, reverse-complement symmetry, very long contexts, and the fact that the thesis's inputs are 100 to 200 bp fragments in bags of millions.

**Why.** E2 asks whether a sequence encoder adds anything over hand-crafted features. You need to build the baselines and know the models' limits.

**Prerequisites.** M4, B2, B3.

**Learn from.** Repo [`courses/attention-in-transformers`](../../courses/attention-in-transformers/README.md) and [`books/understanding-deep-learning`](../../books/understanding-deep-learning/README.md); [`books/deep-learning-for-biology`](../../books/deep-learning-for-biology/learning-the-logic-of-dna.md); papers: DeepSEA (Zhou and Troyanskaya 2015), Enformer (Avsec et al. 2021), HyenaDNA (Nguyen et al. 2023), Caduceus (Schiff et al. 2024), Evo 2 (see the [repo note](../virtual-cell-research/02-paper-notes/evo2.md)); Ilse et al. 2018, "Attention-based Deep Multiple Instance Learning".

**You can.**
- Compare tokenizations for DNA (single nucleotide, k-mer, byte-pair) and their costs.
- Explain a convolutional filter as a learned motif and how it relates to a position weight matrix.
- Explain why long-context models (HyenaDNA, Mamba-style) exist and why that matters little for 100 to 200 bp fragments.
- Explain reverse-complement equivariance and why DNA models care.
- Build a frozen-embedding plus small-head pipeline and compare it to k-mer and hand-crafted baselines.
- Set up attention-based multiple-instance learning where a patient is a bag of fragments.

### Recall

<details><summary>1. Why is attention costly on DNA, and what do HyenaDNA-style models do about it?</summary>

DNA sequences of interest are very long and attention costs grow quadratically in length. Long-convolution or state-space layers scale sub-quadratically, which allows much longer context at single-nucleotide resolution.
</details>

<details><summary>2. Why might long-context models add little for 100-200 bp fragments?</summary>

Their advantage is long-range context, and a fragment is short. (The proposal also notes that Evo 2 was not trained on fragments of that length.) Gains would have to come from the learned local representation, which a simpler k-mer baseline may match.
</details>

<details><summary>3. What is reverse-complement equivariance?</summary>

DNA is double-stranded: a sequence and its reverse complement describe the same molecule from the other strand. A model that respects this gives matched outputs for both; some architectures build it in, others learn it with augmentation.
</details>

<details><summary>4. How is a first-layer convolution filter on one-hot DNA related to a PWM?</summary>

Its weights give a score for each base at each position, similar to a position weight matrix (though unnormalized scores, not log-odds probabilities); trained filters often resemble known motifs.
</details>

<details><summary>5. In multiple-instance learning, what is the "bag" and the "instance" for cfDNA, and what does attention pooling do?</summary>

A patient is a bag; fragments are instances; only the bag has a label. Attention pooling learns weights per fragment and combines them into one patient vector, so a few informative fragments can dominate. With millions of fragments, a subset is sampled per step.
</details>

<details><summary>6. What baselines must a frozen DNA-model embedding beat in E2?</summary>

Hand-crafted features (fragment length, end motifs, methylation), k-mer frequency models, and a flank or position invariance control. Without them, any gain is uninterpretable.
</details>

<details><summary>7. What does pretraining overlap risk mean here?</summary>

If a model's pretraining data included the evaluation cohort or genome regions, results may reflect memorization. The proposal treats such checkpoints as unable to support a generalization claim.
</details>

**Build.** Implement a one-hot CNN with one convolution layer and max-pooling, and a 6-mer count logistic regression, on a synthetic task where the label is the presence of a planted motif. *Predict* which wins at low signal, then compare. Extract the filters and compare them with the planted motif. Add reverse-complement augmentation and check the effect. Then build a small attention-MIL head over bags of simulated fragments.

**Transfer.** In the [Evo 2 blind-spots note](../virtual-cell-research/02-paper-notes/evo2-variant-effect-blind-spots.md), explain the flank-invariance control and write how you would adapt it to a fragment encoder.

**Bridge.** Write the E2 comparison table: embeddings vs hand-crafted vs k-mer, with identical splits and capacity.

**Card seeds.** *Definition:* "Reverse-complement equivariance." *Comparison:* "Single-nucleotide vs k-mer tokenization." *Motivation:* "Why does multiple-instance learning fit patient-level labels?"

---

## M7 Interpretability you can falsify

**Your edge and the gap.** You can use SHAP and attention maps. The gap is the difference between *decodable* and *used*, controls for probes, sparse autoencoders, and causal interventions on features.

**Why.** E4 is the thesis's interpretability question, with an explicit claim rule: a feature counts only if it aligns with annotation in a held-out cohort, its intervention changes the output as predicted, and a confounder does not explain it better.

**Prerequisites.** M3, M6, B3, B4, B8.

**Learn from.**
- Hewitt and Liang 2019, "Designing and Interpreting Probes with Control Tasks".
- Adebayo et al. 2018, "Sanity Checks for Saliency Maps".
- Bricken et al. 2023, "Towards Monosemanticity", and Cunningham et al. 2023, "Sparse Autoencoders Find Highly Interpretable Features in Language Models".
- Belinkov 2022, "Probing Classifiers: Promises, Shortcomings, and Advances".
- Repo: [Nair et al. note](../virtual-cell-research/02-paper-notes/genomic-lm-sparse-autoencoders-nair-2026.md), [small-model SAEs](../virtual-cell-research/02-paper-notes/sae-small-gene-language-models.md).

**You can.**
- Explain why a probe that decodes a concept does not show the model uses it, and what a control task is.
- Describe a sparse autoencoder (dictionary learning with a sparsity penalty), its failure modes (dead features, feature splitting) and what "explained variance" and "reconstruction loss" mean.
- Describe interventions: ablation, activation patching and steering, and what they test.
- Apply sanity checks to attributions.
- Apply the proposal's claim rule to a feature and name the evidence for each condition.

### Recall

<details><summary>1. A linear probe on layer 6 predicts tissue of origin at 90% accuracy. What may you conclude?</summary>

That the information is linearly decodable from layer 6. Not that the model uses it for its prediction, nor that the representation is "about" tissue of origin. You need a control task (to measure selectivity), a simple-input baseline, and an intervention.
</details>

<details><summary>2. What is a control task for a probe?</summary>

A task with the same inputs where each input type gets a fixed random label, so the only way to solve it is memorization. A good probe has high *selectivity*: real-task accuracy minus control-task accuracy.
</details>

<details><summary>3. What does a sparse autoencoder do and how is it trained?</summary>

It learns an overcomplete dictionary: activations are encoded into many sparse features and decoded back, trained to reconstruct activations under a sparsity penalty. Features that are active rarely and align with concepts are easier to read than raw neurons.
</details>

<details><summary>4. Name two failure modes of SAEs.</summary>

Dead features that never activate; feature splitting where one concept spreads over many features (or merges across a size change); reconstruction errors that hide what the model really uses; and sensitivity to the training data and sparsity setting.
</details>

<details><summary>5. What is the difference between ablating a feature and steering it?</summary>

Ablation sets it to zero (or a mean) and checks whether the output changes as predicted; steering pushes it in a direction to see whether the output moves in the expected direction. Both are interventions; neither is automatically causal in the biological sense.
</details>

<details><summary>6. Why can saliency maps be misleading, and how does a sanity check help?</summary>

Some methods give similar maps for a trained and a randomized model, so they reflect the input or architecture, not what was learned. Randomizing weights or labels and seeing the map change tests that the attribution depends on the model.
</details>

<details><summary>7. State the proposal's claim rule.</summary>

A feature or set counts as encoding tumor biology only if (1) it aligns with annotation in a held-out cohort, (2) an intervention changes the output as biology predicts, and (3) a confounder (age, batch, center) does not explain it better.
</details>

<details><summary>8. What baseline should accompany a TF-motif probe?</summary>

A plain motif scan (position weight matrix) of the same sequences. If a trivial scan recovers the same information, the model's feature is not special; the small-model SAE study lacked such a baseline per the proposal.
</details>

**Build.** On a synthetic CNN trained to detect a planted motif plus a distractor (batch-like) feature: (1) train a probe for the motif with a control task; (2) train a small sparse autoencoder on an intermediate layer and find which feature tracks the motif; (3) ablate it and check the output; (4) check how well the same features predict the batch variable. *Predict* each result first.

**Transfer.** In the Nair note, mark which of the three claim-rule conditions the study checked and which it did not.

**Bridge.** Write the E4 test sheet: for each feature, annotation F1, intervention effect, confounder predictability, pass or fail.

**Card seeds.** *Condition reversal:* "A probe result shows use only if ... " *Comparison:* "Ablation vs steering." *Motivation:* "Why is 'decodable' weaker than 'used'?"

---

## M8 Causal inference and experimental design (deferred)

Not on the thesis's critical path: the proposal has no perturbations and makes no causal claims. It is the next layer for the virtual-cell direction (perturbation data and counterfactuals). Schedule it after M7.

- Learn from repo [`books/causal-inference-with-python`](../../books/causal-inference-with-python/README.md) and Hernán and Robins, *Causal Inference: What If*.
- Core ideas: potential outcomes, DAGs, identification, negative controls, instrumental variables, interference, and randomized and observational designs.
- Exit test: the same three parts as the others. Write its recall set when you reach it, using the [causal research proposal](../virtual-cell-research/00-plan/proposals/causal-research-proposal.md) as the demand source.

---

## Progress

| Node | Cold audit score | Started | Exit test (day 0) | Retake (day 30) | Bridge done |
| --- | --- | --- | --- | --- | --- |
| M1 High-dimensional statistics | | | | | |
| M2 Diagnostic evaluation | | | | | |
| M3 Confounding and shortcuts | | | | | |
| M4 Fusion baselines | | | | | |
| M5 Mixtures and simulation | | | | | |
| M6 DNA sequence models and MIL | | | | | |
| M7 Interpretability | | | | | |
| M8 Causal inference | | | | | |

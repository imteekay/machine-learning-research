# Healthcare ML Practice Guide

The [roadmap](./roadmap.md) says what to learn and the [study guide](./study-guide.md) says where. This guide says **how to practice each phase so it stays in memory**, and how to check that it did. The method is in [Practicing Research](../../craft-of-research/practicing-research.md); the reasons are in [Effective Learning](../../learning/effective-learning.md). Read those once.

## Table of Contents

- [How to use this guide](#how-to-use-this-guide)
- [More strategies from the wider literature](#more-strategies-from-the-wider-literature)
- [Your first week](#your-first-week)
- [Phase 0: Clinical evaluation foundations](#phase-0-foundations--clinical-medicine-biostatistics-ml-and-evaluation-pitfalls)
- [Phase 1: Healthcare data and constraints](#phase-1-healthcare-data-modalities-and-health-system-constraints)
- [Phase 2: Specialist clinical models](#phase-2-specialist-clinical-models--imaging-screening-and-prognosis)
- [Phase 3: Longitudinal EHR](#phase-3-longitudinal-ehr-and-disease-trajectory-modeling)
- [Phase 4: Medical foundation models](#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track)
- [Phase 5: Clinical agents and collaboration](#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration)
- [Phase 6: Validation and deployment](#phase-6-clinical-validation-deployment-safety-and-bio-to-clinic-translation)
- [Track progress](#track-progress)

## How to use this guide

Per phase: **recall questions** (answer first, then open), **drills** (blank file, at most one peek), an **exit test** with a pass rule, and a **learning experiment** that tests your practice rather than the medicine.

This repository is on GitHub. Use only public or synthetic data in drills and notes. Never put patient records in the repo.

Answers are from this repo's roadmap, study guide and paper notes. This track has no experiment results of its own yet, so the answers are about concepts and the paper note for *Capabilities of Gemini 4 in Medicine*; confirm against the source before relying on a number.

## More strategies from the wider literature

These come from [Memory Systems and Card Craft](../../learning/memory-systems-and-card-craft.md). Most of that evidence is practitioner experience, so treat the numbers as starting points and check them against your own delayed recall.

1. **Cards per phase.** Each phase below ends its drills with *card seeds*. Add the ones you can answer, rewrite them in your own words, and use the [card checklist](../../craft-of-research/templates/card-checklist.md). Aim for 2 or 3 related cards per idea (never one orphan).
2. **Anchor papers and skims.** Deep-read only a handful of anchor papers per phase (for example: the two or three papers the roadmap marks as core for that phase) and write 5 to 20 cards each. Skim the rest and write cards only if you can make at least 5 good questions.
3. **Tweak and predict.** After you reproduce a result from the roadmap's E-numbered experiments, change 1 to 5 lines and write down the expected effect first. Each phase has one suggested tweak.
4. **Budget.** About 10 to 15 minutes a day of review. If you are over budget, stop adding cards for a week.
5. **Retention as a dial.** Foundations (metrics, losses, splits) are worth high retention. Paper details are not. Lower the target for peripheral cards instead of skipping days.
6. **Is it worth a card?** If you need it within about 5 days, cram instead. If you can look it up cheaply and rarely use it, skip it.
7. **Explain it.** Once a week write one plain-language page on this phase, and see where you stall (self-explanation; moderate evidence).

## Your first week

If healthcare is not your primary track, use only Friday.

| Day | Do |
| --- | --- |
| Mon | Baseline tasks 1 and 2 from [Practicing Research](../../craft-of-research/practicing-research.md#start-here-the-baseline-week). Test Phase 0 prerequisites cold |
| Tue | Drills P0-1 and P0-2 |
| Wed | Baseline task 3 on a paper from the roadmap |
| Thu | Baseline task 4 on roadmap experiment E0.1 |
| Fri | Quiz: Phase 0 questions, from memory |
| Weekend | Start the Phase 0 evaluation-checklist milestone, baseline task 5, first weekly review |

## Phase 0: Foundations — clinical medicine, biostatistics, ML and evaluation pitfalls

Roadmap: [Phase 0](./roadmap.md#phase-0-foundations--clinical-medicine-biostatistics-ml-and-evaluation-pitfalls).

**Prerequisites.** Conditional probability and Bayes' rule; ROC curves; train/test splits.

<details><summary>Q1. At 1% prevalence, sensitivity 90% and specificity 95%, what is the PPV?</summary>

Per 1,000 people: 10 sick, 9 detected; 990 healthy, 49.5 false positives. PPV = 9 / (9 + 49.5) ≈ 15%. Most positives are false even though both numbers look good.
</details>

<details><summary>Q2. Why must all of a patient's images or visits sit in one split?</summary>

Otherwise the model can memorize the patient and the test score reflects memory (E0.1 measures this inflation).
</details>

<details><summary>Q3. Why can a high AUROC still be clinically useless?</summary>

AUROC measures ranking, not calibration or the prevalence you will actually see. A decision threshold needs calibrated probabilities and a PPV at realistic prevalence.
</details>

<details><summary>Q4. Why is flipping a chest X-ray not a safe augmentation?</summary>

Flipping can turn normal anatomy into dextrocardia, so the label no longer holds.
</details>

<details><summary>Q5. Why is P(Y | X) in hospital records not a treatment effect?</summary>

Treatments follow clinician decisions: sicker patients are treated more, so confounding by indication can make a helpful drug look harmful.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P0-1 | Write PPV and NPV as a function of prevalence | Q1 gives about 15% |
| P0-2 | Write a patient-grouped split | Assert no patient in both sides |
| P0-3 | Write expected calibration error and a calibration curve | A perfectly calibrated synthetic model gives about 0 |
| P0-4 | Write a patient-level bootstrap confidence interval | Wider than the image-level one when patients have many images |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *short proof:* Compute PPV from sensitivity, specificity and prevalence.
- *motivation:* Why must a patient's images stay in one split?
- *comparison:* AUROC versus AUPRC at low prevalence.
- *Tweak and predict:* In P0-2, split by image instead of by patient. Predict the AUROC inflation, then check.

**Exit test.** Audit any healthcare ML paper in 10 minutes and list split unit, label source, baseline strength, calibration status and likely shortcuts. **Pass:** audit two papers closed-book against a checklist, on separate days.

**Learning experiment.** *H: after spaced practice, I find at least 4 of 5 planted flaws in a short mock paper summary at day 30.* Ask a peer or a model to plant them without telling you which; score at day 30.

## Phase 1: Healthcare data, modalities and health-system constraints

Roadmap: [Phase 1](./roadmap.md#phase-1-healthcare-data-modalities-and-health-system-constraints).

**Prerequisites.** Phase 0 splits and leakage.

<details><summary>Q1. Why does an 8-bit RGB pipeline lose signal in CT?</summary>

CT intensities are 12 to 16 bit Hounsfield units. Without windowing (lung, soft tissue, bone) the diagnostic range gets clipped.
</details>

<details><summary>Q2. Why is missingness itself informative in an EHR?</summary>

A lab is ordered when a clinician suspects something, so its absence can carry information, and the pattern differs by site (E1.1 tests whether it is structured by site and region rather than random).
</details>

<details><summary>Q3. Why do temporal cutoffs matter?</summary>

Billing codes and discharge summaries come after the event you are predicting; including them leaks the future.
</details>

<details><summary>Q4. What are registries like SUS good and bad for?</summary>

Good for burden, access, stage at diagnosis and inequity. Weak for individual causal inference because of unlinked tables and no molecular data.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P1-1 | Write Hounsfield windowing into 3 channels | Output ranges are as expected on a synthetic volume |
| P1-2 | Write a temporal cutoff filter for events | No event after the prediction time |
| P1-3 | Write a missingness-by-site table | Matches a hand count on a toy set |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Hounsfield windowing.
- *motivation:* Why can missingness itself carry information?
- *condition reversal:* A temporal cutoff is leak-free only if ... (what must be excluded?)
- *Tweak and predict:* In P1-2, include post-event codes in the features. Predict the AUROC change and why it is not real.

**Exit test.** Write a data contract for one dataset: unit of analysis, temporal cutoff, missingness meaning, privacy rules. **Pass:** a reviewer finds no field a later phase would need.

**Learning experiment.** *H: writing the data contract from blank at day 7 and day 30 gets more complete each time.* Count fields.

## Phase 2: Specialist clinical models — imaging, screening and prognosis

Roadmap: [Phase 2](./roadmap.md#phase-2-specialist-clinical-models--medical-imaging-screening-and-prognosis).

**Prerequisites.** Phases 0 and 1; CNN basics; survival analysis basics.

<details><summary>Q1. What is right-censoring and why does it matter for cancer risk?</summary>

Patients leave follow-up or the study ends before the event, so their event time is only known to be later. Ignoring censoring biases risk. Sybil-style models predict 1 to 6 year risk with censoring-aware losses.
</details>

<details><summary>Q2. What does external validation test that an internal split does not?</summary>

Transportability to other hospitals, scanners and populations, which separates clinical signal from site shortcuts.
</details>

<details><summary>Q3. How can an imaging model shortcut?</summary>

By using markers, borders, framing or scanner traits that correlate with the label. E2.1 checks this with perturbations and negative controls.
</details>

<details><summary>Q4. Why is gigapixel pathology trained with multiple-instance learning?</summary>

Only the slide has a label, not each patch, so patches are pooled (for example with attention) into a slide prediction.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P2-1 | Write a C-index | Matches `scikit-survival` on a toy set |
| P2-2 | Write attention-MIL pooling | Output invariant to patch order |
| P2-3 | Write a shortcut test (crop or mask the border) | A model using only the border scores above chance on a planted dataset |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Right-censoring.
- *comparison:* Attention-MIL versus classifying patches independently.
- *motivation:* What does external validation test that an internal split does not?
- *Tweak and predict:* In P2-3, mask the image border. Predict how the AUROC of a shortcut-using model changes.

**Exit test.** Design a specialist pipeline end to end: loss, split unit, external validation and the baseline a generalist must beat. **Pass:** all four named, unaided.

**Learning experiment.** *H: predicting (with a probability) whether a shortcut test will lower AUROC, before each run, gives a Brier score under 0.25.*

## Phase 3: Longitudinal EHR and disease trajectory modeling

Roadmap: [Phase 3](./roadmap.md#phase-3-longitudinal-ehr-and-disease-trajectory-modeling).

**Prerequisites.** Phase 2 baselines; gradient boosting; calibration.

<details><summary>Q1. Why can local GBDT beat zero-shot LLMs on structured EHR risk?</summary>

Local prevalence, coding conventions and continuous lab distributions are learned directly. The roadmap's hypothesis (E3.1, not yet run here) is that GBDT or logistic models win on discrimination and calibration.
</details>

<details><summary>Q2. When might an EHR foundation model help?</summary>

When unstructured longitudinal history must be synthesized, or when transfer from millions of timelines helps small tasks. It must still beat a strong local baseline.
</details>

<details><summary>Q3. What breaks a single-center model?</summary>

Coding shift across hospitals and eras.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P3-1 | Write a prediction-window dataset builder | No feature after the prediction time |
| P3-2 | Write a Cox model baseline | C-index above 0.5 on a planted signal |
| P3-3 | Write a site-held-out split | No site in both sides |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *comparison:* Local GBDT versus zero-shot LLM prompting on structured risk.
- *motivation:* Why do strict temporal cutoffs matter?
- *condition reversal:* The Cox model is valid when ... (what does it assume about hazards?)
- *Tweak and predict:* In P3-1, move the prediction cutoff earlier or later. Predict the change in performance and in leakage risk.

**Exit test.** Explain why local tabular often wins; design leak-free cutoffs; say where foundation models add value. **Pass:** all three, two days.

**Learning experiment.** *H: contrasting local ML with LLM prompting after learning each on separate days (insight 8) gives a better mixed-quiz score than learning them together.*

## Phase 4: Generalist and multimodal medical foundation models (anchor track)

Roadmap: [Phase 4](./roadmap.md#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track). Source: the [Gemini 4 in Medicine note](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md).

**Prerequisites.** Phase 0 evaluation habits; transformers; Phase 2 baselines.

<details><summary>Q1. Why can verbosity adjustments change a leaderboard?</summary>

Length penalties and turn deductions reward concise answers, so ranking can invert between concise and verbose settings without any change in clinical accuracy (E4.1 tests this).
</details>

<details><summary>Q2. When would you choose a compact open-weight medical model over a frontier API?</summary>

When privacy, latency or local deployment matter more than peak accuracy.
</details>

<details><summary>Q3. What two effort-scaling regimes does the note describe?</summary>

Wide-range models cut cost by ending multi-turn exploration early, which hurts agentic workflows; narrow-range models sustain tool depth.
</details>

<details><summary>Q4. Name four things to check in any medical FM benchmark.</summary>

Task weighting, length bias, caching and cost accounting, and refusal rates (plus the split unit and a simple local baseline).
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P4-1 | Write a harness that reports raw score, length-adjusted score, refusal rate and cost per task | Each metric matches a hand count on 5 examples |
| P4-2 | Write multi-window packing for CT slices | Three channels with different windows |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *motivation:* Why can length-adjusted scores reorder a leaderboard?
- *comparison:* A compact open-weight model versus a frontier API.
- *definition:* pass@1 versus sub-check accuracy.
- *Tweak and predict:* In P4-1, change the length-penalty weight. Predict at what weight two models swap rank.

**Exit test.** Trace Med-PaLM → Med-Gemini → MedGemma 1.5 → Gemini 4; say when to pick an open model; critique a benchmark on the four checks. **Pass:** the critique finds an issue you can point to in the paper.

**Learning experiment.** *H: after pass 1, I recall the paper's main claim, evidence and weak point at 1 and 7 days; after rereading only, less.* Split two papers between conditions.

## Phase 5: Clinical reasoning, agentic workflows and clinician-AI collaboration

Roadmap: [Phase 5](./roadmap.md#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration).

**Prerequisites.** Phase 4; tool use; Phase 0 controls.

<details><summary>Q1. Why does 90% sub-check accuracy still fail many end-to-end tasks?</summary>

Failures multiply across sequential checks. The roadmap cites roughly 23 to 55% strict `pass@1` despite 90%+ per-check accuracy. With ten checks at 90% each, 0.9¹⁰ ≈ 35%.
</details>

<details><summary>Q2. What does a clean control add to a critic experiment?</summary>

It measures over-flagging: a critic can catch planted flaws and still flag correct inputs (E5.1).
</details>

<details><summary>Q3. Why measure clinician + AI, not AI alone?</summary>

Automation bias: clinicians adopt plausible model errors. Utility lives in the combination.
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P5-1 | Write draft → deterministic check → critic, on synthetic vignettes | Planted flaws caught; clean cases pass |
| P5-2 | Write a code-execution step that measures an interval on a rendered signal | Error below a stated tolerance |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *motivation:* Why include clean controls in a critic experiment?
- *comparison:* Synchronous versus asynchronous compute budgets.
- *short proof:* Why does 90% per check give about 35% over ten checks?
- *Tweak and predict:* In P5-1, remove the clean cases. Predict how the apparent specificity changes.

**Exit test.** Design a workflow with sync and async budgets, deterministic gates, clean controls and a plan for evaluating oversight. **Pass:** each element present and justified.

**Learning experiment.** *H: predicting the critic's sensitivity and false-positive rate before running gives a better Brier score than my first guess.*

## Phase 6: Clinical validation, deployment, safety and bio-to-clinic translation

Roadmap: [Phase 6](./roadmap.md#phase-6-clinical-validation-deployment-safety-and-bio-to-clinic-translation).

**Prerequisites.** Phases 0 to 5.

<details><summary>Q1. What are the four rungs of the evidence ladder?</summary>

Audited benchmarks; interactive simulations and verification harnesses; real-world workflow pilots and safety audits; prospective clinician-in-the-loop trials.
</details>

<details><summary>Q2. Why can an overall AUC hide harm?</summary>

A subgroup (by sex, age, site, public versus private care) can have much worse performance that the average covers.
</details>

<details><summary>Q3. What can recalibration fix after a shift, and what can it not?</summary>

It can recover part of a calibration loss. It cannot restore discrimination lost to a real change in what the features mean (E6.1 states the expected pattern).
</details>

| ID | Drill | Check |
| --- | --- | --- |
| P6-1 | Write a subgroup performance table with intervals | Subgroup sizes shown |
| P6-2 | Write a shift test across site or era, before and after recalibration | Recalibration changes ECE, not AUROC |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* The four rungs of the evidence ladder.
- *motivation:* Why can an overall AUC hide subgroup harm?
- *condition reversal:* Recalibration repairs a shift only if ... (what must still hold about discrimination?)
- *Tweak and predict:* In P6-2, apply recalibration. Predict which of ECE and AUROC changes and which does not.

**Exit test.** Design a rung-3 safety audit and a rung-4 evaluation plan: baselines, subgroup slices, shift monitors, governance and escalation. **Pass:** a written plan that names the weakest assumption.

**Learning experiment.** *H: recall of the four rungs and the Phase 0 flaw list at day 30 is at least 80%.*

## Track progress

| Phase | Drills done | Exit test passed (dates) | Delayed recall at 30 days |
| --- | --- | --- | --- |
| 0 | | | |
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 5 | | | |
| 6 | | | |

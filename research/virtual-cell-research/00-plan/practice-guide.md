# Virtual Cell Practice Guide

The [roadmap](./roadmap.md) says what to learn and the [study guide](./study-guide.md) says where. This guide says **how to practice each phase so it stays in memory**, and how to check that it did. The method is in [Practicing Research](../../craft-of-research/practicing-research.md) and the reasons are in [Effective Learning](../../learning/effective-learning.md). Read those once; this file only adds what is specific to the track.

## Table of Contents

- [How to use this guide](#how-to-use-this-guide)
- [More strategies from the wider literature](#more-strategies-from-the-wider-literature)
- [Your first week](#your-first-week)
- [Phase 0: Foundations](#phase-0-foundations)
- [Phase 1: Single-cell data and tooling](#phase-1-single-cell-data-and-tooling)
- [Phase 2: Single-cell foundation models](#phase-2-single-cell-foundation-models)
- [Phase 3: Multi-omics and epigenetic context](#phase-3-multi-omics-and-epigenetic-context)
- [Phase 4: Perturbation modeling](#phase-4-perturbation-modeling-and-causal-prediction)
- [Phase 5: Spatial and tissue-level modeling](#phase-5-spatial-and-tissue-level-modeling)
- [Phase 6: World models and clinical translation](#phase-6-world-models-closed-loop-and-clinical-translation)
- [Track progress](#track-progress)

## How to use this guide

This guide practices the **research** thread. The knowledge underneath it (biology, statistics, ML) is built in the separate [foundations track](../../foundations/README.md), with [biology](../../foundations/biology.md) and [ML and statistics](../../foundations/ml-and-statistics.md) nodes that each end in a mastery test and a bridge task back to this guide. If a recall question here feels like memorizing results you cannot yet reason about, the matching foundations node is the fix, not more drills here.

Per phase you get five parts:

1. **Prerequisites**: what must be solid first. Test them cold before starting (insight 2).
2. **Recall questions**: answers are hidden. Answer out loud or on paper, then open. Put the ones you miss in the [review queue](../../craft-of-research/templates/review-queue.md).
3. **From-memory drills**: do these on a blank page. Peek once at most.
4. **Exit test**: a pass rule. Do not call a phase done until you pass it, on two separate days.
5. **Learning experiment**: a test of whether your practice works, not of the biology.

Use the roadmap's experiments (E0.1 and so on) as the **applied** step. The drills build the skills those experiments use, so do them before the experiment, not instead of it.

Answers are my reading of this repo's roadmap, study guide and [LEARNINGS](../04-experiments/LEARNINGS.md). If an answer looks wrong, check the source and fix it here.

## More strategies from the wider literature

These come from [Memory Systems and Card Craft](../../learning/memory-systems-and-card-craft.md). Most of that evidence is practitioner experience, so treat the numbers as starting points and check them against your own delayed recall.

1. **Cards per phase.** Each phase below ends its drills with *card seeds*. Add the ones you can answer, rewrite them in your own words, and use the [card checklist](../../craft-of-research/templates/card-checklist.md). Aim for 2 or 3 related cards per idea (never one orphan).
2. **Anchor papers and skims.** Deep-read only a handful of anchor papers per phase (for example: scVI, Geneformer or scGPT, Perturb-seq (Dixit 2016), a perturbation-prediction benchmark paper, and the Hernán and Robins causal-inference text) and write 5 to 20 cards each. Skim the rest and write cards only if you can make at least 5 good questions.
3. **Tweak and predict.** After you reproduce a result from the E-numbered experiments in the roadmap, change 1 to 5 lines and write down the expected effect first. Each phase has one suggested tweak.
4. **Budget.** About 10 to 15 minutes a day of review. If you are over budget, stop adding cards for a week.
5. **Retention as a dial.** Foundations (metrics, losses, splits) are worth high retention. Paper details are not. Lower the target for peripheral cards instead of skipping days.
6. **Is it worth a card?** If you need it within about 5 days, cram instead. If you can look it up cheaply and rarely use it, skip it.
7. **Explain it.** Once a week write one plain-language page on this phase, and see where you stall (self-explanation; moderate evidence).

## Your first week

Assume virtual cell is the primary track.

| Day | Do |
| --- | --- |
| Mon | Baseline tasks 1 and 2 from [Practicing Research](../../craft-of-research/practicing-research.md#start-here-the-baseline-week). Then test the Phase 0 prerequisites below cold, noting which fail |
| Tue | Baseline task 3 on a virtual-cell paper from the roadmap. Add five cards to the queue from the Phase 0 recall questions |
| Wed | Drill P0-1 (NB log-likelihood) from a blank page |
| Thu | Baseline task 4: turn one roadmap hypothesis into question, baseline and falsifying result |
| Fri | Quiz: 3 questions from this track, 3 from the others if you have cards, else repeat Phase 0 questions. Fill in skill tracker baseline |
| Weekend | Start the Phase 0 hands-on milestone. Baseline task 5. First weekly review |

## Phase 0: Foundations

Roadmap: [Phase 0](./roadmap.md).

**Prerequisites (cold test).** Matrix factorization and PCA; Bayes' rule; the idea of a likelihood; what a gene is and what RNA-seq measures.

### Recall questions

<details><summary>1. Why is P(Y | X) learned from an atlas not P(Y | do(X))?</summary>

An atlas is observational: cells differ for many reasons at once, so a gene correlated with another may be a regulator, a target, or share a cause. A knockout is an intervention that sets one gene and watches the rest. Co-expression is symmetric, so it cannot tell a regulator from its target. In E0.5, co-expression with a TF in control cells barely ranked the genes that responded to its knockout (median AUROC 0.53).
</details>

<details><summary>2. Why can zeros in droplet single-cell data be explained without special "dropout" modeling?</summary>

Low depth plus negative binomial overdispersion explains them. In E0.1, zero inflation added under 0.13% to the held-out log-likelihood on UMI data.
</details>

<details><summary>3. What does energy distance reward that a mean-based error does not?</summary>

It compares whole distributions, so a bimodal response can be distinguished from a prediction that collapses to the same mean (the point of E0.3). Caveat from LEARNINGS: in high dimension it is dominated by the mean, so it detects bimodality only in low dimensions (roughly 10 to 50).
</details>

<details><summary>4. Why is a knockout's own mRNA often unchanged after Cas9?</summary>

Cas9 edits DNA and destroys the protein, but the mRNA can remain. Knockdown checks need CRISPRi data or a protein or indel readout.
</details>

<details><summary>5. Name two things that make a "model A beats B" claim untrustworthy on single-cell data.</summary>

Examples: no simple baseline such as PCA plus logistic regression; cells from the same donor in train and test; no uncertainty over donors or perturbations; a metric that rewards the shared stress response.
</details>

### From-memory drills

| ID | Drill | Check |
| --- | --- | --- |
| P0-1 | Write the negative binomial log-likelihood for one count with mean μ and dispersion θ | Compare with a scipy or scvi-tools implementation on random values |
| P0-2 | Derive the ELBO of a VAE with an NB decoder | Each term named, matches the paper |
| P0-3 | Write energy distance in NumPy | Matches `pertpy` on a toy pair of populations |
| P0-4 | Write a permutation test with matched random gene sets | Calibrated on null data (about 5% false positives at 0.05) |
| P0-5 | (Optional) Write a two-layer MLP with backprop in NumPy, then the PyTorch twin. Predict the loss after 100 steps first | Gradients match `torch.autograd` to about 1e-6; loss curves agree |
| P0-6 | Gap-finding drill: for one subfield, list 5 papers, then write what they agree on, one result that does not fit, and the evidence-backed argument you would make | The question you derive passes the "So what?" test in the [craft doc](../../craft-of-research/the-craft-of-ml-research.md) |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Define energy distance between two samples. What is it zero for?
- *motivation:* Why is a knockout's own mRNA often unchanged after Cas9?
- *comparison:* Negative binomial versus a Gaussian on log1p counts: what does each assume about mean and variance?
- *Tweak and predict:* In P0-4, use random gene sets that are not matched on expression level. Predict which way the false-positive rate moves, then check.

### Exit test

The roadmap's three exit checks, closed-book: explain an ATAC peak to a biologist, explain P(Y|X) vs P(Y|do(X)) to an engineer, derive the NB-VAE ELBO. **Pass:** each correct and unaided, on two different days.

### Learning experiment

*H: after one week of spaced recall, I answer at least 4 of these 5 questions correctly 30 days later without notes.* Score at day 30. If lower, the answers were learned by recognition: rewrite them as production questions.

## Phase 1: Single-cell data and tooling

Roadmap: [Phase 1](./roadmap.md).

**Prerequisites.** Phase 0 count statistics; pandas and NumPy; what a batch is.

### Recall questions

<details><summary>1. Why can over-correcting batch effects be as bad as under-correcting?</summary>

Under-correction lets a model learn the lab. Over-correction removes real disease signal. E1.1 tests that integration reduces batch variance while keeping a known signal such as the interferon response.
</details>

<details><summary>2. Is more data always better for annotation on unseen donors?</summary>

No. In E1.2, a smaller uniformly processed set did not beat a larger mixed-chemistry one for unseen donors; diversity mattered, and size plateaued past roughly 8k to 32k cells. Within one chemistry the uniform set did well.
</details>

<details><summary>3. Why can a count matrix re-identify a donor?</summary>

Identity is spread across hundreds of genes (sex, HLA, ribosomal, mitochondrial, eQTL-linked). In E1.3, 67 pre-registered sensitive genes alone linked 28% of donors, and removing them lowered linkage only about 6%.
</details>

<details><summary>4. Why do silhouette-based integration metrics need caution?</summary>

They can be gamed: a method can improve the score without keeping biology. The roadmap lists this under "when a metric lies".
</details>

### From-memory drills

| ID | Drill | Check |
| --- | --- | --- |
| P1-1 | Write the preprocessing chain (QC, normalization, HVGs, PCA, neighbors, clustering) from memory with a reason for each threshold | Compare with the sc-best-practices page |
| P1-2 | Write a donor-grouped split for a toy AnnData | No donor appears in both sides; assert it |
| P1-3 | Sketch a config file that regenerates one training set | Another run gives the same hash |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *motivation:* Why is batch the biggest confounder in single-cell data?
- *comparison:* Under-correction versus over-correction of batch: which signal does each lose?
- *motivation:* Why split by donor and not by cell?
- *Tweak and predict:* In P1-2, split by cell instead of by donor. Predict whether held-out annotation F1 rises or falls and by roughly how much, then check.

### Exit test

The roadmap's exit checks: regenerate any training set from a config; justify each QC threshold; say which datasets you may use for what. **Pass:** you do the first from a clean checkout and answer the other two in writing without notes.

### Learning experiment

*H: building the pipeline from blank (P1-1) rather than copying a tutorial lets me justify more QC thresholds a week later.* Do half the steps each way and count justifications at day 7.

## Phase 2: Single-cell foundation models

Roadmap: [Phase 2](./roadmap.md).

**Prerequisites.** Attention (can write it with shapes), masked-language-model pretraining, PCA as a baseline.

### Recall questions

<details><summary>1. How do Geneformer and scGPT differ in representing a cell?</summary>

Geneformer ranks genes by expression, which discards magnitudes. scGPT bins values, which keeps them. The choice decides what the model can represent.
</details>

<details><summary>2. What did E2.2 find about fine-tuning versus a linear probe?</summary>

On real Geneformer V1-10M, fine-tuning and LoRA stayed 0.07 to 0.17 below PCA plus logistic regression at every budget. Only the frozen embedding with a linear probe won, up to about 300 labels. Pretraining beat scratch by 0.17 to 0.34.
</details>

<details><summary>3. Why is "random directions are enriched for pathways" a trap?</summary>

Well-measured genes correlate with everything and Hallmark sets favor them. With the plain test, random directions looked enriched in 99.6% of units (E2.3). You need a random-direction control and a per-gene offset correction.
</details>

<details><summary>4. What does a rank-truncation experiment tell you?</summary>

How much of the signal survives when only the top K genes are kept. In E2.6, K=1000 reached about 1.01 of the HVG+PCA macro-F1 and K=100 was clearly worse.
</details>

### From-memory drills

| ID | Drill | Check |
| --- | --- | --- |
| P2-1 | Write masked self-attention with shapes | Matches a reference on a random batch |
| P2-2 | Write rank-based tokenization of a cell | Same tokens as the Geneformer logic on a toy cell |
| P2-3 | Write the baseline: HVG, PCA, logistic regression on held-out donors | Runs, and you can say what "beats PCA" means with a donor-level interval |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Rank-based tokenization: what information does it drop?
- *comparison:* Geneformer versus scGPT: how is a cell turned into tokens?
- *motivation:* Why must HVG + PCA + logistic regression be run first?
- *Tweak and predict:* In P2-1, remove the causal mask on a next-token objective. Predict what happens to training loss, and to loss on held-out data.

### Exit test

Explain the tokenization and objective of scGPT, Geneformer and UCE and predict one failure of each; justify a backbone with baseline numbers. **Pass:** the explanation survives questions from a critic (or a written self-critique against the paper notes), and the baseline number has an interval.

### Learning experiment

*H: writing P2-1 from blank takes under half the time on the third attempt than the first, with zero peeks.* Log time and peeks each attempt.

## Phase 3: Multi-omics and epigenetic context

Roadmap: [Phase 3](./roadmap.md).

**Prerequisites.** Phase 2 baselines; what ATAC measures; contrastive loss.

### Recall questions

<details><summary>1. What is an ATAC peak and how does it link to a gene?</summary>

A region of accessible chromatin, where a transcription factor can bind. Peaks are linked to genes by proximity or by correlation across cells, but most nearby peaks do not regulate the gene (E3.1).
</details>

<details><summary>2. Did baseline chromatin predict which cells respond to a knockout?</summary>

No, in the primary erythroid data: 0 of 4 responsive TFs beat a matched random-peak null, while the same cell's post-perturbation chromatin did track the response (E3.3).
</details>

<details><summary>3. Can RNA and ATAC of the same cell be matched on unseen donors?</summary>

Partly: top-10 for 30% of cells among 2,000 (E3.2), easiest for dynamic states and hardest for quiescent ones.
</details>

<details><summary>4. Why is a site offset in ATAC dangerous?</summary>

A global-mean imputation had R² of −0.18 on an unseen site (E3.2), so unseen sites need their own checks.
</details>

### From-memory drills

| ID | Drill | Check |
| --- | --- | --- |
| P3-1 | Write symmetric InfoNCE with temperature | Matches `open_clip`'s loss on a random batch |
| P3-2 | Write a peak-by-cell to gene-activity matrix from fragments (toy) | Row sums match the input |
| P3-3 | Write a matched-random-peak null for one TF | Null distribution looks centered on zero effect |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* What is an ATAC peak?
- *motivation:* Why do most nearby peaks not regulate the gene?
- *short proof:* Write symmetric InfoNCE with temperature. What does a lower temperature do?
- *Tweak and predict:* In P3-1, halve the batch size. Predict the effect on the number of negatives and on the value of the loss.

### Exit test

Explain peak, link and why it might change a knockout's effect, with one example of your own; show a working joint encoder with measured error; say which datasets support the Master's hypothesis and which are missing. **Pass:** all three, in writing, then re-answered after one week.

### Learning experiment

*H: contrasting InfoNCE with the Phase 4 objective after learning each separately (insight 8) beats learning them together.* Learn one now and one two days later, then discriminate in a mixed quiz.

## Phase 4: Perturbation modeling and causal prediction

Roadmap: [Phase 4](./roadmap.md).

**Prerequisites.** Phases 0, 2, 3; potential outcomes; energy distance.

### Recall questions

<details><summary>1. What is "systematic variation" and why does it inflate scores?</summary>

Perturbed cells share a generic response (stress, loss of proliferation). A model predicting only this average shift scores well on naive metrics. In E4.4, the mean of the other perturbations had a raw Pearson of 0.24 with a held-out perturbation, higher than the prior-based models (0.16).
</details>

<details><summary>2. Why can global Pearson hide a bad model?</summary>

In E4.6, global Pearson was 0.986 to 0.998 for every method on Norman double perturbations, including no change. Use top-DE-gene delta metrics, and a no-change control.
</details>

<details><summary>3. Where is target-specific signal concentrated?</summary>

In perturbations that have a close relative (same complex) among the training perturbations. Centered Pearson rose from 0.02 to 0.10 from the lowest to the highest similarity quartile (E4.4).
</details>

<details><summary>4. Why must unseen perturbation, unseen cell type and unseen dose be separate splits?</summary>

Each tests a different capability, and the split defines the result. A model good at an unseen dose can still fail on an unseen drug (E4.3).
</details>

<details><summary>5. What did E4.1 find about adding ATAC context?</summary>

Adding measured baseline ATAC context to an RNA-context ridge did not lower error for an unseen TF or unseen state, because RNA state already encodes the chromatin state. This is a negative result for the Master's H1 in that setting; report it as one.
</details>

### From-memory drills

| ID | Drill | Check |
| --- | --- | --- |
| P4-1 | Write a perturbation-level split and the mean-shift baseline | Predictions for a held-out perturbation use no information from it |
| P4-2 | Write the Systema-style centered Pearson on a toy matrix | Shuffled-label model scores near 0 |
| P4-3 | Write a minimal Δ-prediction model (embedding → MLP → Δ) | Beats the shuffled-embedding control on the E0.4 toy cell |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Centered (Systema-style) Pearson: what is subtracted and why?
- *comparison:* Mean-shift baseline versus a perturbation-specific model: what does each explain?
- *condition reversal:* ATAC context helps an unseen-knockout model only if ... (what must ATAC contain that RNA does not?)
- *Tweak and predict:* In P4-3, shuffle the perturbation embeddings across perturbations. Predict how far the score falls toward the mean-shift baseline.

### Exit test

Defend the thesis question with strong baselines and OOD splits; the harness reports systematic-variation-corrected metrics by default; explain to a clinician what the model can and cannot predict. **Pass:** a written one-page defense that a critic cannot answer with "the mean shift does that too".

### Learning experiment

*H: writing a prediction and a probability before each Phase 4 run makes my Brier score in the last four runs lower than in the first four.* See [Practicing Research](../../craft-of-research/practicing-research.md#every-experiment-predict-first).

## Phase 5: Spatial and tissue-level modeling

Roadmap: [Phase 5](./roadmap.md).

**Prerequisites.** Phase 4 baselines; graph message passing; spatial technology basics.

### Recall questions

<details><summary>1. Why does cell segmentation matter for the PhD hypothesis?</summary>

Errors create fake "neighbor effects", the exact signal being studied.
</details>

<details><summary>2. What is the baseline a niche encoder must beat?</summary>

Hand-crafted neighbor smoothing. In E5.3 a learned encoder beat expression alone and a shuffled graph but never beat smoothing over 15 nearest neighbors (0.274 vs 0.331 NMI). Always report the 1- and 2-hop neighbor-mean baseline.
</details>

<details><summary>3. Why can a spatial perturbation dataset fail to test bystander effects?</summary>

In Perturb-map Visium, lesions are tumor nodules, so only 2 to 10 non-tumor spots sat within 100 µm of a lesion (E5.2). Power, not modeling, was the limit.
</details>

<details><summary>4. What limited niche transfer across tissues?</summary>

The test tissue: the transfer matrix was flat by row and varied about 5× by column (E5.3).
</details>

### From-memory drills

| ID | Drill | Check |
| --- | --- | --- |
| P5-1 | Write one round of message passing on a kNN graph | Matches PyG's `GCNConv` on a toy graph |
| P5-2 | Write the neighbor-mean baseline and a masked-spot evaluation | Shuffled-graph control scores near 0 |
| P5-3 | Write a border-aware metric (error by distance to a boundary) | Reports a curve, not one number |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* What is a niche, in this roadmap?
- *motivation:* Why can segmentation errors create fake neighbor effects?
- *comparison:* A learned niche encoder versus neighbor smoothing: which must be reported as the baseline?
- *Tweak and predict:* In P5-2, change the neighbor count (for example from 15 to 5 and to 30). Predict the direction of change in niche recovery, then check.

### Exit test

Explain how a localized perturbation spreads in tissue and how your model represents it; show border-aware, held-out-patch evaluation; state the spatial range over which the model is trusted. **Pass:** the third answer has a number and its evidence.

### Learning experiment

*H: building P5-1 before reading the Novae code makes me find at least two design choices in the code that I would not have predicted.* Count them.

## Phase 6: World models, closed loop and clinical translation

Roadmap: [Phase 6](./roadmap.md).

**Prerequisites.** Phase 4 harness; survival basics (C-index, calibration); active learning idea.

### Recall questions

<details><summary>1. What did E6.3 show about closing the loop?</summary>

Ensemble-UCB found half of the erythroid hits after 523 experiments versus 696 for random (about 25% fewer). The gain came from the predicted mean, not the uncertainty (UCB was close to greedy), and hits cluster in functional families.
</details>

<details><summary>2. Why can a model with a small gain in Pearson have no screening value?</summary>

In E6.7, ridge-on-residual enrichment was 0.95× random for the held-out drug split, although E4.7 had shown +0.015 Pearson. Ranking top-k needs different evidence from average accuracy.
</details>

<details><summary>3. Why must post-treatment samples be excluded from a response predictor?</summary>

They carry the outcome (E6.1).
</details>

<details><summary>4. Why is a recursive one-step map a strong rollout baseline?</summary>

In E6.4 it kept knockout-specific signal at day 14 and beat generic dynamics for 19 of 19 TFs; the small JEPA-style latent rollout was worse. Score rollouts on the knockout-specific part.
</details>

### From-memory drills

| ID | Drill | Check |
| --- | --- | --- |
| P6-1 | Write precision@k and an enrichment-over-random curve | Random scores 1× on shuffled labels |
| P6-2 | Write a C-index and a time-dependent calibration check | Agrees with `scikit-survival` on a toy set |
| P6-3 | Write a UCB selection loop on a toy world | Beats random by a margin you can state with an interval |

**Card seeds and a tweak.** Types are from the [card checklist](../../craft-of-research/templates/card-checklist.md).

- *definition:* Precision@k and enrichment over random.
- *motivation:* Why can a small gain in Pearson give no screening value?
- *condition reversal:* Active learning beats random selection only if ... (what must the model's predictions rank correctly?)
- *Tweak and predict:* In P6-3, replace UCB with greedy selection. Predict whether the number of experiments to reach half the hits changes much, then check.

### Exit test

A clinically framed result (positive or negative) with external validation and a model card; a working model → selection → update loop; an explanation of what the cell model can be trusted for. **Pass:** a written audit that names its weakest assumption.

### Learning experiment

*H: reviewing every Phase 0 to 5 card at its due date means that, at the start of Phase 6, I still pass at least 80% of them.* The delayed-recall rate is the direct measure of whether the system worked.

## Track progress

Copy this table into your research log or skill tracker.

| Phase | Prerequisites tested | Drills done | Exit test passed (date, date) | Delayed recall at 30 days |
| --- | --- | --- | --- | --- |
| 0 | | | | |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
| 5 | | | | |
| 6 | | | | |

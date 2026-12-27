# Insights and open questions: cross-paper synthesis

> Synthesis of the notes in [`../02-paper-notes/`](../02-paper-notes/) (sections 6 *Critical analysis* and 7 *Relevance*) plus the toy experiments in [`../04-experiments/`](../04-experiments/). It is a map of what the notes jointly suggest, not a set of established facts.
>
> **How to read confidence.** Each insight carries a confidence tag. The tag reflects the *weakest link of the evidence I link to*, not how plausible the idea is.
> - **High**: at least one linked note was read in full text or reproduced in a toy experiment, and the direction is consistent across notes.
> - **Medium**: the claim comes from full-text notes on one side and abstract-only notes on the other, or from a single full-text paper.
> - **Low**: mostly abstract-only notes, notes built from model memory, or a "my take" inference. Treat as a hypothesis, not a result.
>
> Numbers are quoted only where a note or write-up states them. "Toy" means my own small-scale reproduction (synthetic or small public data); it validates a harness, not a paper.

Roadmap: [`../00-plan/roadmap.md`](../00-plan/roadmap.md) · Proposal: [`../00-plan/proposals/research-proposal.md`](../00-plan/proposals/research-proposal.md)

## Contents

1. [Cross-cutting insights](#1-cross-cutting-insights)
2. [Contradictions and tensions](#2-contradictions-and-tensions)
   - [2A. Known / not known / what the findings mean](#2a-known--not-known--what-the-findings-mean)
3. [Ranked falsifiable hypotheses and experiments](#3-ranked-falsifiable-hypotheses-and-experiments)
4. [Open questions and the re-fetch / verify-first list](#4-open-questions-and-the-re-fetch--verify-first-list)
5. [Index of `01-foundations/`](#5-index-of-01-foundations)

---

## 1. Cross-cutting insights

### I1. Every claim needs a baseline that cannot learn the thing you claim

**Intuition.** Across very different papers the same failure repeats: a model is scored against a weak comparator, and a trivial predictor (cell-type mean, perturbation mean, additive sum, k-hop neighbor mean, PCA, ridge on the same embedding) turns out to capture most of the headline gain. The notes name the trivial predictor for each domain: PCA / scTOP-style linear pipeline for cell identity, training-mean and additive baselines for perturbations, cell-type-mean for niche and cross-modal tasks, k-hop mean for spatial propagation, "known targets as features" for mechanism claims.

**Why it matters for the virtual cell.** A virtual cell is useful only if it predicts something a cheap lookup cannot. If the bar is not set per task, every phase of the roadmap can produce a result that looks positive and means nothing.

**Evidence.**
- [simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md): a few-line rank-normalised linear pipeline matches or beats zero-shot scFMs (small loss in-distribution, wins cross-species).
- [zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md) (full text): zero-shot scGPT (3 variants) and Geneformer on 5 human datasets; HVG beat both on all cell-type metrics, scGPT won only on PBMC 12k AvgBIO, Geneformer ranked last on batch integration. [scfm-context-dependent-utility](../02-paper-notes/scfm-context-dependent-utility.md): same direction (skimmed). [fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md): FMs below Seurat v5 under Gaussian noise (abstract-only, no numbers).
- [spatialprop](../02-paper-notes/spatialprop.md): only modest gains over a k-hop mean. [nicheformer](../02-paper-notes/nicheformer.md) critique: cell type alone is a niche shortcut.
- Toy: [E2.1](../04-experiments/foundation-models/E2.1-mini-scgpt-vs-pca/README.md) (random-init transformer as a negative control; PCA wins at toy scale), [E5.1](../04-experiments/spatial-and-tissue/E5.1-niche-context/README.md) (cell type alone gives R² 0.36 for neighborhood composition), [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md) (a mean-shift baseline scores 0.755 on raw delta Pearson).

**Confidence: High** for the pattern; the toy runs and the full-text notes agree. Magnitude at real scale is unverified for most scFMs.

### I2. The "systematic variation" shortcut inflates perturbation metrics

**Intuition.** Most perturbations in a screen trigger a shared stress or generic response. A model that predicts that shared response scores well on Pearson delta, R² on all genes, or top-DE metrics without knowing anything perturbation-specific. Notes repeatedly request Systema-style residualisation, projected residuals, or template-removed targets.

**Why it matters.** The Master's thesis is evaluated on exactly these metrics. Without correction, "ATAC helps" could simply mean "ATAC helps predict the generic response".

**Evidence.**
- [perturbation-response-decomposition](../02-paper-notes/perturbation-response-decomposition.md): a global template plus an interaction term (read to ~100k characters); [virtual-cells-predict-explain-discover](../02-paper-notes/virtual-cells-predict-explain-discover.md) (full read): relative change plus negative controls is the most actionable rule.
- Many notes list the same caveat: [gears](../02-paper-notes/gears.md), [cpa](../02-paper-notes/cpa.md), [scgenept](../02-paper-notes/scgenept.md) [README only], [scouter](../02-paper-notes/scouter.md) [full], [x-cell](../02-paper-notes/x-cell.md), [state-arc](../02-paper-notes/state-arc.md), [pertformer](../02-paper-notes/pertformer.md).
- Toy: [E4.5](../04-experiments/perturbation-and-causality/E4.5-scgen-unseen-cell-type/README.md): the shared ISG program explains roughly 70-84% of each type's response; uncorrected R² hides this. [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md): raw delta Pearson rewards the mean-shift baseline.

**Confidence: High** for the mechanism (full-text + toy). Medium for how much of any specific published model's gain it removes (those notes are abstract-only).

### I3. Pretraining loss is not representation quality, and scale curves are mostly in-distribution

**Intuition.** Loss scaling, benchmark plateaus and downstream utility decouple. Data-scaling work reports plateaus on standard tasks; the counter-explanation is that the *benchmarks* are saturated (cell-type tasks are easy for linear models), not the models.

**Why it matters.** The "context vs scale" framing of the thesis depends on whether scale is truly exhausted for the tasks that matter (unseen perturbations, unseen contexts). Nobody in the notes has shown a downstream power law on an OOD task.

**Evidence.**
- [scfm-pretraining-data-scaling](../02-paper-notes/scfm-pretraining-data-scaling.md) (abstract-only): plateau claim. [scfm-scaling-recipes](../02-paper-notes/scfm-scaling-recipes.md) (abstract-only): loss scaling vs downstream. [x-cell](../02-paper-notes/x-cell.md) (project page only; alpha about 0.32, R2 0.96): the "scale" arm for perturbations.
- Toy: [E2.1](../04-experiments/foundation-models/E2.1-mini-scgpt-vs-pca/README.md): pretraining loss fell below the floor while `<cls>` barely beat an untrained network (toy scale; the guess that `<cls>` encodes depth is untested).
- [fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md) (abstract-only): robustness failures under noise.

**Confidence: Medium-Low.** The sources on both sides of the scaling debate are largely abstract-only; the toy result is at toy scale.

### I4. Context is the proposed fix, but "context" is not one thing

**Intuition.** Position papers say virtual cells fail to transport across contexts because context (donor, cell type, tissue, chromatin state, niche) is not explicit. The notes point out that these are different shifts and that a position paper shows scale does not fix transport, not that *adding features* does.

**Why it matters.** This is the central thesis hypothesis (H1) and the PhD hypothesis. The synthesis suggests framing context as a menu with separate tests: chromatin (E4.1/E3.x), trans regulator activity (RegFM-like), prior knowledge graphs (GO/text/DepMap), niche (E5.x).

**Evidence.**
- [virtual-cells-need-context](../02-paper-notes/virtual-cells-need-context.md) (full text; see section 4), [ai-virtual-cell-priorities](../02-paper-notes/ai-virtual-cell-priorities.md) ("universal" vs task-specific representation), [large-perturbation-model-lpm](../02-paper-notes/large-perturbation-model-lpm.md) (context is a lookup ID, so it cannot do unseen contexts by construction).
- Competing context sources: [regfm](../02-paper-notes/regfm.md) (trans activity), [scgenept](../02-paper-notes/scgenept.md) and [langpert](../02-paper-notes/langpert.md) (text/LLM priors), [pertadapt-closing-the-loop](../02-paper-notes/pertadapt-closing-the-loop.md) (GO-masked adapter), [fifteen-challenges-genai-cell-biology](../02-paper-notes/fifteen-challenges-genai-cell-biology.md) (placeholder; see H-15C1 below).

**Confidence: Medium.** The conceptual argument is consistent across notes; direct evidence that a *specific* context type reduces unseen-context error is absent from the notes I have full text for.

### I5. Raw ATAC may not add regulatory information over RNA at small scale; how it is tokenised and supervised decides the outcome

**Intuition.** Any ATAC feature tracks cell type, so a gain "that grows with gene specificity" appears even for a random gene's peaks. A model that cannot use peaks as a cell-type proxy (no gene identity) does recover a real own-gene signal, and learns to attend to promoter-proximal peaks. When features approach samples, adding region-level features hurts.

**Why it matters.** It directly weakens the naive form of the Master's hypothesis and sharpens the design: shuffled-peak controls, motif/TF-level aggregation, and evaluation where RNA cannot see the state.

**Evidence.**
- Toy [E3.1](../04-experiments/multiomics-chromatin/E3.1-atac-regulatory-info/README.md): H rejected for raw peaks (own 0.31 vs shuffled 0.28 for per-gene ridge; own 0.21 vs 0.07 for TinyGET without gene identity). 105 training metacells only.
- Design contrasts in notes: [get-general-expression-transformer](../02-paper-notes/get-general-expression-transformer.md) (motif-aware, full read), [epifoundation](../02-paper-notes/epifoundation.md) (RNA-supervised, full text), [atacformer](../02-paper-notes/atacformer.md) (bag of regions, no position), [chromfound](../02-paper-notes/chromfound.md) (coordinate tokens; only 2 enhancer-gene examples), [epiagent](../02-paper-notes/epiagent.md) and [holocell](../02-paper-notes/holocell.md) (abstract-only).
- [scgpt-tad-contextual-similarity](../02-paper-notes/scgpt-tad-contextual-similarity.md): RNA FMs may already encode some chromatin structure (abstract-only).

**Confidence: Medium.** One toy result plus full-text design critiques; real-scale ATAC models are abstract-only.

### I6. Attention is not a GRN; edges add little over gene-level features

**Intuition.** Perturbation targets are predicted well by gene-level properties (mean, variance, dropout); attention or correlation edges add about nothing once those are controlled. Deletion of a token in a foundation model is a change to the input distribution, not a knockout. In toy co-expression embeddings, the model cannot tell regulator from target because co-expression is symmetric.

**Why it matters.** The virtual cell's "Explain" level requires causal edges. Interpretability claims in the thesis must clear gene-level baselines, and in-silico KO outputs (Geneformer, EpiAgent, TERRA, HoloCell) are hypotheses, not predictions, until compared to real perturbation data.

**Evidence.**
- [attention-edges-no-value](../02-paper-notes/attention-edges-no-value.md) (full text): gene-level features AUROC 0.81-0.88 versus about 0.70 for attention or correlation edges; edges add about zero gain.
- [geneformer](../02-paper-notes/geneformer.md) (deletion is not a knockout), [scprint](../02-paper-notes/scprint.md) (model memory), [scfm-sparse-autoencoders](../02-paper-notes/scfm-sparse-autoencoders.md) (reports the expected null on regulation; abstract-only), [terra](../02-paper-notes/terra.md), [epiagent](../02-paper-notes/epiagent.md).
- Toy: [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md) (null AUROC about 0.5 for regulator vs target; P(Y|X) is not P(Y|do(X))), [E0.2](../04-experiments/perturbation-and-causality/E0.2-tf-knockout-targets/README.md) (0/10 TF knockouts significantly move known targets in a Cas9 screen; YY1 the exception).

**Confidence: High** for "attention edges have no incremental value" (one full-text paper, two model families only, plus toy consistency); Medium for generalising to all FMs.

### I7. What you condition on decides what you erase

**Intuition.** Integration and covariate-conditioned models can remove the signal of interest if the covariate is nested with it (e.g. conditioning on donor when disease is a donor-level label). Standard scIB-style metrics reward mixing and can hide the loss; embedding metrics can also be gamed and drift between runs.

**Why it matters.** A virtual cell for disease must keep disease programs while removing batch. The same logic applies to perturbation models with covariate embeddings (CPA-style) and to spatial models whose "niche" label is derived from expression.

**Evidence.**
- Toy [E1.1](../04-experiments/measurement-and-batch-effects/E1.1-integration-without-erasing-disease/README.md): donor conditioning dropped held-out disease AUROC 0.999 to 0.75 and ISG Spearman 0.92 to 0.52 when disease was donor-level; inconclusive on Kang (no real batch).
- [scpoli](../02-paper-notes/scpoli.md) (read at method level), [drifting-islands-embedding-metrics](../02-paper-notes/drifting-islands-embedding-metrics.md) (abstract plus code README only: top on standard metrics, worst on scGraph in 7/11 atlases), [cpa](../02-paper-notes/cpa.md) (leakage concern; abstract-only/model memory).

**Confidence: Medium.** Mechanism demonstrated on synthetic data only; the metric-gaming evidence is abstract-only.

### I8. Spatial "niche" gains are confounded by cell type, segmentation spillover and spatial leakage

**Intuition.** Neighborhood composition is largely determined by cell type; neighbor transcripts leak into a cell through segmentation; random cell splits put neighbors in train and test. All three produce a spurious "niche signal".

**Why it matters.** The PhD hypothesis (non-local responses, tissue borders) is only testable if these three controls are built into every spatial evaluation.

**Evidence.**
- [nicheformer](../02-paper-notes/nicheformer.md) (read), [scviva](../02-paper-notes/scviva.md) and [novae](../02-paper-notes/novae.md) (abstract-only), [stofm](../02-paper-notes/stofm.md) (read; no simple baselines), [spatialformer](../02-paper-notes/spatialformer.md) (co-occurrence vs signaling), [spatialprop](../02-paper-notes/spatialprop.md) (observational, not interventional).
- Toy [E5.1](../04-experiments/spatial-and-tissue/E5.1-niche-context/README.md): cell type alone R² 0.36 (composition); a mini transformer tied a ridge on the same genes (0.476 vs 0.485); 15% spillover moved the intrinsic readout only slightly; random-CV inflation at most 0.02 on the toy.

**Confidence: Medium.** Toy plus full-text critique; magnitudes on real tissue unmeasured.

### I9. Observational spatial or "in-silico" models learn correlation; interventions need perturbation ground truth

**Intuition.** Neighbor-conditioned predictors, virtual-tissue simulators and in-silico KOs learn co-localisation and co-expression. The few spatial datasets with real perturbations (Perturb-map) are small, mouse, low-plex and spatially clustered by clone.

**Why it matters.** The PhD claim "spatial models beat isolated cells at counterfactual prediction" needs a perturbation ground truth. Without it, CIFM-, TERRA-, SpatialProp-style claims cannot be certified.

**Evidence.** [perturb-map](../02-paper-notes/perturb-map.md), [spatialprop](../02-paper-notes/spatialprop.md) (full text), [cifm-generative-virtual-tissue](../02-paper-notes/cifm-generative-virtual-tissue.md), [terra](../02-paper-notes/terra.md), [tiny-recursive-spatial-omics](../02-paper-notes/tiny-recursive-spatial-omics.md) (all abstract-only).

**Confidence: Medium-Low** (one full-text paper; the rest abstract-only).

### I10. Histology predicts composition well; cell-state programs only as far as they correlate with composition

**Intuition.** "Can H&E predict X?" splits into whether X is a composition readout (recoverable) or a state program (partly invisible to morphology). Patient-level ranking can be good while gene-level accuracy is moderate. Encoder choice and slide/donor leakage reorder method rankings.

**Why it matters.** It bounds the translational arm: archived slides can carry the virtual cell to patients for composition-like biomarkers, not for everything.

**Evidence.** Toy [E6.2](../04-experiments/closed-loop-and-translation/E6.2-histology-to-expression/README.md) (immune infiltration ranking rho 0.70-0.81 in 3/3 simulated worlds; IFN/PD-L1-like program 1/3; median gene-level Pearson about 0.47; a linear probe beat the kNN predictor). Notes: [omiclip-loki](../02-paper-notes/omiclip-loki.md), [stpath](../02-paper-notes/stpath.md), [stp-bench-and-st-prediction-review](../02-paper-notes/stp-bench-and-st-prediction-review.md), [hex-virtual-spatial-proteomics](../02-paper-notes/hex-virtual-spatial-proteomics.md), [deepspot-m-and-storm](../02-paper-notes/deepspot-m-and-storm.md).

**Confidence: Medium-Low.** The toy world was built with the answer in it; the published methods are mostly skimmed.

### I11. Distributional generative models need distributional metrics, and may not beat a mean shift on mean metrics

**Intuition.** Flow matching, diffusion and copula models target the *distribution* of responses (responders vs non-responders). Their advantage should show on E-distance or responder-fraction, not on MSE of the mean. The OT coupling between control and perturbed cells in unpaired data is a modelling choice, not ground truth; a decoder smooths cells and distributional metrics penalise it.

**Why it matters.** The thesis metric is E-distance. It is the natural fit for flow matching, but E-distance itself is untested for what it rewards at small sample sizes.

**Evidence.** [flow-matching-bio-review](../02-paper-notes/flow-matching-bio-review.md), [scdfm](../02-paper-notes/scdfm.md), [primeflow-poppert](../02-paper-notes/primeflow-poppert.md), [perturbdiff](../02-paper-notes/perturbdiff.md), [lingshu-cell](../02-paper-notes/lingshu-cell.md), [scale-transport](../02-paper-notes/scale-transport.md), [cinema-ot](../02-paper-notes/cinema-ot.md) (all abstract-only); toy [E4.5](../04-experiments/perturbation-and-causality/E4.5-scgen-unseen-cell-type/README.md) (VAE decoder smoothing flagged by energy distance).

**Confidence: Low-Medium.** Nearly all sources are abstract-only; the metric argument is sound but the model-level claims are unverified.

### I12. "World model" is used for one-step conditional generators; rollout stability is untested

**Intuition.** Models branded as world models (Lingshu-Cell, CellOS, Chreode, AlphaCell, CellWorld) mostly predict an endpoint in one step. Perspective papers define the term; no note shows multi-step error behaviour on time-resolved data. Perturb-seq endpoints do not identify dynamics.

**Why it matters.** Phase 6 and the proposal's "cascading effects" claim need rollouts. Without a closure/compounding test the label carries no predictive content.

**Evidence.** [cell-world-models-perspectives](../02-paper-notes/cell-world-models-perspectives.md), [vcwm-three-gaps](../02-paper-notes/vcwm-three-gaps.md), [cellos](../02-paper-notes/cellos.md), [chreode](../02-paper-notes/chreode.md), [alphacell](../02-paper-notes/alphacell.md), [cellworld](../02-paper-notes/cellworld.md), [maxtoki](../02-paper-notes/maxtoki.md), [lingshu-cell](../02-paper-notes/lingshu-cell.md), [perturbgen](../02-paper-notes/perturbgen.md) (abstract-only except [cellworld](../02-paper-notes/cellworld.md), read in full text but a spatial latent-prediction model with no rollout test, and partial reads of perturbgen).

**Confidence: Low.** The gap is stated consistently by the critiques, but each is based on abstracts.

### I13. Cross-modal translation and matching largely recover cell type; within-type metrics are the honest ones

**Intuition.** RNA-to-protein, ATAC-to-RNA and contrastive matching scores inflate when cell types are separable. Contrastive alignment keeps the *shared* part (identity) and can drop modality-specific regulatory signal. FOSCTTM and correlation should be evaluated within cell type and against cell-type-mean baselines.

**Why it matters.** The Master's plan may impute ATAC for RNA-only Perturb-seq (E3.2). If imputed ATAC is just a cell-type proxy, E4.1 gains from it are uninterpretable.

**Evidence.** [sctranslator](../02-paper-notes/sctranslator.md), [sclinguist](../02-paper-notes/sclinguist.md), [scclip](../02-paper-notes/scclip.md), [scarf](../02-paper-notes/scarf.md), [captain](../02-paper-notes/captain.md), [labeled-gw-ot-cross-modality-perturbation](../02-paper-notes/labeled-gw-ot-cross-modality-perturbation.md) (FOSCTTM and dosage-match disagree; prediction R about 0.09), [multimodal-foundation-models-cell-biology](../02-paper-notes/multimodal-foundation-models-cell-biology.md) (perspective), [ptv-perturbation-proteomics-virtual-cell](../02-paper-notes/ptv-perturbation-proteomics-virtual-cell.md). Mostly abstract-only.

**Confidence: Low-Medium.**

### I14. Benchmark integrity: contamination, tuning budgets and leakage are first-order confounds

**Intuition.** Pretraining corpora overlap evaluation datasets; tuned-vs-default comparisons differ by HPO budget; text-embedding priors favor famous genes; LLM-based predictors may have memorised benchmark papers; random splits leak. The "ATAC helps" or "FM helps" effect can be a tuning or contamination effect.

**Why it matters.** Every E4.x result must report equal tuning budgets, held-out-after-cutoff data, and leakage checks. Otherwise the thesis result is uninterpretable.

**Evidence.** [vcbench-biollm](../02-paper-notes/vcbench-biollm.md) (partial: VCBench via GitHub README, BioLLM abstract-only; contamination), [scgpt-bayesian-hpo-multiomics](../02-paper-notes/scgpt-bayesian-hpo-multiomics.md) (full text, with internal inconsistencies noted), [scgenept](../02-paper-notes/scgenept.md), [langpert](../02-paper-notes/langpert.md), [vcworld](../02-paper-notes/vcworld.md), [stp-bench-and-st-prediction-review](../02-paper-notes/stp-bench-and-st-prediction-review.md), [stpath](../02-paper-notes/stpath.md) (donor/slide leakage).

**Confidence: Medium.** One full-text paper plus consistent flags across many abstract-only notes.

### I15. Perturbation data quality limits what any model can learn (assignment, escapers, depth)

**Intuition.** Cas9 knockouts give mixtures of null and functional alleles; most TF knockouts barely move the transcriptome in the toy reproduction; the KO cannot be QC'd from its own mRNA. Generic priors pool cell types.

**Why it matters.** A ceiling on the Master's evaluation: if most knockouts are indistinguishable from noise, mean baselines will be hard to beat and per-perturbation conclusions are underpowered. CRISPRi and knockdown filters matter.

**Evidence.** [perturb-seq-dixit-2016](../02-paper-notes/perturb-seq-dixit-2016.md), toy [E0.2](../04-experiments/perturbation-and-causality/E0.2-tf-knockout-targets/README.md) (0/10 significant; escaper EM step cut), [scdebart](../02-paper-notes/scdebart.md) (reverse task solvable by target-gene drop).

**Confidence: Medium** (toy on Dixit 2016 with a documented cut step; real-scale CRISPRi not yet rerun).

### I16. Zero-shot cross-line prediction is won by calibrated transfer of measured effects, not by one end-to-end model

**Intuition.** All three Virtual Cell Challenge 2026 winners are pipelines: transfer pseudobulk effects from other cell types, adapt them with the target line's control cells, then generate cells from the controls. The winner is a meta-analysis plus SVD and ridge (no deep generative model); the third place used a large diffusion model only as a confidence gate over pooled reference effects.

**Why it matters.** The baseline for any context-aware model (ATAC, regulator state) is a calibrated transfer from public screens, not a single-dataset linear fit. Without it "context helps" is untested against the strongest cheap competitor.

**Evidence.** [virtual-cell-challenge-2026](./virtual-cell-challenge-2026.md) sections 3-7 (team self-reports relayed by Arc, no code, no ablations); [x-cell](../02-paper-notes/x-cell.md) for the base model; consistent with I1.

**Confidence: Low.** Descriptions are self-reported and unablated; Arc itself says ablations are still needed.

### I17. Models recover the cross-line average and over-call DE genes; the line-specific response is the missing piece

**Intuition.** On validation lines predicted responses to the same knockdown had cosine 0.77-0.89 across lines versus 0.55 measured, and models called many more significant genes than the measured median of 22-44 per target (X-team 122-136, winner about 500, others up to 4,200).

**Why it matters.** It is the measured version of the "interaction is the small remainder" picture (I2) and gives a concrete target for the context thesis: reduce the cross-line cosine gap and the DE over-calling, not only raise an average score.

**Evidence.** [virtual-cell-challenge-2026](./virtual-cell-challenge-2026.md) section 8 (Arc's analysis of the challenge validation data); [perturbation-response-decomposition](../02-paper-notes/perturbation-response-decomposition.md) (full-text decomposition, same direction).

**Confidence: Medium.** Two independent lines of evidence agree on direction, but the challenge figures come from a wrap-up page, not a paper.

### I18. The space a model is trained in must match the space it is scored in, and cell generation is a variance source

**Intuition.** X-Cell matched the mean of per-cell log-normalized expression while the challenge scored the log of the pseudobulk mean; the raw output was biased and was not submitted. Separately, redrawing cells under the same pseudobulk prediction moved a score by up to 0.004, more than the gap between 3rd and 4th place. Validation-to-test rank correlation among the top 20 was only 0.49.

**Why it matters.** Small leaderboard gaps and published model comparisons can be inside the noise of the generation step or the scoring space. Every comparison needs several generation seeds and a stated scoring space.

**Evidence.** [virtual-cell-challenge-2026](./virtual-cell-challenge-2026.md) sections 6.2 and 7; [perturbation-and-causality](./perturbation-and-causality.md#12-evaluation-metrics-and-pitfalls).

**Confidence: Low.** Self-reported by a team and by Arc, no independent reproduction.

---

### I19. The strongest baseline is a prior, it depends on the split, and the model should fit the residual over it

**Intuition.** CellGemma ([paper note](../02-paper-notes/cellgemma.md)) gets its edge by being handed the empirical mean shift and generating only the residual; an MLP with the same prior goes from Pearson-delta 0.164 to 0.352. In [E4.7](../04-experiments/perturbation-and-causality/E4.7-mean-shift-split-ladder/README.md) on Tahoe-100M the right prior depends on what is withheld: the per-drug mean over other cell lines when the drug is seen (Pearson 0.832 on held-out pairs and held-out lines), the per-cell-line mean when it is not (0.435 unseen drug, 0.406 unseen MoA). A ridge on fingerprint and cell embeddings adds at most +0.015 over the right prior (+0.015 pair, -0.015 drug, 0.000 MoA, +0.005 cell line) and is 0.31 to 0.33 worse than the prior when fitted without it. The paper's own Tahoe gaps over mean-shift (+0.20, +0.30, +0.26, +0.14) are not monotone in "difficulty".

**Why it matters.** "Beats mean-shift" is meaningless without stating the prior available and the rung withheld; a linear model with the same prior is the minimum bar; and for unseen drugs the per-cell-line prior is a constant, so it carries no ranking information across drugs.

**Evidence.** E4.7 (Tahoe, 16,591 drug x line rows, 12.5% of shards, 5 uM, linear models only); [perturbation-and-causality](./perturbation-and-causality.md); CellGemma ablation (paper).

**Confidence: Medium.** One dataset, one dose, linear model, my own Systema-style correction; the MLP/LLM comparison is untested.

---

### I20. Correlation on delta does not forecast screening value; a screen needs its own arms

**Intuition.** In [E6.7](../04-experiments/closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/README.md) the same ridge that beats the prior by +0.015 Pearson ranks held-out drugs at 0.95x (drug split) and 0.86x (MoA split) of random for raising an MHC-I program in the top 20 per cell line. A Tanimoto 5-nearest-neighbour baseline gets 1.33x and 1.52x; an oracle that uses the drug's own effect in the other lines reaches 3.2x and 3.0x, so the property is repeatable and the gap to 1x is real signal a model must capture. CellGemma's wet-lab test (3 of 5 compounds with any effect) has no random-compound arm.

**Why it matters.** Report hit-rate-vs-k with a random arm, a same-chemistry baseline and an oracle ceiling; remove same-mechanism drugs; do not infer screening value from a correlation gain. Random runs moved by 0.1 across code revisions, so differences of about 0.1 around 1x are noise.

**Evidence.** E6.7; [evaluation-metrics](./evaluation-metrics-for-biology-models.md).

**Confidence: Medium-Low.** Linear predictor only; 9-gene program from a 3,000-gene panel; threshold at the training q90; transcript change, not protein.

---

### I21. Cell sentences keep annotation signal at modest K, and what they keep is gene membership; ordinary tokenizers fragment gene symbols

**Intuition.** In [E2.6](../04-experiments/foundation-models/E2.6-gene-tokens-and-rank-truncation/README.md) (Census lung, 15 coarse classes, held-out donors) top-300 rank sentences match HVG+PCA (macro-F1 0.880 vs 0.880), top-1000 slightly exceed it (0.890), top-100 lose 0.066; the set alone scores 0.874, shuffled order 0.867, a random 1,000-gene panel 0.721. The Gemma 4 tokenizer splits 99.2% of 20,054 symbols into several tokens (mean 3.9), GPT-2 99.7%.

**Why it matters.** A top-K sentence is a sound input for annotation-type signal; gene-native tokens cut a 1,000-gene sentence from about 4,000 tokens to 1,000; rank order adds little beyond which genes are present, so claims about "rank-value encoding" need a set-only control. It does not show that an LLM extracts this signal.

**Evidence.** E2.6; [single-cell-ml-foundations](./single-cell-ml-foundations.md).

**Confidence: Medium.** One tissue, coarse labels, SVD probe, no test of sentence-length depth leakage.

---

### I22. Retrieval of measured effects plus a closed-form operator is the bar; the line-specific part may be a control-expression rescaling, and prediction size may tell you when to trust it

**Intuition.** Zo-1 ([paper note](../02-paper-notes/zo1-retrieval-not-pretraining.md)) forms the condition mean from a kernel-weighted average of measured responses (identity kernel across donor lines, STRING neighbours for unseen genes) and fits a 0.52M-parameter ridge plus rank-128 correction per target line in about 6 s. With no measured evidence in the target line the operator collapses to the panel-average response rescaled gene-wise by (target control / average control)^γ, which the authors report at 0.756 pooled Pearson Δ on Tahoe zero-shot lines against 0.597 for State. Swapping in another line's control profile gives -0.395. The norm of the predicted response alone ranks queries by realised accuracy at Spearman 0.836 (full head 0.867); answering the top half lifts mean Pearson Δ from 0.503 to 0.732, but the ranking fails on Tahoe (ρ 0.154) where Pearson Δ is near ceiling.

**Why it matters.** (1) It extends I16/I17: the line-specific component can be small and mechanistic (multiplicative transport), so the context baseline is retrieval plus rescaling, not a single-dataset linear fit. (2) It is the closest published instance of I19's "fit the residual over the right prior". (3) A cheap abstention score (prediction norm) is directly testable for screens (I20). (4) "Transport", "unseen perturbation" and "zero-shot context" are different tasks with different supports; results must be labelled by task, as the paper does with its Table 1.

**Evidence.** [zo1-retrieval-not-pretraining](../02-paper-notes/zo1-retrieval-not-pretraining.md) (author-reported, preprint, weights gated, no independent reproduction; Systema competitor numbers read from figures); consistent with [virtual-cell-challenge-2026](./virtual-cell-challenge-2026.md); I1, I2, I16, I17, I19.

**Replication ([E4.8](../04-experiments/perturbation-and-causality/E4.8-zo1-retrieval-transport/README.md), transport task only).** On four CRISPRi lines (K562, RPE1, HepG2, Jurkat; 1,743 shared knockdowns) leave-one-line-out donor averaging gives centered Pearson 0.37-0.47 vs ≈ 0-0.10 for shuffled donors, and a diagonal + rank-128 closed-form operator adds +0.06 to +0.13 (0.50-0.69), from the rank term; diagonal rescale alone adds ≈ 0. Prediction norm ranks accuracy at Spearman 0.57-0.62 (top-half gain +0.10) but is largely an effect-size proxy (partial 0.37-0.48; ≈ 0 among the weakest perturbations). Raw Pearson Δ would have hidden it (mean 0.29-0.58). Unseen-perturbation, zero-shot and any comparison with pretrained models remain untested.

**Confidence: Medium for transport + operator (paper plus a replication on 2 new lines); Low for the rest.** Claims are from one preprint; the evaluation gates (re-scoring, paired bootstrap, Holm, control-profile falsification) are stronger than usual, but the main comparison model is State only and the transport wins use the query perturbation in other lines.

### I23. Model counterfactuals propose graph edits; independent outcomes test them

**Intuition.** [CELLens](../02-paper-notes/cellens.md) exposes two distinct sources of error: the edges between concepts and the membership of each concept. A conspicuous simulated response can tell an expert where to look. It is not independent evidence that the revised graph is right: the simulation is conditioned on the structure being revised.

**Why it matters.** Record edits and their rationale, distinguish directed links from associations, separate edge-only and membership-only ablations, and keep intervention targets used to assess generalization out of edit selection. Score held-out response prediction and graph recovery separately; either can improve without the other.

**Paper evidence.** One guided rice case and five expert interviews. The refined simulator matched an expected direction in its own generated responses; the preprint did not test that result against independently measured interventions.

**Experiment evidence ([E4.9](../04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md)).** Across 160 abstract linear Gaussian DAGs, ranking edits by four independent validation interventions gave 0.1240 RMSE on unseen targets, better than no edits (0.1327) but worse than ranking by observational likelihood (0.0941; 31.8% higher, paired 95% CI 20.8%–43.6%). It also increased structural Hamming distance versus no edits (2.31 vs. 1.99). Hold interventions out for evaluation even if observational evidence turns out to be the stronger edit selector; do not infer graph recovery from predictive improvement.

**Confidence.** The benchmark supports this distinction for its matched linear simulator, fixed two-edit budget, and limited intervention coverage. It does not show whether CELLens-style edits improve biological prediction or recover mechanisms. Target coverage and measurement noise are open variables, not established explanations for the result.

---

### I24. Benchmark design is part of the result: split by similarity component, report a budget-normalised curve, and show seed noise

**Intuition.** [NanoFold](../02-paper-notes/nanofold.md) builds a protein benchmark so that no similarity cluster or PDB entry spans splits, stratifies on structural metadata, seals the test labels, and ranks methods by area under the learning curve at a fixed sample budget rather than by one final number. Cell benchmarks hit the same failure: random rows or cells share clones, donors or homologs across the split.

**Why it matters.** It is a concrete template for virtual-cell evaluations: group by connected component (donor, guide, clone, gene family), stratify on metadata, hold a sealed set, report the curve. Its own ablations also show the cost of skipping seed noise: several reported gaps (0.455 vs 0.457; 0.457 vs 0.472) come from one seed per model.

**Paper evidence.** Design and splits: §3–4 (verbatim). Ablation numbers are public-validation FoldScores, one seed each (§5). Tables 5, 7, 9 and the appendices were not read verbatim.

**Experiment evidence.** None. The proposed [E-eval-DNA](../00-plan/roadmap.md) now also asks for a learning-curve AUC and a component-grouped split (my take, untested).

**Confidence.** Low to medium: partial read of one benchmark paper from another domain; the transfer to cells is my inference.

### I25. A causal perturbation model's failure is ambiguous until you can test it where its assumptions hold

**Intuition.** [Tejada-Lapuerta et al.](../02-paper-notes/causal-ml-single-cell-genomics.md) list what the default single-cell SCM assumes (acyclic, static, fully observed, perfect single-target interventions, independent mechanisms) and argue each fails in real cells. They add that a causal method failing in an unseen environment does not say whether the assumptions or the inference are at fault.

**Why it matters.** It explains why a real-data comparison alone cannot tell us what to fix, and it motivates simulation arms with known assumptions beside real Perturb-seq arms. It pairs with [I23](#i23-model-counterfactuals-propose-graph-edits-independent-outcomes-test-them), where an abstract SCM test already separated predictive and structural outcomes.

**Paper evidence.** Full text of arXiv v1 read via extracted PDF text (conclusion; Box 1; assumption sections; Fig. 2 caption). It is a perspective with one toy simulation, not a benchmark.

**Experiment evidence.** None for the imperfect-intervention question (H-a in the note is untested). E4.9 tested a different question on abstract linear Gaussian DAGs.

**Confidence.** Low to medium: one full-text perspective with no empirical benchmark, plus a related but not identical abstract experiment of mine.

### I26. Differential expression is a total effect; direct effects need a dynamics model, and so far the real-data check overlaps with DE

**Intuition.** [LCD-CLIPR](../02-paper-notes/lcd-clipr-latent-causal-diffusions.md) models expression as a stationary diffusion and shows that the post-perturbation mean (differential expression) equals the unrolled effect of direct links, so DE cannot be read as direct regulation. Its estimator separates the two, provably only for a linear true drift.

**Why it matters.** It sharpens the assumption audit in [I25](#i25-a-causal-perturbation-models-failure-is-ambiguous-until-you-can-test-it-where-its-assumptions-hold): a model that relaxes "no time, no cycles" still needs ground truth for the nonlinear case.

**Paper evidence.** Main text of the PNAS article read in full: Theorem 1 statement, simulations on linear systems (AUROC 0.74 to 0.98), K562 implication check (top-50 accuracy 0.66, base rate 0.138). The proof and SI were not read.

**Experiment evidence.** None.

**Confidence.** Low to medium: one full-text paper, with the guarantee and the simulation both under linear truth and the real-data check partly overlapping with DE.

### I27. A correct trajectory does not identify the missing dynamics

**Intuition.** An ODE plus a learned correction can fit the observed dynamics by compensating for a poor prior, missing inputs, or both. Observations of the sum do not uniquely assign contributions to either term unless additional measurements or constraints distinguish them.

**Paper evidence.** The [Sousa thesis](../02-paper-notes/sousa-2025-hybrid-signaling-thesis.md) explicitly distinguishes prediction from recovery of unobserved inputs. It holds out treatments within AU565 and scores population-median time courses. [Tognetti et al.](../02-paper-notes/tognetti-2021-breast-cancer-signaling.md) instead holds out cell-line IC50 labels while using measured target-line signaling features. Neither test shows that the model predicts an unmeasured intervention response in a new line or uniquely recovers omitted interactions. The [2023 chapter](../02-paper-notes/sousa-2023-hybrid-identifiability.md) provides provisional synthetic motivation; only its abstract was available.

**Experiment evidence.** No new run. In the related but distinct [E4.9](../04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md), some edits improved predictive error while worsening structural recovery. That is an analogy from an abstract static graph, not validation of a signaling ODE.

**Open question.** Do measured baseline inputs and a mechanistic prior improve prediction of held-out signaling trajectories over a mean trajectory and an equally informed neural-only model? First check that markers, treatments, time points and controls overlap across lines; otherwise the experiment cannot isolate transfer.

**Confidence.** High for the distinction between the reported endpoints (convergent primary texts); low for the proposed transfer benefit (untested).

### I28. "No forgetting" in a perturbation model needs a per-context mean-shift baseline and a pretraining-retention check

**Intuition.** Pearson Δ on many perturbation sets is dominated by a shared, generic response (see I1 and E4.7). A model can keep that part while losing perturbation-specific structure, so a low forgetting rate on Pearson Δ may mostly mean the cheap component was kept. Separately, protecting new contexts and protecting the original pretraining distribution compete.

**Paper evidence.** The [Xaira PRM blog](../02-paper-notes/xaira-continual-learning-prm.md) (not peer-reviewed; text only) reports 0.6% forgetting over four staged lines vs ~69% for full fine-tuning, but a drop from 0.679 to 0.120 on held-out pretraining data, and 18.9% forgetting when pretraining is protected. Baselines start from different checkpoints. The [X-Cell preprint](../02-paper-notes/x-cell.md) (partly read) reports test-loss scaling exponent 0.03 against train-loss 0.32, a related warning that headline training curves overstate held-out gains.

**Experiment evidence.** None for continual learning. The mean-shift ladder in E4.7 shows the metric concern for static splits only.

**Open question.** Does the 0.6% figure survive a per-context mean-shift baseline and a residualised metric, and is the pretraining loss intrinsic to the method?

**Confidence.** Low: one non-peer-reviewed vendor report, figures not inspected, no code.

### I29. Aggregate geometric accuracy hides domain-validity failures, and inference-time steering only guarantees the constraints you encode

**Intuition.** In biomolecular cofolding, models that score near state of the art on lDDT and DockQ still fail basic physical checks on 42–73% of top-1 poses (steric clashes, wrong chirality, overlapping chains). Inference-time constraint steering (Feynman–Kac resampling + flat-bottom potentials) fixes those exact checks without retraining, but scoring it on the same checks partly tests optimizer compliance rather than unmodeled physics. Separately, distribution shift hurts *interactions* (interfaces under a TM < 0.5 structural split) far more than individual entities (monomer folding).

**Why it matters.** As an open-source molecular primitive, [Boltz-1](../02-paper-notes/boltz-1.md) (MIT) enables reproducible protein–ligand and protein–protein structural analysis for the "Explain" layer of a virtual cell, without solving cell-state perturbation transport. Methodologically, it reinforces [I11](#i11-distributional-generative-models-need-distributional-metrics-and-may-not-beat-a-mean-shift-on-mean-metrics) and [I24](#i24-benchmark-design-is-part-of-the-result-split-by-similarity-component-report-a-budget-normalised-curve-and-show-seed-noise): generative models need explicit validity checks beyond headline accuracy, and interaction-level OOD splits are much stricter than entity-level or sequence-similarity splits.

**Paper evidence.** Full text of [Boltz-1](../02-paper-notes/boltz-1.md) (*Nature Methods*, 2026) read via open-access HTML (PDF saved; Supplementary Algorithms 1–5 and code not inspected). PoseBusters physical validity: Chai-1 ~27%, Boltz-1 43%, AlphaFold3 ~58%, Boltz-1x (steered) 97%, while intraprotein lDDT stays 0.85 (vs AF3 0.87) and ligand–protein lDDT 0.65–0.66 (vs AF3 0.69). Extended Data Fig. 1–2 show the largest drop on TM < 0.5 splits is at protein–protein and ligand–protein interfaces.

**Experiment evidence.** None (structural biology is outside this repo's single-cell POC scope; no POC warranted).

**Open question.** Do steered poses (Boltz-1x) remain physically valid under *unchecked* downstream physics (molecular dynamics, free-energy calculations), and when does 3D structural information improve unseen-drug cellular perturbation prediction over SMILES/MoA baselines?

**Confidence.** Medium for the structural-biology finding (one peer-reviewed full-text paper, though architectural ablations were only run at small scale and PoseBusters checks mirror the steering potentials); Low for any direct transfer to single-cell perturbation models (analogy only).

---

### I30. A frozen scFM embedding may carry the shared perturbation response but lose the regulator-specific part, and a probe has to be fit-free of the downstream predictor

**Intuition.** Perturbation benchmarks confound the encoder with the head trained on top of it. CLAMP fits one mechanistic network through a frozen encoder and scores it in gene space. Across four scFMs and four Perturb-seq datasets, the networks recover less than a 512-d random projection in all but 3 of 36 comparisons. The deficit concentrates in what distinguishes one regulator from another: a 64-d random projection with SGI 0.20 still picks the right intervention 48% of the time on Norman, while scFMs with higher SGI (0.27-0.35) stay at or below 30%.

**Why it matters.** A correlation on the response can be won by the response all perturbations share (see [I2](#i2-the-systematic-variation-shortcut-inflates-perturbation-metrics), [I17](#i17-models-recover-the-cross-line-average-and-over-call-de-genes-the-line-specific-response-is-the-missing-piece)). Any adapter built on a frozen scFM inherits whatever the encoder dropped, so report retrieval or a mean-subtracted metric next to correlation, and include PCA and random projections of equal width as baselines.

**Paper evidence.** [CLAMP](../02-paper-notes/clamp-mechanistic-probe-scfm.md) (ICLR 2027 submission, anonymous, not peer-reviewed; main text and Appendices A, B and K read). Table 1 on Norman: Identity SGI 0.72 / DGI 0.78 / Top-1 0.63, PCA 0.63 / 0.71 / 0.59, random projection (512) 0.46 / 0.55 / 0.54, scFMs SGI 0.15-0.35 and Top-1 0.13-0.30; random-weight and shuffled-label controls near 0. Separable interventions: 8.4 in gene space vs 2.4-4.5 at scFM outputs, already reduced at the first block. Structural check: 4 of 6 K562-validated TFs recovered through Identity, about 2-3 through scGPT, scPRINT and Stack-Large, 1 through Tahoe-x1.

**Experiment evidence.** None in this repo. No POC was run (needs ~500 H200 GPU-hours of scFM fits, code unreleased). Consistent in direction with [E0.5](../04-experiments/perturbation-and-causality/E0.5-coexpression-vs-intervention/README.md) and [E2.3](../04-experiments/interpretability/E2.3-scfm-sae-pathways-vs-regulation/README.md), which are different measurements.

**Open question.** Is the lost specificity a property of the encoder, or of the synthetic count-edited inputs and the fixed Hill model the probe uses? Does an intervention-contrastive pretraining objective restore it, as the authors suggest but did not test?

**Confidence.** Low to Medium: one unreviewed preprint with unreleased code, four encoders, and a probe whose scores mix encoder, edit procedure and mechanistic family. Treat the direction (scFMs trail simple projections on specificity) as consistent with [I6](#i6-attention-is-not-a-grn-edges-add-little-over-gene-level-features) and [I1](#i1-every-claim-needs-a-baseline-that-cannot-learn-the-thing-you-claim), not as a mechanism.

---

## 2. Contradictions and tensions

| # | Tension | Side A (notes) | Side B (notes) | Experiment that would resolve it |
|---|---------|----------------|----------------|-----------------------------------|
| T1 | **Do FMs scale?** | Loss/size scaling and "SOTA on many tasks": [x-cell](../02-paper-notes/x-cell.md), [scfm-scaling-recipes](../02-paper-notes/scfm-scaling-recipes.md), [cellfm](../02-paper-notes/cellfm.md), [scfoundation](../02-paper-notes/scfoundation.md), [holocell](../02-paper-notes/holocell.md) | Plateaus and simple baselines: [scfm-pretraining-data-scaling](../02-paper-notes/scfm-pretraining-data-scaling.md), [simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md), [zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md), [fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md) | Plot *downstream OOD* metrics (unseen-perturbation, Systema-residualised) against pretraining cells and parameters, with a linear baseline line. Plateau on annotation but not on OOD perturbation would reconcile both (hypotheses S1, S2 below). Both sides are mostly abstract-only, so first verify claims (section 4). |
| T2 | **Attention as GRN vs no incremental value** | [scprint](../02-paper-notes/scprint.md) and [geneformer](../02-paper-notes/geneformer.md) present attention / deletion as regulatory (model memory for scPRINT) | [attention-edges-no-value](../02-paper-notes/attention-edges-no-value.md) (full text): about zero over gene-level features | Within-target-gene design (same target, different perturbations), as the critique suggests; run on E0.2-style CRISPRi targets with gene-level baseline always included. Possible reconciliation: attention helps CollecTRI AUPRC but not knockout-validated edges (H-SP1). |
| T3 | **Perturbation FMs vs mean/linear baselines** | Gains reported by [pertformer](../02-paper-notes/pertformer.md), [state-arc](../02-paper-notes/state-arc.md), [tahoe-x1](../02-paper-notes/tahoe-x1.md), [lingshu-cell](../02-paper-notes/lingshu-cell.md), [scgenept](../02-paper-notes/scgenept.md), [gears](../02-paper-notes/gears.md) | Critiques in the notes: linear/mean baselines hard to beat; gains concentrated where perturbations share a generic response ([perturbation-response-decomposition](../02-paper-notes/perturbation-response-decomposition.md), [scouter](../02-paper-notes/scouter.md)) | One harness (E4.4) with PerturBench-style splits, Systema-corrected metrics, ridge+DepMap and training-mean baselines; rerun each published model's released predictions. The roadmap lists both the negative papers and a "do outperform on well-calibrated metrics" paper; read them together (roadmap Phase 4 readings). |
| T4 | **Multimodal gains vs RNA-only** | [multiflow](../02-paper-notes/multiflow.md), [clm-x](../02-paper-notes/clm-x.md), [holocell](../02-paper-notes/holocell.md), [captain](../02-paper-notes/captain.md), [get-general-expression-transformer](../02-paper-notes/get-general-expression-transformer.md) claim benefit | Toy [E3.1](../04-experiments/multiomics-chromatin/E3.1-atac-regulatory-info/README.md): raw peaks add nothing over generic cell-state ATAC; [scgpt-tad-contextual-similarity](../02-paper-notes/scgpt-tad-contextual-similarity.md) hints RNA FMs already encode some structure; [regfm](../02-paper-notes/regfm.md) (trans activity) may subsume ATAC | Same-architecture +/- ATAC ablation on unseen contexts with equal HPO budget, shuffled-ATAC and master-regulator-activity controls (E4.1, H-RF1, H-15C1). Check what MultiFlow already ablates before running. |
| T5 | **Deterministic vs stochastic/distributional models** | [alphacell](../02-paper-notes/alphacell.md) (deterministic vector fields), [scgen](../02-paper-notes/scgen.md) (single shift) | [scdfm](../02-paper-notes/scdfm.md), [perturbdiff](../02-paper-notes/perturbdiff.md), [primeflow-poppert](../02-paper-notes/primeflow-poppert.md), [lingshu-cell](../02-paper-notes/lingshu-cell.md) | E4.3 on a dataset with known responder structure; report E-distance and responder fraction, not only MSE; subsample cells to expose small-n behaviour of E-distance (E0.3). |
| T6 | **Latent-space vs expression-space prediction** | [cellworld](../02-paper-notes/cellworld.md), [cellos](../02-paper-notes/cellos.md) (latent objectives) | A virtual cell must output measurable quantities; latent metrics cannot be checked against expression ([cellworld](../02-paper-notes/cellworld.md) critique) | Latent-trained model plus light decoder versus reconstruction-trained model on held-out gene imputation and perturbation (H-b E5.2 and CellWorld H-a). |
| T7 | **Explicit priors vs data-driven context** | GRN / GO / text priors: [regformer](../02-paper-notes/regformer.md), [heist](../02-paper-notes/heist.md), [pertadapt-closing-the-loop](../02-paper-notes/pertadapt-closing-the-loop.md), [scgenept](../02-paper-notes/scgenept.md) | Priors are cell-type-agnostic, biased to well-studied genes, and may leak annotations ([gears](../02-paper-notes/gears.md), [pertadapt-closing-the-loop](../02-paper-notes/pertadapt-closing-the-loop.md)) | Degree-preserving shuffled-graph ablations (RegFormer H-RF1, HEIST H-a) and gene-annotation-depth stratification (GenePT H2). If shuffled graphs match, the gain is architecture, not biology. |
| T8 | **Explanation vs prediction** | [virtual-cells-predict-explain-discover](../02-paper-notes/virtual-cells-predict-explain-discover.md): build them together | [vcr-agent-mechanistic-reasoning](../02-paper-notes/vcr-agent-mechanistic-reasoning.md): "verified" explanations favor studied pathways; gains may come from drug-target priors | Explanation-supervised model versus "known targets as features" on unseen drugs (VCR critique); E4.2 mechanism-stratified error. |
| T9 | **Does histology carry state or only composition?** | [stpath](../02-paper-notes/stpath.md), [omiclip-loki](../02-paper-notes/omiclip-loki.md), [hex-virtual-spatial-proteomics](../02-paper-notes/hex-virtual-spatial-proteomics.md) report useful prediction | [stp-bench-and-st-prediction-review](../02-paper-notes/stp-bench-and-st-prediction-review.md) "state vs composition" question; toy [E6.2](../04-experiments/closed-loop-and-translation/E6.2-histology-to-expression/README.md) | H-SB1: residual after regressing predicted composition per spot (E6.2 + E4.4). Report patient-level not only spot-level. |
| T10 | **Cross-modal pretraining as a training signal** | [multimodal-foundation-models-cell-biology](../02-paper-notes/multimodal-foundation-models-cell-biology.md), [captain](../02-paper-notes/captain.md) imply the second modality improves representations | Contrastive alignment keeps shared (identity) information only ([scclip](../02-paper-notes/scclip.md)); unpaired alignment can hallucinate correspondences | H-MM-2: pretrain with ATAC, then test on RNA-only unseen KOs; compare to RNA-only pretraining. |
| T11 | **Metrics that disagree** | scIB-style standard metrics ([scpoli](../02-paper-notes/scpoli.md)) | scGraph ([drifting-islands-embedding-metrics](../02-paper-notes/drifting-islands-embedding-metrics.md)); FOSCTTM vs dosage match ([labeled-gw-ot-cross-modality-perturbation](../02-paper-notes/labeled-gw-ot-cross-modality-perturbation.md)) | Check whether each metric's ranking predicts a downstream task (perturbation transfer, disease-signal retention); report metrics jointly. |

---

## 2A. Known / not known / what the findings mean

Consolidated from the *Research summary* blocks of the notes. Evidence tier: **[full]** = note says full text was read; **[abstract]** = abstract, press release or skimmed only, so claims are not verified; **[partial]** = only part of the paper, a README or a model card was read; **[none]** = placeholder, no paper content. Numbers are those stated in the notes.

**Already known (full text read)**
- Scale does not help because the bottleneck is context coverage (a transportability problem); within one context simple baselines match sophisticated models, across contexts all fail. In held-out donor-timepoint contexts of a 22M-cell primary CD4+ T cell Perturb-seq, scLDM beats mean baselines on Δ-correlation, cosine and L2 but DEG recall is about 0.09 (precision about 0.67); DEG-F1 rises from below 0.1 to about 0.19 as a perturbation is seen in 8 rather than 3 or fewer contexts, and correlates weakly with cell count (r = 0.11) ([virtual-cells-need-context](../02-paper-notes/virtual-cells-need-context.md) [full]).
- Text priors cut unseen-gene error: Scouter's single-gene normalized MSE is about 49% of biolord's and 51% of GEARS', and on Norman two-gene perturbations 21.2% of GEARS' (against GEARS, biolord and fine-tuned FMs only, no mean/ridge baseline) ([scouter](../02-paper-notes/scouter.md) [full]).
- A pretrained generative slide-level model predicts expression across organs: pretraining-validation PCC 0.266 vs 0.198 for TRIPLEX (+34.4%), first in PCC on 8 of 10 zero-shot HEST-Bench datasets; low absolute level, possibly encoder-driven ([stpath](../02-paper-notes/stpath.md) [full]).
- Squidiff and PerturbGen are full-text reads: PerturbGen balanced accuracy 62.8-72.0% vs 43.5-52.7% for CellOracle; Squidiff beats scGen and GEARS on selected comparisons, one split not significant ([squidiff](../02-paper-notes/squidiff.md) [full], [perturbgen](../02-paper-notes/perturbgen.md) [full]).
- A rank-normalised linear pipeline (ANOVA selection, whitened PCA, logistic regression) is near foundation models zero-shot: cross-species macro F1 0.679 vs 0.639 for the best FM, Tabula Sapiens 0.887 vs 0.911 for TF-Sapiens ([simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md) [full]).
- Zero-shot scGPT and Geneformer embeddings lose to HVG on all cell-type metrics on 5 human datasets ([zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md) [full]).
- Latent prediction of masked cells (JEPA-style) over 46M spatial cells helps region and niche tasks more than annotation; Nicheformer stays best on fine-tuned annotation; evidence covers four datasets and 300 HVGs ([cellworld](../02-paper-notes/cellworld.md) [full]).
- A knowledge-grounded LLM reasoner reaches DE F1 0.63 vs GAT 0.49, scVI 0.21, STATE 0.17, CPA 0.03 on Tahoe-100M-derived chemical perturbations; removing biological context drops it to near random. Single data source, closed-source LLM, no post-cutoff contamination test ([vcworld](../02-paper-notes/vcworld.md) [full]).
- A panel-agnostic marker-token MAE transfers across spatial-proteomics cohorts (reconstruction r 0.800, zero-shot segmentation wins 8/9) ([virtual-tissues-virtues](../02-paper-notes/virtual-tissues-virtues.md)).
- Perspectives define the field: universal representations plus virtual instruments ([ai-virtual-cell-priorities](../02-paper-notes/ai-virtual-cell-priorities.md) [full]) and predict / explain / discover with L1-L3 levels ([virtual-cells-predict-explain-discover](../02-paper-notes/virtual-cells-predict-explain-discover.md) [full]). Neither contains experiments or a minimum baseline.

**Claimed but not verified (abstract-only)**
- FM embeddings carry no future-fate signal, endpoint predictors lose state-space closure under iteration, and a multimodal model shows no meaningful chromatin-to-RNA intervention effect ([vcwm-three-gaps](../02-paper-notes/vcwm-three-gaps.md) [abstract], qualitative).
- No FM publishes a cell-level training manifest, and multi-scale integration and in-silico experimentation are not testable end to end ([vcbench-biollm](../02-paper-notes/vcbench-biollm.md) [partial: VCBench README numbers, BioLLM abstract]). README numbers: perturbation PRR Geneformer 0.627, scGPT 0.503, Arc State 0.402 vs additive 0.890 and mean 0.579; no model reaches virtual-cell level 3.
- FMs fall below Seurat v5 under added noise ([fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md) [abstract]); the "missing biological context" explanation is the authors' attribution, untested.
- World-model and "15 challenges" framings ([cell-world-models-perspectives](../02-paper-notes/cell-world-models-perspectives.md) [abstract], [fifteen-challenges-genai-cell-biology](../02-paper-notes/fifteen-challenges-genai-cell-biology.md) [press release only]). [harnessing-ai-to-build-virtual-cells](../02-paper-notes/virtual-cell-perspectives-2025.md) is [partial] (piece 2 only; a perspective with no new data, so still not evidence for performance). [harnessing-ai-to-build-virtual-cells](../02-paper-notes/harnessing-ai-to-build-virtual-cells.md) is [none]: nothing in it is evidence. Other partial or README-only support: [tahoe-x1](../02-paper-notes/tahoe-x1.md) [model card only, no metric values], [x-cell](../02-paper-notes/x-cell.md) [project page only], [chrombert](../02-paper-notes/chrombert.md) [abstract plus docs], [scgenept](../02-paper-notes/scgenept.md) / [sclambda](../02-paper-notes/sclambda.md) / [ptv-perturbation-proteomics-virtual-cell](../02-paper-notes/ptv-perturbation-proteomics-virtual-cell.md) [README only], [drifting-islands-embedding-metrics](../02-paper-notes/drifting-islands-embedding-metrics.md) [README only].

**Not known**
- Whether any OOD task benefits from scale; whether adding explicit context (chromatin, space, donor) fixes transport (no positive control seen in any note); how much of published perturbation-model gain survives a corrected harness; whether pretraining overlap inflates OOD results; what operational threshold makes a model a "world model".

**What the papers try to determine and how**
- Mostly: is a heavily pretrained model better than a cheap baseline (linear pipeline, HVG, Seurat, GAT), judged by held-out classification, integration or DE F1 on shared splits. Perspectives instead try to fix definitions and priorities; they run no experiments.

**What it means (my take, partly inference)**
- The strongest verified pattern is I1: strong simple baselines are routinely competitive zero-shot. The perspectives give vocabulary but set no baseline, so they cannot be falsified; the context argument is plausible but rests on an abstract. Read all "context fixes it" and "world model" claims as hypotheses until a positive control or rollout test exists (rows 19-21 in section 3).

---

## 3. Ranked falsifiable hypotheses and experiments

Ranked by (a) how much a result would change the Master's/PhD direction, (b) how cheap the test is, (c) whether a prerequisite is already built in `04-experiments/`. Phases follow [`../00-plan/roadmap.md`](../00-plan/roadmap.md). "Status" refers to existing write-ups.

> **MultiFlow caveat (applies to rows 1, 3, 4).** [multiflow](../02-paper-notes/multiflow.md) is abstract-only. It is the closest prior work: coupled RNA+ATAC flow matching in *unseen cellular contexts*, claiming better expression and accessibility prediction than modality-specific methods. The note itself says: *if MultiFlow already shows RNA+ATAC-conditioned < RNA-only on unseen contexts against linear baselines, H1 is pre-empted* and the thesis should pivot to mechanism (E4.2) or imputed ATAC. The note also points out that MultiFlow **predicts** ATAC as an output while the thesis uses ATAC as **input context**, so these may not be the same test. Rows flagged "possibly tested" below should be checked against the MultiFlow full text (and its ablations and baselines) *before* any compute is spent.

| Rank | ID / phase | Hypothesis (falsifiable) | Null / falsifier | Status and prerequisites | MultiFlow? |
|-----:|------------|--------------------------|------------------|--------------------------|------------|
| 1 | **E4.4** (P4) | A Systema-style corrected harness with training-mean, additive and ridge baselines shows published perturbation models' advantage shrinks (GEARS, CellFM, PertFormer, Tahoe-x1, RegFM, Scouter). | Advantage survives residualisation beyond CI. | Not run on real data. Harness pattern exists in [E4.5](../04-experiments/perturbation-and-causality/E4.5-scgen-unseen-cell-type/README.md) and [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md). Gating step for everything else (I1, I2). | No |
| 2 | **E4.1** (P4, thesis H1) | Same architecture with ATAC context (measured or imputed) beats RNA-only on unseen KOs and unseen contexts after correction, with equal tuning budget. Add controls: shuffled ATAC, cell-type one-hot, master-regulator activity from RNA (H-15C1), text/GenePT embeddings (scGenePT H1), doubling RNA data ([scfm-scaling-recipes](../02-paper-notes/scfm-scaling-recipes.md) control). | No difference beyond CI, or the gain vanishes against any control. | Run (E4.1, 2026-11-30): rejected on Perturb-Multiome with a ridge model; shuffled-ATAC and text-prior controls still to add. | **Possibly tested** (MultiFlow, CLM-X, PertFormer). Verify what ablations they report first. |
| 3 | **E4.2** (P4) | The ATAC gain concentrates on TF/chromatin-regulator knockouts and on genes with many cell-type-specific distal peaks; peak-linked regulatory paths predict lower error (VCR H1; attention-edges incremental-AUROC design). | Gain uniform across classes; no incremental AUROC over gene-level features. | Not run. The edge-increment design is in [attention-edges-no-value](../02-paper-notes/attention-edges-no-value.md). | Possibly (MultiFlow reports peak-gene structure preservation, not necessarily this); verify. |
| 2b | **E4.8** (P4) | Donor-average transport and a closed-form diagonal + rank-128 operator beat the perturbed mean and shuffled donors across four lines; prediction norm ranks accuracy. | Donor ≈ shuffled; operator adds < 0.03; norm uninformative. | **Run (2026-12-06): supported**, transport only; norm is largely an effect-size proxy. STRING unseen-perturbation and Eq. 11 zero-shot arms next ([I22](#i22-retrieval-of-measured-effects-plus-a-closed-form-operator-is-the-bar-the-line-specific-part-may-be-a-control-expression-rescaling-and-prediction-size-may-tell-you-when-to-trust-it)). | No |
| 4 | **E3.1b** (P3) | Motif/TF-activity features (chromVAR-style) rather than raw peaks, evaluated where RNA cannot see the state (stimulated vs resting, held-out cell types), show own-vs-shuffled gain. | Own = shuffled again. | Follows directly from [E3.1](../04-experiments/multiomics-chromatin/E3.1-atac-regulatory-info/README.md) (H rejected on raw peaks, 105 metacells). | No |
| 5 | **E3.3** (P3) | Baseline chromatin accessibility at a TF's motif sites predicts which cells respond to its knockout (per-cell effects, e.g. from CINEMA-OT matching), above a random matching. | Equal partial R². | Needs Perturb-multiome data and E3.2 if ATAC is imputed. | Possibly (MultiFlow uses coupled multiomic perturbation data; abstract-only). |
| 6 | **E3.2** (P3) | A cell-type-aware matching or contrastive model beats gene-activity kNN on FOSCTTM *within* cell types, and imputed ATAC retains regulatory signal (E3.1-style residual test). | No gain within types; imputed ATAC loses the TF-specific gain. | Not run. Candidate models: [atacformer](../02-paper-notes/atacformer.md) (CRAFT), [scclip](../02-paper-notes/scclip.md), [scarf](../02-paper-notes/scarf.md), [labeled-gw-ot-cross-modality-perturbation](../02-paper-notes/labeled-gw-ot-cross-modality-perturbation.md). | No |
| 7 | **E2.1 / E2.2** (P2) | Released scGPT/Geneformer/UCE embeddings do not beat scTOP + whitened PCA + LR on under-covered tissues with donor splits; fine-tuning gain appears only at <= 1k labels; noise (binomial thinning) hurts FMs faster than PCA. | FMs win by a CI-separated margin out of distribution. | Toy done ([E2.1](../04-experiments/foundation-models/E2.1-mini-scgpt-vs-pca/README.md): H rejected at toy scale, next E2.1b). Full-scale run not done. | No |
| 8 | **S1/S2** (P2, new) | Pretraining-data plateau is *later* for perturbation tasks than for annotation; downstream OOD metrics follow a power law while annotation does not. | Same plateau point. | Cheap version: mini model at 10k/100k/1M cells. Based on abstract-only notes. | No |
| 9 | **E1.1b / E1.2 / E1.3** (P1) | Conditional integration keeps donor-level disease programs on a real multi-study cohort; curated 1M-cell subset matches 10M heterogeneous set; donors are re-identifiable above chance. | Disease signal lost; more data wins; chance. | E1.1 toy done ([E1.1](../04-experiments/measurement-and-batch-effects/E1.1-integration-without-erasing-disease/README.md): supported on synthetic, inconclusive on Kang). | No |
| 10 | **E2.3b** (P2) | SAE features on scFM embeddings (with PCA/ICA and SAE-on-raw-expression baselines) align with pathways but not TF-target edges beyond co-expression. | FM-SAE recovers edges beyond co-expression SAE. | Warm-up [E2.3a](../04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/README.md) done on synthetic data (H1-H5 supported). | No | **Run as E2.3 (2026-11-30)**: H1 rejected (SAE on Geneformer no more pathway-enriched than SAE on expression, PCA or random after bias correction); H2 supported (no unit-based score beats co-expression). |
| 11 | **E0.2b** (P0) | An EM escaper model, or CRISPRi (Replogle) data, produces target-set enrichment where Cas9 KO did not. | Still no enrichment. | Follow-up to [E0.2](../04-experiments/perturbation-and-causality/E0.2-tf-knockout-targets/README.md) (0/10 TFs significant). | No |
| 12 | **E0.5** (P0) | A bilinear decoder with directed GRN-prior embeddings closes more of the error gap than co-expression embeddings (which closed about 3%). | Still about 3% and null AUROC. | Next step of [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md). | No |
| 13 | **E4.3** (P4) | A conditional flow/diffusion model beats a mean-shift baseline on E-distance and responder fraction for a dataset with known heterogeneity, while MSE on the mean is equal; copula population models are more robust at small n. | E-distance also equal. | Not run. Related E0.3 question (what E-distance rewards) unrun. | Possibly (MultiFlow is a flow model; but multiomic, not responder fraction). |
| 14 | **E4.5b** (P4) | Latent arithmetic still transfers when a whole lineage is held out; amplitude vs gene-set specificity decomposed. | Gain disappears when the nearest neighbour type is removed. | Next step of [E4.5](../04-experiments/perturbation-and-causality/E4.5-scgen-unseen-cell-type/README.md) (supported; caveat about neighbour borrowing). | No |
| 15 | **E5.1b / E5.2 / E5.3** (P5) | Niche features add information beyond cell type on real MERFISH/Xenium with held-out slides and spillover correction; first-ring neighbors of KO patches in Perturb-map are better predicted by a spatial model than isolated-cell model; direction-aware kernels beat distance-only attention; continual pretraining beats random init at equal compute. | Cell-type-mean or k-hop mean ties; no ring effect. | [E5.1](../04-experiments/spatial-and-tissue/E5.1-niche-context/README.md) toy supported (simulator contains the effect). E5.2/E5.3 not run. Perturb-map size is a feasibility risk ([perturb-map](../02-paper-notes/perturb-map.md)). | No |
| 16 | **E6.1 / E6.2** (P6) | After regressing predicted composition per spot, residual predicted expression has PCC < 0.1 (state not captured); patient-level ranking differs from spot-level ranking; donor-level split reduces PCC vs slide-level; an interpretable bottleneck loses < 0.02 AUROC vs end-to-end H&E. | Residual PCC substantial; same ranking; no leakage. | Toy [E6.2](../04-experiments/closed-loop-and-translation/E6.2-histology-to-expression/README.md) partially supported; real HEST-1k subset is the next step. | No |
| 17 | **E6.3** (P6) | Uncertainty-based acquisition reaches 50% of hits with >= 30% fewer perturbations than random in a retrospective simulation; a new-context acquisition rule beats a new-gene rule. | No difference. | Not run. From [virtual-cell-perspectives-2025](../02-paper-notes/virtual-cell-perspectives-2025.md) (placeholder). | No |
| 18 | **E6.4** (P6) | One-step endpoint predictors iterated k times compound error faster than latent rollouts; "world model" label adds no predictive content. | Equal compounding. | Not run. Needs time-resolved data; depends on notes that are abstract-only ([chreode](../02-paper-notes/chreode.md), [cellos](../02-paper-notes/cellos.md), [vcwm-three-gaps](../02-paper-notes/vcwm-three-gaps.md)). | No |
| 19 | **E2.4** (P2) | Adding explicit context (cell-type one-hot, donor, ATAC-derived or niche features) to a within-context-trained model improves held-out-context error over the same model without it, while a parameter-matched larger model does not ([virtual-cells-need-context](../02-paper-notes/virtual-cells-need-context.md) transportability claim). | Context features and extra parameters give the same cross-context error. | Not run; the source is abstract-only, so first check its splits. | No |
| 20 | **E2.5** (P2) | Under binomial count thinning, the linear rank-normalised pipeline of [simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md) degrades no faster than scGPT/Geneformer embeddings, and "missing context" ([fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md)) does not explain the gap: the FM gap is unchanged by adding a cell-type prior. | FM degrades faster and a context prior closes the gap. | Not run; merges with E2.1/E2.2. | No |
| 21 | **E6.5** (P6) | Applying the [vcwm-three-gaps](../02-paper-notes/vcwm-three-gaps.md) tests to one released model: (a) frozen embeddings predict future fate from a time-resolved split no better than a shuffled-time baseline; (b) k-fold iteration of an endpoint predictor leaves the data manifold (measured by distance to the nearest real cell) faster than a latent rollout; (c) a [vcworld](../02-paper-notes/vcworld.md)-style LLM reasoner keeps its DE F1 on drugs released after the LLM cutoff. | Embeddings predict fate, iteration stays on-manifold, or F1 collapses post-cutoff. | Not run; needs time-resolved data and a contamination-safe drug set. | No |

Quick, cheap checks worth slotting in early (no new data): contamination check on E2.1 (gains larger on datasets likely in pretraining), shared-encoder rule for any H&E comparison, report scGraph beside scIB, and a random-init and shuffled-graph control for every model-based claim.

---

## 4. Open questions and the re-fetch / verify-first list

### 4.1 Open questions

1. **Is the gain from ATAC regulatory, or a cell-state proxy?** (E3.1 toy says proxy at small scale; GET/EpiFoundation notes suggest design can matter.) Which ATAC representation (peaks, motifs, RNA-supervised) has the best chance?
2. **Does trans regulator activity inferred from RNA subsume ATAC?** (RegFM, H-15C1, VIPER-style.) This would change the thesis story from "epigenetic context" to "regulator-state context".
3. **Is there any OOD task where pretraining scale helps downstream?** Nobody in the notes shows an OOD power law.
4. **How much of any published perturbation model's gain survives residualisation?** Needs reruns, not note-reading.
5. **Is the unseen-cell-type setting real?** E4.5 flagged neighbour borrowing; most benchmarks in the notes are unseen cell type, not unseen perturbation.
6. **What does E-distance reward at small n?** Answered in E4.3 (E0.3): dominated by the mean in high dimension. E4.1 adds that per-pair relative E-distance is unstable and needs a median normaliser.
7. **Does explicit spatial structure help counterfactuals, or only compositions?** Needs spatial perturbation ground truth beyond Perturb-map's size.
8. **What is the measurable test for "closed loop" and "world model"?** Perspective notes give definitions without success criteria.
9. **How should unseen contexts be defined** (donor, tissue, chromatin state, niche) so that a position like "virtual cells need context" is testable per axis?
10. **Are virtual-TCGA style atlases safe as ground truth?** Errors propagate silently ([deepspot-m-and-storm](../02-paper-notes/deepspot-m-and-storm.md)).
11. **Does a non-linear model (MLP, GEARS-style, CellGemma) beat ridge-on-residual and the Tanimoto neighbour baseline on held-out-drug screens?** (E4.7 and E6.7 tested only linear models; the zero-shot CellGemma extension was not run.)
12. **What is the replicate noise ceiling on the Tahoe pseudobulk rows**, and how much of the oracle's 3x is noise-limited? Not measured.
13. **Does sentence length leak depth into cell-sentence LLM inputs**, and does the K = 300 to 1000 result hold on a held-out-dataset split? (E2.6 split by donor only.)

### 4.2 Verify first (key claims not backed by full text)

Ordered by how much a thesis decision depends on them.

**A. Placeholders (note text contains no paper content; do not cite as evidence)**

| Note | Problem | What to extract on re-fetch |
|------|---------|------------------------------|
| [harnessing-ai-to-build-virtual-cells](../02-paper-notes/harnessing-ai-to-build-virtual-cells.md) | Not retrieved; not even the abstract. | The 3 reading questions in its section 7: definition (task vs architecture), context as first-class input, proposed evaluation. |
| [virtual-cell-perspectives-2025](../02-paper-notes/virtual-cell-perspectives-2025.md) | Partial: piece 2 read via PMC (no experiments; closed-loop speed-up cited, not demonstrated); piece 1 not retrieved. | Whether closed-loop claims carry a measurable test (E6.3). |
| [fifteen-challenges-genai-cell-biology](../02-paper-notes/fifteen-challenges-genai-cell-biology.md) | Not retrieved. | Build the planned table: challenge -> E-ID -> falsifiable metric; find uncovered challenges. |
| [geneformer-v2](../02-paper-notes/geneformer-v2.md) | Full text read (Europe PMC); exact AUCs and any HVG baseline comparison are still missing, and the zero-shot critique is borrowed from the V1 benchmark. | Whether zero-shot gap to HVG+PCA is addressed; quantization claims. |

**B. Built from model memory or marked uncertain (verify method and numbers before use)**

[cpa](../02-paper-notes/cpa.md) (abstract-only; method from general knowledge), [gears](../02-paper-notes/gears.md), [scfoundation](../02-paper-notes/scfoundation.md), [uce](../02-paper-notes/uce.md), [scprint](../02-paper-notes/scprint.md), [scbert](../02-paper-notes/scbert.md) (cell count and independent re-evaluations marked uncertain), [geneformer](../02-paper-notes/geneformer.md) (status says read, but the critique leans on independent benchmarks not read; re-check the 447/478 gene-list claims and the T2 comparison).

**C. Position-defining abstract-only notes (the thesis argument leans on them)**

1. [multiflow](../02-paper-notes/multiflow.md): ablations, splits, baselines, whether ATAC is input or output. Highest priority (pre-emption risk for H1).
2. [virtual-cells-need-context](../02-paper-notes/virtual-cells-need-context.md): case-study model, splits and numbers (now read in full; remaining: Appendices C and D).
3. [scfm-pretraining-data-scaling](../02-paper-notes/scfm-pretraining-data-scaling.md), [scfm-scaling-recipes](../02-paper-notes/scfm-scaling-recipes.md), [x-cell](../02-paper-notes/x-cell.md): what is being scaled (data vs model vs compute) and which metric.
4. [fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md), [scfm-context-dependent-utility](../02-paper-notes/scfm-context-dependent-utility.md): protocol details and contamination overlap ([zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md) is now full text; only its contamination overlap with pretraining data remains to check).
5. [pertformer](../02-paper-notes/pertformer.md), [clm-x](../02-paper-notes/clm-x.md), [regfm](../02-paper-notes/regfm.md), [state-arc](../02-paper-notes/state-arc.md), [tahoe-x1](../02-paper-notes/tahoe-x1.md), [holocell](../02-paper-notes/holocell.md): whether the splits are unseen-perturbation or unseen-cell-type, and what baselines were used.
6. [epiagent](../02-paper-notes/epiagent.md), [chromfound](../02-paper-notes/chromfound.md) and [chrombert](../02-paper-notes/chrombert.md) (abstract plus project docs): ATAC-model scale and validation (note: chromfound is read in full but its enhancer-gene evidence covers 2 genes).
7. [vcbench-biollm](../02-paper-notes/vcbench-biollm.md): contamination findings and the name collision with the 2026 arXiv "VCBench" in-the-wild benchmark.
8. World-model set: [cell-world-models-perspectives](../02-paper-notes/cell-world-models-perspectives.md), [vcwm-three-gaps](../02-paper-notes/vcwm-three-gaps.md), [cellos](../02-paper-notes/cellos.md), [chreode](../02-paper-notes/chreode.md), [alphacell](../02-paper-notes/alphacell.md), [cellworld](../02-paper-notes/cellworld.md), [maxtoki](../02-paper-notes/maxtoki.md) (note: built from blog/press/README).
9. Spatial set: [novae](../02-paper-notes/novae.md), [scviva](../02-paper-notes/scviva.md), [nichecompass](../02-paper-notes/nichecompass.md), [spatialformer](../02-paper-notes/spatialformer.md), [omnicell](../02-paper-notes/omnicell.md), [scgpt-spatial](../02-paper-notes/scgpt-spatial.md), [terra](../02-paper-notes/terra.md), [cifm-generative-virtual-tissue](../02-paper-notes/cifm-generative-virtual-tissue.md), [tiny-recursive-spatial-omics](../02-paper-notes/tiny-recursive-spatial-omics.md).

**D. Roadmap-cited papers with no note yet** (the central negative-result literature the synthesis relies on indirectly): Ahlmann-Eltze et al. (linear baselines), Systema, PertEval-scFM, PerturBench, Kedzierska et al. zero-shot benchmark, "Deep learning-based perturbation models do outperform uninformative baselines on well-calibrated metrics". These are in the roadmap's Phase 4 readings; the notes in `02-paper-notes/` refer to them second-hand, so several insights (I1, I2, T3) currently rest on secondary citations.

### 4.3 Known internal inconsistencies to keep in mind

- [scgpt-bayesian-hpo-multiomics](../02-paper-notes/scgpt-bayesian-hpo-multiomics.md): the paper itself has inconsistent seeds/learning-rate/epochs; do not treat its tuning gains as a reference.
- [glyph](../02-paper-notes/glyph.md) and [virtual-tissues-virtues](../02-paper-notes/virtual-tissues-virtues.md) use different section numbering than the template (critical analysis in section 7 / data in section 6); mine them by heading, not by number. Glyph is a clinical-embedding paper; its relevance is the SAE-association method ([E2.3a](../04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/README.md)).
- Toy experiments are one dataset each (Kang, Dixit, synthetic). Use them to validate harness behaviour, not to settle questions.

---

## 5. Index of `01-foundations/`

Documents written for this synthesis (conceptual background by topic; some are written in parallel with this file):

| File | Scope |
|------|-------|
| [biology-of-the-cell.md](biology-of-the-cell.md) | Cell biology, gene regulation, chromatin and what each assay measures. |
| [single-cell-ml-foundations.md](single-cell-ml-foundations.md) | Single-cell data and ML basics: counts, normalisation, integration, foundation models, evaluation. |
| [perturbation-and-causality.md](perturbation-and-causality.md) | Perturbation screens, causal inference, baselines and evaluation pitfalls. |
| [multimodal-and-spatial.md](multimodal-and-spatial.md) | Multi-omics, chromatin context, spatial transcriptomics and tissue-level modelling. |
| [virtual-cell-challenge-2026.md](virtual-cell-challenge-2026.md) | Top-3 winners of the Virtual Cell Challenge 2026: architecture, data learnings, biological insights (feeds I16-I18). |

Pre-existing files:

| File | Scope |
|------|-------|
| [virtual-cell-foundation.md](virtual-cell-foundation.md) | What made an AI virtual cell possible (measuring, perturbing, modelling). |
| [multi-omics-integration.md](multi-omics-integration.md) | Notes on integrating multi-omics and microarray data for ML in genetics. |
| [computational-oncology.md](computational-oncology.md) | Essential oncology biology and computational methods. |
| [protein-localization-latent-representation.md](protein-localization-latent-representation.md) | Latent representations of protein localisation. |

Related material outside this folder: [`../00-plan/roadmap.md`](../00-plan/roadmap.md), [`../00-plan/proposals/research-proposal.md`](../00-plan/proposals/research-proposal.md), [`../00-plan/study-guide.md`](../00-plan/study-guide.md), [`../02-paper-notes/`](../02-paper-notes/), [`../04-experiments/`](../04-experiments/), [`../research-log.md`](../research-log.md).

## Data, not architecture, as the bottleneck (from the "data problem" note)

(note) [ml-life-sciences-data-problem](../02-paper-notes/ml-life-sciences-data-problem.md): AlphaFold succeeded on curated public structures; biology lacks an equivalent for cells, and pharma data is trapped in manual workflows. **Why it matters for the virtual cell**: the highest-leverage work is curated, standardized, raw, perturbational data. Open question: what *kind* of curation (uniformity vs diversity) helps; E1.2 found diversity beat uniformity across chemistries.

## Open: which generalization axis breaks first? (from the generalizable-perturbation-benchmark note, provisional)

(note, unverified) [generalizable-perturbation-benchmark](../02-paper-notes/generalizable-perturbation-benchmark.md): the source article was not accessible; related benchmarks (13–27 methods, 25–29 datasets) test unseen perturbation, combination and cross-cell-type transfer. Open question: does performance fall faster along the perturbation axis or the cell-type axis? Falsifiable: method rankings differ by axis. Revisit when the full text is available.

## Open: why do positive and negative FM papers disagree? (from the FM-improve note)

(note, abstract-fragment) [foundation-models-improve-perturbation](../02-paper-notes/foundation-models-improve-perturbation.md): combining several FMs improved genetic and chemical perturbation prediction toward a performance limit, in contrast to [linear-baseline results](../02-paper-notes/deep-learning-vs-linear-baselines.md). Candidate explanations to test: metric calibration, baseline strength (perturbation-pretrained linear), data size, and FM ensembling. Falsifiable: the positive result vanishes against a perturbation-pretrained linear baseline.

## Open: do "spatial" models use space? (from the spatial-FM evaluation note, placeholder)

(note, unread) [spatial-fm-multiscale-evaluation](../02-paper-notes/spatial-fm-multiscale-evaluation.md): the source was inaccessible. The control is cheap regardless: permute spatial coordinates within a tissue and compare. Falsifiable: a spatial model's score is unchanged under permutation, meaning it ignores space.

## Scale vs grounding (from the native-biology-LMs note)

(note, partial abstract) [survey-native-biological-language-models](../02-paper-notes/survey-native-biological-language-models.md): argues scaling alone will not teach AI biology; ground models in canonical biological processes and world models. **Why it matters for the virtual cell**: consistent with the data on scaling returns. Falsifiable: perturbation prediction scaling with pretraining data is flat past a threshold.

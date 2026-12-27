# IterPert: active learning on a budget for Perturb-seq screens

> Huang, Lopez, Hutter, Kudo, Rios & Regev. *Sequential Optimal Experimental Design of Perturbation Screens Guided by Multi-modal Priors*. bioRxiv (v1, Dec 2023). DOI: 10.1101/2023.12.12.571389 · Code: [Genentech/iterative-perturb-seq](https://github.com/Genentech/iterative-perturb-seq)
>
> PDF not downloaded into `../papers/`.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: read (bioRxiv full text through a summarising fetch, all but the last ~4k characters; numbers as relayed, repo not opened)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: IterPert picks which perturbations to run next in a Perturb-seq screen, using the kernel of a trained GEARS model fused with kernels from six prior-knowledge sources, with greedy distance-maximising batch selection **(paper)**.
- **Why it matters for the virtual cell**: it is the experiment-selection half of a closed loop; the model decides what data to collect, which matters when each round is slow and costly.
- **Main claim**: comparable accuracy with about a third of the perturbations of the next best method; stated as more than 5-fold speed-up vs uniform sampling over five rounds by the end of round one, and more than 3-fold by linear extrapolation **(paper)**.

## 2. Problem it solves

Perturb-seq cannot cover the combinatorial space, rounds take weeks, so few labelled perturbations and few rounds are available; standard active learning assumes many cheap rounds **(paper)**.

## 3. Method

- Base predictor: GEARS; its kernel provides model-based similarity **(paper)**.
- Six prior kernels: extra Perturb-seq data (RPE1), optical pooled screen morphology, scRNA-seq co-expression atlas, ESM-2 protein embeddings, node2vec PPI embeddings, BioGPT literature embeddings **(paper)**.
- Fusion: min-max normalisation plus mean, found best by the authors; batch selection by greedy distance maximisation **(paper)**.

## 4. Data

K562 CRISPRi Perturb-seq, 2,058 essential-gene perturbations; random 205-perturbation hold-out; 100 initial perturbations, 5 rounds of 100. Extension to the genome-scale K562 screen (9,748 perturbations, batch 300, 3 rounds). Simulated batch effects over 48 lanes **(paper)**. Both datasets are in the public Replogle 2022 release (see [replogle-2022-genome-scale-perturb-seq](replogle-2022-genome-scale-perturb-seq.md)).

## 5. Evaluation and results

- Metrics: GEARS focal loss on hold-out, MSE on top-20 DE genes, Pearson of predicted vs true change **(paper)**.
- Baselines: eight active-learning strategies from Holzmuller et al. plus random; TypiClust best baseline; 10 runs (5 for prior ablation) **(paper)**.
- Genome-scale: consistent gains over random and TypiClust, especially in round 1 **(paper)**.
- Ablations: all priors together beat any single one; RPE1 Perturb-seq best single prior; removing the model kernel hurts **(paper)**.
- Baselines are active-learning ones; there is no mean/additive predictor as the underlying model, so gains are relative to GEARS-with-random-data **(my take)**.

## 6. Critical analysis

- Limitations (paper): in silico only, simulated batch effects may understate real ones; single-gene perturbations only; no chemical or optical readouts; mean fusion not context-specific; only GEARS tested; genome-scale run excluded the RPE1 prior (no second genome-scale line).
- Weaknesses I see (my take): (a) the hold-out is random genes from the same screen, so it may favour selecting diverse perturbations that cover dominant response modes, which a simple mean predictor also captures; (b) if a mean-of-training-deltas predictor is close to GEARS on this data, the selection speed-up measures how fast GEARS escapes a weak baseline, not how well biology is learned (see [simple-models-beat-scfms](simple-models-beat-scfms.md)); (c) RPE1 being the best prior means the strongest signal is another Perturb-seq screen, which is unavailable for new cell types; (d) the headline fold-speed-ups depend on a linear extrapolation.
- What would change my mind: the same selection beating random when the predictor is an additive/mean baseline and the metric is delta-based on held-out DE genes; a real second wet-lab round confirming the gain.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: it is the cheapest form of the closed-loop idea (model chooses experiments), and a direct test of whether priors from other modalities carry information about perturbation similarity.
- Hypotheses worth testing:
  1. On the public K562 essential screen, random selection with a mean-delta predictor vs IterPert-style selection with GEARS: falsified if mean-delta plus random sampling after 500 perturbations reaches within 5% of GEARS-IterPert MSE on top-20 DE genes.
  2. Prior ablation with free priors only (ESM-2, node2vec/STRING, co-expression): falsified if the fused free priors do not beat random selection by at least 20% in round-1 MSE.
  3. Does diversity alone suffice? Compare IterPert vs k-means on perturbation-effect-embedding (no model kernel) at equal budget. Falsified if k-means is within noise of IterPert.
  4. Transfer of selection: choose perturbations using K562 priors, then evaluate on RPE1 held-out genes; falsified if selection gain disappears.

## 8. Related work

- Closed-loop framing: [pertadapt-closing-the-loop](pertadapt-closing-the-loop.md), [vcworld](vcworld.md).
- Other active-learning notes: [active-learning-drugreflector](active-learning-drugreflector.md), [many-needles-active-hit-discovery](many-needles-active-hit-discovery.md).
- Base model: [gears](gears.md); baseline-strength caution: [simple-models-beat-scfms](simple-models-beat-scfms.md), [perteval-scfm](perteval-scfm.md).

## Resources

- bioRxiv: https://www.biorxiv.org/content/10.1101/2023.12.12.571389v1
- Code: https://github.com/Genentech/iterative-perturb-seq

## Tested in E6.5

[E6.5](../04-experiments/closed-loop-and-translation/E6.5-active-perturbation-selection/README.md): with a cross-cell-line prior kernel, variance selection needs 200 labels vs 550 for random (shuffled prior: 500); k-center matches it, so coverage drives the saving.

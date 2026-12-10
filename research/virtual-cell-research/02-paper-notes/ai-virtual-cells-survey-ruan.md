# A Survey of AI Virtual Cells: from state representation to perturbation prediction to intervention design

> Ruan J, He C, Yang Y, Luo J, Quan R\*. *A Survey of AI Virtual Cells: Representation Learning, Perturbation Prediction, and Intervention Design*. Preprints.org, posted 2026-11-09, v1, **not peer-reviewed**, CC BY 4.0. DOI: [10.20944/preprints202611.0779.v1](https://doi.org/10.20944/preprints202611.0779.v1) · [PDF](../papers/ai-virtual-cells-survey-ruan.pdf) · Code: a curated GitHub resource list (link in the paper; not inspected).
>
> **Title note**: the research table lists this as "...State Representation, Perturbation-Response Prediction, and Intervention Design". The PDF's own title is the one above. Same three-stage structure, different wording.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: read, partial. Text extracted from the saved 37-page PDF. Read verbatim: abstract, start of the introduction, Table 1 to 4 captions, Sections 6.5 to 7.3 (design, evaluation), Section 9 (generalization, closed loop) and the conclusion. **Not read in detail**: Sections 2 to 6.4 (model-family descriptions), the rest of Section 7, Section 8, the tables' cell contents and the reference list beyond spot checks.
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a survey that links three tasks into one chain: (A) state representation learning, (B) perturbation-response prediction, (C) intervention discovery and design, with tables of datasets (Tables 2 and 3) and methods by architecture (Table 4). **(paper)**
- **Why it matters for the virtual cell**: its evaluation section is a compact checklist of holdout types, baselines and information-matching that can be reused when designing experiments. **(my take)**
- **Main claim**: the chain works when representations keep response-relevant variation and predictions stay useful for the candidates explored during selection; evaluation must test both response recovery and the outcomes of selected interventions. **(paper)**

## Research summary

- **Context (already known)**: screening is costly and covers few interventions and contexts. **(paper)**
- **Gap (not known)**: how state learning, response learning and intervention selection fit together and how to evaluate the whole chain. **(paper)**
- **Approach**: a literature survey with a task taxonomy, dataset and method tables, an evaluation framework, and discussion of multimodal, temporal, spatial extensions, generalization and closed-loop labs. No new experiments. **(paper)**
- **Results**: qualitative synthesis only. No new numbers of the authors' own. **(paper)**
- **Implications**: it names open questions (coverage vs size, adaptation labels, selection policies under a common budget) but tests none of them. **(my take)**

## 2. Problem it solves

Fragmented literatures on representation models, response predictors and design methods use different inputs, holdouts and scores, so results are hard to compare. **(paper)**

## 3. Method

Taxonomy by task (Table 1: inputs, outputs, learning objective) and by model family (Table 4, Figure 2: statistical, transformer, GNN, diffusion, latent, agent). **(paper)**

## 4. Data

Table 2 lists perturbation datasets (for example Norman combinations 2019, about 0.11M cells; sci-Plex 2020, about 0.65M cells) and Table 3 lists atlases and model corpora (for example scBaseCount 2026, over 502M profiles). Figure 3 plots reported scale. Sizes come from the cited sources, not from the authors' measurement. **(paper)**

## 5. Evaluation and results

Not an empirical paper. Its evaluation framework (Section 7) **(paper)**:
- **Holdouts**: cell, intervention, combination, target-family, chemical-scaffold, dose, time, and cell-type/donor/tissue/animal splits. Preprocessing, retrieval support and model selection should follow the independent experimental unit (donor or tissue).
- **Information matching**: baseline forecasts, treated-modality completion and in-context queries use different response evidence, so comparators must receive the same observed layers and support examples.
- **Baselines**: no-change, training-mean, context-matched mean, linear, additive and nearest-response baselines; for graph or multimodal models, remove or shuffle the added structure.
- **Metric caveat**: it cites Systema (shared shifts inflate control-referenced correlation) and shared control noise inflating effect correlations.

The generalization discussion (Section 9) cites others' results: Kedzierska et al. (zero-shot Geneformer and scGPT can underperform simpler alternatives on some tasks), DenAdel et al. (performance plateaued with a fraction of the cells), a primary CD4+ T-cell Perturb-seq study (only partially shared effects with K562 and Jurkat), and the 2026 Virtual Cell Challenge design (six cell-line contexts, responses withheld). **(paper, cited second-hand; not checked against the originals)**

**The table's "compares out-of-distribution generalization" is not supported as a quantitative comparison.** The survey discusses OOD design and cites others' findings; it reports no cross-model OOD table that I found in the sections I read. **(my take)**

## 6. Critical analysis

- **Limitations (paper)**: the extracted text has no explicit limitations section (the only "limitations" hit is a reference title, Kedzierska et al., Genome Biology 2025, a different paper from the ICML 2025 PertEval-scFM entry).
- **Weaknesses I see (my take)**: non-peer-reviewed; breadth over depth; no independent re-measurement; claims about other papers rest on the authors' reading. Because it was posted in Nov 2026, it may describe preprints whose numbers have not been checked.
- **What would change my mind**: a table of the same models scored under one harness across the holdout types it lists, with seeds and baselines.

## 7. Relevance to my research

- It confirms the evaluation structure already used in [E4.4 to E4.9](../04-experiments/README.md): mean and linear baselines, effect-referenced metrics, independent experimental units. It adds one explicit item: **information matching** (a completion model needs a comparator that sees the same observed layer). **(my take)**
- Hypotheses worth testing: none new. The coverage-vs-size question it poses is already **H-CTX1** in [virtual-cells-need-context](virtual-cells-need-context.md).

## 8. Related work

[virtual-cells-need-context](virtual-cells-need-context.md), [systema](systema.md), [perteval-scfm](perteval-scfm.md), [state-arc](state-arc.md), [virtual-cells-predict-explain-discover](virtual-cells-predict-explain-discover.md).

## Resources

- [Preprints.org DOI](https://doi.org/10.20944/preprints202611.0779.v1) · [local PDF](../papers/ai-virtual-cells-survey-ruan.pdf)

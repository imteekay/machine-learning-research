# Cell perspectives: world models for biomedicine, and a world model of the virtual cell

> *World models for biomedicine*. Cell 189(19):5845 (2026), doi 10.1016/j.cell.2026.08.032 · *A world model of the virtual cell*. Xing EP, Song L. Cell 189(19):5831-5844 (2026), doi 10.1016/j.cell.2026.08.042, PMID 42753692 (Review; not open access, no PMCID) / ICML 2026 listing. Code: n/a

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract only; Cell pages returned 403, so neither full text was read). Xing and Song: citation and abstract checked against the Europe PMC record on 2026-12-10. World models for biomedicine: secondary summaries only.
- **Read on**: 2026-11-25; Xing and Song record re-checked 2026-12-10

## 1. TL;DR

- **What**: two position pieces. The first argues biomedical AI should move beyond classification and single-step prediction to models that represent states, accept interventions and simulate future states (secondary summary). The second defines a virtual cell world model as a generative system that simulates cell outcomes under interventions, contrasting it with task-specific expression predictors (ICML abstract).
- **Why it matters for the virtual cell**: it is the field's vocabulary for the "next step" the PhD targets.
- **Main claim**: abstract-only; no results (perspectives).

## Research summary

- **Context (already known)**: Biomedical AI mostly does classification and single-step prediction, and "world model" and "virtual cell" are used loosely. (paper, secondary summary)
- **Gap (not known)**: What a world model of a cell or of biomedicine should be, and how it differs from task-specific predictors. (paper, secondary summary)
- **Hypothesis / what they try to determine**: That models should represent states, accept interventions and simulate future states. (paper, abstract-only)
- **Approach (how they investigated)**: Position pieces: they propose definitions, with no experiments. (paper, abstract-only)
- **Results (what they found)**: No results; full text not available (Cell pages returned 403). (paper)
- **Implications (what it means)**: The definitions give vocabulary for the PhD target but are not testable without a benchmark. **(my take)**

## 2. Problem it solves

Fragmented use of "world model" and "virtual cell" **(paper, secondary)**.

## 3. Method

Perspectives; the second paper proposes an operational definition built on world-model architecture **(paper, abstract-only)**. Per the Europe PMC abstract, Xing and Song define a virtual cell world model (VCWM) as a model of a persistent cellular state that evolves under genetic, chemical and environmental interventions, in contrast to predictive foundation models built for specific endpoints, and they outline an architecture, a data framework, a training strategy and evaluation principles, with existing biological foundation models as possible building blocks **(paper, abstract-only; the details of each are not verified)**.

## 4. Data

None.

## 5. Evaluation and results

None retrieved. Not empirical.

## 6. Critical analysis

- Limitations (paper): not retrieved.
- Weaknesses I see (my take): definitions without benchmarks can be unfalsifiable; read together with the three-gaps paper for testable criteria.
- What would change my mind: a quantitative benchmark showing models meeting the definition outperform predictors on held-out interventions.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): framing and citations for the tissue world model.
- Hypotheses worth testing:
  - **H-a (E6.4)**: models satisfying the "simulate under intervention" definition show lower multi-step error than one-step predictors; else the definition adds no predictive content.

## 8. Related work

[vcwm-three-gaps](vcwm-three-gaps.md), Towards World Models in Biomedical Research (arXiv 2606.05925).

## Resources

- [Cell, World models for biomedicine](https://www.cell.com/cell/fulltext/S0092-8674(26)01005-6) · [Cell, A world model of the virtual cell](https://www.cell.com/cell/fulltext/S0092-8674(26)01015-9) · [ICML listing](https://icml.cc/virtual/2026/80215)

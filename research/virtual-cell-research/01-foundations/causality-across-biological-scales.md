# Causality Across Biological Scales: Foundations

Intuition-first note on multi-level causation in biology: the claim that no single level (gene, protein, network, cell, tissue, organ) is the "real" place where causes live, and that causation runs both up and down the hierarchy. It does not repeat the single-level causal toolkit (potential outcomes, confounding, identifiability, modularity) in [perturbation-and-causality.md](./perturbation-and-causality.md), or the cell-biology primer in [biology-of-the-cell.md](./biology-of-the-cell.md). Each concept has plain intuition, why it matters for the virtual cell, and sources.

Conventions: the material comes from two opinion posts by Chris Hayduk ([post 1, 2026-11-26](https://x.com/ChrisHayduk/status/2125768664741769405), [post 2, 2026-12-02](https://x.com/ChrisHayduk/status/2127965196962451719)), which cite Denis Noble. I read the posts only; I have not read Noble's papers, nor the OpenAI protein-design preprint that post 1 quotes. Claims are tagged **(post)** for what the posts assert, **(textbook)** for standard physiology I am confident of, **(my take)** for my inference, and **(uncertain)** where I would check a primary source before quoting. The posts give no data, so nothing here is empirical evidence. Roadmap context: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation), [Causal Inference track](../00-plan/roadmap.md#causal-inference-for-perturbations).

## Table of Contents

- [Causality Across Biological Scales: Foundations](#causality-across-biological-scales-foundations)
  - [Table of Contents](#table-of-contents)
  - [1. Levels of organization](#1-levels-of-organization)
  - [2. No privileged level of causality](#2-no-privileged-level-of-causality)
  - [3. Upward and downward causation: the cardiac loop](#3-upward-and-downward-causation-the-cardiac-loop)
  - [4. Feedback, emergence and the potential-outcomes framing](#4-feedback-emergence-and-the-potential-outcomes-framing)
  - [5. Where bottom-up perturbation models can fail](#5-where-bottom-up-perturbation-models-can-fail)
  - [6. Implications for virtual-cell design](#6-implications-for-virtual-cell-design)
  - [7. Open questions and caveats](#7-open-questions-and-caveats)
  - [8. Falsifiable experiments tied to the roadmap](#8-falsifiable-experiments-tied-to-the-roadmap)

---

## 1. Levels of organization

**Intuition.** Biology is described at nested levels: molecules (proteins, RNA), molecular networks, organelles, cells, tissues, organs, organism. Each level has its own variables and its own regularities (a voltage, a cell state, a tissue gradient). Higher levels are built from lower ones, but are described with variables that do not exist below (a rhythm is not a property of one protein). **(textbook)**

**Why it matters for the virtual cell.** A "virtual cell" picks one level (usually the transcriptome of a cell) as its state. Everything above (tissue context, niche, organ physiology) and below (protein conformation, ion concentrations, metabolite fluxes) is either ignored or compressed into that state. Knowing the level you chose tells you which causes you can and cannot represent.

Sources: [biology-of-the-cell.md](./biology-of-the-cell.md), post 2.

---

## 2. No privileged level of causality

**Intuition.** The claim attributed to Noble **(post, secondhand; uncertain)**: there is no level at which causes "really" live. The gene-centric view says causes flow from DNA up to phenotype. The multi-level view says a cause at any level can be the explanation of an event at another, and which level is the useful one depends on the question. (My understanding is that Noble calls this the principle of biological relativity, but I have not verified that wording against his papers.)

**Why it matters for the virtual cell.** Perturbation benchmarks treat the gene knockout as the cause and the expression change as the effect. That is one valid cut. If the cause of an expression change is a tissue-level signal, a mechanical load or a membrane voltage, a gene-indexed model will attribute it to whichever gene happens to correlate with it.

Sources: post 2.

---

## 3. Upward and downward causation: the cardiac loop

**Intuition.** The posts' example, which matches standard cardiac electrophysiology **(textbook)**:

- **Upward (molecular → cellular):** ion channel proteins let ions cross the membrane, which sets the membrane voltage.
- **Downward (cellular → molecular):** the membrane voltage determines whether voltage-gated channels open or close, which changes the ion flow, which changes the voltage again.
- **Emergence:** the heart's rhythm is a property of this closed loop across levels. Neither the channel alone nor the voltage alone "causes" it.

A useful way to see it: ask "what caused this channel to open?" The proximate answer is the cell-level voltage (downward). Ask "what caused the voltage?" The answer is the channels (upward). Both are true, and the rhythm exists only in the loop.

**Why it matters for the virtual cell.** The same structure shows up in cells without electrical excitability: a transcription factor changes gene expression, which changes cell state, which changes TF activity through signalling and chromatin (a regulatory loop), and tissue context (niche, neighbours, mechanics) feeds back on the cell. **(my take)** A model that predicts a knockout's effect from the gene's identity alone sees only the upward arrow.

Sources: post 2.

---

## 4. Feedback, emergence and the potential-outcomes framing

**Intuition.** The potential-outcomes framing in [perturbation-and-causality.md](./perturbation-and-causality.md) section 11 asks: what would this unit's outcome be under intervention X versus not-X? That works when the outcome is a defined variable and the intervention is a clean assignment. With feedback loops across levels:

- The "outcome" can be a dynamical property (a rhythm, an attractor) rather than a value, so it is not a single readout at a single time.
- An intervention at one level changes the loop's dynamics, so the effect depends on timing and on the state of the other levels.
- Structural causal models need cycles or time-unrolling to represent a loop. **(my take)** Time-unrolling is the standard fix, but it requires time-resolved data that snapshot scRNA-seq lacks (a cell is destroyed by measurement).

**Why it matters for the virtual cell.** The identifiability statements in the existing note assume modularity (a knockout changes one mechanism and leaves others alone). Strong cross-level feedback is the case where that assumption is most likely to fail. **(my take)**

Sources: post 2; [perturbation-and-causality.md](./perturbation-and-causality.md) section 11 and its appended modularity and checklist sections.

---

## 5. Where bottom-up perturbation models can fail

**Intuition.** Three failure modes that follow from sections 3 and 4 **(my take, hypotheses not findings)**:

1. **Context-dependent effects.** The same knockout has different effects in different tissue or niche contexts because the downward signal differs. A model trained in one context learns the wrong average.
2. **Compensation.** Downward feedback can cancel the upstream change (homeostasis), so the measured response at the cell level is small even when the molecular change is large, or the reverse.
3. **Tissue-level causes mistaken for cell-level ones.** A cell's state shift caused by its neighbours looks like a cell-intrinsic effect if the neighbours are not measured.

**Why it matters for the virtual cell.** These predict where a model should look good in-distribution and fail out of distribution: new contexts, new tissues, long horizons. They are testable (section 8).

Sources: related existing evidence in the repo: context conditioning in [E4.1](../04-experiments/perturbation-and-causality/E4.1-context-conditioned-perturbation/README.md), bystander effects in [E5.2](../04-experiments/spatial-and-tissue/E5.2-bystander-effects/README.md), multi-step rollouts in [E6.4](../04-experiments/closed-loop-and-translation/E6.4-multistep-rollouts/README.md).

---

## 6. Implications for virtual-cell design

**Intuition.** What the multi-level view suggests, and what the posts argue **(post)** that an LLM-style biology model would need: represent data at several scales natively, represent relations between scales, and reason in both directions. In practice for this project **(my take)**:

- **State at more than one level.** Cell state plus a tissue/niche context vector (see [multimodal-and-spatial.md](./multimodal-and-spatial.md)), and where available a molecular layer (protein, ATAC; see [multi-omics-integration.md](./multi-omics-integration.md)).
- **Cross-scale evaluation.** Score predictions at more than one level (gene-level response, cell-state shift, tissue-level composition), because a model can be right at one and wrong at another.
- **Dynamics.** Prefer time-resolved data and rollouts where possible; snapshot-only training cannot distinguish a loop from a one-way chain.
- **Caution on LLMs as "models of all biology."** The post-1 claim is a prediction, not a result. The related repo evidence ([E4.4](../04-experiments/perturbation-and-causality/E4.4-target-or-shortcut/README.md), mean baselines beating models) suggests the bar is empirical, not conceptual.

**Why it matters for the virtual cell.** It converts a philosophical claim into design requirements that can be tested and rejected.

Sources: posts 1 and 2; cross-links above.

---

## 7. Open questions and caveats

- The posts are opinion with one textbook example. I have not verified the Noble attribution or read the primary papers.
- I did not read the OpenAI protein-design preprint quoted by post 1, so its results are not used here.
- Is downward causation a real physical distinction or a useful description? Philosophers disagree. **(uncertain)** This note takes the pragmatic stance: if modelling a level's feedback improves prediction, it matters.
- How much of cell-level transcriptomic variation in current benchmarks is tissue-driven is not known to me.

---

## 8. Falsifiable experiments tied to the roadmap

These are proposals, not yet in [roadmap.md](../00-plan/roadmap.md) and with no folders under `04-experiments/`. IDs follow the roadmap scheme and are unused as of 2026-12-02. Per the README convention, write hypothesis, null and success criterion before running. Untested domains (spatial/tissue, time-resolved) come first.

| ID | Concept (section) | Falsifiable claim | What would refute it |
|---|---|---|---|
| E5.5 | Tissue-level causes (5) | on a public spatial dataset with many tissue regions (e.g. a Xenium or MERFISH atlas), adding neighbourhood composition to a cell-intrinsic expression model improves held-out-region prediction of a cell's state beyond a shuffled-neighbour control | no gain over the shuffled-neighbour control; the apparent niche effect is cell-type composition only |
| E6.8 | Dynamics and loops (3, 4) | on time-resolved data (e.g. a differentiation or reprogramming time course), a model with the state at t-1 and t plus a regulator-feedback term predicts t+1 better than a one-way (regulator → target) model | equal error once matched on parameters; no feedback term helps |
| E4.8 | Context-dependent effects (5) | for the same knockouts measured in two or more cell lines in a large Perturb-seq resource, the effect correlation between lines is lower than within-line replicate correlation by more than noise, and a context-conditioned model beats the pooled mean on the disagreeing subset | cross-line correlation matches replicate correlation (no context dependence), or conditioning does not help |
| E2.7 | Compensation (5) | genes with strong homeostatic feedback (annotated negative autoregulators) show smaller cell-level responses to their own knockdown than matched non-feedback genes at equal knockdown efficiency | equal response sizes after matching knockdown efficiency |
| E0.6 | Cross-scale scoring (6) | model rankings on gene-level metrics differ from rankings on a cell-state or pathway-level metric for at least some baseline/model pairs, using existing results from [E4.3](../04-experiments/perturbation-and-causality/E4.3-distributional-drug-response/README.md) and [E4.4](../04-experiments/perturbation-and-causality/E4.4-target-or-shortcut/README.md) | identical rankings across scales (cheap check, no new training) |

Pick order: E0.6 is a cheap reanalysis; E5.5 and E6.8 cover the least-tested domains; E4.8 and E2.7 reuse data already in [03-data/datasets.md](../03-data/datasets.md) where possible (check availability before committing).

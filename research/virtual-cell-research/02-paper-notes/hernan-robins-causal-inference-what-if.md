# Hernán & Robins, Causal Inference: What If: potential outcomes, confounding and target trials

> Hernán M. A., Robins J. M. *Causal Inference: What If*. Chapman & Hall/CRC (2020). Free PDF and code: https://miguelhernan.org/whatifbook

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. Written from background knowledge of the book's structure; not re-read line by line.

- **Roadmap phase(s)**: [Phase 0](../00-plan/roadmap.md#phase-0-foundations), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: observational data are used to answer "what if" treatment questions. **(paper)**
- **Gap**: a precise definition of the causal question and of when observational data can answer it. **(paper)**
- **Approach**: potential outcomes, exchangeability, positivity, consistency; g-methods (IP weighting, standardization, g-estimation); target trial emulation. **(paper)**
- **Results**: identification conditions and estimators. **(paper)**
- **Implications**: gives the clinical-validation vocabulary for Phase 6 and the counterfactual framing for Phase 4. **(my take)**

## 1. TL;DR

- **What**: a textbook in three parts: causal inference without models, with models, and for time-varying treatments.
- **Why it matters for the virtual cell**: a perturbation prediction *is* a counterfactual Y(do(X)). The book states when such a quantity is identifiable from data, and its target-trial idea is the right template for an in-silico trial.
- **Main claim**: a causal estimate is only as good as the exchangeability, positivity and consistency assumptions you can defend. **(paper)**

## 2. Problem it solves

Prevents confusing association with causation in treatment-effect estimates.

## 3. Method (ideas to carry over)

- **Exchangeability / confounding**: treated and untreated would have the same outcome distribution if swapped. In cells: batch, cell cycle and guide efficiency break it. **(my take)**
- **Positivity**: every covariate stratum needs both treated and control units. In cells: an unseen perturbation in an unseen cell type violates it, which is exactly the OOD problem. **(my take)**
- **Consistency / well-defined intervention**: "knockout" must mean one thing. CRISPRi knockdown efficiency varies per guide, so "the treatment" is a distribution. **(my take)**
- **Target trial emulation**: specify the randomized trial you wish you had (eligibility, strategies, time zero, outcome) and emulate it. **(paper)**
- **Time-varying confounding and g-methods**: needed once perturbation is followed over time (Phase 6 rollouts). **(paper)**

## 4. Data

None; the book uses NHEFS and simulated examples.

## 5. Evaluation and results

Not applicable.

## 6. Critical analysis

- Limitations (paper): epidemiology focus, low-dimensional treatments, no high-dimensional outcomes. **(paper)**
- Weaknesses I see: nothing on high-dimensional outcome distributions (a cell state is a vector), so counterfactual *distribution* evaluation must come from elsewhere (E-distance, see [E0.3](../00-plan/roadmap.md#experiments--hypotheses)). **(my take)**
- What would change my mind: a perturbation benchmark whose conclusions do not depend on positivity (same results with and without overlap).

## 7. Relevance to my research

- Hypotheses worth testing: *prediction error on unseen perturbations grows with the distance of the perturbation to the nearest training perturbation (a positivity proxy)*; testable on the [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md) harness.
- Phase 6: write each in-silico trial as a target-trial protocol before running it.

## 8. Related work

[Elements of Causal Inference](./peters-janzing-scholkopf-elements-of-causal-inference.md) (SCM view), [perturbation-and-causality](../01-foundations/perturbation-and-causality.md).

## Resources

- https://miguelhernan.org/whatifbook

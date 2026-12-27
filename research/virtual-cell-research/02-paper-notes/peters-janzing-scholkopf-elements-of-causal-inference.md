# Peters, Janzing & Schölkopf, Elements of Causal Inference: SCMs, interventions, identifiability

> Peters J., Janzing D., Schölkopf B. *Elements of Causal Inference: Foundations and Learning Algorithms*. MIT Press (2017), open access: https://mitpress.mit.edu/9780262037310

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. Written from background knowledge of the book's structure; not re-read line by line.

- **Roadmap phase(s)**: [Phase 0](../00-plan/roadmap.md#phase-0-foundations), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: ML learns P(Y|X); decisions need P(Y|do(X)). **(paper)**
- **Gap**: a formal bridge between observational distributions, interventions and learning. **(paper)**
- **Approach**: structural causal models (SCMs), independent causal mechanisms, interventions, identifiability, causal discovery, and distribution shift. **(paper)**
- **Results**: under which assumptions causal structure and intervention effects can be recovered. **(paper)**
- **Implications**: the theory behind "causal representation learning" and behind why atlas-only models fail on interventions. **(my take)**

## 1. TL;DR

- **What**: SCMs as the language of causality, with the principle of independent causal mechanisms (each mechanism can change without changing the others).
- **Why it matters for the virtual cell**: a knockout changes one mechanism (one gene's structural equation); a model that respects modularity should extrapolate to unseen knockouts, one that learns an entangled correlation will not.
- **Main claim**: interventional distributions are not determined by the observational one without further assumptions. **(paper)**

## 2. Problem it solves

When can a model trained on observation or on a few interventions predict a new intervention?

## 3. Method (ideas to carry over)

- **SCM**: X_i := f_i(PA_i, N_i). A gene-level GRN is an SCM with TF parents. **(my take)**
- **Intervention**: replace one f_i; others stay. CRISPRi approximates a soft intervention (shrinks, not deletes). **(my take)**
- **Independent causal mechanisms and sparse mechanism shift**: environments differ by few mechanisms. This is why modular perturbation embeddings can generalize. **(paper)**
- **Identifiability**: single-intervention data can identify direct effects of intervened nodes but not combinations of unseen interventions without structural assumptions; this is the theoretical root of the combinatorial-perturbation difficulty. **(my take)**
- **Causal discovery**: conditional-independence, score-based and invariance (ICP) methods. **(paper)**

## 4. Data

None.

## 5. Evaluation and results

Not applicable; theory.

## 6. Critical analysis

- Limitations (paper): mostly low-dimensional, no feedback loops in the main treatment (cycles discussed briefly). **(paper)**
- Weaknesses I see: cells have feedback and time scales; acyclic SCMs are an approximation. **(my take)**
- What would change my mind: a perturbation dataset where cyclic-aware models clearly beat acyclic ones on held-out knockouts.

## 7. Relevance to my research

- Hypotheses worth testing: *models that predict Δ per perturbation with a shared decoder (modular) generalize to unseen single knockouts better than models that predict the full post-state*; compare on [E0.4](../04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md).
- [E0.5](../04-experiments/perturbation-and-causality/E0.5-coexpression-vs-intervention/README.md) already measured P(Y|X) vs P(Y|do(X)): AUROC 0.53, consistent with the book's non-identifiability claim.

## 8. Related work

[Hernán & Robins](./hernan-robins-causal-inference-what-if.md) (potential outcomes view), [Interpretation, extrapolation and perturbation](./interpretation-extrapolation-perturbation-review.md).

## Resources

- https://mitpress.mit.edu/9780262037310

# Stack: in-context learning of single-cell biology

> Dong M., Adduri A., Gautam D., Carpenter C., Shah R., Ricci-Tam C., Kluger Y., Burke D. P., Roohani Y. H. (Arc Institute, Yale, UC Berkeley, UPenn). *Stack: In-Context Learning of Single-Cell Biology*. bioRxiv (2026-01-09). DOI: 10.64898/2026.01.09.698608

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only was read (full text returned HTTP 429); architecture, objective, parameters and baselines are unknown.**

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: most scFMs embed each cell independently despite measurement noise. **(paper)**
- **Gap**: use other cells as context. **(paper)**
- **Approach**: a foundation model with *tabular attention* so each cell's representation is informed by cells in its context; in-context learning from unlabeled cells representing a perturbation or donor. **(paper)**
- **Results**: pretrained on 149M uniformly preprocessed human cells; "substantial improvements" zero-shot; builds "Perturb Sapiens", a perturbed-cell atlas across 28 tissues, 40 cell classes and 201 perturbations, subsets validated against in vitro stimulation profiles. **(paper)**
- **Implications**: patient-specific prediction by prompting with a few of the patient's cells, without retraining. **(my take)**

## 1. TL;DR

- **What**: context-conditioned scFM with in-context learning.
- **Why it matters for the virtual cell**: it turns population context (donor, perturbation) into an input, which is the roadmap's route to patient-specific predictions.
- **Main claim**: in-context learning applies to single-cell biology. **(paper)**

## 2. Problem it solves

Independent-cell embeddings ignore the population a cell belongs to.

## 3–5. Method, data, results

Not read beyond the abstract. Open questions to check in the full text: how context cells are selected, whether context leaks the label, baselines (PCA, scVI), and which perturbation validation is wet-lab.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: if the context contains perturbed cells of the same condition, "prediction" may be copying the context population; needs a held-out-context control. **(my take)**
- What would change my mind: results holding when context cells come from a different donor or batch than the query.

## 7. Relevance to my research

- Hypotheses worth testing: *Stack-style context conditioning beats a fixed embedding for unseen-donor annotation, and the gain shrinks when context comes from another batch* (extends E2.2).

## 8. Related work

[scPEFT](./scpeft.md), [STATE](./state-arc.md), [Tahoe-x1](./tahoe-x1.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.01.09.698608v1

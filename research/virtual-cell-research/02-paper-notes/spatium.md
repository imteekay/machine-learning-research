# Spatium: a protein language foundation model for spatial proteomics

> Wang T., Wu S., Huang L., Liu J., Huang K., Zhou X. (Xidian University; UTHealth Houston). *Spatium: A Protein Language Foundation Model for Spatial Proteomics*. bioRxiv 2026.07.23.740264 (2026-07-26). Code: github.com/ploughhh/Spatium (not fetched).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: spatial proteomics panels differ and overlap only partly. **(paper)**
- **Approach**: a protein language foundation model learning co-expression hierarchies, robust to panel composition and measurement scale; lightweight task adaptation. **(paper)**
- **Data**: >51M cells across platforms. **(paper)**
- **Results**: claims cell-identity recovery, microenvironment signatures, reconstruction of missing protein measurements; no numbers in the abstract. **(paper)**
- **Implications**: panel-agnostic encoding is a prerequisite for cross-study protein models. **(my take)**

## 1. TL;DR

- **What**: panel-robust protein-language model.
- **Why it matters for the virtual cell**: combining studies requires handling partial panels; imputation of missing proteins is the protein analog of modality translation.
- **Main claim**: co-expression-aware protein tokens give a universal encoder. **(paper)**

## 2–5. Problem, method, data, results

Abstract only; baselines not stated.

## 6. Critical analysis

- Limitations: none stated in abstract.
- Weaknesses I see: imputation scored on in-panel proteins may reflect marker redundancy, not new information. **(my take)**
- What would change my mind: held-out-protein reconstruction beating a regression on correlated markers.

## 7. Relevance to my research

- Phase 5/6 protein layer; partial-panel handling.
- Hypotheses worth testing: *held-out-protein reconstruction beats ridge regression on the remaining panel only for proteins with weak correlates*.

## 8. Related work

[KRONOS](./kronos.md), [HEX](./hex-virtual-spatial-proteomics.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.07.23.740264v1

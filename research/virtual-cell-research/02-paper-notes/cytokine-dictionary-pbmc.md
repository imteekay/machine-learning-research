# A single-cell cytokine dictionary of human peripheral blood

> Oesinghaus L., Becker S., Vornholz L., Papalexi E., ..., Seelig G., Theis F. J. (UW, Helmholtz Munich, TUM, Parse Biosciences). *A single-cell cytokine dictionary of human peripheral blood*. bioRxiv 2025.12.12.693897 (2025-12-15). License CC-BY-NC-ND 4.0. Code: github.com/theislab/HumanCytokineDict, github.com/theislab/huCIRA. Some authors are Parse co-founders; Theis consults for several companies.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only (full text returned HTTP 429).**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: cytokine effects are pleiotropic, context-dependent and redundant. **(paper)**
- **Gap**: no comprehensive cell-type-resolved map. **(paper)**
- **Approach**: PBMCs from 12 donors stimulated in vitro with 90 cytokines, 9,697,974 cells; analysis of donor variation, consensus signatures, cytokine similarity, gene modules, cell–cell and cytokine–cytokine networks; software released. **(paper)**
- **Results**: an IL-32-β-initiated cascade rewires myeloid programmes (recruits neutrophil-recruiting factors, suppresses Th1, promotes IL-10-family cytokines); dictionary applied to SLE, MS and non-small cell lung carcinoma. **(paper)**
- **Implications**: primary human immune cells, clinically closer than cell lines. **(my take)**

## 1. TL;DR

- **What**: a primary-cell cytokine perturbation atlas.
- **Why it matters for the virtual cell**: immune signaling is the likely first clinical use; donors (12) allow donor-level held-out evaluation.
- **Main claim**: a cell-type-resolved cytokine response map with disease applications. **(paper)**

## 2–5. Problem, method, data, results

Not read beyond the abstract.

## 6. Critical analysis

- Limitations: unknown. Twelve donors is small for population generalization. **(my take)**
- Weaknesses I see: in vitro PBMC stimulation misses tissue context; CC-BY-NC-ND limits derivatives. **(my take)**
- What would change my mind: held-out-donor cytokine prediction above a donor-mean baseline.

## 7. Relevance to my research

- A Phase 4 immune dataset for held-out-cytokine and held-out-donor splits; also for immune context in the TME (Phase 5).
- Hypotheses worth testing: *cytokine response predicted from other cytokines' responses (similarity structure) beats mean shift for held-out cytokines*.

## 8. Related work

[Tahoe-100M](./tahoe-100m.md), [PerturBase](./perturbase.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2025.12.12.693897v1

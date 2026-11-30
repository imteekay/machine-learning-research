# Virtual Cell Challenge: toward a Turing test for the virtual cell

> Roohani Y. H., Hua T. J., Tung P.-Y., Bounds L. R., et al., Burke D. P., Goodarzi H., Hsu P. D. (Arc Institute). *Virtual Cell Challenge: Toward a Turing test for the virtual cell*. Cell (commentary, 2025-06-26). PubMed 40578317.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Cell page blocked (403); summary from Arc Institute news pages and EurekAlert. The author list beyond the lead is from a search listing and not fully verified.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (secondary sources)
- **Read on**: 2026-11-30

## Research summary

- **Context**: no community benchmark answers "can a model stand in for a Perturb-seq experiment?" **(paper)**
- **Approach**: ~300,000 scRNA-seq profiles from CRISPRi of 300 selected genes in H1 human embryonic stem cells; 2025 task: predict single-gene perturbation effects in a held-out cell type; $100,000 grand prize; sponsors NVIDIA, 10x Genomics, Ultima; baseline Arc's STATE. **(paper, via Arc/news)**
- **Results (2025 round)**: >5,000 registrants from 114 countries, >1,200 teams submitted, >300 teams made a final submission; the 2026 edition is zero-shot with no training set. **(Arc news)**
- **Implications**: a community test set with a held-out context. **(my take)**

## 1. TL;DR

- **What**: a prize benchmark.
- **Why it matters for the virtual cell**: the roadmap suggests submitting during the Master's; the held-out-cell-type design matches the OOD question. See [virtual-cell-challenge-2026](../01-foundations/virtual-cell-challenge-2026.md).
- **Main claim**: a Turing-test-style benchmark is needed and feasible. **(paper)**

## 2–5. Problem, method, data, results

As above; scoring metrics not read here.

## 6. Critical analysis

- Limitations: single cell type, one assay family (CRISPRi), 300 genes.
- Weaknesses I see: public leaderboard metrics can be gamed by systematic variation unless corrected ([Systema](./systema.md)). **(my take)**
- What would change my mind: winners generalizing to a second cell type.

## 7. Relevance to my research

- Test bed for the Master's model; align E0.4-type controls with the Challenge metrics.
- Hypotheses worth testing: *top Challenge entries' advantage over mean baseline shrinks under Systema correction*.

## 8. Related work

[STATE](./state-arc.md), [Systema](./systema.md).

## Resources

- https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up · https://www.eurekalert.org/news-releases/1089091

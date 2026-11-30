# UNI: towards a general-purpose foundation model for computational pathology

> Chen R. J., Ding T., Lu M. Y., ..., Mahmood F. *Towards a general-purpose foundation model for computational pathology*. Nature Medicine 30:850–862 (2024). DOI: 10.1038/s41591-024-02857-3 · PMC11403354 · github.com/mahmoodlab/uni

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Journal page gated; summary from search excerpts of the PMC/GitHub pages (abstract level).**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: H&E histology is the cheapest, most available clinical readout.
- **Approach**: Self-supervised vision model pretrained on >100M images from >100,000 diagnostic H&E whole-slide images across 20 major tissue types (>77 TB); GitHub states pretraining excluded public sets such as TCGA and CAMELYON to limit contamination. (paper)
- **Results**: Evaluated on 34 representative computational-pathology tasks (a preprint reported 33); weights available for academic use. (paper)
- **Implications**: A pathology encoder is the histology arm of cell→tissue→patient models (E6.2 H&E→expression).

## 1. TL;DR

- **What**: UNI
- **Why it matters for the virtual cell**: H&E embeddings are the scalable patient-level input; they let a virtual-cell model reach clinics lacking single-cell assays.
- **Main claim**: A general-purpose slide/tile encoder works across many tasks. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Weights are academic-use only (license restricts company use; check before applying in a company setting); task-level numbers not read. **(my take)**
- What would change my mind: A direct comparison of UNI features vs expression-derived features on the same patients.

## 7. Relevance to my research

- Hypotheses worth testing: *UNI tile embeddings predict spatial expression of immune markers as well as OmiCLIP embeddings*.

## 8. Related work

[CONCH](./conch-pathology-vlm.md), [Prov-GigaPath](./prov-gigapath.md), [OmiCLIP](./omiclip-loki.md).

## Resources

- https://pmc.ncbi.nlm.nih.gov/articles/PMC11403354

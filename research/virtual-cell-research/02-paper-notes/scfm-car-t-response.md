# Single-cell foundation models predict durable CAR T response despite imperfect cell annotation

> Yale-led group (authors not captured). *Single-cell foundation models predict durable CAR T response despite imperfect cell annotation*. Research Square rs-10412263 (2026); also a NeurIPS 2026 listing. Preprint, not peer-reviewed.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Research Square page returned only the title; summary from search excerpts. Authors and full text not read. (The Research Square record also shows a sibling title, 'Single-cell foundation models resolve immune taxonomy in a healthy PBMC reference atlas', so versions may differ.)**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: CAR T durability varies; annotation of CAR T cells by scFMs trained on healthy blood is imperfect.
- **Approach**: Four scFMs (scGPT, scFoundation, CellPLM, UCE; two fine-tuned) applied to pre-infusion CAR T products from 33 pediatric B-ALL patients. (secondary)
- **Results**: Weighted F1 annotation fell 0.21–0.25 on CAR T vs healthy blood across outcome groups, yet patient-level cell composition separated long-duration B-cell aplasia from other outcomes with leave-one-out AUROC 0.879; CD8+XCL1/2+ cells emerged as a durable-persistence biomarker across models under CD19 stimulation. (secondary)
- **Implications**: Clinical prediction may not require perfect per-cell annotation; a preprint with n=33, so provisional.

## 1. TL;DR

- **What**: scFM-based patient-outcome prediction in CAR T.
- **Why it matters for the virtual cell**: Shows a clinical endpoint where scFM composition features help despite annotation errors.
- **Main claim**: Patient-level composition predicts durable response despite annotation drift. (secondary)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: n=33 patients with leave-one-out CV risks optimism; no baseline (e.g. flow-cytometry composition) mentioned in the excerpt; a preprint. **(my take)**
- What would change my mind: A flow-cytometry-composition or marker-gene baseline matching the AUROC.

## 7. Relevance to my research

- Hypotheses worth testing: *scFM-derived composition adds nothing over a marker-gene-based composition baseline in CAR T durability prediction*.

## 8. Related work

[Empirical evaluation of scFMs in cancer](./scfm-cancer-outcomes-evaluation.md), [scFM context-dependent utility](./scfm-context-dependent-utility.md).

## Resources

- https://www.researchsquare.com/article/rs-10412263/v1

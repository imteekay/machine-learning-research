# SpaTranslator: a deep generative framework for universal spatial multi-omics cross-modality translation

> Dong H., Mao S., Liu Y., Tian T., Zhang L., Wu J., Zhang S., Jiang P., Yin D., Xing X., Wang P., Li H. *SpaTranslator*. bioRxiv 2025.11.15.688644 (2025-11-16). CC-BY-NC-ND.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: paired spatial multi-omics is scarce and expensive. **(paper)**
- **Approach**: GNN + adversarial variational generative model that simulates paired spatial multi-omics from single-omics input. **(paper)**
- **Results**: "consistently outperforms baselines" on clustering accuracy and biological coherence for ST→epigenome and ST→proteome; validated by marker recovery, motif enrichment and regulation inference; no numbers in the abstract. **(paper)**
- **Implications**: virtual paired data from unpaired measurement. **(my take)**

## 1. TL;DR

- **What**: spatial cross-modality translator.
- **Why it matters for the virtual cell**: generating missing modalities in tissue with neighborhood context.
- **Main claim**: universal translation across modalities. **(paper)**

## 2–5. Problem, method, data, results

Abstract only; data scale and baselines not named.

## 6. Critical analysis

- Limitations: none in abstract.
- Weaknesses I see: generated pairs can inherit the input's structure (a smoothed copy); biology checks (motif enrichment) are indirect. **(my take)**
- What would change my mind: translation beating a spatial-neighbor-averaged type-mean baseline on held-out sections.

## 7. Relevance to my research

- Synthetic paired data for E3.2-type training, flagged as generated.
- Hypotheses worth testing: *translated ATAC adds no predictive information about RNA beyond what the source RNA already gives* (information cannot be created by translation; tests E3.1 logic).

## 8. Related work

[SWITCH](./switch-spatial-multiomics.md), [scTranslation](./sctranslation-benchmark.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.11.15.688644v1

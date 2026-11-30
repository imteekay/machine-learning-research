# Reusability report: transferability of SSL models from single-cell to spatial transcriptomics

> *Reusability report: exploring the transferability of self-supervised learning models from single-cell to spatial transcriptomics*. Nature Machine Intelligence (2025). PMC12695652-adjacent record; mirrored on Vizgen's resources page. Builds on Richter et al. (SSL in single-cell genomics).

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Journal page gated; summary from the Vizgen mirror/abstract excerpt.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: single-cell SSL pretraining is hoped to transfer to spatial data. **(paper)**
- **Approach**: three pretrained SSL models (random mask, gene-programme mask, Barlow Twins) evaluated on cell-type prediction and spatial clustering. **(paper)**
- **Results**: models trained *from scratch on spatial data beat fine-tuned single-cell models* at cell-type prediction; authors attribute this to a domain gap between single-cell and spatial data; causes not explained in the abstract. **(paper)**
- **Implications**: single-cell pretraining does not transfer for free to space. **(my take)**

## 1. TL;DR

- **What**: a negative transfer report.
- **Why it matters for the virtual cell**: the PhD plan assumes a single-cell backbone is reusable for spatial; this tests that.
- **Main claim**: from-scratch spatial beats fine-tuned single-cell. **(paper)**

## 2–5. Problem, method, data, results

Datasets not read.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: ambient RNA, panel-restricted genes (targeted panels) and segmentation errors are plausible gap sources; untested. **(my take)**
- What would change my mind: a controlled panel-restriction ablation on dissociated data closing the gap.

## 7. Relevance to my research

- Motivates Nicheformer-style joint pretraining ([Nicheformer](./nicheformer.md)) over single-cell-only pretraining.
- Hypotheses worth testing: *restricting single-cell data to a targeted spatial panel recreates most of the transfer gap*.

## 8. Related work

[SSL in single-cell (Richter)](./ssl-single-cell-richter.md), [Nicheformer](./nicheformer.md).

## Resources

- https://vizgen.com/resources/reusability-report-exploring-the-transferability-of-self-supervised-learning-models-from-single-cell-to-spatial-transcriptomics/

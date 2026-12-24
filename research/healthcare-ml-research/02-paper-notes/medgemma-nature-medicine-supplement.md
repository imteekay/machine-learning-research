# MedGemma (Nature Medicine 2026) supplementary information: evaluations and training details

> MedGemma authors. Supplementary information to *An open vision-language model for diverse medical applications*, Nature Medicine (2026), DOI [10.1038/s41591-026-04626-w](https://doi.org/10.1038/s41591-026-04626-w). Supplement "in the format provided by the authors and unedited" (47 pages). [PDF](../papers/medgemma-nature-medicine-2026-supplementary.pdf) · [source file](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41591-026-04626-w/MediaObjects/41591_2026_4626_MOESM1_ESM.pdf). The main article was not accessed.

Conventions: **(paper)** = stated in the paper; **(code)** = read from a repository (none inspected); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track)
- **Evaluation ladder rung(s)**: Rung 1 (benchmarks).
- **Status**: skimmed (title page, Section A.1 and Supplementary Table 9 read; Sections B–J, prompts, training data and the EHRQA synthetic set not read in detail)
- **Read on**: 2026-12-24

## 1. TL;DR

- **What** (paper): supplementary methods and results for MedGemma 4B, MedGemma 27B Text and MedGemma 27B multimodal, plus MedSigLIP, across text QA, image classification, VQA, chest X-ray report generation and agentic behavior.
- **Why it matters for healthcare ML** (my take): this is the open-weight, locally runnable counterpart to the closed frontier portfolios in [Gemini 4 in Medicine](./capabilities-of-gemini-4-in-medicine.md), and the evaluation protocol (A.1) is a model for reporting.
- **Main claim**: not stated in the supplement; I only record the tables I read.

## 2–4

Evaluation approach (A.1): single inference run per example; temperature 0.0 for MedGemma on medical benchmarks; persona system messages for generalist baselines; only public datasets for API models; external numbers included only from models with a model card, attributable responsible party, explicit license and a technical report **(paper, A.1)**. Section I adds an internal synthetic EHR set (EHRQA).

## 5. Evaluation and results

Supplementary Table 9 (author-reported):

| Task | MedGemma 4B | 27B Text | 27B multimodal |
|---|---|---|---|
| MedQA (4-option accuracy) | 64.1 | 86.2 | 85.3 |
| MMLU Med | 70.0 | 87.0 | 86.2 |
| MedXpertQA (text only) | 14.2 | 25.7 | 23.7 |
| EHRQA | 67.6 | 86.3 | 90.5 |
| MIMIC CXR (avg F1, 5 conditions) | 88.9 | N/A | 90.0 |
| CheXpert CXR (avg F1) | 48.1 | N/A | 49.9 |
| MIMIC CXR report RadGraph F1 | 29.5* | N/A | 27.0* |

*Pretrained checkpoints. Single run per example, so no confidence intervals in this table.

## 6. Critical analysis

- **Limitations (paper)**: not read.
- **Weaknesses I see (my take)**: single-run evaluation with no uncertainty; the 27B text model beats the multimodal 27B on several text tasks; EHRQA is internal and synthetic.
- **What would change my mind**: repeated runs with intervals on the same tables.

## 7. Relevance to my research

- **Relation to the [research charter](../00-plan/research-proposal.md)**: input to the Phase 4 hands-on milestone (open-weight evaluation harness) and a candidate local baseline for roadmap E4.1/E4.2.
- **POC decision**: not warranted. The roadmap already holds E4.1/E4.2, which would use these weights; running them needs data and compute I have not scoped.
- **Open hypotheses worth testing**: roadmap E4.2 (input representation ablation) on a public benchmark with MedGemma 4B.

## 8. Related work

[Gemma 4 report](./gemma-4-technical-report.md); local MedGemma 1.5 report under `papers/medgemma/`.

## Resources

- DOI: https://doi.org/10.1038/s41591-026-04626-w

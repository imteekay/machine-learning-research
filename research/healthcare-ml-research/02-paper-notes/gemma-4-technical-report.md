# Gemma 4 Technical Report: open-weight multimodal models (general-purpose)

> Gemma Team, Google DeepMind. *Gemma 4 Technical Report*. arXiv [2607.02770](https://arxiv.org/abs/2607.02770) v2 (v1 2026-07-02; PDF dated 2026-06-19; vendor technical report). [PDF](../papers/arxiv-2607.02770.pdf) · Weights: open (not inspected).

Conventions: **(paper)** = stated in the paper; **(code)** = read from a repository (none inspected); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track) (open-weight base for MedGemma-style work)
- **Evaluation ladder rung(s)**: Rung 1 only (general benchmarks). The one medical row is MedXPertQA MM.
- **Status**: skimmed (abstract, introduction and benchmark table read from the PDF text; architecture and safety sections not read in detail)
- **Read on**: 2026-12-24

## 1. TL;DR

- **What** (paper): open-weight natively multimodal models (dense 2.3B, 4.5B, 12B, 31B and a mixture-of-experts), with a unified encoder-free 12B variant that ingests raw audio and image patches, and a thinking mode.
- **Why it matters for healthcare ML** (my take): it is the likely open base for the next MedGemma and for local, privacy-preserving experiments; the report itself is not medical.
- **Main claim** (paper): large gains across STEM, multimodal and long-context benchmarks; Gemma 4 31B reports MMLU Pro 85.2, GPQA Diamond 84.3, LiveCodeBench v6 80.0, MedXPertQA MM 61.3 (benchmark table).

## 2. Problem it solves

Compute-efficient open models with strong multimodal and reasoning ability **(paper)**.

## 3. Method

Dense and MoE models, thinking mode, long-context design choices; details beyond the abstract not read **(paper)**.

## 4. Data and benchmarks

General benchmarks; Arena Text Elo for human preference. Training data composition not read.

## 5. Evaluation and results

Vendor-reported numbers, no independent reproduction **(paper)**. The medical row is a single benchmark and says nothing about clinical safety or calibration.

## 6. Critical analysis

- **Limitations (paper)**: none read in my sections.
- **Weaknesses I see (my take)**: vendor-reported benchmarks with a thinking mode; contamination controls not checked by me; the Arena comparison is a snapshot.
- **What would change my mind**: independent clinical-task evaluation under the same prompts as [Gemini 4 in Medicine](./capabilities-of-gemini-4-in-medicine.md).

## 7. Relevance to my research

- **Relation to the [research charter](../00-plan/research-proposal.md)**: base-model reference only.
- **POC decision**: not warranted. General-purpose LLM report; no falsifiable clinical gap to test with it.
- **Open hypotheses worth testing**: whether Gemma 4 sizes preserve clinical performance after medical tuning at 4B–31B (needs a MedGemma-on-Gemma-4 release).

## 8. Related work

[MedGemma Nature Medicine supplement](./medgemma-nature-medicine-supplement.md) (built on Gemma 3).

## Resources

- arXiv abstract: https://arxiv.org/abs/2607.02770

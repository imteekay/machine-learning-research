# CellVerse: do large language models really understand cell biology?

> Zhang F., Liu T., Zhu Z., Wu H., Wang H., Zhou D., Zheng Y., Wang K., Wu X., Heng P.-A. *CellVerse: Do Large Language Models Really Understand Cell Biology?* arXiv 2505.07865 (2025-05-09); NeurIPS 2025 per the roadmap.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read abstract + HTML verbatim through §4.2 and a model summary for the rest.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: read (method-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: LLMs are applied to single-cell data via text. **(paper)**
- **Gap**: no benchmark of language-driven cell-biology understanding. **(paper)**
- **Approach**: multiple-choice QA from cell sentences and GRN edges as text; three hierarchical tasks: cell-type annotation, drug-response prediction, perturbation analysis (significance and direction); zero- and few-shot; 14 LLMs from 160M to 671B (C2S-Pythia, Qwen-2.5, Llama-3.3, DeepSeek-V3/R1, GPT-4/4o/4.1). **(paper)**
- **Results**: best annotation accuracy 42.4% (DeepSeek-R1, scRNA-seq), 61.4% (GPT-4.1, CITE-seq), 29.3% (GPT-4.1-mini, ASAP-seq); drug response ~55%, near random; perturbation significance 76.7%, direction 63.0% (DeepSeek-R1). Specialist C2S-Pythia models hallucinate; few-shot gives limited or negative gains. **(paper)**
- **Implications**: general LLMs do not "understand" cells from text alone. **(my take)**

## 1. TL;DR

- **What**: a reality-check benchmark.
- **Why it matters for the virtual cell**: calibrates how much to trust LLM bridges (Cell2Sentence, GenePT, chat interfaces) for prediction.
- **Main claim**: LLMs are near chance on drug response and weak on annotation from text. **(paper)**

## 2. Problem it solves

Quantifying LLM competence on cell biology.

## 3. Method

Multiple choice (open-ended answers unreliable). Data: MS scRNA-seq (3,000 cells, 18 types), CITE-seq PBMC (7), ASAP-seq PBMC (9), erlotinib sensitive/resistant scRNA-seq, K562 scATAC-seq (5,060 genes).

## 4–5. Data, results

As above. No non-LLM baseline in the excerpt (no PCA/CellTypist).

## 6. Critical analysis

- Limitations (paper): no difficulty levels; English-only prompts. **(paper)**
- Weaknesses I see: no specialist non-LLM baseline in the excerpt, so "LLM vs classical" is unanswered; multiple-choice can inflate or deflate scores; perturbation direction at ~63% is above the 50% prior only modestly. **(my take)**
- What would change my mind: a classical baseline on the same QA showing LLMs lose.

## 7. Relevance to my research

- Use as the negative control when evaluating LLM-derived priors; E4 experiments should include a "text-only" arm.
- Hypotheses worth testing: *an LLM-prior-only perturbation predictor does not beat mean shift under Systema correction*.

## 8. Related work

[C2S-Scale](./c2s-scale.md), [Cell2Sentence](./cell2sentence.md), [GenePT](./genept.md).

## Resources

- https://arxiv.org/abs/2505.07865

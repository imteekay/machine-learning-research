# C2S-Scale: scaling cell-sentence LLMs to 27B for single-cell and multi-cell tasks

> Rizvi S. A., Levine D., Patel A., et al. (28 authors, incl. Dhodapkar R. M., Perozzi B., Azizi S., van Dijk D.). *Scaling Large Language Models for Next-Generation Single-Cell Analysis* (C2S-Scale). bioRxiv 2025.04.14.648850 (v4, 2026-01-01).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read mostly verbatim (abstract, §1–4.7.9, §4.8–4.12, §7.2); the middle span was summary-level.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read
- **Read on**: 2026-11-30

## Research summary

- **Context**: models are split between expression-only and text-only systems. **(paper)**
- **Gap**: can one LLM cover expression, text and multi-cell tasks? **(paper)**
- **Approach**: cell sentences (K=1000 genes for annotation; up to 20 cells in an 8,192-token context for multi-cell tasks); base-LLM tokenizer with no vocabulary change; decoder-only 410M–27B (Pythia, Gemma-2); next-token pretraining, instruction fine-tuning, LoRA (rank 4–128), and GRPO with task rewards. >50M profiles from 825 datasets (human, mouse; mostly CELLxGENE/HCA), >1T tokens of multitask data. **(paper)**
- **Results**: annotation >85% accuracy on several immune/pancreas/lung datasets (88% OOD); L1000 GRPO gains (410M: Kendall τ +9.2%, Pearson +6.6%; summary-level); GRPO reduces scFID on interferon genes by 16%; SciPlex3 "outperforms" ChemCPA, scGPT, CondOT on scFID and MMD (no numbers in the text); virtual screen of 4,266 drugs with a Gemma-3 4B "delta sentence" model (top 200 up/200 down DEGs): 16 of top 23 hits plausible; in a melanoma organoid model 5 of 6 tested hits raised HLA-A/B/C, including silmitasertib (CX-4945). **(paper)**
- **Implications**: the most direct LLM virtual-cell demonstration, with wet-lab flow cytometry, but narrow validation. **(my take)**

## 1. TL;DR

- **What**: 27B-scale cell-sentence LLMs with RL.
- **Why it matters for the virtual cell**: perturbation prediction for cytokines, drugs and combinations, plus a closed loop to experiments.
- **Main claim**: scaling LLMs on cell data yields gains across tasks, including a validated virtual screen. **(paper)**

## 2. Problem it solves

Unifying expression, text and multi-cell reasoning.

## 3. Method

As above; scFID is a new metric in scGPT embedding space (authors show it separates cell types, P=2.23e-4).

## 4. Data

>50M cells; L1000 and Tahoe-100M for the perturbation model. Virtual-screen scoring: ssGSEA on an MHC class I antigen-presentation set; hits at score >0.75, P<0.05, reviewed by Gemini and two oncologists before wet-lab.

## 5. Evaluation and results

Baselines: scGPT, Geneformer, scFoundation, GPT-4o, Gemini 1.5, Llama-3.1 8B, BioMistral, scVI, CellTypist, logistic regression, PCA, Nicheformer, ChemCPA, CondOT, depending on task. The scGPT baseline was trained on 3,801 of 5,000 HVGs (asymmetric comparison).

## 6. Critical analysis

- Limitations (paper): unidirectional causal attention; "predictive correlations" not causation; hallucination risk; conservative gene-overlap metric; silmitasertib mechanism needs characterization. **(paper)**
- Weaknesses I see: wet-lab validation only by flow cytometry in organoids and cell lines; scFID is not an established metric; no linear/mean baselines on delta metrics visible; internal inconsistencies (scQA set ~2,000 vs ~1,600 pairs; Gemma-2 vs Gemma-3 base models). **(my take)**
- What would change my mind: delta-metric comparison against mean/linear baselines and an independent replication of the screen hits.

## 7. Relevance to my research

- Hypotheses worth testing: *a text-delta model's gain over mean-shift on unseen drugs disappears under Systema correction* (applies to [E4.3](../04-experiments/perturbation-and-causality/E4.3-distributional-drug-response/README.md)).

## 8. Related work

[Cell2Sentence](./cell2sentence.md), [CellVerse](./cellverse.md), [Systema](./systema.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.04.14.648850

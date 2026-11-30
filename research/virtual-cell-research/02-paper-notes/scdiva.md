# ScDiVa: masked discrete diffusion for joint modeling of single-cell identity and expression

> Wang M., Chen C., Jiang G., Ren Z., Zhao C., Shi L., Ma Y. *ScDiVa: Masked discrete diffusion for joint modeling of single-cell identity and expression*. arXiv 2602.03477 (2026-02-03).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read via abstract + HTML verbatim through §3.4 and a model summary for tables.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: read (method-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: autoregressive generation imposes artificial gene order and accumulates error; Gaussian diffusion fits discrete dropout poorly. **(paper)**
- **Gap**: a diffusion pretraining objective suited to sparse counts. **(paper)**
- **Approach**: masked discrete diffusion with an absorbing [MASK] state, forward corruption q(x_t|x_0)=(1−t)δ(x_t,x_0)+tδ(x_t,∅). Bidirectional encoder (RoPE, no absolute positions), entropy-normalized serialization r_k = v_k/(H(g_k)+ε) keeping top 1,200 genes, input = gene embedding + MLP(value), a never-masked [LAT] anchor token, dual loss (cross-entropy on identities + λ·MSE on values, λ=10). 12 layers, 512-d, ~94.5M parameters, vocab 41,818 genes. One-step inference by default. **(paper)**
- **Results**: 59.2M-cell *proprietary* pretraining corpus; Immune Avg-batch 0.9555 but Avg-bio 0.7785 vs GeneMamba 0.8131; COVID-19 Avg-bio 0.6689 vs Harmony 0.4468; MS fine-tuned Macro-F1 0.7271 vs 0.5342; zero-shot over 8 datasets accuracy 0.914/Macro-F1 0.841; perturbation Adamson Pearson 0.837, Norman 0.709. **(paper, summary-level)**
- **Implications**: diffusion pretraining is viable, evidence for perturbation thin. **(my take)**

## 1. TL;DR

- **What**: masked discrete diffusion scFM.
- **Why it matters for the virtual cell**: generation of identity + expression jointly without a gene ordering; relates to the roadmap's diffusion-objective concept.
- **Main claim**: discrete diffusion matches or beats prior scFMs across integration, annotation and perturbation. **(paper)**

## 2. Problem it solves

Order dependence and dropout mismatch in generative scFMs.

## 3. Method

As above; multi-step diffusion gave only "local gains" at "significant latency cost" (shown qualitatively).

## 4. Data

Proprietary 59.2M-cell corpus (composition undisclosed); public benchmarks Immune, Zheng68k, BMMC, PBMC12k, COVID-19, MS, hPancreas, Adamson, Norman.

## 5. Evaluation and results

Baselines include GeneMamba, Geneformer, Harmony, scGPT, scFoundation, CellFM, scBERT, GeneCompass, UCE, GEARS. No PCA/linear baseline in the summary; perturbation comparisons only in a figure.

## 6. Critical analysis

- Limitations (paper): latency of multi-step diffusion; proprietary data; compute and energy. **(paper)**
- Weaknesses I see: claims "match or surpass" yet trails on some Avg-bio and Perirhinal Cortex; GRNs inferred from attention with no experimental check; proprietary data prevents replication. **(my take)**
- What would change my mind: public-data retraining and a delta-metric perturbation benchmark with linear baselines.

## 7. Relevance to my research

- Hypotheses worth testing: *masked discrete diffusion beats masked-value MSE at equal parameters on held-out-donor cell-type F1 but not on unseen-perturbation Δ* (extend E2.1).

## 8. Related work

[Cell-JEPA](./cell-jepa.md), [scGPT](./scgpt.md), [flow matching review](./flow-matching-bio-review.md).

## Resources

- https://arxiv.org/abs/2602.03477

# SATScG: scaling an autoregressive transformer for single-cell generation

> Sharipov A, Mukhtarov Y, Molybog I. *Scaling an Autoregressive Transformer for Single-Cell Generation*. arXiv 2608.02961 (v1, Aug 2026; preprint). Code: https://github.com/haw-ai-i/SATScG

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Read via arXiv HTML (~100k of ~106k characters, model-extracted); repo not opened.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (summary-level; appendix limitations truncated)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: **(paper)** An RQ-VAE tokenizer (8 tokens per cell) plus a LLaMA-style causal transformer over sentences of 32 cells, trained on ~200M scBaseCount cells, with a fitted two-exponent scaling law.
- **Why it matters for the virtual cell**: **(my take)** It gives a compute-optimal recipe for generative cell models and a warning that pretraining loss need not transfer to perturbation loss.
- **Main claim**: **(paper)** L(N,D) = 2.90 + 2.05e4/N^0.81 + 4.28e3/D^0.57; compute-optimal data scales as C^0.59, model size as C^0.41.

## 2. Problem it solves

**(paper)** Given cells of one type, generate more of that type; and test whether single-cell models follow Chinchilla-style laws when both model and data vary (prior work varying one axis reported plateaus).

## 3. Method

**(paper)** RQ-VAE over 18,080 genes: 256-d latent, 8 residual codebooks of 256 entries, frozen. Transformer trained from scratch with next-token cross-entropy, separators masked from loss; mean-pooled hidden states give a cell-line embedding. Sampling proportional to cell count (uniform sampling overfit rare types).

## 4. Data

**(paper)** ~200M-cell fixed subset of scBaseCount ([scbasecount](scbasecount.md)); cell types with >=1,000 cells; 20% held out per type.

## 5. Evaluation and results

- **(paper)** Scaling grid: 5 sizes (1.31M-83.9M params) x data budgets 38.1M-362M cells, 22 fit points; alpha 0.81, beta 0.57, E 2.90 nats; R^2 0.977; four held-out runs predicted within 0.5%.
- **(paper)** Generation (4.43M model): mean-expression Pearson 0.960 vs 0.964 for a held-out-empirical baseline; discriminability 0.990 vs 0.998.
- **(paper)** Perturbation: Stage 2 fine-tuning is proposed but no results reported; held-out control-cell loss on a perturbation benchmark is checkmark-shaped (falls then rises) while atlas validation loss keeps falling.
- **(my take)** Cleanest evidence in the notes that scaling-law loss is not a proxy for perturbation utility; scale is small (<=84M, single H100).

## 6. Critical analysis

- Limitations (paper): small scale; within-run single-size generation probe; lossy tokenizer.
- Weaknesses I see (my take): "discriminability" and mean-Pearson are weak generative metrics (mean-dominated); the checkmark hypothesis (composition mismatch) is untested; no downstream perturbation numbers.
- What would change my mind: Stage 2 beating a mean baseline on Norman or Replogle.

## 7. Relevance to my research

- How it relates to the proposal: **(my take)** tests whether pretraining scale helps Phase 4 perturbation prediction.
- Hypotheses worth testing:
  1. Refit L(N,D) on 3 small sizes and predict a 4th: falsified if error >2%.
  2. Fine-tune checkpoints at several pretraining budgets on Norman: falsified if perturbation Pearson-delta is monotone in pretraining loss.
  3. Compare atlas-proportional vs perturbation-domain-weighted sampling: falsified if the checkmark rise persists.

## 8. Related work

[scfm-scaling-recipes](scfm-scaling-recipes.md), [scfm-pretraining-data-scaling](scfm-pretraining-data-scaling.md), [simple-models-beat-scfms](simple-models-beat-scfms.md), [tahoe-x1](tahoe-x1.md).

## Resources

- https://arxiv.org/abs/2608.02961 · https://github.com/haw-ai-i/SATScG

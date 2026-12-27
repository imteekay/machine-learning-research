# Xaira blog: continual learning for virtual cell models (PRM memory layer on X-Cell)

> Bo Wang (Chief AI Scientist) with Neal G. Ravindra, Haotian Cui, Haoyang Zeng, Yongju Lee, Chloe Wang. *Continual Learning for Virtual Cell Models*. Xaira Therapeutics blog, 2026-12-15. [Source](https://www.xaira.com/news/continual-learning-for-virtual-cell-models) · Base model: [X-Cell preprint](https://www.biorxiv.org/content/10.64898/2026.03.18.712807v1) ([note](./x-cell.md))

Conventions: **(blog)** = stated in the blog; **(my take)** = my own inference. Not peer-reviewed, no preprint, no code or data release mentioned.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), Phase 6 (models that must keep absorbing new screens)
- **Status**: read (text only; the figures and Table 1 are images and were not inspected). Text was fetched through a subagent, so quoted numbers are second-hand until re-checked on the page.
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: PRM (Profile-Routed Residual Memory), a memory layer added to X-Cell so it can learn new cell contexts without replaying older data. **(blog)**
- **Why it matters**: a virtual cell has to absorb each new screen. If every new context erases the earlier ones, retraining from scratch is the only safe route. **(my take)**
- **Main claim**: four lines learned in order (HepG2, RPE1, Jurkat, K562), ~2,000-gene panel, unseen test perturbations, Pearson Δ. Earlier-context scores drop 0.6% on average with PRM vs ~69% with full fine-tuning. **(blog)**

## 2. Reported numbers (blog)

| Method | Acquisition (Pearson Δ) | Forgetting |
| --- | --- | --- |
| PRM | 0.575 | 0.6% |
| Full fine-tuning | 0.539 | 69.2% |
| LoRA + 5% replay + distillation | 0.496 | 9.6% |
| PRM + LoRA + 5% replay | 0.590 | -2.02% (backward gain) |

- Ablation: no protection gives ~58% forgetting. Protection without calibration gives ~0.3% forgetting but K562 acquisition ~0.11. Both together give K562 ~0.53.
- Storage: ~10.9B stored values, at most ~15M updatable per stage.
- Table 1 reports mean ± SD over three adaptation runs; some other configs use 1–3 runs.

## 3. Critical analysis

- **The blog's own open issue**: on held-out X-Atlas/Orion pretraining data the score fell from 0.679 to 0.120. Protecting pretraining data restored 0.622 but raised four-stage forgetting from 0.6% to 18.9%. Stronger anchoring gave 2.6% forgetting with reduced learning. So the headline covers the four stage contexts only, and there is a forgetting/plasticity trade-off. **(blog)**
- **Not like-for-like**: PRM and baselines start from differently prepared checkpoints, so some acquisition gain may come from the starting model. **(blog)**
- **Reading of "forgetting"**: forgetting is relative to a Pearson Δ score. Pearson Δ against the control-to-perturbed shift is dominated by the generic, shared response in many datasets ([E4.4](../04-experiments/perturbation-and-causality/E4.4-target-or-shortcut/README.md), [E4.7](../04-experiments/perturbation-and-causality/E4.7-mean-shift-split-ladder/README.md)), which can be retained cheaply. A model that keeps the mean shift per context would show little "forgetting" on this metric. No mean-shift baseline per context is reported. **(my take)**
- **Unknowns**: which X-Cell size (55M or 4.9B), initialisation, and number of seeds for the headline. The preprint's Pisces data includes the same four Perturb-seq screens by name, so overlap with pretraining data is possible. **(my take)**
- **What would change my mind**: a per-context mean-shift baseline retained at the same level, or a residual metric (Systema-style) that still shows ~0.6% forgetting.

## 4. Decision on a POC

None. The result concerns a closed model with no code, the base weights beyond Mini are not released, and a toy (synthetic) continual-learning simulation would test generic forgetting behaviour that is already well studied outside biology, not whether PRM holds on perturbation data. The one cheap, decision-relevant check is the per-context mean-shift baseline above, which needs the four screens and PRM-like staged training; defer until E4.7 harness reuse is scoped.

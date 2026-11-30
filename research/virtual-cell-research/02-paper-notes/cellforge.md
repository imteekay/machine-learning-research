# CellForge: agentic design of virtual cell models

> Tang X., Chen J., Shao D., Yu Z., Cui Y., Wang W., Wu F., Zhuang Y., Shi W., Huang Z., Cohan A., Lin X., Theis F., Krishnaswamy S., Gerstein M. *AI Scientists for Building Virtual-Cell Models* (system name CellForge). arXiv 2508.02276 (v1 2025-08-04; v3 2026-10-14). CC-BY.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract only (the arXiv title differs from the roadmap label).**

- **Roadmap phase(s)**: [Cross-cutting: AI agents](../00-plan/roadmap.md#ai-agents-as-research-accelerators)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Autonomous agents could design models from noisy single-cell data.
- **Approach**: A team of agents: literature survey, data parsing, baseline selection, critic-mediated discussion among data-modeling, single-cell biology and deep-learning agents; then writes training code, runs experiments and returns a trained predictor, with no human-specified architecture, loss or protocol. (paper)
- **Results**: On six perturbation datasets (transcriptomic, epigenomic, proteomic; extended to paired multi-omic readouts) models are 'competitive with' hand-crafted SOTA; blinded human evaluators rated its research plans more sound and innovative than single LLMs or deep-research systems; no effect sizes in the abstract. (paper)
- **Implications**: Agents can build perturbation predictors; evaluation is vs existing baselines and human review, not clinical outcomes.

## 1. TL;DR

- **What**: Agentic perturbation-model design.
- **Why it matters for the virtual cell**: A candidate way to scale the harness: an agent proposes a model, the E0.4 harness scores it.
- **Main claim**: Agents match hand-crafted models. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: If the baseline set lacks mean/linear, 'competitive' is weak; human ratings of plans are subjective. (my take) **(my take)**
- What would change my mind: Agent-built models beating mean/additive baselines under Systema metrics.

## 7. Relevance to my research

- Hypotheses worth testing: *agent-designed models converge to mean shift on unseen perturbations under Systema-corrected metrics*.

## 8. Related work

[CellVoyager](./cellvoyager.md), [Agentic well-scoped problems](./compbiobench-agentic-systems.md), [Systema](./systema.md).

## Resources

- https://arxiv.org/abs/2508.02276

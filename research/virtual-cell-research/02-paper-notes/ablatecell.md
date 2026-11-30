# AblateCell: reproduce-then-ablate agent for virtual cell repositories

> Xia X, Yao C, Tsoi M, Mao X, Huang W, Wei J, Wu H, Tan C, Yu L, Yang Y, Liu M, Sun S, Gao Z. *AblateCell: A Reproduce-then-Ablate Agent for Virtual Cell Repositories*. arXiv 2604.19606 (v2, 2026-04-30; preprint). Code: not found in the text I read.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read via arXiv HTML (first ~100k of ~127k characters, model-extracted).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (summary-level)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: **(paper)** A two-stage LLM agent that first reproduces a baseline from a virtual-cell repo in Docker, then runs a bandit-guided DAG of ablations to rank which components matter.
- **Why it matters for the virtual cell**: **(my take)** It automates the "which part of this model actually matters" question, complementing CellForge (which designs models) and the benchmarking-skeptic notes.
- **Main claim**: **(paper)** 88.9% end-to-end task success vs 59.0% for human experts, 33.3% RepoMaster, 9.7% Mini-SWE-Agent.

## 2. Problem it solves

**(paper)** Repositories are non-standardized, so ablations are rarely done; coding agents generate code but do not verify by reproduction or test importance.

## 3. Method

- **(paper)** Stage 1: planner + code agent in Docker, iterating on errors until the official pipeline runs or an iteration cap.
- **(paper)** Stage 2: ablations as a DAG; modified UCB bandit over hypothesis families with domain-knowledge weights; reward trades performance change against GPU-hours; each candidate in an isolated git worktree. Knowledge base from AST-parsed code, LLM function descriptions, embedding retrieval.

## 4. Data

**(paper)** Three repos (CPA, GEARS, BioLORD); Norman2019 for CPA/GEARS, a single-cell infection dataset for BioLORD.

## 5. Evaluation and results

- **(paper)** Baselines: six human experts (closed-book, 2 h) and one-shot Mini-SWE-Agent and RepoMaster.
- **(paper)** Reproduction TSR 96.3%, ablation TSR 92.0%, Acc@5 for critical components 93.3% (heuristic 40.0%, random 13.3%). Removing planner-executor: TSR 65.4%; removing adaptive sampling: Acc@5 53.3%. GEARS case: ablating the GNN encoder raised MSE by 89.7%.
- **(my take)** Only three repos, ground truth from 3 annotators per repo; agent baselines ran one-shot and often stopped early, which inflates the gap.

## 6. Critical analysis

- Limitations (paper): perturbation-prediction only with predefined domain knowledge; three repositories; one-shot baselines.
- Weaknesses I see (my take): ablation importance is measured on Norman, a dataset where mean baselines are competitive, so a "critical component" may matter only relative to a weak signal.
- What would change my mind: the agent flagging that a model's gain over a mean baseline is nil.

## 7. Relevance to my research

- How it relates to the proposal: **(my take)** a cheap auditing tool for the Phase 4 model zoo and a test for agentic systems in the AI-agents track.
- Hypotheses worth testing:
  1. Run an equivalent ablation protocol by hand on GEARS with Norman: falsified if the top-5 components differ from AblateCell's under 3 seeds.
  2. Add a "replace with mean baseline" node to the ablation DAG: falsified if full GEARS beats the mean baseline by >1 std on centered metrics.
  3. Check reproduction fidelity: do reproduced CPA/GEARS metrics fall within 5% of published numbers?

## 8. Related work

CellForge ([cellforge](cellforge.md)), Biomni ([biomni](biomni.md)), [compbiobench-agentic-systems](compbiobench-agentic-systems.md), [cellvoyager](cellvoyager.md).

## Resources

- https://arxiv.org/abs/2604.19606

# Biomni: autonomous biomedical research with an AI agent

> Huang K., Zhang S., Wang H., et al. (Stanford). *Autonomous biomedical research with an AI agent*. Science (2026-07-09), DOI 10.1126/science.adz4351. Precursor: *Biomni: A General-Purpose Biomedical AI Agent*, bioRxiv 2025.05.30.656746.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Science page gated; summary from Epocrates, Technology Networks and EurekAlert items and the preprint record (secondary).**

- **Roadmap phase(s)**: [Cross-cutting: AI agents](../00-plan/roadmap.md#ai-agents-as-research-accelerators)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: General-purpose biomedical agents need a defined action space.
- **Approach**: An LLM planner over an action space mined from ~2,500 recent papers across 25 domains: ~150 specialized tools, 59 databases, >100 software packages (counts differ by source). (secondary)
- **Results**: Evaluated on standardized benchmarks and, on several tasks, against human experts; the authors flag that key domains remain untested and benchmarks cover only part of biomedical research. (secondary)
- **Implications**: Breadth of tools, not depth of a single validated pipeline.

## 1. TL;DR

- **What**: General biomedical agent.
- **Why it matters for the virtual cell**: A possible orchestration layer for the roadmap's multi-tool pipeline (data → model → analysis).
- **Main claim**: A general agent can perform multi-step biomedical tasks competitively. (secondary)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Unverified counts; benchmark coverage limited; unclear failure analysis. (my take) **(my take)**
- What would change my mind: Per-task failure analysis vs human experts.

## 7. Relevance to my research

- Hypotheses worth testing: *agent success rates fall sharply for tasks with no cheap verifier*.

## 8. Related work

[CellVoyager](./cellvoyager.md), [Agentic well-scoped problems](./compbiobench-agentic-systems.md).

## Resources

- https://www.eurekalert.org/news-releases/1134718

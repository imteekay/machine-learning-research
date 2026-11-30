# Agentic systems are adept at solving well-scoped, verifiable problems in computational biology (CompBioBench)

> Nair S., Gunsalus L., Orcutt-Jahns B., et al. *Agentic systems are adept at solving well-scoped, verifiable problems in computational biology*. bioRxiv 2026.04.06.716850 (2026).

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **bioRxiv page rate-limited; summary from a Sciety listing and a podcast summary (secondary). The >80% accuracy figure is unverified.**

- **Roadmap phase(s)**: [Cross-cutting: AI agents](../00-plan/roadmap.md#ai-agents-as-research-accelerators)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Agent benchmarks mix open-ended and verifiable tasks. (secondary)
- **Approach**: CompBioBench: 100 computational-biology tasks built from synthetic/augmented data and real datasets with scrambled or scrubbed metadata so problems stay hard but objectively gradable; general-purpose agents started from a minimal environment and had to fetch their own data and tools. (secondary)
- **Results**: A podcast summary reports Codex CLI (GPT 5.4) and Claude Code (Opus 4.6) exceeded 80% accuracy (unverified). Related verifiable benchmarks: scBench (394 scRNA-seq problems), EpiBench (106 epigenomics problems), GeneBench. (secondary)
- **Implications**: Agents excel when tasks are well-scoped and verifiable.

## 1. TL;DR

- **What**: Agent benchmark paper.
- **Why it matters for the virtual cell**: Tells where to use agents in the roadmap (QC, preprocessing, replication) and where not (open-ended biology).
- **Main claim**: Well-scoped verifiable tasks are solved at high accuracy. (secondary)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Unverified figures; synthetic-ish tasks may be easier than real analysis. (my take) **(my take)**
- What would change my mind: Accuracy on tasks with no verifier.

## 7. Relevance to my research

- Hypotheses worth testing: *agents' accuracy on the E0.x replication tasks tracks the existence of a numeric checker*.

## 8. Related work

[CellForge](./cellforge.md), [Biomni](./biomni.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.04.06.716850v1

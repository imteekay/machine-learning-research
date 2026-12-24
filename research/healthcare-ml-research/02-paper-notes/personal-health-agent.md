# Personal Health Agent (PHA): data-science, domain-expert and coaching sub-agents

> Heydari AA, Gu K, Srinivas V, Yu H, … Liu X, McDuff D, Xu X (Google Research, Google DeepMind, Columbia; 38 authors). *The Anatomy of a Personal Health Agent*. arXiv [2508.20148](https://arxiv.org/abs/2508.20148) v2 (2025-09-18; preprint, not peer-reviewed). Local PDF: not kept (148 pages, about 94 MB). Code: none stated. The paper notes it is a conceptual framework, not a product description.

Conventions: **(paper)** = stated in the paper; **(code)** = read from a repository (none inspected); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration)
- **Evaluation ladder rung(s)**: Rungs 1–2 (benchmarks, expert and user ratings). Consumer wellness, not clinical care.
- **Status**: skimmed (abstract and introduction read from the PDF text, which I extracted and then deleted to avoid committing a 94 MB file; the other roughly 145 pages, including results, were not read)
- **Read on**: 2026-12-24

## 1. TL;DR

- **What** (paper): a multi-agent framework with a data science agent for wearable and record time series, a health domain expert agent, and a health coach agent, derived from an analysis of search and forum queries plus user-centered design.
- **Why it matters for healthcare ML** (my take): the data-science-agent idea (code over personal time series, with population context) is the closest item here to my interest in quantitative analysis tools for clinical data.
- **Main claim** (paper): the most comprehensive evaluation of a health agent to date: 10 benchmark tasks, more than 7,000 annotations and 1,100 hours of expert and user effort. No numeric results in the abstract, and I did not read the results.

## 2–5

Problem, method, data and results were not read beyond the abstract and introduction; I do not record any metric. Next action: re-download the PDF only if a result is needed.

## 6. Critical analysis

- **Limitations (paper)**: not read.
- **Weaknesses I see (my take)**: from the abstract alone, "most comprehensive" is a self-assessment; no baselines are named.
- **What would change my mind**: not assessable at this read depth.

## 7. Relevance to my research

- **Relation to the [research charter](../00-plan/research-proposal.md)**: peripheral (consumer wellness).
- **POC decision**: not warranted. Not read in enough depth, and wearable data and the system are not available.
- **Open hypotheses worth testing**: none.

## 8. Related work

[Psychiatric-intake RL](./psychiatric-intake-rl-simulation.md) shares authors (Galatzer-Levy, Liu, Xu).

## Resources

- arXiv abstract: https://arxiv.org/abs/2508.20148

# ResidencyRL: multi-turn RL for clinical agents in simulated encounters

> Liévin V, Schmidgall S, Strother T, Bijamov A, … Tu T, Racz D, Yang L (Google DeepMind, Google Research, Houston Methodist, Trinity Health, Stanford Oncology Partners; 35 authors). *ResidencyRL: Reinforcement Learning in Simulated Clinical Environments*. arXiv [2608.07418](https://arxiv.org/abs/2608.07418) v2 (v1 2026-08-07; PDF text dated 2026-10-12; preprint, not peer-reviewed). [PDF](../papers/arxiv-2608.07418.pdf) · Code and weights: not released.

Conventions: **(paper)** = stated in the paper; **(code)** = read from a repository (none inspected); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration)
- **Evaluation ladder rung(s)**: Rung 2, with clinician side-by-side review (Rung 3-like, no patients).
- **Status**: skimmed (abstract and introduction read from the PDF text; results tables, benchmarks, appendices read only through a subagent's HTML summary)
- **Read on**: 2026-12-24

## 1. TL;DR

- **What** (paper): online multi-turn RL (up to 60 dialogue turns and 8 tool calls, with a documentation API) of a Gemini model against LLM patient simulators, including adversarial ones, with a structured reward covering diagnosis, management, communication, documentation and safety.
- **Why it matters for healthcare ML** (my take): extends the psychiatry-only recipe in [psychiatric-intake-rl-simulation](./psychiatric-intake-rl-simulation.md) to general encounters, so the same circularity concern applies at larger scale.
- **Main claim** (paper): adversarial diagnostic accuracy 88.0% vs 81.0% for the base model, missed red-flag rate reduced by 31%, blinded clinicians preferred the trained agent in 87.6% of side-by-side comparisons; consistent directional gains on AgentClinic and CRAFT-MD.

## 2. Problem it solves

LLMs do well on static medical benchmarks, but optimizing the whole encounter (history, hypotheses, management, documentation) is underdeveloped; short-horizon dialogue RL optimizes fragments **(paper, abstract)**.

## 3. Method

GRPO-style online RL with simulator patients and an LLM autorater reward in [-3, 3] **(subagent HTML summary; unverified)**. Training corpus of about 57k generated scenarios.

## 4. Data and benchmarks

Held-out telehealth and adversarial sets; AMIE multi-visit benchmark; AgentClinic (MedQA, MIMIC-IV); CRAFT-MD; an oncology set; a 97-item clinician side-by-side **(paper per abstract; sizes from subagent summary, unverified)**. Scenario construction draws on public demographics and DDXPlus conditions.

## 5. Evaluation and results

Baseline is the untrained base model only. The abstract reports 7.0% relative accuracy gain under adversarial conditions and "consistent directional improvements" (not significance) on AgentClinic and CRAFT-MD; the subagent summary lists AgentClinic gains as not significant (p=0.176, 0.079).

## 6. Critical analysis

- **Limitations (paper, via summary)**: text-only, English, US, single visit; management quality judged by an autorater positively biased toward the trained model; adversaries automated; no physical exam; code and weights not released; Alphabet-funded with employee authors.
- **Weaknesses I see (my take)**: reward model and evaluator share a family; "directional" is not "significant"; the headline accuracy change is 7 points on an adversarial set built by the same simulator family.
- **What would change my mind**: replication with an external judge and a strong prompted baseline.

## 7. Relevance to my research

- **Relation to the [research charter](../00-plan/research-proposal.md)**: Phase 5 evidence on training agents, see [I7](../01-foundations/insights-and-open-questions.md#i7-rl-in-simulation-for-clinical-dialogue-gains-are-measured-against-an-evaluator-from-the-same-family-so-they-are-rung-2-evidence).
- **POC decision**: not warranted. Gemini-scale RL, unreleased code, no data.
- **Open hypotheses worth testing**: see the grading-sensitivity audit E4.1 in the roadmap.

## 8. Related work

[Psychiatric-intake RL](./psychiatric-intake-rl-simulation.md), [AMIE Video](./amie-video-realtime-consultations.md), [Gemini 4 in Medicine](./capabilities-of-gemini-4-in-medicine.md).

## Resources

- arXiv abstract: https://arxiv.org/abs/2608.07418

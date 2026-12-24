# AMIE (Video): a Gemini-based multi-agent system for real-time video consultations

> Nagda M, Lee J, Thompson M, … Schaekermann M, Palepu A (Google Research, Google DeepMind; 40 authors, including S. Schmidgall). *Towards Expert-level Medical AI for Real-time Video Consultations*. arXiv [2608.09861](https://arxiv.org/abs/2608.09861) v1 (2026-08-10; preprint, not peer-reviewed). [PDF](../papers/arxiv-2608.09861.pdf) · Code: none stated.

Conventions: **(paper)** = stated in the paper; **(code)** = read from a repository (none inspected); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track), [Phase 5](../00-plan/roadmap.md#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration)
- **Evaluation ladder rung(s)**: Rung 2 (randomized OSCE with actors and simulated scenarios). No real patients.
- **Status**: skimmed (abstract, introduction, headline results from the PDF text; methods detail, ablations and appendices not read in full)
- **Read on**: 2026-12-24

## 1. TL;DR

- **What** (paper): AMIE (Video) is an asynchronous multi-agent system with a low-latency Talker, a Planner and a Perception agent over live audio-video, built on Gemini models.
- **Why it matters for healthcare ML** (my take): shows what a generalist multimodal model can do in a live setting when the architecture hides reasoning latency, and shows the evaluation limits of actor-based OSCEs.
- **Main claim** (paper): in a randomized OSCE (100 scenarios, 15 patient actors, PCPs consulting by video), clinical evaluators rated AMIE (Video) on par or better than PCPs on history-taking, diagnosis, management and physical observation. Overall case-specific rubric 83% vs 68% (p=1.32e-9); top-1 diagnosis 91% vs 77% (p=0.039). Patient actors preferred PCPs for rapport.

## 2. Problem it solves

Text-only medical AI discards audio-visual cues that matter in telehealth; earlier audio-visual efforts had not reached clinician-level performance **(paper, abstract)**.

## 3. Method

Three cooperating agents: Talker (fast dialogue from recent frames), Planner (periodic deeper clinical reasoning), Perception (audio-visual cue log) **(paper; detail from subagent HTML summary, not verified)**. Also a taxonomy and automated evaluations for clinical audio-visual cues.

## 4. Data and benchmarks

100 OSCE scenario packs, 15 patient actors, 20 clinical evaluators; PCP arm of 10 US board-certified PCPs per the Methods (line ~432), although the abstract says 30 PCPs: **an inconsistency inside the paper** that I did not resolve. Dermatology and pediatrics excluded **(paper)**.

## 5. Evaluation and results

Baselines: PCPs by video and AMIE (Text). Mean encounter 8.94 vs 9.30 minutes. AMIE (Video) vs AMIE (Text) overall rubric 83% vs 75% (p=1.19e-8) **(paper, Results)**. Latency figures (21.4 s to 2.6 s per turn) come from the subagent summary, unverified.

## 6. Critical analysis

- **Limitations (paper)**: not ready for deployment; turn-based interaction; fine anatomical precision, subtle affect and high-frequency movements remain weak; actable presentations only; actors younger than typical patients; incomplete blinding (synthetic voice, PCP cameras off).
- **Weaknesses I see (my take)**: PCPs were consulting in an unfamiliar, constrained setting; rubric checklists reward thoroughness, which an AI with no time pressure gets cheaply; actor-based scenarios are scripted.
- **What would change my mind**: a prospective study with real patients and the clinician's usual workflow as comparator.

## 7. Relevance to my research

- **Relation to the [research charter](../00-plan/research-proposal.md)**: Rung-2 evidence for multimodal agentic consults; see [I7](../01-foundations/insights-and-open-questions.md#i7-rl-in-simulation-for-clinical-dialogue-gains-are-measured-against-an-evaluator-from-the-same-family-so-they-are-rung-2-evidence).
- **POC decision**: not warranted. Proprietary Gemini system, no code or data, live audio-video, and no clinical data on hand.
- **Open hypotheses worth testing**: none new beyond the roadmap's clinician-plus-AI vs clinician-alone measurement.

## 8. Related work

[Capabilities of Gemini 4 in Medicine](./capabilities-of-gemini-4-in-medicine.md); [ResidencyRL](./residencyrl.md); AMIE text work (Tu et al. 2024).

## Resources

- arXiv abstract: https://arxiv.org/abs/2608.09861

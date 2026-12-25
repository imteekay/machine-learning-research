# Healthcare Machine Learning Research

**North star**: move clinical medicine and health systems forward with rigorous, clinically grounded machine learning across multiple complementary research avenues — anchored by **generalist and multimodal medical foundation models** (such as Gemini 4 and open-weight medical VLMs like MedGemma), alongside **specialist clinical models**, **longitudinal EHR trajectory modeling**, **agentic clinical workflows & verification**, and **real-world clinical validation & bio-to-clinic translation**.

Details on the open multi-avenue research charter, working hypotheses (H1–H5), four-rung evidence standards, and bridge to [`virtual-cell-research`](../virtual-cell-research/README.md) are in [`00-plan/research-proposal.md`](./00-plan/research-proposal.md).

## Folder Layout

The numbered folders follow the research loop: **plan → learn → read papers → catalogue data → run experiments → log**.

| Folder / file | What goes here |
| --- | --- |
| [`00-plan/`](./00-plan/) | Research charter, Phases 0–6 roadmap, and codebase/resource study guide |
| [`01-foundations/`](./01-foundations/) | Domain primers on clinical modalities, failure modes, and cross-paper synthesis |
| [`02-paper-notes/`](./02-paper-notes/) | One evidence-tagged note per paper. Start from [`_template.md`](./02-paper-notes/_template.md) |
| [`03-data/`](./03-data/) | Catalogue of clinical datasets, registries, and frontier benchmarks (metadata only — never PHI) |
| [`04-experiments/`](./04-experiments/) | Pre-registered experiments (`E<id>-<slug>/`). Start from [`_template.md`](./04-experiments/_template.md) |
| [`papers/`](./papers/) | Downloaded source PDFs specific to this hub (existing repo PDFs under `../../papers/` remain in place and are linked relatively) |
| [`research-log.md`](./research-log.md) | Dated log of progress, verified findings, POC decisions, and next steps, newest first |

## Index

### 00-plan: Charter, roadmap, and study guide

| File | Purpose |
| --- | --- |
| [research-proposal.md](./00-plan/research-proposal.md) | Multi-avenue Research Charter (Tracks A–D + Cross-Cutting), working hypotheses H1–H5, four-rung evaluation ladder, and bridge to `virtual-cell-research` |
| [roadmap.md](./00-plan/roadmap.md) | Phases 0–6 + Cross-Cutting Tracks with concepts, readings mined from the repo, milestones, falsifiable experiments (`EX.Y`), and exit checks |
| [study-guide.md](./00-plan/study-guide.md) | 6-step clinical codebase study protocol, study order at a glance, and per-phase books, courses, papers, and local repos/notebooks |
| [practice-guide.md](./00-plan/practice-guide.md) | How to practice each phase: recall questions, from-memory drills, exit tests, tracker |

### 01-foundations: Primers and synthesis

| File | Purpose | Roadmap phase |
| --- | --- | --- |
| [healthcare-ml-foundation.md](./01-foundations/healthcare-ml-foundation.md) | Clinical scales (cell to health system), imaging/EHR/SUS modalities, modeling paradigms, failure modes checklist, and four-rung ladder | 0, 1, all |
| [insights-and-open-questions.md](./01-foundations/insights-and-open-questions.md) | Cross-paper synthesis with High/Medium/Low confidence rubric (`I1`–`I7`), active tensions, ranked experiment queue, and verify-first papers | all |

### 02-paper-notes: Paper deep dives

| Note | Paper | Roadmap phase |
| --- | --- | --- |
| [capabilities-of-gemini-4-in-medicine.md](./02-paper-notes/capabilities-of-gemini-4-in-medicine.md) | *Capabilities of Gemini 4 in Medicine* (Google DeepMind et al., Dec 2026) · [PDF](./papers/capabilities-of-gemini-4-in-medicine.pdf) | 4, 5, 6 |
| [psychiatric-intake-rl-simulation.md](./02-paper-notes/psychiatric-intake-rl-simulation.md) | *Training language models in simulation for psychiatric intake* (arXiv 2610.40476, preprint; skimmed) · [PDF](./papers/arxiv-2610.40476.pdf) | 5, 6 |
| [residencyrl.md](./02-paper-notes/residencyrl.md) | *ResidencyRL: Reinforcement Learning in Simulated Clinical Environments* (arXiv 2608.07418 v2, preprint; skimmed) · [PDF](./papers/arxiv-2608.07418.pdf) | 5 |
| [amie-video-realtime-consultations.md](./02-paper-notes/amie-video-realtime-consultations.md) | *Towards Expert-level Medical AI for Real-time Video Consultations* (arXiv 2608.09861, preprint; skimmed) · [PDF](./papers/arxiv-2608.09861.pdf) | 4, 5 |
| [gemma-4-technical-report.md](./02-paper-notes/gemma-4-technical-report.md) | *Gemma 4 Technical Report* (arXiv 2607.02770, general-purpose; skimmed) · [PDF](./papers/arxiv-2607.02770.pdf) | 4 |
| [medgemma-nature-medicine-supplement.md](./02-paper-notes/medgemma-nature-medicine-supplement.md) | Supplement to *An open vision-language model for diverse medical applications* (Nature Medicine 2026; main article not read) · [PDF](./papers/medgemma-nature-medicine-2026-supplementary.pdf) | 4 |
| [personal-health-agent.md](./02-paper-notes/personal-health-agent.md) | *The Anatomy of a Personal Health Agent* (arXiv 2508.20148 v2; abstract and introduction only, PDF not kept) | 5 |

Template: [`02-paper-notes/_template.md`](./02-paper-notes/_template.md)

### 03-data: Datasets and benchmarks

| File | Purpose |
| --- | --- |
| [datasets.md](./03-data/datasets.md) | Clinical imaging, longitudinal EHR, Brazilian SUS / Onco-360, frontier agentic benchmarks (12 suites), and bio-to-clinic datasets with split & governance caveats |

### 04-experiments: Pre-registered experiments

| File | Purpose |
| --- | --- |
| [README.md](./04-experiments/README.md) | Index of planned and completed experiments (`E0.1`–`E6.1`) |
| [LEARNINGS.md](./04-experiments/LEARNINGS.md) | Cross-experiment verified learnings ledger |
| [_template.md](./04-experiments/_template.md) | Pre-registration template (Hypothesis, Null, Splits, Baselines, Calibration, Subgroup slices, Success Criterion) |

## Suggested Reading Order

1. Start with [`00-plan/research-proposal.md`](./00-plan/research-proposal.md) for the multi-avenue north star and hypotheses.
2. Read [`01-foundations/healthcare-ml-foundation.md`](./01-foundations/healthcare-ml-foundation.md) for modalities, failure modes, and the four-rung evidence ladder.
3. Read [`02-paper-notes/capabilities-of-gemini-4-in-medicine.md`](./02-paper-notes/capabilities-of-gemini-4-in-medicine.md) and [`01-foundations/insights-and-open-questions.md`](./01-foundations/insights-and-open-questions.md) for the current late-2026 anchor synthesis.
4. Pick your active phase in [`00-plan/roadmap.md`](./00-plan/roadmap.md) and pair it with [`00-plan/study-guide.md`](./00-plan/study-guide.md).

## Conventions

- **Evidence tagging**: every paper note distinguishes **(paper)** (stated in the paper), **(code)** (inspected directly in a repository), and **(my take)** (personal inference or critique).
- **Confidence rubric**: insights in `01-foundations/insights-and-open-questions.md` are tagged **High**, **Medium**, or **Low** by the weakest link in the cited evidence.
- **Pre-registered experiments**: every experiment writes Hypothesis, Null, Splits, Strong Baselines, and Success Criterion *before* running code, and includes a negative control or error-free control when relevant.
- **No PHI in git**: clinical data live outside the repository; `03-data/` stores metadata, access paths, and leakage notes only.
- **Session logging**: append a short newest-first entry in [`research-log.md`](./research-log.md) after every paper deep dive or experiment run.

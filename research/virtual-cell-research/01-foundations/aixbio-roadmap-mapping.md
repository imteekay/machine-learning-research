# AIxBio beginner roadmap: what it adds to this research

**Source**: "So You Want to Start AIxBio … (Complete Roadmap)", a public Notion page. It is written for wet-lab biologists (graduate students, postdocs) who want to start AI-for-biology research. Read on 2026-12-27.
**Evidence level**: an unfinished beginner roadmap. Two sections ("How to Read ML Papers", "Following Trend") are stubs, and the last part (a collaboration project idea) is marked members-only and is idea-incubation. Its six cited references are in this repo as skimmed notes (see below).

**Verdict**: the virtual-cell program is far deeper than this page. The page is useful for four things, listed below, and is deliberately not copied.

## Page section → repo coverage

| Page section | What it teaches | Where the repo covers it | Action |
| --- | --- | --- | --- |
| Python basics, Colab, vibe coding | Programming on-ramp | [skills.md](../../../skills.md), [learning-path.md](../../../learning-path.md) | None |
| Math for ML (linear algebra, calculus, stats; then information theory, graphs, optimization, Fourier) | Prioritized math, tied to ML use | [math.md](../../../math.md), [Phase 0](../00-plan/roadmap.md#phase-0-foundations) math concepts | None. The page's ordering rule (core three first, others on demand) matches the repo |
| Deep learning: perceptron → MLP → backprop → PyTorch, with a NumPy-only build | Mechanics before frameworks | Phase 0 ML concepts (no build step) | **Add** a "from-scratch ladder" to the Phase 0 milestone |
| LLMs: tokenization, embeddings, Transformer, GPT-2 reimplementation, fine-tuning, distillation, quantization, Hugging Face | LLM mechanics by rebuilding | [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), E2.1, E2.2, E2.6 | **Add** an optional GPT-2 reimplementation prerequisite to Phase 2 |
| AIxBio landscape: drug discovery, foundation models, perturbation models, virtual cell, lab automation | Field map | Phases 2, 4, 6 | **Add** three Phase 6 "generate and design" references and two orientation readings |
| Challenges and limitations (hype, data scarcity) | Critical stance | Evaluation Science track, [insights-and-open-questions](./insights-and-open-questions.md) | None. The repo goes further (baselines, leakage, calibrated metrics) |
| Identify the gap (big picture, critical thinking, arguments, good questions) | Research-question formation | [The Craft of ML Research](../../craft-of-research/the-craft-of-ml-research.md) | **Add** a short "build the big picture first" drill |
| OmiXHub (remote, supervised, open research group; Kaggle-style co-authorship) | Collaboration model | "Find your people" section of the craft doc | **Add** the pattern as an example |

## What the page adds

1. **Six references** now in [02-paper-notes](../02-paper-notes/): [AI Bytes](../02-paper-notes/ai-bytes-nature-methods.md), [Ma & Zou](../02-paper-notes/biological-foundation-models-ma-zou.md), [de novo protein design review](../02-paper-notes/de-novo-protein-design-review-2026.md), [DNA → expression review](../02-paper-notes/dna-to-expression-deep-learning-review.md), [self-driving labs review](../02-paper-notes/self-driving-labs-review.md), [Stanford RNA 3D Folding](../02-paper-notes/stanford-rna-3d-folding-kaggle.md). Five are metadata-only (publisher pages were unreachable). The RNA competition paper has its abstract.
2. **Prediction → generation framing**. The page describes the field's shift from predicting properties of existing molecules to generating new candidates. In this repo, Phases 2–5 are prediction (embed, predict responses). Phase 6 is where generation and closed-loop experiment selection appear. The new Phase 6 readings make that boundary explicit.
3. **From-scratch builds as understanding checks** (NumPy MLP, Transformer and GPT-2 reimplementation), which the roadmap lacked.
4. **Open collaboration pattern**: blind competitions and shared preprints as a route to contribute, with Serratus-style remote research as precedent.

## What the page lacks that this research needs

- No baselines-first discipline or evaluation design. The repo's central lesson (simple linear or template baselines often match learned models) is absent from the page. The page's own linear-baseline citation is the only trace of it.
- No causal framing. Perturbation prediction is a counterfactual claim, and the page treats it as another prediction task.
- No data issues: batch effects, donor leakage, privacy of patient single-cell data.
- No clinical or regulatory layer.
- No falsifiable experiments with exit criteria. This is the main structural gap relative to the roadmap's Experiments & Hypotheses subsections.

## Prediction → generation, mapped

| Stage | Question | Roadmap phase | Example in repo |
| --- | --- | --- | --- |
| Represent | What is this cell's state? | 2, 3 | E2.1, E3.x |
| Predict | What happens if I perturb it? | 4 | Phase 4 experiments |
| Generate | What should I make or test next? | 6 | E6.3, E6.5, E6.7 |
| Execute | Run it, read the result, update | 6 (simulated) | closed loop; [self-driving labs review](../02-paper-notes/self-driving-labs-review.md) for the real thing |

## Not adopted, and why

- Rust vs Python discussion: out of scope for the research goal.
- Funding and sponsorship plan of the page's author: a personal project, not a research input. Only the collaboration pattern was extracted.
- Python, Colab and basic-math tutorials: the repo already covers these in more depth.

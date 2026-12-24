# Insights and Open Questions: Cross-Paper Synthesis

> Living synthesis of [`../02-paper-notes/`](../02-paper-notes/), verified local technical reports in [`../../../papers/`](../../../papers/), and future pre-registered experiments in [`../04-experiments/`](../04-experiments/README.md). This is a map of what the evidence jointly suggests, not settled clinical fact.
>
> **How to read confidence.** Each insight carries a confidence tag reflecting the *weakest link of the linked evidence*, not how plausible the idea sounds:
> - **High**: supported by at least one full-text read and/or local code/experiment verification, with consistent direction across sources.
> - **Medium**: supported by a single full-text paper/technical report, or partial/exploratory evidence with explicit caveats.
> - **Low**: based on abstracts, secondary notes, or `(my take)` extrapolation. Treat as a working hypothesis.

Roadmap: [`../00-plan/roadmap.md`](../00-plan/roadmap.md) · Research Charter: [`../00-plan/research-proposal.md`](../00-plan/research-proposal.md)

## Contents

1. [Cross-cutting insights](#1-cross-cutting-insights)
2. [Contradictions and tensions](#2-contradictions-and-tensions)
3. [Ranked falsifiable hypotheses and queued experiments](#3-ranked-falsifiable-hypotheses-and-queued-experiments)
4. [Open questions and verify-first reading queue](#4-open-questions-and-verify-first-reading-queue)
5. [Index of `01-foundations/`](#5-index-of-01-foundations)

---

## 1. Cross-cutting insights

### I1. Unspecialized generalist frontier models now match or surpass prior specialized medical paradigms on broad clinical workflows — *when paired with portfolio routing and tools*

**Intuition.** Earlier medical AI systems required domain-specific fine-tuning or custom modality encoders (Med-PaLM, Med-Gemini). By late 2026, unspecialized frontier portfolios achieve competitive or leading performance across EHR/FHIR agents, long scanned records, telehealth, and medical imaging — provided you route workloads across model/effort tiers and give models code/API tools.

**Why it matters.** It shifts where research leverage lives: away from training monolithic bespoke encoders for every modality, toward **routing, verification, tool grounding, and clinical validation** — while leaving open where compact local specialists still dominate on privacy, latency, or structured local EHRs.

**Evidence.**
- [capabilities-of-gemini-4-in-medicine.md](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) (full text): without task-specific fine-tuning, Gemini 4 Neon leads 7/12 benchmarks (67.05% macro-avg; 7/7 External-7 at 63.54% vs Opus 5.5 60.15%, $p=0.016$), while Gemini 4 Helium reaches 65.14% at 4.3–6.1× lower cost than Opus 5.5.
- Contrast with [MedGemma 1.5 Technical Report](../../../papers/medgemma/TECHNICAL_REPORT.md) (full local report): a single unchanged 4B open architecture + frozen MedSigLIP reaches CT/MRI/WSI/CXR/doc capabilities purely through input representation engineering (multi-channel HU windowing, 85-slice / 126-patch caps) + distillation + medical RL — showing compact local adaptation remains viable when hospital firewalls forbid commercial APIs.

**Confidence: Medium** (single full-text vendor report for Gemini 4 without local specialist ML baselines; full local report for MedGemma 1.5).

### I2. High per-step accuracy masks a steep last-mile reliability cliff in autonomous clinical workflows

**Intuition.** Multi-step clinical and administrative tasks fail conjunctively: getting 90% of individual checkpoints right across dozens of sub-checks yields ~50% strict `pass@1`, and getting 85% of criteria right on complex multi-file deliverables yields ~20% `pass@1`.

**Why it matters.** Benchmarking sub-check averages creates dangerous optimism about autonomous agents. Safe deployment requires decomposing workflows into human-verified checkpoints or deterministic validators rather than end-to-end autonomy.

**Evidence.**
- [capabilities-of-gemini-4-in-medicine.md](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) (full text, §3.2): on `HealthAdminBench v2`, models pass 90–92% of 1,698 individual checks yet max out at 55.6% strict `pass@1`; on `DAYJOB: Healthcare`, 83–86% single-criterion pass rate collapses to at most 23.3% strict `pass@1`.
- Same source (§4.4–4.5): in offline partner pilots, Abridge's inpatient agent surfaced real chart contradictions yet omitted a post-ECT lithium restart step; Practo's agent caught 23/30 planted Rx errors yet still missed 7/30 including a QT-prolonging drug-drug interaction.

**Confidence: High** (replicated across two independent external agentic benchmarks and two independent partner audits in the full-text report).

### I3. Evaluation protocol artifacts (length/turn penalties, refusals, cache assumptions, and leakage) can invert model rankings by more than the gap between models

**Intuition.** Small leaderboard margins (1–4 points) are often smaller than swings caused by response-length normalization, turn caps, API safety refusals, tokenizer differences, or patient/temporal leakage.

**Why it matters.** Comparing papers or checkpoints on headline scores without inspecting grading formulas, refusal rates, and split hygiene produces illusory progress.

**Evidence.**
- [capabilities-of-gemini-4-in-medicine.md](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) (full text, §3.3–3.5): length scaling dropped peak Neon by 16.2 pts on `EM Cases` (73.9% -> 57.7%, below medium Neon 60.0%) and penalized the Antigravity harness by 20–66 pts; peak Opus 5.5 lost ~4.4 pts on `HealthBench Pro` from $>14\times$ verbosity growth and suffered an 11.0% safety refusal rate on `EM Cases`; premature closure at 11.7 turns cost Neon 12.5 pts on `AMIE Multimodal`; Anthropic's tokenizer generated 1.54× as many tokens on identical `MLCR v1.1` OCR text.
- [AI for Medical Diagnosis README](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md) (local course notes): patient overlap across train/test splits leaks patient identity and inflates diagnostic scores; label-destroying flips corrupt CXR labels.
- [Sybil Technical Report](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md) (local code-anchored report): subtle data-contract bugs (e.g., `slice_location` vs `img_position` schema mismatch, un-ordered PNG slice stacks, or dropping censoring masks) silently distort survival risk estimates.

**Confidence: High** (multiple independent full-text and code-anchored sources).

### I4. Independent critique and code execution drive large gains on hard reasoning and precision perception — while naïve retrieval inside an agent harness has diminishing marginal returns

**Intuition.** Giving a frontier model an independent Critic and Python execution lets it challenge flawed clinical premises and measure pixels directly (e.g., ECG intervals). Adding an uncleaned SQL literature store *on top* of an already strong multi-agent harness adds little rubric gain while multiplying token cost and verbosity.

**Why it matters.** Harness engineering should prioritize **structured verification and programmatic tools** before heavy raw-text RAG, and must measure latency/verbosity trade-offs explicitly.

**Evidence.**
- [capabilities-of-gemini-4-in-medicine.md](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) (full text, §3.5): on 1,426 tasks (unpenalized), the Antigravity Multi-Agent Harness alone added **+6.6 to +9.3 pts** ($p<0.001$), led by flawed-premise prompts (+13.9 to +21.5 pts) and 12-lead ECGs (+11.4 to +13.7 pts, with Python measurement code written in 50% of audited Argon ECG runs). Adding SQL literature retrieval inside the harness added only +0.4 to +1.3 pts (significant only for Carbon, $p=0.03$) while raising cost 5–9× ($1.74–$6.66/task).

**Confidence: Medium** (single within-family study on Gemini 4 Neon/Carbon/Hydrogen without length penalties or external model comparators).

### I5. Tool execution does not eliminate narrative transcription errors or cross-assay miscalibration

**Intuition.** Even when an agent executes exact computational tools (BAM/VCF queries, wet-lab priors) and arrives at the right qualitative clinical/scientific conclusion, its natural-language synthesis can still misquote numbers, dates, and citations, or produce severely overconfident quantitative predictions across mismatched experimental assays.

**Why it matters.** Trusting prose reports generated by tool-using agents is unsafe without **deterministic structured bindings** (pulling every reported metric/citation directly from verified tool objects) and **out-of-distribution uncertainty calibration**.

**Evidence.**
- [capabilities-of-gemini-4-in-medicine.md](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) (full text, §4.2–4.3): in the Gamow/NICUnet & Northwell genomics audits, Carbon isolated the right `LHX1` and `TBX20` variants yet misstated read-depth ratios, strand counts (6/5 vs 9/2), VCF allele shares, and misdated a June 2025 ClinVar entry to 2022. In the Broad MelanomaBox wet-lab screen, Carbon nominated an effective 3-drug combo (43.26% viability) yet forecast 22.6% (90% PI 15.8–31.4%, off by 20.7 pts) due to growth-arrest vs ATP-assay mismatch and circular self-confirmation.

**Confidence: Medium** (two independent external partner audits in a single report, on an earlier Carbon checkpoint).

### I6. Data-contract, demographic, and regulatory bottlenecks remain the primary barriers to clinical impact

**Intuition.** From 2017 reviews through 2026 technical reports, the hardest problems remain continuous hospital data sharing, cohort demographic diversity, calibration under site shift, and prospective regulatory evidence.

**Evidence.**
- [AI in Healthcare: Past, Present and Future README](../../../papers/artificial-intelligence-in-healthcare-past-present-and-future/README.md) (local notes): flags regulatory standards and lack of continuous data-sharing incentives as the two core hurdles.
- [Sybil Technical Report](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md): NLST training cohort is 2002–2004 and 92% White, motivating external validation in MGH and CGMH (Taiwan) and careful local recalibration.
- [Onco-360 Foundation](../../virtual-cell-research/03-data/onco-360-foundation.md): highlights Brazil's SUS fragmentation across SIH/SIA/SIM/SISCAN and the gap between public administrative registries and rich clinical/molecular data.

**Confidence: High** (convergent across historical surveys, code-anchored clinical models, and local Brazilian health-system analyses).

---

### I7. RL in simulation for clinical dialogue: gains are measured against an evaluator from the same family, so they are Rung 2 evidence

**Intuition.** Two 2026 Google papers train a Gemini model with multi-turn GRPO against LLM-simulated patients and score it with an LLM autorater: [psychiatric intake](../02-paper-notes/psychiatric-intake-rl-simulation.md) and [ResidencyRL](../02-paper-notes/residencyrl.md). Both report gains over the untrained base model, with a smaller human or out-of-family check. A third system, [AMIE (Video)](../02-paper-notes/amie-video-realtime-consultations.md), is evaluated in an actor-based OSCE.

**Evidence.**
- Psychiatry (arXiv 2610.40476, abstract): 76.7% of 60 matched pairs preferred, under-triage 12.9% vs 30.5%, but comprehensive appropriate treatment in only 46.7% of human-evaluated encounters and a critical question omitted in 60.6% of simulated intakes. Comparator: the base model only.
- ResidencyRL (arXiv 2608.07418, abstract): adversarial diagnostic accuracy 88.0% vs 81.0%, side-by-side clinician preference 87.6%. Directional, not necessarily significant, gains on external benchmarks (summary, unverified).
- AMIE (Video) (arXiv 2608.09861): rubric 83% vs 68% for PCPs by video; the abstract says 30 PCPs while the Methods say 10 (unresolved inconsistency).

**Why it matters.** Simulator, reward and automated judge sharing a model family make improvements partly self-referential; real patients, strong prompted baselines and an external judge are the missing rungs (see [I3](#i3-evaluation-protocol-artifacts-lengthturn-penalties-refusals-cache-assumptions-and-leakage-can-invert-model-rankings-by-more) on protocol artifacts).

**Open question.** Do the gains survive an out-of-family autorater and a strong prompted frontier baseline?

**Confidence: Low to Medium**: three preprints, all from one group, abstracts and headline numbers read, methods and appendices not; no independent replication.

---

## 2. Contradictions and tensions

1. **Generalist frontier APIs vs. locally trained EHR / compact open specialists**:
   - *Side A*: Gemini 4 Neon/Helium excel across 12 clinical suites zero-shot (`capabilities-of-gemini-4-in-medicine.md`).
   - *Side B*: JAMIA 2025 (queued in Phase 3) reports locally trained ML models outperform LLMs on structured clinical prediction tasks, and MedGemma 1.5 shows 4B open models handle 3D CT/MRI/WSI inside hospital firewalls (`papers/medgemma/TECHNICAL_REPORT.md`).
   - *Resolution needed*: Read JAMIA 2025 in full text and compare local GBDTs vs frontier SQL/FHIR agents on matched EHR tasks (`ClinSeek` / MIMIC-IV) under privacy and cost constraints.
2. **Verbosity & deliberation depth vs. clinical conciseness**:
   - Raising reasoning effort or adding multi-agent verification improves unadjusted completeness (`EM Cases` Neon 73.9%; Antigravity +6.6–9.3 pts), yet triggers harsh penalties under clinician-preferred conciseness rules (2,000-char target) and raises latency/cost 5–9×.
   - *Resolution needed*: Test separating *internal verification depth* from *concise clinician-facing synthesis* (queued in `E4.1` / `E5.1`).
3. **High benchmark performance vs. unmeasured false-positive rates in real workflows**:
   - Practo's pilot (§4.5) measured planted prescription error recall (23/30 = 76.7%) without error-free control prescriptions — leaving alert-fatigue false-positive rate completely unknown.

---

## 3. Ranked falsifiable hypotheses and queued experiments

Synced with [`../00-plan/roadmap.md`](../00-plan/roadmap.md) and [`../04-experiments/README.md`](../04-experiments/README.md):

| Rank | ID | Question | Target Hypothesis | Status |
| --- | --- | --- | --- | --- |
| 1 | **E0.1** | How much does random vs. patient-grouped splitting inflate CXR AUROC and corrupt calibration/PPV? | Charter H1 | planned |
| 2 | **E4.1** | How strongly do length penalties and refusal scoring flip model rankings on open clinical Q&A rubrics? | Charter H4 | planned |
| 3 | **E5.1** | Does an independent Critic + deterministic check catch planted clinical/Rx errors *without* inflating false positives on clean control orders? | Charter H4 | planned |
| 4 | **E3.1** | On structured longitudinal tabular clinical prediction with strict time cutoffs, does a locally tuned GBDT match or beat zero-shot LLM prompting? | Charter H2 | planned |
| 5 | **E1.1** | How severely does site/temporal shift degrade discrimination and calibration on public clinical data, and how much does local recalibration recover? | Charter H1 | planned |
| 6 | **E2.1** | Does a 2D slice-aggregated pretrained backbone with proper HU windowing capture prognostic signal without leakage? | Charter H3 | planned |
| 7 | **E6.1** | Does a simple drift + subgroup-equity monitor detect synthetic hospital shift before calibration collapses? | Charter H5 | planned |

---

## 4. Open questions and verify-first reading queue

Papers already referenced in [`../00-plan/roadmap.md`](../00-plan/roadmap.md) that should be read in full text next to raise confidence on key tensions:

1. **Locally trained ML vs. LLMs on clinical prediction** (*JAMIA*, 2025) — directly tests Tension #1 (Phase 3).
2. **The myth of generalisability in clinical research and machine learning in health care** (Futoma et al., *Lancet Digital Health*, 2020) — anchors Phase 0 & Phase 6 shift framing.
3. **Clinician–VLM collaboration in radiology report generation** ([local PDF](../../../papers/collaboration-between-clinicians-and-vision–language-models-in-radiology-report-generation/paper.pdf)) — tests Rung 3/4 human-AI teaming dynamics (Phase 5).
4. **Generalist vs. specialist tuning (`arXiv:2311.16452`) & Med-Gemini (`arXiv:2404.18416`)** — traces the exact 2023 -> 2026 shift toward Gemini 4 (Phase 4).
5. **DT-Transformer (`arXiv:2605.14227`) & EHR FM for early pancreatic cancer** — assesses longitudinal trajectory foundation models (Phase 3).

---

## 5. Index of `01-foundations/`

- [`healthcare-ml-foundation.md`](./healthcare-ml-foundation.md) — Core primer on clinical scales, modalities, modeling paradigms, failure modes, and the four-rung evidence ladder.
- [`insights-and-open-questions.md`](./insights-and-open-questions.md) — This cross-paper synthesis, tensions, and ranked experiment queue.

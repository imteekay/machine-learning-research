# Capabilities of Gemini 4 in Medicine: generalist frontier portfolios, cost-accuracy scaling, agentic workflows, and real-world safety audits

> Samuel Schmidgall, Valentin Liévin, Lin Yang, Ningren Han, Anil Palepu, Wei-Hung Weng, … Vivek Natarajan, Meet Shah† & Tao Tu† (Google DeepMind, Google Research, Google for Health, Google, Stanford University, Gamow Labs, CHOP, Mount Sinai, Cohen Children's Medical Center / Northwell, Broad Institute / Harvard, Abridge, Practo, Johns Hopkins University). *Capabilities of Gemini 4 in Medicine*. Technical Report (2026-12-22). [PDF](../papers/capabilities-of-gemini-4-in-medicine.pdf) · Source URL: [gstatic.com/medpalm/capabilities_of_gemini_4_in_medicine.pdf](https://www.gstatic.com/medpalm/capabilities_of_gemini_4_in_medicine.pdf) · Code: not released (proprietary evaluation pipelines & Antigravity harness; public API models).

Conventions: **(paper)** = stated in the paper; **(code)** = read from a repository (none inspected / harness closed); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4 (Generalist & Multimodal Medical FMs)](../00-plan/roadmap.md#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track) (anchor paper), [Phase 5 (Clinical Reasoning, Agentic Workflows & Collaboration)](../00-plan/roadmap.md#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration), and [Phase 6 (Clinical Validation & Safety)](../00-plan/roadmap.md#phase-6-clinical-validation-deployment-safety-and-bio-to-clinic-translation)
- **Evaluation ladder rung(s)**: Rungs 1–3 (controlled benchmarks, multi-agent simulation/verification harness, exploratory partner workflow pilots & audits); explicitly leaves Rung 4 (prospective clinician-in-the-loop trials) as the next gate before clinical deployment.
- **Status**: read (full 49-page PDF text read verbatim, including Sections 1–6, Tables 1–2, Figures 1–10 captions/labels, and Appendices A–E with Tables A.1, B.1–B.3, D.1).
- **Read on**: 2026-12-24

## 1. TL;DR

- **What** (paper): A systematic evaluation of four unspecialized **Gemini 4** foundational research models (**Neon**, **Carbon**, **Helium**, **Hydrogen**) alongside **Claude Opus 5.5** and **GPT-6 Astra** across three reasoning-effort levels (18 configurations) on **12 clinical benchmarks (11,359 unique tasks, 23 specialty/domain groups)** spanning live EHR/portal agents, scanned long charts, audio-visual telehealth, and specialist imaging — plus a within-family **Antigravity multi-agent + code + literature harness** study (1,426 tasks) and **six exploratory partner case studies** with post-run safety audits.
- **Why it matters for healthcare ML** (my take): It marks a structural inflection point from 2023–2024 specialized medical models (Med-PaLM, Med-Gemini) to **unspecialized generalist frontier portfolios + workload-aware effort routing + tool/code execution**. Equally valuable is what it exposes about *failure modes*: (1) high sub-check accuracy masks a severe last-mile `pass@1` cliff in autonomous workflows; (2) benchmark rankings shift under length/turn penalties, endpoint refusals, and tokenizer/caching rules; and (3) every real-world partner audit still found concrete factual, calibration, or care-plan slips requiring deterministic checks and clinician oversight.
- **Main claim** (paper): Without task-specific fine-tuning or custom modality encoders, Gemini 4 leads **10 of 12** benchmarks at peak effort and forms the entire **8-point empirical cost-accuracy Pareto frontier** ($0.06–$0.92/task): Neon achieves the highest 12-benchmark macro-average (67.05%) at 2.6× lower estimated cost than Opus 5.5 (~1.9× under equalized caching), and Helium (65.14%) matches Opus 5.5 (64.15%) at 6.1× lower provisional cost (~4.3–4.4× cache-equalized). Multi-agent critique and Python code execution add +6.6 to +9.3 points on unpenalized consultations, while partner studies show real utility alongside errors that forbid unverified clinical use.

## 2. Problem it solves

(paper, §1) Physician AI adoption in the US jumped from 38% (2023) to 81% (2026) (AMA 2026), and clinicians increasingly query AI for treatment and management rather than static diagnosis. Yet prior medical LLM evaluations leaned heavily on static exam questions (e.g., MedQA) and domain-fine-tuned systems (Med-PaLM, Med-Gemini), while randomized clinical trials of diagnostic support and ambient scribes show mixed results and persistent automation bias (Goh et al. 2024, 2025; Lukac et al. 2025; Qazi et al. 2026). The report addresses three coupled evidence gaps:

1. **Workflow breadth without specialization**: can generalist frontier models execute interactive EHR/portal workflows, long scanned chart review, and multimodal telehealth/imaging without custom fine-tuning or bespoke encoders?
2. **Cost-accuracy & effort scaling**: how do accuracy, tool exploration, and API cost trade off across controllable reasoning-effort budgets?
3. **Verification & real-world robustness**: do single-call outputs hold up under independent multi-agent critique, code execution, noisy real-world clinical/scientific inputs, and post-run safety audits?

## 3. Method

(paper, §2.1, §3.5, Appendices B–E)

1. **Evaluated model portfolio (18 configurations, Table 1)** — zero task-specific fine-tuning, identical harnesses/tools/prompts per benchmark:
   - **Gemini 4 Neon** (Nov 2026; high-depth variant adapting Carbon): `low`, `medium`, `xhigh` (peak); `$3.00 / $0.15 / $15.00` per 1M input / cached / output tokens.
   - **Gemini 4 Carbon** (Nov 2026; general frontier): `low`, `medium`, `max` (peak); `$4.00 / $0.20 / $20.00`.
   - **Gemini 4 Helium†** (Dec 2026; updated fast/efficient tier): `low`, `medium`, `high` (peak); provisional Hydrogen pricing `$1.50 / $0.075 / $7.50`.
   - **Gemini 4 Hydrogen†** (Nov 2026; prior fast/efficient tier): `low`, `medium`, `high` (peak); `$1.50 / $0.075 / $7.50`.
   - **Claude Opus 5.5** (Sep 2026; Anthropic API): `low`, `medium`, `max`; `$4.00 / $0.20 / $20.00`.
   - **GPT-6 Astra** (Sep 2026; OpenAI API): `low`, `medium`, `max`; `$10.00 / $1.00 / $50.00`.
   - *Note*: An earlier deprecated **Gemini 4 Argon** checkpoint was excluded from the main 12-benchmark suite but appears in three partner pilots (§4.1, §4.4, §4.5) and exploratory Antigravity trajectory audits (Fig. 7).
2. **Grader calibration & refusal logging (§2.1, Appendix D)**:
   - Because Helium arrived in Dec 2026, Helium and a matched calibration run of Hydrogen (marked `†`) used updated Dec 2026 automated graders on 4 suites (`HealthBench Professional`, `EM Cases`, `Specialist Multimodal`, `ClinSeek`). On Hydrogen, Dec graders scored 0.43–0.93 percentage points stricter than Nov graders (making Helium comparisons vs Nov baselines conservative).
   - Explicit API refusals were logged separately and scored at 0 (Opus 5.5 refused 0.5–1.1% overall, peaking at 11.0% on `EM Cases`; audited Gemini 4 and GPT-6 Astra runs had 0%).
3. **Standardized cost accounting & cache sensitivity (Appendix C)**:
   - $C = (T_{\text{in}} p_{\text{in}} + T_{\text{cache}} p_{\text{cache}} + (T_{\text{think}} + T_{\text{vis}}) p_{\text{out}}) / 10^6$.
   - Single-turn benchmarks assume $T_{\text{cache}} = 0$. Multi-turn primary estimates use provider-logged cache rates for external models (85.7% mean for Opus 5.5) vs a standardized 96% cache share for Gemini 4 — supplemented by equalized-cache sensitivity checks at both 96% and 85.7%.
4. **Antigravity multi-agent orchestration + code + literature harness (§3.5, Figs. 6–7)**:
   - Sandboxed workspace with shell, Python execution, image/file viewing, and three generic roles (no benchmark-specific prompts): **Orchestrator** (plans, executes code, writes final draft), **Researcher subagents** (save retrieved evidence to shared notes), and **Independent Critic** (audits draft against inputs and notes).
   - Exposed an MCP server with **887,598** peer-reviewed articles/guidelines/care plans + **225,380** US FDA drug labels queried via raw SQL and full-text search (no text cleaning, embeddings, or semantic reranking), allowing agents to view original PDF pages, figures, and tables as images.
   - Four arms tested within-family on peak-effort Neon, Carbon, and Hydrogen across `EM Cases`, `Specialist Multimodal`, and `HealthBench Professional` (1,426 tasks, **non-length-penalized** rubric scores; Helium and external models excluded).
5. **Four-rung evaluation framework (§1, §4)**: combines Rung 1 (12 benchmarks), Rung 2 (interactive FHIR/portal/patient simulations & Antigravity harness), and Rung 3 (6 external partner pilots across discovery, clinical practice, and care delivery with post-run failure audits).

## 4. Data and benchmarks

(paper, §2.2, Fig. 2, Appendix A Table A.1 & Fig. A.1) — **12 benchmarks, 11,359 unique tasks** across 23 harmonized specialty/domain groups (7 independent external suites, 4 internal Google-curated suites, + MedGemma 4-dataset imaging suite). Added to [`03-data/datasets.md`](../03-data/datasets.md).

- **Agentic environments (5 suites, all external)**:
  1. **DAYJOB: Healthcare** ($N=50 \times 3$ rollouts): containerized multi-file operations deliverables (appeals, reconciliations, trial forms); 2,785 binary criteria (incl. 649 negative prohibitions); strict `pass@1`.
  2. **HealthAdminBench v2** ($N=135 \times 3$): computer-use across 4 simulated web portals (EHR, 2 payer, fax) for prior auth, claim appeals, DME orders; 11 hold-submission conflict cases; DB-state + LLM checks; strict `pass@1`.
  3. **PhysicianBench** ($N=100 \times 3$): live FHIR R4 server workflows (orders, workups, treatment plans); 670 programmatic + LLM checkpoints; all-or-nothing `pass@1`.
  4. **HealthAgentBench v2** ($N=54 \times 3$, license-cleared subset of 75): 3D chest CT, pathology WSI, CXR report repair, MIMIC-IV audits/QA; 81% programmatic checks; `pass@1`.
  5. **ClinSeek** ($N=300$ random patient subsample of 1,800): SQL querying over MIMIC-IV under a strict temporal cutoff masking future discharge/coding/outcome fields; automated multi-label `Set-F1`.
- **Clinical cases & long-context records (3 suites; 2 external, 1 internal)**:
  6. **HealthBench Professional** ($N=525$, external): clinician-authored prompts across 28 specialties; 191 (36%) adversarial/flawed-premise prompts; 1,135 weighted rubric items with 2-sided length adjustment centered at 2,000 chars.
  7. **EM Cases** ($N=534$, internal): serial multi-turn emergency & inpatient internal medicine questions (267 cases, 3,846 physician criteria); length-adjusted full-credit rate.
  8. **MLCR v1.1** ($N=205 \times 3$ distractor tiers = 615 evals, external): 10 synthetic scanned workers'-comp/surgical charts (1,071 pages; 0×/1×/2× distractor tiers -> ~107 to 321 mean pages); Gate 0 length cutoff ($\le 5\times$ ref) + Gate 1 3-judge majority vote.
- **Multimodal consultations & medical imaging (4 suites; 3 internal + MedGemma)**:
  9. **AMIE Audio-Video** ($N=500$, internal): single-turn audio-visual telehealth vignettes with consented patient actors; case-specific rubric score.
  10. **AMIE Multimodal** ($N=105$, internal): multi-turn simulated consultations (35 derm, 35 PTB-XL 12-lead ECGs, 35 clinical docs) with standardized patient simulator; 4-domain score with 1-sided turn penalty above 20 turns ($\beta_{\text{turn}} = 0.00244\text{ turn}^{-1}$, Appendix E).
  11. **Specialist Multimodal** ($N=367$, internal): 1-turn and 3-turn clinician questions (184 derm, 93 lab PDFs, 90 rendered 12-lead ECGs; 5,560 physician criteria); full-credit rate.
  12. **MedGemma imaging suite** ($N=8{,}484$, 74.7% of total tasks): 4-dataset unweighted macro score over **EyePACS** fundus ($3{,}161$), **MIMIC-CXR** macro-F1 ($2{,}877$), **US-Derm** ($1{,}996$, internal), and **Path MCQA** ($450$, internal).

## 5. Evaluation and results

### 5.1 Peak-effort 12-benchmark results (paper, Fig. 1a, Tables B.1, B.2, D.1)

| Benchmark ($N$) | Neon (xhigh) | Carbon (max) | Helium† (high) | Hydrogen† (high) | Opus 5.5 (max) | Astra (max) |
| --- | --- | --- | --- | --- | --- | --- |
| DAYJOB: Healthcare (50) | **23.3** | 10.0 | 18.0 | 4.0 | 18.7 | 8.7 |
| HealthAdminBench v2 (135) | 54.8 | 54.3 | **55.6** | 50.4 | 52.8 | 52.3 |
| PhysicianBench (100) | **77.3** | 68.7 | 72.3 | 67.7 | 72.3 | 62.0 |
| HealthAgentBench v2 (54) | **70.4** | 58.0 | 63.6 | 63.6 | 66.0 | 50.6 |
| ClinSeek (300) | **71.5** | 70.6 | 64.9 | 63.6 | 68.5 | 63.2 |
| HealthBench Pro (525) | 63.5 | 58.7 | 61.7 | 58.5 | 59.5 | **64.8** |
| EM Cases (534) | **57.7** | 57.4 | 57.2 | 56.5 | 53.5 | 56.4 |
| MLCR v1.1 (205) | **83.9** | 80.2 | 82.3 | 81.3 | 83.1 | 76.6 |
| AMIE Audio-Video (500) | 68.7 | **69.0** | 64.6 | 64.2 | 56.6 | 57.7 |
| AMIE Multimodal (105) | 81.8 | 94.2 | 94.1 | 85.1 | 94.3 | **94.7** |
| Specialist Multimodal (367) | **71.4** | 68.2 | 66.5 | 64.4 | 69.3 | 64.4 |
| MedGemma 4-dataset (8,484) | 80.2 | **81.0** | 80.9 | 79.4 | 75.0 | 75.2 |
| **12-bench macro avg (%)** | **67.05** | 64.19 *(med 64.39)* | 65.14 | 61.55 | 64.15 | 60.56 |
| **External-7 macro avg (%)** | **63.54** | 57.21 *(med 57.58)* | 59.77 | 55.57 | 60.15 | 54.04 |
| **Mean API cost / task** | $0.92 | $0.98 *(med $0.78)* | $0.39* | $0.25 | $2.40 | $1.09 |
| **Mean output tokens (k)** | 38.8 | 29.7 | 27.0 | 17.7 | 49.3 | 8.8 |

*Provisional Hydrogen-tier pricing for Helium. Bold = peak-effort row leader (note: lower-effort settings beat peak on several length-penalized rows, e.g., Neon med 60.0% on EM Cases, Astra low 65.4% on HealthBench Pro, Opus low 85.4% on MLCR v1.1, Carbon med 82.3% on MedGemma).*

### 5.2 Key quantitative findings (paper, §3.1–3.5, Appendices C–D)

- **Statistical reliability (exact paired sign-flip tests, unadjusted, Appendix D)**:
  - Neon (xhigh) vs Astra (max): $\Delta = +6.49$ pts, $p = 0.027$ (10/12 won).
  - Neon (xhigh) vs Opus 5.5 (max): $\Delta = +2.90$ pts, $p = 0.10$ (n.s. overall despite winning 11/12 because Neon closed AMIE Multimodal interviews early at 11.7 turns -> 81.8% vs 94.3%); on the **7 independent external benchmarks alone**, Neon won **7/7** ($\Delta = +3.39$ pts, 63.54% vs 60.15%, $p = 0.016$).
  - Helium (high) vs calibrated Hydrogen (high): $\Delta = +3.59$ pts, $p = 0.0010$ (11 wins, 1 tie); Helium vs Astra: $\Delta = +4.58$ pts, $p = 0.0073$; Helium vs Opus 5.5: $\Delta = +0.99$ pts, $p = 0.37$ (External-7 $\Delta = -0.38$, $p = 0.66$).
- **Empirical cost-accuracy Pareto frontier (§3.1, Fig. 1b, Appendix C)**:
  - All 8 Pareto-optimal settings belong to Gemini 4: Hydrogen (low/med/high), Helium (low/med/high), and Neon (med/xhigh) spanning $0.06–$0.92/task.
  - Under equalized agentic prefix-cache rates (96% or Opus 5.5's observed 85.7%), peak Neon is ~1.9× cheaper than peak Opus 5.5 and peak Helium is 4.3–4.4× cheaper, with all 8 frontier points unchanged.
- **Effort scaling & tool-call persistence (§3.2, Fig. 3)**:
  - **Narrow-range (Carbon)**: kept 12-bench mean within 1.7 pts and agentic tool calls within 7.0% from peak to low effort (cost shift only 1.3×).
  - **Wide-range (Neon, Helium, Hydrogen, Opus 5.5)**: low effort cut cost 4.0–10.1× by cutting tool calls 2.5–4.4×, collapsing agentic scores by 12.5–17.5 pts (e.g., HealthAgentBench v2 fell 19.1 pts on Neon and 39.5 pts on Hydrogen), while single-turn clinical/multimodal averages shifted $\le 3.7$ pts.
- **Last-mile reliability cliff (§3.2)**:
  - `HealthAdminBench v2`: 90–92% accuracy on 1,698 individual checks -> only **50.4–55.6%** strict `pass@1`.
  - `DAYJOB: Healthcare`: 83–86% single-criterion accuracy -> max **23.3%** strict `pass@1`.
- **Grading & operational sensitivity (§3.3–3.4, Fig. 5)**:
  - **Length penalties invert rankings**: on `EM Cases`, peak Neon led unadjusted at 73.9% but lost 16.2 pts after length scaling (57.7%, below med Neon 60.0%). On `HealthBench Pro`, raising Opus 5.5 from low to max expanded output tokens $>14\times$ and dropped its score from 63.9% to 59.5%.
  - **Endpoint refusals**: peak Opus 5.5 refused **11.0% (59/534)** of `EM Cases` acute-care prompts (trauma, toxicology), pulling its adjusted score to 53.5%.
  - **OCR tokenization**: Anthropic's tokenizer produced 1.54× more input tokens than Gemini 4 on identical `MLCR v1.1` OCR text.
  - **Single-call ECG gap**: rendered 12-lead ECGs scored far lower than derm/labs across all families (Opus 5.5 55.8% vs Neon 54.1%).
- **Antigravity multi-agent + code + literature study (§3.5, Fig. 6, non-length-penalized)**:
  - Multi-Agent Harness alone lifted 3-benchmark mean by **+6.6 to +9.3 pts** over Direct (Holm $p < 0.001$; e.g., Neon 74.0% -> 80.6% at $0.77/task, Hydrogen -> 76.2% at $0.19/task).
  - Largest gains on **flawed-premise adversarial prompts** (`HealthBench Pro`, $n=191$: **+13.9 to +21.5 pts** vs +5.5 to +8.4 on standard) and **rendered 12-lead ECGs** (**+11.4 to +13.7 pts**, driven by Python pixel-ruler interval measurement in 50% of ECG episodes in the Argon audit).
  - Adding raw SQL literature retrieval *inside* the harness added only **+0.4 to +1.3 pts** (significant only for Carbon, $p=0.03$) while raising mean cost **5–9×** ($1.74–$6.66/task) and expanding replies up to 24.3k characters (imposing a 20–66 pt penalty under the 2,000-char rule).
- **Six exploratory partner studies & safety audits (§4, Table 2)**:
  1. *Stanford (Argon, blinded proteome-wide MR of myocardial T1, $N=39{,}339$)*: caught 4 unflagged data bugs (20,614 zero-underflow $p$-values, duplicate rsIDs, 310-protein subset drop, 6,570 allele-swapped join drops) + duplicate rows in held-out deCODE ECM1; reproduced 29 withheld estimates ($R^2 = 0.994$) and isolated `SOD2` ($\text{PP.H4} = 0.9999$) while flagging LD artifacts. *Caveat*: Reddy et al. 2025 preprint predates pretraining cutoff.
  2. *Gamow Labs / NICUnet & Northwell (Carbon, WGS & CHD VUS)*: refuted a false-positive Manta 1.72 Mb `17q12` deletion via BAM read depth (ratio 1.094 vs 0.50 expected) and found a novel `LHX1` frameshift (`c.282dup`) judged likely diagnostic by NICUnet leaders; upgraded `TBX20` `p.(Asp176Tyr)` VUS to Likely Pathogenic (6 pts). *Audit*: misquoted depth ratios, strand counts (6/5 vs 9/2), VCF allele shares, citations, and misdated a June 2025 ClinVar PM5 entry to 2022.
  3. *Broad Institute MelanomaBox (Carbon, prospective wet-lab 3-drug screen in BRAF V600E LOXIMVI)*: avoided single-agent greedy pick and luciferase-inhibitor confounders; nominated `encorafenib + cobimetinib + capivasertib`, cutting 72-h ATP signal to $43.26\% \pm 1.41\%$. *Audit*: miscalibrated quantitative forecast ($22.6\%$, 90% PI $15.8\text{--}31.4\%$ — missed by 20.7 pts) due to cross-assay transfer errors and circular synergy self-confirmation; single plate without matched single/2-drug synergy controls.
  4. *Abridge (Argon, 2 offline inpatient EHR consults)*: surfaced discordant anticoagulation notes, an intra-note suicidality contradiction, and oral psychiatric meds (`clozapine`, `lithium`, etc.) missing from structured EHR queries. *Audit*: omitted the lithium *resume* step after a hold-before-ECT plan.
  5. *Practo (Argon vs Gemini 3.1 Pro, offline outpatient care & Rx errors)*: raised 5-visit care-plan score (0.40 vs 0.21) and caught 23/30 planted Rx errors unprompted (vs 15/30) in 63% fewer tokens. *Audit*: no error-free control orders (FPR unmeasured); missed 7/30 planted errors incl. a QT-prolonging DDI; repeated missed same-day obstetric assessment.
  6. *Johns Hopkins (Gemini 4, CVD prevention trial)*: expanded clinician-reviewed behavioral coaching bank across AHA Life's Essential 8 using Fitbit + survey + guidelines (no PHI sent to model). *Audit*: ongoing trial — approval rates and clinical outcomes remain blinded.

## 6. Critical analysis

- **Limitations (paper)**:
  - Evaluates base foundational research models only; does not certify clinical safety, consumer products, or regulated devices; leaves Rung 4 (prospective trials) untested (§1, §5.3).
  - Controlled suites omit real hospital EHR heterogeneity, population shifts, and live workflows; `MedGemma` accounts for 74.7% of tasks; `ClinSeek` is a subsample; `HealthAgentBench v2` excludes non-cleared tasks; `MLCR v1.1` uses synthetic charts (§5.3).
  - Cost accounting has prefix-cache asymmetry in the main table (96% standardized for Gemini 4 vs provider-logged 85.7% for Opus 5.5), provisional Hydrogen-tier pricing for Helium, and mixed Nov vs Dec 2026 grader waves (§2.1, §5.3, Appendix C).
  - Partner studies are small, offline/exploratory, ran on earlier `Argon`/`Carbon` checkpoints (not `Neon`/`Helium`), lacked external model comparators (`Practo` only compared Gemini 3.1 Pro; no clean-order controls for FPR), and Johns Hopkins outcomes are blinded (§5.3).
  - Antigravity study (§3.5) excluded Helium and external models and dropped length penalties.
- **Weaknesses I see (my take)**:
  - **First-party benchmark share & internal suites**: 5 of 12 benchmarks (`EM Cases`, `AMIE Audio-Video`, `AMIE Multimodal`, `Specialist Multimodal`, and half of `MedGemma`) are internal or Google-curated, and two of Gemini 4's widest margins (`AMIE Audio-Video`, `MedGemma`) sit there. The authors deserve credit for reporting `External-7` explicitly (Table D.1), which shows Neon still genuinely leads (`63.54%` vs Opus `60.15%`, $p=0.016$), **while Helium's lead over Opus 5.5 vanishes on External-7 (`59.77%` vs `60.15%`)** — a nuance easy to miss from the abstract alone.
  - **No local/specialist clinical ML baselines**: the report compares frontier LLMs against each other, not against locally trained specialist models (e.g., local GBDTs on MIMIC-IV prediction tasks, or specialist imaging models on EyePACS/MIMIC-CXR/Path). That leaves the Phase 3 JAMIA question ("when do frontier models beat local ML?") unanswered here.
  - **LLM-judge & rubric circularity**: most non-imaging benchmarks rely partly or wholly on LLM-graded rubrics; the paper itself notes retrieved primary FDA/guideline sources occasionally disagreed with benchmark rubrics (§3.5), and length/turn penalties dramatically invert rankings — meaning small leaderboard gaps (1–3 pts) are within measurement-protocol noise.
  - **Silent narrative hallucination despite tool grounding**: the NICUnet/TBX20 genomics audit (§4.2) is the sharpest warning in the paper — even when the model *ran the exact BAM/VCF tool calls and reached the right clinical variant*, its final narrative misquoted read depth ratios, strand counts, allele fractions, and dates. Tool execution alone does not prevent transcription errors from tool output into prose without deterministic programmatic report generation.
  - **Uncorrected multiple comparisons & pretraining leakage**: Appendix D's pairwise $p$-values are unadjusted for multiple comparisons, and in Stanford's MR case study (§4.1) the target paper (`Reddy et al. 2025`) predates the pretraining cutoff.
- **What would change my mind**: (1) an independent external evaluation running Gemini 4 Neon/Helium, Opus 5.5, GPT-6 Astra, and strong specialist/local ML baselines in the same open harness (including multi-agent verification for *all* families) with matched graders and real clinical cohorts; (2) Rung-4 prospective clinician-in-the-loop trials showing net improvement in clinical decisions and time without automation-bias harm; (3) programmatic verification layers that eliminate prose-transcription errors from tool outputs.

## 7. Relevance to my research

- **Relation to the [Research Charter](../00-plan/research-proposal.md)**:
  - **Anchor reference for Track A (Generalist Medical FMs) and Phase 4**: establishes the late-2026 empirical state of the art for unspecialized medical frontier models, workload-aware portfolio routing, and cost-accuracy frontiers.
  - **Directly informs H3 & H4**: shows how **tool/code execution** (Python ECG interval measurement, BAM/SQL/FHIR querying) partially replaces bespoke modality encoders (H3), and provides concrete evidence for the **last-mile `pass@1` cliff** and **critic-based verification vs latency/verbosity trade-offs** (H4).
  - **Bridges to `virtual-cell-research`**: §4.1 (proteome-wide Mendelian randomization), §4.2 (clinical WGS/VUS interpretation), and §4.3 (wet-lab drug combination design with cross-assay miscalibration) sit directly at the boundary between molecular/biological AI and clinical medicine.
- **POC decision — why no POC is warranted now**:
  - Gemini 4 models are closed-weight API models and both the internal evaluation suites and Antigravity harness code are proprietary/unreleased.
  - Re-running 11,359 commercial API tasks is out of scope and would not answer an open decision in `04-experiments/`.
  - Instead, the paper sharpens two concrete, low-cost, open experiments already queued in the roadmap: **E4.1** (length-penalty and grading sensitivity audit) and **E5.1** (independent critic + clean-control false-positive rate audit on clinical prompts).
- **Open hypotheses worth testing**:
  1. Does separating *tool-exploration budget* from *internal reasoning tokens* eliminate the wide-range agentic collapse seen at low effort (§3.2)?
  2. Can deterministic structured-extraction templates (binding every reported number/date directly to a tool output variable) eliminate the prose-transcription errors seen in §4.2?
  3. On `ClinSeek` / structured MIMIC-IV prediction tasks, how do locally trained GBDT/EHR models compare to peak-effort frontier SQL agents?

## 8. Related work

- **(paper) Lineage in Google's medical AI program**: Med-PaLM (Singhal et al., *Nature* 2023), Med-PaLM 2 (Singhal et al., *Nature Medicine* 2025), Med-PaLM M (Tu et al., *NEJM AI* 2024), Med-Gemini (Saab et al., `arXiv:2404.18416`, 2024), AMIE (Tu et al., *Nature* 2025; Saab et al., *Nature Medicine* 2026; Brodeur et al., *The Lancet* 2026; Nagda et al., 2026), MedGemma (Sellergren et al., *Nature Medicine* 2026; MedGemma 1.5 local report).
- **(paper) Clinical evaluation & agentic orchestration**: MedHELM (Bedi et al., *Nature Medicine* 2026), HealthBench (Arora et al., 2025) & HealthBench Pro (Hicks et al., 2026), MedAgentBench (Jiang et al., *NEJM AI* 2025), MAI-DxO sequential diagnosis (Nori et al., *Science* 2026), MDAgents (Kim et al., NeurIPS 2024), multi-method health AI evaluation ladder (Montgomery-Taylor et al., `arXiv:2611.05127`, 2026).
- **(my take) Related local docs in this repo**: [MedGemma 1.5 Technical Report](../../../papers/medgemma/TECHNICAL_REPORT.md) (open 4B specialized contrast — input engineering vs frontier tool use), [MKB README](../../../papers/mkb/README.md) (native encoders/decoders contrast), [Clinician-VLM Radiology Collaboration](../../../papers/collaboration-between-clinicians-and-vision–language-models-in-radiology-report-generation/paper.pdf) (cited as Tanno et al. 2025).

## Resources

- [Local PDF](../papers/capabilities-of-gemini-4-in-medicine.pdf) · [Original URL](https://www.gstatic.com/medpalm/capabilities_of_gemini_4_in_medicine.pdf)
- Public benchmark repos referenced in the paper: [microsoft/HealthAgentBench](https://github.com/microsoft/HealthAgentBench), [Wisedocs-AI/medical-long-context-reasoning](https://github.com/Wisedocs-AI/medical-long-context-reasoning) (MLCR v1.1), [Broad MelanomaBox](https://sandboxes.broadinstitute.org/melanoma/)
- Unverified items: internal suites (`EM Cases`, `AMIE Audio-Video`, `AMIE Multimodal`, `Specialist Multimodal`, `US-Derm`, `Path MCQA`) and proprietary Antigravity harness code are not publicly inspectable.

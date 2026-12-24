# Research Charter: Healthcare Machine Learning

## North Star

**Move medicine forward** by understanding, building, and rigorously evaluating machine learning systems that improve biomedical discovery, clinical decision-making, and healthcare delivery — from generalist multimodal foundation models down to locally calibrated clinical models.

Unlike a single narrow thesis, healthcare ML spans multiple tightly coupled problems. A model that scores well on a medical licensing exam can fail on messy hospital charts, break under cross-center dataset shift, miss a drug interaction, or refuse an emergency query. Progress requires working across the stack while keeping every claim anchored to honest clinical baselines, patient-level evaluation, and real workflow constraints.

## Why Multiple Research Avenues

Moving medicine forward is not one modeling problem. Four complementary research avenues organize this workspace, with **Generalist Medical Foundation Models** as an initial anchor track:

| Avenue | Core question | Representative models & work | Roadmap phase(s) |
| --- | --- | --- | --- |
| **Track A: Generalist & Multimodal Medical Foundation Models** *(Anchor Track)* | Can unspecialized or lightly adapted multimodal foundation models reliably execute end-to-end clinical workflows (text, 2D/3D imaging, WSI, ECG, EHR, live software) across controllable cost-accuracy budgets? | Med-PaLM / Med-PaLM 2 / Med-PaLM M, Med-Gemini, MedGemma 1.5, MKB, [Gemini 4 in Medicine](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) | 4, 5 |
| **Track B: Medical Imaging, Screening & Prognostic Risk** | Where do task-specific vision and volumetric models capture sub-visual clinical signal (e.g., future cancer risk, gigapixel pathology, dermatology, movement) and how do they generalize across scanners and demographics? | CheXNet, Dermatology CNN, Gigapixel Pathology, [Sybil](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md), Cerebral Palsy DL | 2 |
| **Track C: Longitudinal EHR & Disease Trajectory Modeling** | When do structured EHR foundation models and temporal transformers outperform strong locally trained ML models (GBDT / regularized linear / survival models) on diagnosis, trajectory forecasting, and early detection? | Deep EHR, DT-Transformer, Pancreatic Cancer EHR FMs, JAMIA 2025 LLMs vs local ML, LABDAPS/USP multicentric cohorts | 1, 3 |
| **Track D: Clinical Reasoning, Agentic Workflows & Clinician-AI Collaboration** | How do multi-agent verification, tool/code execution, clinical guidelines, and clinician-in-the-loop workflows close the gap between fluent single-call answers and safe bedside decisions? | Clinician-VLM radiology collaboration, ReXplain, Agentic breast cancer treatment, Antigravity orchestrator-critic harness (Gemini 4) | 5, 6 |
| **Cross-Cutting: Clinical Reliability, Generalizability & Health-System Translation** | How do we detect and mitigate dataset shift, confounding, shortcut learning, miscalibration, automation bias, and equity gaps — including in resource-constrained systems like Brazil's SUS? | *The myth of generalisability* (Lancet), LABDAPS dataset shift & fairness, PySUS, [Onco-360](../../virtual-cell-research/03-data/onco-360-foundation.md) | 0, 1, 6, all |

## Bridge to Virtual Cell Research

This folder complements [Virtual Cell Research](../../virtual-cell-research/README.md) rather than duplicating it:

```
Molecule / DNA / Chromatin ──► Single Cell & Perturbation ──► Tissue & Spatial TME ──► Patient, EHR, Imaging & Clinic ──► Population & Health System (SUS)
└─────────────────────── virtual-cell-research ───────────────────────┘               └───────────────────── healthcare-ml-research ─────────────────────┘
```

- Molecular/cellular representation learning, Perturb-seq, single-cell FMs, and spatial omics live in [`virtual-cell-research/`](../../virtual-cell-research/).
- Clinical foundation models, radiology/pathology/dermatology imaging, EHR trajectories, agentic clinical workflows, clinician-AI collaboration, and clinical validation live here.
- Shared boundary topics (whole-slide pathology FMs like UNI/CONCH/Prov-GigaPath, precision oncology / drug response, liquid biopsy diagnostics, and Brazilian SUS oncology epidemiology via [Onco-360](../../virtual-cell-research/03-data/onco-360-foundation.md)) are cross-linked rather than duplicated.

## Working Hypotheses (Initial Portfolio)

These are falsifiable working hypotheses across avenues; each maps to pre-registered experiments (`EX.Y`) in the [roadmap](./roadmap.md).

- **H1 (Evaluation & Leakage — Phase 0)**: Patient-overlap leakage, random center splits, and prevalence mismatch inflate clinical metrics more than most architecture changes; simple patient-grouped, externally validated baselines expose the real difficulty.
- **H2 (Local Tabular ML vs Generalist LLMs — Phase 3)**: On structured clinical prediction tasks from local EHRs, tuned locally trained models (GBDT, regularized logistic/Cox) match or beat zero-shot general-purpose LLMs until longitudinal context, unstructured notes, or multi-step tool queries dominate.
- **H3 (Input Engineering vs Bespoke Encoders — Phase 4)**: For generalist medical foundation models, input representation engineering (e.g., 3D slicing, multi-window RGB packing, WSI patch budgeting as in MedGemma 1.5) and tool/code execution (e.g., Python ECG interval measurement in Gemini 4) account for large multimodal gains without changing the core transformer backbone.
- **H4 (Verification & Last-Mile Reliability — Phase 4/5)**: High per-criterion accuracy in clinical agents hides a steep strict `pass@1` cliff; structured verification (independent critic, deterministic code checks, primary-source grounding) reduces flawed-premise and calculation errors but introduces latency and verbosity trade-offs that separate asynchronous from point-of-care use.
- **H5 (External Generalizability & Calibration — Phase 6)**: Cross-hospital dataset shift and demographic/regional differences degrade calibration and positive predictive value at real clinical prevalence even when AUROC looks stable; explicit subgroup auditing, recalibration, and shift checks are mandatory before clinical claims.

## Evaluation Standards

Every paper note and experiment in this workspace applies the four-rung clinical evaluation lens (referenced in [Capabilities of Gemini 4 in Medicine](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md)):

1. **Controlled, audited benchmarks**: patient-grouped splits, external cohorts, strong simple baselines (clinical risk scores, logistic/Cox, GBDT, local models), raw + adjusted metrics, and refusal/failure logging.
2. **Interactive simulations & verification harnesses**: multi-turn dialogue, live EHR/tool sandboxes, strict `pass@1` alongside sub-check rates, cost-accuracy Pareto curves, and negative/clean-order controls.
3. **Real-world workflow pilots & safety audits**: messy/uncleaned inputs, intermediate claim verification, omission/contradiction audits, and subgroup/equity checks.
4. **Prospective clinician-in-the-loop trials**: the evidentiary gate before any clinical deployment claim (randomized or prospective workflow studies measuring clinician + AI performance, automation bias, and patient outcomes).

## Deliverables

- Evidence-tagged paper deep dives in [`02-paper-notes/`](../02-paper-notes/), starting with [Capabilities of Gemini 4 in Medicine](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md).
- Durable clinical ML primers and cross-paper synthesis in [`01-foundations/`](../01-foundations/).
- A verified dataset and benchmark catalogue in [`03-data/datasets.md`](../03-data/datasets.md).
- Pre-registered, reproducible small-scale experiments (`EX.Y`) in [`04-experiments/`](../04-experiments/) when a falsifiable decision gap warrants a PoC.
- A dated research log in [`research-log.md`](../research-log.md).

## Resources

See the [Healthcare ML Roadmap](./roadmap.md) and [Healthcare ML Study Guide](./study-guide.md) for the phased curriculum built from resources already in this repository.

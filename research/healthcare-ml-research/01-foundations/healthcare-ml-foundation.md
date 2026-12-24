# Healthcare Machine Learning Foundation

> Core domain primer for `healthcare-ml-research`: clinical modalities, biological-to-health-system scales, generalist vs. specialist model paradigms, and the canonical failure modes that separate an academic AUROC from clinical utility.

Roadmap: [`../00-plan/roadmap.md`](../00-plan/roadmap.md) · Research Charter: [`../00-plan/research-proposal.md`](../00-plan/research-proposal.md) · Synthesis: [`./insights-and-open-questions.md`](./insights-and-open-questions.md)

---

## 1. Medicine as a Multi-Scale Problem

Clinical decisions rarely sit at a single biological or operational level. Moving medicine forward requires understanding how information flows across scales — and where our sister hub [`virtual-cell-research`](../../virtual-cell-research/README.md) connects to bedside care:

```
Molecules & Cells           Organs & Imaging              Patient Trajectory           Health System
(virtual-cell-research)     (specialist & multimodal)     (longitudinal EHR & agent)   (population & policy)
──────────────────────      ──────────────────────────    ─────────────────────────    ─────────────────────
• DNA/WGS, RNA, ATAC        • 2D CXR, fundus, derm        • Irregular time-series      • Triage & referrals
• Cell states, TME          • 3D CT/MRI volumes           • Notes, labs, meds, FHIR    • Prior auth & billing
• Perturbations & drugs     • Gigapixel H&E WSI           • Risk & survival (1–6 yr)   • Public health (SUS)
• Biomarkers & liquid bx    • 12-lead ECG, telehealth     • Care plans & safety audits • Equity & governance
```

A practical rule of thumb: **upstream biological discoveries** (e.g., a causal target from Mendelian randomization, a pathogenic WGS variant, or a drug combination) only help patients once they survive **downstream clinical translation** (assay calibration, cohort generalization, EHR workflow integration, clinician review, and health-system access).

---

## 2. Clinical Data Modalities and Representation Engineering

Unlike standard vision/NLP benchmarks, clinical data are high-dynamic-range, irregularly sampled, partially observed, and deeply coupled to hospital workflows:

| Modality | Raw physics / structure | Representation challenge | Repo anchor |
| --- | --- | --- | --- |
| **2D medical imaging** (CXR, fundus, derm) | High resolution, subtle local findings, standardized orientation | Label-destroying augmentations (e.g., horizontal flip on CXR turns normal into dextrocardia); multi-label imbalance | [`courses/ai-for-medicine/ai-for-medical-diagnosis/README.md`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md) |
| **3D volumetric imaging** (CT, MRI) | 12–16 bit signed Hounsfield Units (CT) or multi-sequence contrasts (MRI), variable slice thickness & spacing | Must preserve dynamic range and orientation; e.g., Sybil resamples to `(0.703125, 0.703125, 2.5)` mm & enforces abdomen-to-clavicle order; MedGemma 1.5 packs 3 HU windows into RGB and caps at 85 slices inside a 32K budget | [`papers/sybil-.../report.md`](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md), [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) |
| **Whole-slide pathology (WSI)** | Gigapixel multi-resolution pyramids ($10^5 \times 10^5$ px) | Requires tissue segmentation, multi-scale tiling, and bag/sequence aggregation (e.g., MedGemma 1.5 caps at 126 patches = 32,256 tokens) | [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md), [`papers/detecting-cancer-metastases-on-gigapixel-pathology-images/paper.pdf`](../../../papers/detecting-cancer-metastases-on-gigapixel-pathology-images/paper.pdf) |
| **Signals & audio-video** (12-lead ECG, telehealth) | Calibrated time/voltage grids, speech + visual cues | Vision-only models misread millimeter ECG intervals unless given signal encoders or Python pixel-measurement tools | [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) |
| **Longitudinal EHR & FHIR** | Irregular events, missingness-not-at-random, structured codes + free-text notes + scanned PDFs | Informative presence (a test being ordered already signals clinician suspicion), temporal leakage from discharge/billing codes, cross-hospital schema drift | [`papers/scalable-and-accurate-deep-learning-with-electronic-health-records/paper.pdf`](../../../papers/scalable-and-accurate-deep-learning-with-electronic-health-records/paper.pdf), [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) |
| **Administrative / public-health registries** (SUS, DATASUS, Onco-360) | Fragmented subsystems (SIH, SIA, SIM, SISCAN, APAC) with asynchronous reporting | Probabilistic patient linkage, missing staging/biomarker fields, regional disparities, LGPD governance | [`../../virtual-cell-research/03-data/onco-360-foundation.md`](../../virtual-cell-research/03-data/onco-360-foundation.md) |

---

## 3. Four Modeling Paradigms in Healthcare ML

1. **Classical & local tabular/survival ML**: Logistic regression, GBDTs, Cox/discrete-time survival models trained on site-specific EHR features. Cheap, auditable, often strong baselines on structured local cohorts.
2. **Task-specific deep specialist models**: Custom architectures and losses tuned to a narrow clinical endpoint (e.g., Sybil's 3D ResNet + monotone cumulative survival head predicting 1–6 yr lung cancer risk from a single LDCT). High reliability on target distribution, brittle outside training hardware/population.
3. **Domain-adapted open multimodal models**: Compact medical VLMs trained via input representation engineering, distillation, and medical RL (e.g., MedGemma 1.5 4B — frozen MedSigLIP + Gemma 3 4B adapted for CT/MRI/WSI/CXR/docs). Deployable locally inside hospital firewalls at low marginal cost.
4. **Unspecialized generalist frontier portfolios + agentic tool harnesses**: Frontier reasoning models (e.g., Gemini 4 Neon/Carbon/Helium/Hydrogen, Claude Opus 5.5, GPT-6 Astra) operating zero-shot across EHR/FHIR APIs, web portals, long scanned charts, and Python/SQL sandboxes, with workload-aware effort routing and multi-agent verification.

A central theme of this research folder is mapping **where each paradigm wins** rather than assuming one replaces the others.

---

## 4. Core Clinical ML Failure Modes (Checklist)

Every paper read or experiment run in `healthcare-ml-research` should be audited against these failure modes:

1. **Patient & temporal leakage**: Same patient in train and test (inflates imaging/EHR metrics), or future variables (discharge ICD codes, post-treatment biomarkers, follow-up notes) leaking into prediction inputs.
2. **Base-rate neglect & metric mismatch**: Reporting accuracy under extreme class imbalance (`Accuracy = Sensitivity * P(disease) + Specificity * P(normal)`), or reporting AUROC without **PPV/AUPRC, calibration (ECE/Brier), and clinical utility at an actionable operating threshold**.
3. **Censoring & competing risks**: Treating lost-to-follow-up patients as negatives instead of using censored survival targets (as in Sybil's `y_mask` and Kaplan–Meier censoring weights).
4. **Confounding & shortcut learning**: Models exploiting hospital site, portable-vs-PA X-ray markers, scanner protocol, or ordering patterns rather than pathophysiology — breaking under site or temporal shift (*the myth of generalisability*).
5. **Last-mile autonomy cliff**: High per-step accuracy (85–92%) compounding into low end-to-end `pass@1` (23–55%) across multi-step clinical/admin workflows.
6. **Tool-to-prose transcription & calibration drift**: Even when an agent runs the right code/query and finds the right clinical answer, it can misquote numbers, strand counts, or dates in prose, or emit overconfident quantitative forecasts across mismatched assays.
7. **Evaluation artifact sensitivity**: Rankings inverting under response-length penalties, conversation-turn penalties, safety refusals, tokenizer differences, or LLM-judge rubrics that conflict with primary clinical guidelines.
8. **Equity & demographic shift**: Training cohorts skewed toward a single demographic (e.g., NLST 92% White, US academic ICUs) degrading silently on underrepresented populations or public health systems such as Brazil's SUS.

---

## 5. The Four-Rung Clinical Evidence Ladder

Adopted from [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) (citing Montgomery-Taylor et al., `arXiv:2611.05127`):

- **Rung 1 — Controlled, audited benchmarks**: Necessary for rapid iteration and cross-model comparison, but vulnerable to saturation, leakage, and rubric artifacts.
- **Rung 2 — Interactive simulations & scaffolded verification**: Tests multi-turn information gathering, tool persistence, FHIR/portal execution, and critic-based error checking.
- **Rung 3 — Real-world partner pilots & safety audits**: Exposes dirty hospital/lab data, workflow friction, false positives, and silent omissions under human expert review.
- **Rung 4 — Prospective clinician-in-the-loop trials**: Required to measure real patient outcomes, clinician time, automation bias, and net clinical benefit before deployment.

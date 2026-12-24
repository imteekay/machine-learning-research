# Healthcare Datasets and Benchmarks Catalogue

> Working inventory of clinical datasets, public registries, and evaluation benchmarks referenced across `healthcare-ml-research`, existing repository resources, and [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md).
>
> **Rule**: Never put patient PII or raw restricted clinical files into this repository. Record access governance, split rules, and leakage traps here before using any dataset in [`../04-experiments/`](../04-experiments/README.md).

Roadmap: [`../00-plan/roadmap.md`](../00-plan/roadmap.md)

---

## 1. Medical Imaging & Multimodal Clinical Datasets

| Dataset | Modality & task | Scale / cohort | Access & governance | Key split / bias / leakage caveats | Repo / paper anchor |
| --- | --- | --- | --- | --- | --- |
| **NIH ChestX-ray14** | 2D CXR, 14-label multi-label classification | ~112k frontal CXRs, ~30k patients | Public (NIH) | Must split strictly by **patient ID** (not image); automated NLP labels are noisy; horizontal flip invalid (dextrocardia) | [`courses/ai-for-medicine/ai-for-medical-diagnosis/README.md`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md) |
| **MIMIC-CXR** | 2D CXR + free-text radiology reports | >377k images, Beth Israel Deaconess Medical Center | Credentialed (PhysioNet DUA + CITI training) | Single US tertiary center; ICU/portable-view shortcuts; used in MedGemma imaging suite ($n=2{,}877$ test) | [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md), [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) |
| **NLST (LDCT)** | 3D low-dose chest CT, 1–6 yr lung cancer survival | Multi-center US screening trial (2002–2004) | Controlled (NCI / TCIA DUA) | **92% White**, 2002–2004 scanner tech; must keep censoring masks (`y_mask`) & axial abdomen-to-clavicle slice order; external validation needed (MGH, CGMH Taiwan) | [`papers/sybil-.../report.md`](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md) |
| **EyePACS** | Color retinal fundus photos, diabetic retinopathy grading | $n=3{,}161$ in MedGemma eval suite (large public Kaggle/EyePACS corpus) | Public (Kaggle / EyePACS) | Camera/illumination artifacts and class imbalance across DR grades | [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) |
| **ISIC (2017/2018)** | Dermoscopic skin lesion images | ~40k images (CC-0 dermoscopic in MedGemma 1.5 Table 1) | Public (ISIC Archive) | Ruler/ink-mark spurious correlations; light-skin-tone overrepresentation | [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) |
| **PTB-XL** | 12-lead clinical ECG waveforms | Large public German ECG dataset (35 cases used in AMIE Multimodal) | Public (PhysioNet) | Vision-only rendering loses millimeter precision vs raw 1D signal or programmatic measurement | [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) |
| **Chest ImaGenome / MS-CXR-T** | Sequential CXRs + anatomical bounding boxes / temporal change | ~40k RL examples (Chest ImaGenome) | Credentialed (PhysioNet, MIMIC-CXR derived) | Temporal wording leaked in training corpora can inflate temporal benchmarks unless scrubbed (as in MedGemma 1.5) | [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) |
| **US-Derm / Path MCQA** *(internal Google)* | Clinical dermatology & pathology QA | $n=1{,}996$ (US-Derm), $n=450$ (Path MCQA) | Proprietary / non-public | Cannot be independently reproduced outside Google | [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) |

---

## 2. Longitudinal EHR, Public Health & Brazilian SUS Data

| Dataset / Source | Modality & scope | Access & governance | Key caveats & modeling notes | Repo anchor |
| --- | --- | --- | --- | --- |
| **MIMIC-IV** | De-identified ICU & hospital EHR (structured labs, meds, vitals, ICD, notes) | Credentialed (PhysioNet DUA + CITI) | Single US academic center; strict temporal cutoff required to prevent discharge/billing leakage (as enforced in `ClinSeek`) | [`capabilities-of-gemini-4-in-medicine.md`](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md) |
| **Synthea / EHRQA** | Synthetic longitudinal FHIR patient records & QA pairs | Open / synthetic | Useful for safe workflow prototyping without PHI, but lacks real clinical messiness and missingness-not-at-random | [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) |
| **Brazilian SUS / DATASUS (`PySUS`)** | National public health registries: SIH (inpatient), SIA (outpatient), SIM (mortality), SINAN, SISCAN, APAC | Public de-identified microdata (LGPD rules apply; no re-identification attempts) | Fragmented subsystems, delayed reporting, missing clinical staging/labs, regional under-reporting | [`README.md`](../../../README.md), [`../../virtual-cell-research/03-data/onco-360-foundation.md`](../../virtual-cell-research/03-data/onco-360-foundation.md) |
| **Brazilian Multicentric Cohorts (LABDAPS / USP)** | Multicentric hospital EHR & mortality cohorts across Brazil | Restricted academic IRB / institutional | Exemplifies cross-hospital shift and external validation in middle-income health systems | [`../../usp-masters/advisors/chiavegatto.md`](../../usp-masters/advisors/chiavegatto.md) |

---

## 3. Frontier Clinical & Agentic Benchmarks (from Gemini 4 in Medicine)

| Benchmark | External vs. Internal | $N$ (unique tasks) | Task type & environment | Scoring & known artifacts | Source / Repo |
| --- | --- | --- | --- | --- | --- |
| **DAYJOB: Healthcare** | External (Surge AI 2026) | 50 (×3 rollouts) | Containerized multi-file ops deliverables | Strict `pass@1` over 2,785 binary criteria; huge gap vs 83–86% single-criterion pass | Gemini 4 report (§2.2, Table A.1) |
| **HealthAdminBench v2** | External (`arXiv:2604.09937`) | 135 (×3) | Computer-use across 4 web portals (EHR, 2 payer, fax) | Strict `pass@1` (DB + LLM); 11 hold-submission cases; 90–92% check pass -> ~50–56% `pass@1` | Gemini 4 report (§2.2, Table A.1) |
| **PhysicianBench** | External (`arXiv:2605.02240`) | 100 (×3) | Live FHIR R4 server clinical workflows | All-or-nothing `pass@1` across 670 checkpoints | Gemini 4 report (§2.2, Table A.1) |
| **HealthAgentBench v2** | External (`arXiv:2606.31179`) | 54 of 75 cleared (×3) | 3D CT, WSI, CXR edits, MIMIC-IV audits | `pass@1` (81% programmatic); license-restricted tasks excluded | [microsoft/HealthAgentBench](https://github.com/microsoft/HealthAgentBench) |
| **ClinSeek** | External (`arXiv:2605.20176`) | 300 of 1,800 (subsample) | SQL over MIMIC-IV with strict time cutoff | Automated multi-label `Set-F1`; sensitive to SQL query persistence | Gemini 4 report (§2.2, Table A.1) |
| **HealthBench Professional** | External (`arXiv:2604.27470`) | 525 (28 specialties) | Clinician-authored prompts; 191 (36%) flawed-premise | 2-sided length adjustment centered at 2,000 chars; penalizes verbose high-effort runs | Gemini 4 report (§2.2, Table A.1) |
| **MLCR v1.1** | External (Wisedocs 2026) | 205 (×3 distractor tiers = 615) | Synthetic scanned long charts (107–321 mean pages) | Gate 0 ($\le 5\times$ ref length) + Gate 1 3-judge vote; synthetic charts; tokenizer inflation varies 1.54× | [Wisedocs-AI/medical-long-context-reasoning](https://github.com/Wisedocs-AI/medical-long-context-reasoning) |
| **EM Cases** | Internal (Google) | 534 (267 cases) | Sequential acute/internal medicine turns | Length-adjusted full-credit rate; severe rank flips under length scaling and API refusals | Gemini 4 report (§2.2, §3.3) |
| **AMIE Audio-Video** | Internal (`arXiv:2608.09861`) | 500 | Single-turn audio-visual telehealth with actors | Case-specific rubric; actors, not live patients | Gemini 4 report (§2.2) |
| **AMIE Multimodal** | Internal (*Nat. Med.* 2026) | 105 (35 derm / 35 ECG / 35 doc) | Multi-turn simulated consultations | 1-sided turn penalty $>20$ turns ($\beta = 0.00244$/turn); early closure hurts score sharply | Gemini 4 report (§2.2, App. E) |
| **Specialist Multimodal** | Internal (Google) | 367 (184 derm / 93 lab / 90 ECG) | 1-turn & 3-turn specialist queries | Full-credit rate over 5,560 criteria; rendered 12-lead ECGs remain hardest modality | Gemini 4 report (§2.2, §3.4) |
| **MedGemma imaging suite** | Composite (2 public + 2 internal) | 8,484 (74.7% of total) | Unweighted macro across EyePACS, MIMIC-CXR, US-Derm, Path MCQA | Dominates task-weighted average unless macro-averaged across benchmarks | Gemini 4 report (§2.2) |

---

## 4. Bio-to-Clinic Bridges (Cross-Listed with `virtual-cell-research`)

- **UK Biobank / UKB-PPP & deCODE pQTLs** (proteome-wide Mendelian randomization on cardiac MRI myocardial T1, $N=39{,}339$; see `capabilities-of-gemini-4-in-medicine.md` §4.1).
- **Clinical WGS / ClinVar / gnomAD** (rare neonatal & congenital heart disease variant interpretation; §4.2).
- **Broad MelanomaBox (BRAF V600E LOXIMVI)** (prospective wet-lab 3-drug combination screening; §4.3; [sandboxes.broadinstitute.org/melanoma/](https://sandboxes.broadinstitute.org/melanoma/)).
- For single-cell, perturbation, spatial, and Onco-360 molecular datasets, see [`../../virtual-cell-research/03-data/`](../../virtual-cell-research/03-data/).

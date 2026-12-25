# Healthcare Machine Learning Roadmap

Practice each phase with the [Practice Guide](./practice-guide.md): recall questions, drills, exit tests.

A phased roadmap for **healthcare machine learning**, focused on moving medicine forward across multiple research avenues — with **generalist multimodal medical foundation models** as an anchor track alongside medical imaging, longitudinal EHR modeling, clinical agents, and real-world clinical validation. It complements the [Research Charter](./research-proposal.md) and pairs with the [Healthcare ML Study Guide](./study-guide.md).

This initial version (v1) is curated deliberately from **resources and links already in this repository** ([`README.md`](../../../README.md), [`learning-path.md`](../../../learning-path.md), [`papers/`](../../../papers/), [`courses/ai-for-medicine/`](../../../courses/ai-for-medicine/), and [`research/`](../../README.md)), plus the anchor paper [Capabilities of Gemini 4 in Medicine](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md).

## Table of Contents

- [Healthcare Machine Learning Roadmap](#healthcare-machine-learning-roadmap)
  - [Table of Contents](#table-of-contents)
  - [North Star](#north-star)
  - [How to Use This Roadmap](#how-to-use-this-roadmap)
  - [Concept Dependency Map](#concept-dependency-map)
  - [Hypothesis Ladder](#hypothesis-ladder)
  - [Phase 0: Foundations — Clinical Medicine, Biostatistics, ML and Evaluation Pitfalls](#phase-0-foundations--clinical-medicine-biostatistics-ml-and-evaluation-pitfalls)
  - [Phase 1: Healthcare Data, Modalities and Health-System Constraints](#phase-1-healthcare-data-modalities-and-health-system-constraints)
  - [Phase 2: Specialist Clinical Models — Medical Imaging, Screening and Prognosis](#phase-2-specialist-clinical-models--medical-imaging-screening-and-prognosis)
  - [Phase 3: Longitudinal EHR and Disease Trajectory Modeling](#phase-3-longitudinal-ehr-and-disease-trajectory-modeling)
  - [Phase 4: Generalist and Multimodal Medical Foundation Models (Anchor Track)](#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track)
  - [Phase 5: Clinical Reasoning, Agentic Workflows and Clinician-AI Collaboration](#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration)
  - [Phase 6: Clinical Validation, Deployment, Safety and Bio-to-Clinic Translation](#phase-6-clinical-validation-deployment-safety-and-bio-to-clinic-translation)
  - [Cross-Cutting Tracks](#cross-cutting-tracks)
  - [Appendix A: Repo Resource Inventory](#appendix-a-repo-resource-inventory)
  - [Appendix B: Datasets and Benchmarks Cheat-Table](#appendix-b-datasets-and-benchmarks-cheat-table)

## North Star

A clinical AI system only moves medicine forward if it **Generalizes** across patients and hospitals, **Calibrates** its uncertainty and safety boundaries, **Integrates** into real clinician and patient workflows, and **Demonstrates** value over strong simple baselines.

- **Four-rung clinical evidence ladder** (from [Gemini 4 in Medicine](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md)):
  1. Controlled, audited benchmarks (reproducible preclinical assays)
  2. Interactive simulations and scaffolded verification harnesses
  3. Real-world workflow pilots and safety/failure-mode audits
  4. Prospective clinician-in-the-loop clinical trials
- **Research avenues covered**:
  - **Generalist medical foundation models** (Gemini 4, Med-Gemini, MedGemma 1.5, Med-PaLM family, MKB)
  - **Specialist clinical perception & risk** (radiology, 3D CT/MRI, dermatology, gigapixel pathology, early screening)
  - **Longitudinal EHR & health-system modeling** (FHIR/structured records, disease trajectories, Brazilian SUS / Onco-360)
  - **Agentic clinical workflows & human-AI collaboration** (tool/code use, multi-agent verification, radiology reporting, treatment recommendations, patient communication)
- **The trap to avoid**: models that shine on static exams or randomly split retrospective datasets because of patient leakage, hospital shortcuts, prevalence distortion, or verbosity bias — and then fail in real clinics.

## How to Use This Roadmap

| Phase | Theme | Primary avenue | Core capability unlocked |
| --- | --- | --- | --- |
| 0 | Foundations: clinical framing, biostatistics, ML, evaluation pitfalls | All | Spot leakage, confounding, and weak baselines immediately |
| 1 | Healthcare data, modalities & health-system constraints | All / Track C | Handle EHR, DICOM, WSI, clinical text, SUS data, and privacy safely |
| 2 | Specialist clinical models: imaging, screening & prognosis | Track B | Train and audit 2D/3D clinical vision and time-to-event risk models |
| 3 | Longitudinal EHR & disease trajectory modeling | Track C | Model irregular clinical timelines and benchmark LLMs vs local ML |
| 4 | Generalist & multimodal medical foundation models *(Anchor)* | Track A | Understand, evaluate, and design generalist clinical FMs and input/effort scaling |
| 5 | Clinical reasoning, agentic workflows & clinician-AI collaboration | Track D | Build verified multi-step tool/code agents and human-AI clinical loops |
| 6 | Clinical validation, deployment, safety & bio-to-clinic translation | Cross-cutting / All | Audit dataset shift, fairness, prospective value, and molecular-to-clinic links |

Each phase follows the same structure:

1. **Why this phase matters**
2. **Goal**
3. **Concepts**: `concept: what it is -> why you must master it`
4. **Readings**: repo-sourced papers, reports, and courses with one line on why each is on the path
5. **Hands-on milestone**
6. **Experiments & Hypotheses (`EX.Y`)**: falsifiable tests that check domain and technical mastery
7. **Exit check**

Phases overlap on purpose. Read the critical evaluation and generalizability papers (Phases 0 and 6) *alongside* the foundation model papers (Phase 4), not after them.

## Concept Dependency Map

| Concept | Why healthcare ML needs it | Used in |
| --- | --- | --- |
| Patient-level splitting & data leakage | Same patient in train and test turns a model into a patient-ID memorizer | All phases |
| Sensitivity, specificity, PPV & prevalence | High AUROC can yield low PPV in low-prevalence screening populations | 0, 2, 3, 6 |
| Calibration & decision thresholds | Clinical action requires accurate probabilities, not just rank ordering | 0, 2, 3, 6 |
| Class imbalance & label noise | Diseases are rare; EHR/report labels are extracted with noise and missingness | 0, 1, 2, 3 |
| Label-preserving medical augmentation | Flipping a chest X-ray can turn normal anatomy into dextrocardia | 0, 2 |
| Confounding & causal inference (potential outcomes) | Observational EHR treatments are confounded by severity; correlation != treatment effect | 0, 3, 5, 6 |
| Clinical data standards (DICOM, WSI, FHIR/HL7, ICD) | Modality geometry, bit depth (12–16 bit CT), and temporal cutoffs live in the data format | 1, 2, 3, 4 |
| Survival analysis & censoring (Cox, C-index, time-dependent AUC) | Clinical endpoints like 1–6 year cancer risk are right-censored time-to-event outcomes | 2, 3, 6 |
| Multimodal representation & input engineering | Turning 3D volumes, gigapixel slides, 12-lead ECGs, and PDFs into transformer tokens | 2, 4 |
| Generalist vs specialist tuning & cost-accuracy frontiers | Routing between small/fast models, specialist encoders, and high-effort frontier models | 3, 4, 5 |
| Agentic tool use, code execution & verification | Reading FHIR servers, querying SQL EHRs, measuring ECG grids, catching flawed premises | 4, 5 |
| Last-mile reliability (`pass@1` vs sub-check accuracy) | Passing 90% of individual checks still fails ~45% of end-to-end administrative/clinical tasks | 4, 5, 6 |
| Clinician-AI interaction & automation bias | Even AI-literate physicians adopt planted model errors; UX and verification matter as much as AUC | 5, 6 |
| Dataset shift, fairness & regulation (LGPD/HIPAA) | Models degrade across hospitals, scanners, eras, and underserved populations | 1, 3, 6 |

## Hypothesis Ladder

| Phase | Key hypothesis | Depends on | Unlocks |
| --- | --- | --- | --- |
| 0 | Patient-overlap leakage and prevalence shifts change clinical conclusions far more than standard metric summaries admit | — | Honest clinical evaluation habits |
| 1 | Missingness and coding patterns in real health-system data (e.g., SUS / EHR) are non-random and leak center/access effects | P0 | Realistic data preprocessing & audit checklists |
| 2 | Task-specific imaging/risk models learn real clinical signal, but require external-cohort validation and calibration to separate biology from scanner/site shortcuts | P0, P1 | Strong specialist baselines |
| 3 | On structured EHR tabular prediction, locally trained ML (GBDT/linear) matches or beats zero-shot general LLMs unless unstructured longitudinal synthesis is required | P0, P1 | Honest baseline bar for clinical FMs |
| 4 | Generalist multimodal FMs match or beat specialized clinical pipelines across diverse tasks when paired with sound input engineering and workload-aware effort routing | P2, P3 | Anchor generalist FM foundation |
| 5 | Multi-agent critic review and deterministic tool/code execution close key single-call gaps (flawed premises, ECG measurement) at the cost of latency and verbosity | P4 | Safe asynchronous vs synchronous workflow design |
| 6 | External shift auditing, recalibration, and subgroup fairness checks expose hidden deployment failures that internal benchmarks miss | P2–P5 | Deployment-grade clinical translation |

---

## Phase 0: Foundations — Clinical Medicine, Biostatistics, ML and Evaluation Pitfalls

**Why this phase matters**: healthcare ML fails silently when standard ML instincts meet clinical reality. Random splits leak patients across train and test; accuracy hides 1% disease prevalence; flipped X-rays create impossible anatomy; observational treatment data confuse sicker patients with harmful drugs. Mastering clinical evaluation and biostatistics before scaling models prevents building impressive-looking shortcuts.

**Goal**: read any healthcare ML paper and immediately identify the unit of splitting, label provenance, clinical baseline, calibration/prevalence regime, and whether the claim is predictive, causal, or workflow-validated.

### Concepts

- **Clinical metrics (sensitivity, specificity, PPV, NPV, AUROC, AUPRC)**: conditional probabilities of disease and test outcome -> at 1% screening prevalence, 95% specificity still produces mostly false positives; AUROC alone hides this
- **Calibration & Brier score**: predicted probability vs observed event frequency -> treatment thresholds depend on calibrated risk, not just ranking
- **Patient-level splitting & temporal cutoffs**: all visits/images for one patient in one split, future outcomes masked -> prevents patient-ID memorization and future-label leakage
- **Class imbalance & weighted losses**: rare clinical events dominate unweighted cross-entropy -> requires weighted loss, focal/rebalanced training, and post-hoc recalibration
- **Label-preserving medical data augmentation**: domain-valid transforms -> anatomical orientation, Hounsfield units, and staining carry diagnostic meaning
- **Confounding, selection bias & causal inference (potential outcomes)**: $P(Y \mid X) \neq P(Y \mid \text{do}(X))$ -> clinical records reflect clinician decisions (testing bias, confounding by indication), not randomized experiments
- **The myth of universal generalizability**: clinical populations, protocols, and coding drift across hospitals and eras -> external validation tests transportability, not universal truth

### Readings

Books, courses, foundational papers and code for this phase: [Study Guide -> Phase 0](./study-guide.md#phase-0-foundations).

- [ ] [Artificial intelligence in healthcare: past, present and future](../../../papers/artificial-intelligence-in-healthcare-past-present-and-future/paper.pdf) ([local notes](../../../papers/artificial-intelligence-in-healthcare-past-present-and-future/README.md)): concise map of structured clinical ML vs clinical NLP and regulatory/data-exchange hurdles
- [ ] [Deep Learning in Medicine](../../../papers/deep-learning-in-medicine/paper.pdf) (NEJM): clinical perspective on what deep learning can and cannot yet solve at the bedside
- [ ] [A Review of Challenges and Opportunities in Machine Learning for Health](../../../papers/a-review-of-challenges-and-opportunities-in-machine-learning-for-health/paper.pdf): foundational taxonomy of healthcare ML data, bias, and deployment challenges
- [ ] [The myth of generalisability in clinical research and machine learning in health care](https://www.thelancet.com/action/showPdf?pii=S2589-7500%2820%2930186-2) (Lancet Digital Health): why local validation, recalibration, and continuous monitoring matter more than chasing universal AUC
- [ ] [Deep learning for healthcare: review, opportunities and challenges](https://academic.oup.com/bib/article/19/6/1236/3800524) & [Medical deep learning — A systematic meta-review](https://www.sciencedirect.com/science/article/pii/S0169260722002565?via%3Dihub): broad survey of clinical DL tasks and recurring methodological gaps
- [ ] [Defining precision health: a scoping review protocol](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7888329/pdf/bmjopen-2020-044663.pdf): conceptual scope beyond hospital acute care to prevention and longitudinal health
- [ ] [AI for Medical Diagnosis — local course notes & notebooks](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md): hands-on grounding in CXR preprocessing, weighted loss, DenseNet, patient-overlap leakage, and sensitivity/specificity

### Hands-on Milestone

Build a reusable clinical binary-classification evaluation checklist/script (patient-grouped splits, sensitivity at fixed specificity, PPV across prevalence levels, calibration curve / ECE, bootstrap 95% CIs over patients) and run it on the [AI for Medical Diagnosis notebooks](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md) or a small public clinical dataset.

### Experiments & Hypotheses

- **E0.1 — Patient-overlap leakage inflation**: compare random image-level vs patient-grouped splits on a multi-scan clinical dataset. *H*: image-level splits inflate AUROC beyond the patient-bootstrap 95% CI even for a simple baseline.
- **E0.2 — Prevalence and calibration audit**: evaluate a high-AUROC classifier across realistic screening prevalences (1%, 5%, 20%) before and after probability recalibration. *H*: weighted-loss training improves minority recall at the expense of miscalibrated probabilities unless recalibrated.

### Exit Check

You can audit any healthcare ML paper in 10 minutes and list its split unit, label source, baseline strength, calibration status, and likely shortcuts.

---

## Phase 1: Healthcare Data, Modalities and Health-System Constraints

**Why this phase matters**: healthcare data are heterogeneous, high-dimensional, irregular, noisy, and legally protected. A chest CT is 12–16 bit Hounsfield units in 3D DICOM; a histopathology slide is a gigapixel pyramid; an EHR is irregular multi-table events (FHIR/ICD/labs/notes) where missingness itself encodes clinician suspicion; public health registries like Brazil's SUS have unlinked tables and regional reporting bias.

**Goal**: understand the physical, clinical, and structural contract of every major medical modality and how data-collection mechanics shape what models can validly learn.

### Concepts

- **Medical imaging formats (DICOM, 2D CXR, 3D CT/MRI, Hounsfield windowing)**: 12–16 bit intensities and anisotropic voxel spacing -> standard 8-bit RGB pipelines clip diagnostic signal unless windowed carefully (e.g., lung/soft-tissue/bone windows in MedGemma 1.5; voxel resampling in Sybil)
- **Whole-slide imaging (WSI) & pathology pyramids**: gigapixel multi-resolution tissue scans -> requires tiling, tissue masking, magnification selection, and multiple-instance or patch-sequence aggregation
- **Electronic Health Records (EHR, FHIR R4, ICD-10/11, labs, clinical notes)**: multi-table, irregularly sampled, partly structured and partly free text -> time cutoffs (masking post-discharge coding) are essential to prevent target leakage
- **Waveforms & physiological signals (12-lead ECG, wearables)**: continuous time series vs rendered PDF/image plots -> rendered ECG images lose fine interval precision without measurement tools (seen directly in Gemini 4)
- **Public health & administrative registries (SUS / DATASUS / PySUS / Onco-360)**: population-scale epidemiology without full patient linkage or molecular biomarkers -> strong for burden, access, stage-at-diagnosis, and inequity modeling; weak for individual causal inference
- **Privacy, de-identification & governance (LGPD, HIPAA, credentialed DUAs)**: clinical data are identifiable and regulated -> governs which models can run via cloud APIs vs local/open-weight deployment

### Readings

Books, courses, foundational papers and code for this phase: [Study Guide -> Phase 1](./study-guide.md#phase-1-healthcare-data-modalities-and-health-system-constraints).

- [ ] [MIT 6.S897 Machine Learning for Healthcare](https://ocw.mit.edu/courses/6-s897-machine-learning-for-healthcare-spring-2019) & [MIT Collaborative Data Science for Healthcare](https://www.edx.org/learn/data-science/massachusetts-institute-of-technology-collaborative-data-science-for-healthcare): clinical data realities, MIMIC workflows, and clinician-engineer collaboration
- [ ] [Introdução à Análise de Dados para pesquisa no SUS (Fiocruz)](https://cursosqualificacao.campusvirtual.fiocruz.br/hotsite/analise-dados-sus) & [PySUS](https://github.com/AlertaDengue/PySUS): practical access and cleaning for Brazil's Universal Health System (SUS) datasets
- [ ] [Onco-360 Foundation: Evaluation and Use Plan](../../virtual-cell-research/03-data/onco-360-foundation.md): worked example of auditing a real Brazilian oncology health-system dataset (unit-of-analysis ladder, missingness traps, what it can and cannot answer)
- [ ] [MedGemma 1.5 Technical Report §4 — Input engineering for high-dimensional modalities](../../../papers/medgemma/TECHNICAL_REPORT.md): concrete engineering of 3D CT/MRI slicing, windowing, and WSI patch tokenization under a 32K token cap
- [ ] [Sybil Technical Report §2 — Data & Training Setup](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md): concrete DICOM ordering, voxel spacing, NLST schema, and censoring distribution

### Hands-on Milestone

Profile one public clinical or public-health dataset (e.g., SUS via `PySUS` or Onco-360 parquet audit, or a public imaging/tabular medical dataset) and produce a coverage & data-quality report: unit of observation, missingness by region/site/year, label era breaks, and leakage hazards.

### Experiments & Hypotheses

- **E1.1 — Non-random missingness audit**: quantify whether missing stage/lab/metadata rates correlate with geography, facility, or outcome in a public health dataset (e.g., Painel-Oncologia / SUS). *H*: missingness is strongly structured by site/region rather than missing at random, making naive imputation biased.

### Exit Check

You can write a data contract for a medical imaging, EHR, or registry dataset specifying unit of analysis, temporal cutoff, missingness semantics, and privacy/governance constraints.

---

## Phase 2: Specialist Clinical Models — Medical Imaging, Screening and Prognosis

**Why this phase matters**: specialist supervised and self-supervised models established the first clinical-grade ML benchmarks in dermatology, radiology, pathology, and cancer risk forecasting. They remain the baseline every generalist foundation model must match or justify trading off against.

**Goal**: understand how specialist 2D, 3D, gigapixel, and time-to-event clinical models are trained, supervised, calibrated, and externally validated.

### Concepts

- **2D medical classification & multi-label detection (CNNs / ViTs)**: dermatology photos, chest X-rays, fundus images -> label noise from NLP-extracted radiology reports and domain shift across hospitals
- **Gigapixel whole-slide pathology (patch tiling + MIL)**: classifying metastases or subtypes from $100{,}000 \times 100{,}000$ px slides -> weak slide-level labels, stain variation across labs, and attention/MIL pooling
- **3D volumetric risk & survival modeling**: predicting *future* disease incidence from a single scan (e.g., Sybil 1–6 year lung cancer risk from LDCT) -> right-censoring, hazard parameterization, auxiliary lesion-attention supervision
- **Video & movement biomarkers**: deep learning on clinical videos (e.g., spontaneous infant movements for early cerebral palsy) -> pose/spatiotemporal features and small-cohort external validation
- **External & multi-country validation**: evaluating locked checkpoints across independent health systems (e.g., NLST -> MGH + CGMH Taiwan in Sybil) -> distinguishes clinical signal from cohort artifacts

### Readings

Books, courses, foundational papers and code for this phase: [Study Guide -> Phase 2](./study-guide.md#phase-2-specialist-clinical-models--medical-imaging-screening-and-prognosis).

- [ ] [Dermatologist-level classification of skin cancer with deep neural networks](../../../papers/dermatologist-level-classification-of-skin-cancer-with-deep-neural-networks/paper.pdf) (Nature 2017): landmark transfer-learning medical vision study and taxonomy-based classification
- [ ] [CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning](https://arxiv.org/pdf/1711.05225): classic multi-label chest X-ray DenseNet benchmark and label-extraction caveats
- [ ] [Detecting Cancer Metastases on Gigapixel Pathology Images](../../../papers/detecting-cancer-metastases-on-gigapixel-pathology-images/paper.pdf): patch-based gigapixel histopathology detection and hard-negative mining
- [ ] [Deep Learning in Medical Image Analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC7442218/pdf/nihms-1617552.pdf): structured review of medical imaging architectures, segmentation, and detection
- [ ] [Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest CT](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/paper.pdf) ([engineering report](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md)): 3D volumetric risk prediction, survival loss, attention supervision, and multi-site external validation
- [ ] [Development and Validation of a Deep Learning Method to Predict Cerebral Palsy From Spontaneous Movements in Infants at High Risk](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2794246) & [Uncovering early predictors of cerebral palsy through ML](https://bmjpaedsopen.bmj.com/content/bmjpo/8/1/e002800.full.pdf): non-radiology clinical screening (video + tabular case-control)
- [ ] [Foundation Models in Biomedical Imaging: Turning Hype into Reality](https://arxiv.org/abs/2512.15808): critical bridge from specialist imaging CNNs to imaging foundation models

### Hands-on Milestone

Train or evaluate a specialist medical imaging classifier (e.g., DenseNet/ViT on chest X-rays or dermoscopy) with patient-level splits, weighted loss, probability calibration, and a clinical baseline, then inspect failure cases and shortcut sensitivity (e.g., cropping/background perturbations).

### Experiments & Hypotheses

- **E2.1 — Specialist shortcut & calibration stress test**: compare a specialist imaging classifier's AUROC and calibration under label-preserving vs artifact/border perturbations. *H*: models with high internal AUROC can rely on non-anatomical shortcuts (markers, borders, framing) unless checked with negative controls.

### Exit Check

You can design a specialist medical imaging or prognostic risk pipeline end-to-end, specify its survival/classification loss and external validation protocol, and name the exact baseline a generalist FM must beat.

---

## Phase 3: Longitudinal EHR and Disease Trajectory Modeling

**Why this phase matters**: most clinical decisions depend on longitudinal patient history — medications, diagnoses, lab trends, vitals, and narrative notes — not a single image. Yet structured clinical tabular data are where simple local ML models (GBDT, regularized regression) routinely beat large language models. Knowing *when* sequence/foundation models add value over local ML is central to moving medicine forward.

**Goal**: master longitudinal EHR representation learning, disease trajectory forecasting, and honest benchmarking against strong locally trained tabular and survival baselines.

### Concepts

- **FHIR-based deep EHR representation**: serializing heterogeneous hospital events (codes, labs, free text, timestamps) without manual feature engineering -> Rajkomar et al.'s template for deep EHR prediction
- **Locally trained ML vs generalist LLMs on structured prediction**: GBDT/logistic models trained on local hospital distributions vs prompted/zero-shot LLMs -> local prevalence, coding conventions, and continuous lab distributions favor local tabular models (JAMIA 2025)
- **EHR foundation models & disease trajectory transformers**: pretraining next-event / masked-event transformers over longitudinal patient timelines (e.g., DT-Transformer, early pancreatic cancer EHR FMs) -> tests whether transfer learning across millions of patient histories beats task-specific models
- **Strict temporal cutoffs & prediction windows**: masking future discharge summaries, billing codes, and outcomes (as in ClinSeek over MIMIC-IV) -> prevents silent temporal leakage
- **Multicentric cohort generalization**: validating EHR risk models across hospitals and populations (LABDAPS/USP studies) -> hospital coding shift breaks models trained on a single center

### Readings

Books, courses, foundational papers and code for this phase: [Study Guide -> Phase 3](./study-guide.md#phase-3-longitudinal-ehr-and-disease-trajectory-modeling).

- [ ] [Scalable and accurate deep learning with electronic health records](../../../papers/scalable-and-accurate-deep-learning-with-electronic-health-records/paper.pdf) (npj Digital Medicine 2018): FHIR-based deep EHR modeling across mortality, readmission, length of stay, and discharge diagnoses
- [ ] [Large language models are less effective at clinical prediction tasks than locally trained machine learning models](https://academic.oup.com/jamia/article/32/5/811/8064348) (JAMIA 2025): essential empirical reality check — local tabular ML as the mandatory baseline
- [ ] [DT-Transformer: A Foundation Model for Disease Trajectory Prediction on a Real-world Health System](https://arxiv.org/abs/2605.14227): longitudinal health-system transformer for multi-disease trajectory forecasting
- [ ] [Evaluating EHR Foundation Models for Early Pancreatic Cancer Detection](https://media.licdn.com/dms/document/media/v2/D4E1FAQEDeQJU1iZ7tw/feedshare-document-sanitized-pdf/B4EZ474tziHYBE-/0/1779121185005?e=1779757200&v=beta&t=uMixuAouFGSzzAU5KJ4Nyf95oKhFSuWj7JdOM5CLKrA) *(verify permanent archival link/PDF when reading)*: early low-prevalence cancer detection from longitudinal EHRs
- [ ] [LABDAPS/USP book: Inteligência artificial, saúde e decisão](https://labdaps.fsp.usp.br/livro) & [Chiavegatto advisor notes](../../usp-masters/advisors/chiavegatto.md) (multicentric cohorts, chronic disease prediction, dataset shift review 2025): population and multicentric EHR modeling in Brazil

### Hands-on Milestone

Build a longitudinal clinical prediction benchmark (on public tabular/EHR-style data or MIMIC once credentialed) comparing regularized logistic/Cox regression, GBDT (LightGBM/XGBoost), and a simple sequence/LLM baseline under strict temporal and site/cohort splits.

### Experiments & Hypotheses

- **E3.1 — Local tabular ML vs LLM prompting on structured clinical risk**: compare tuned GBDT and logistic regression against zero-shot/few-shot LLM prompting on a public clinical tabular task using AUROC, AUPRC, and ECE. *H*: locally trained GBDT/logistic models outperform zero-shot LLM prompting on both discrimination and probability calibration.

### Exit Check

You can explain why local tabular ML often beats LLMs on structured EHR risk prediction, design leak-free temporal cutoffs, and specify where EHR foundation models or long-context LLMs genuinely add value.

---

## Phase 4: Generalist and Multimodal Medical Foundation Models (Anchor Track)

**Why this phase matters**: in ~3 years, medical AI has evolved from task-tuned clinical LLMs (Med-PaLM) to multimodal specialist-tuned models (Med-PaLM M, Med-Gemini, MedGemma 1.5) to unspecialized frontier generalist portfolios (Gemini 4) that combine native perception, long-context chart synthesis, live software operation, and controllable test-time compute. Understanding this trajectory — what specialization still buys, what input engineering and tool use replace, and where frontier models still break — is the anchor track of this workspace.

**Goal**: deeply understand the architecture, training stages, input engineering, effort-scaling dynamics, cost-accuracy frontiers, and empirical failure modes of generalist medical foundation models.

### Concepts

- **Clinical knowledge encoding & instruction tuning (Med-PaLM -> Med-PaLM 2)**: how general LLMs encode clinical knowledge and how alignment/prompting shapes safety, factuality, and rubric adherence
- **Generalist vs special-purpose tuning**: when prompting/reasoning on a generalist frontier model outperforms domain fine-tuning (Nori et al. `2311.16452`; Gemini 4 zero-shot vs Med-Gemini fine-tuning) — and when compact open-weight specialized models (MedGemma 1.5 4B) win on privacy, latency, and local deployment
- **Multimodal input representation engineering vs native encoders**: packing 3D CT/MRI slices, multi-window Hounsfield channels, and WSI patches into a fixed context window (MedGemma 1.5) vs native modality encoders & decoders (MKB) vs agentic tool/code inspection (Gemini 4)
- **Test-time reasoning effort & tool-call persistence**: two effort-scaling regimes — wide-range models cut cost by ending multi-turn exploration early (hurting agentic workflows), while narrow-range models sustain tool depth (Gemini 4 §3.2)
- **Empirical cost-accuracy Pareto frontiers**: workload-aware routing across fast/cheap tiers and high-depth frontier models; cache-equalized and tokenizer-aware cost accounting (Gemini 4 §3.1, Appendix C)
- **Benchmark measurement sensitivity**: length penalties, turn-count deductions, default API refusals on acute-care queries, and LLM-judge variance can invert leaderboard rankings (Gemini 4 §3.3–3.4)

### Readings

Books, courses, foundational papers and code for this phase: [Study Guide -> Phase 4](./study-guide.md#phase-4-generalist-and-multimodal-medical-foundation-models).

- [ ] [Large Language Models Encode Clinical Knowledge](https://arxiv.org/pdf/2212.13138) (Med-PaLM, Nature 2023): MultiMedQA and clinician rubric evaluation for clinical LLMs
- [ ] [Towards Expert-Level Medical Question Answering with Large Language Models](https://arxiv.org/pdf/2305.09617) (Med-PaLM 2, Nature Medicine 2025): domain fine-tuning + ensemble refinement on medical QA
- [ ] [Towards Generalist Biomedical AI](https://arxiv.org/pdf/2307.14334) (Med-PaLM M, NEJM AI 2024): early single-weight multimodal biomedical generalist across text, radiology, pathology, dermatology, and genomics
- [ ] [Can Generalist Foundation Models Outcompete Special-Purpose Tuning? Case Study in Medicine](https://arxiv.org/pdf/2311.16452): Medprompt and the generalist-vs-specialist debate
- [ ] [Capabilities of Gemini Models in Medicine](https://arxiv.org/pdf/2404.18416) (Med-Gemini, 2024) & [Journal Club Debate video](https://www.youtube.com/watch?v=qj-4_dP6BQw): web search, uncertainty-guided reasoning, and custom modality encoders
- [ ] [MedGemma 1.5 Technical Report — local read](../../../papers/medgemma/TECHNICAL_REPORT.md) (`arXiv:2604.05081`, plus MedGemma 1 `arXiv:2507.05201`): open-weight 4B multimodal medical FM — continued pretraining, teacher distillation, RL, and 3D CT/MRI/WSI input engineering
- [ ] [Monkey King Bang (MKB) — local technical read](../../../papers/mkb/README.md): alternative architectural paradigm — native modality encoders + native decoders (including medical segmentation masks) around a shared LLM backbone
- [x] **[Capabilities of Gemini 4 in Medicine](../papers/capabilities-of-gemini-4-in-medicine.pdf)** (Google DeepMind, Dec 2026) — **[Paper Note](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md)**: 12 interactive/multimodal/EHR benchmarks (11,359 tasks), cost-accuracy Pareto frontier, effort scaling, Antigravity multi-agent harness, and 6 real-world partner audits
- [ ] [Gemma 4 Technical Report](https://arxiv.org/abs/2607.02770) (2026 arXiv): open-weight general base for medical tuning ([Notes](../02-paper-notes/gemma-4-technical-report.md); skimmed)
- [ ] [MedGemma, Nature Medicine 2026: supplementary information](https://doi.org/10.1038/s41591-026-04626-w): evaluation protocol and per-task tables for open MedGemma 4B/27B ([Notes](../02-paper-notes/medgemma-nature-medicine-supplement.md); supplement only, main article unread)
- [ ] [Multimodal Healthcare AI: Vision-Language Applications for Radiology](https://arxiv.org/pdf/2402.14252) & [Medical multimodal foundation models in clinical diagnosis and treatment](https://www.sciencedirect.com/science/article/abs/pii/S0933365725002003): clinical VLM design and multimodal taxonomy
- [ ] [A Comprehensive Survey of Foundation Models in Medicine](https://arxiv.org/pdf/2406.10729) & [Foundation Model in Biomedicine](https://arxiv.org/pdf/2503.02104): survey references for the broader medical FM landscape

### Hands-on Milestone

Reproduce or dissect one open-weight medical multimodal FM workflow (e.g., MedGemma 1.5 input preprocessing/inference notebooks for CXR/CT/document JSON extraction) and build a lightweight evaluation harness that reports raw score, length-adjusted score, refusal rate, and token/cost per task.

### Experiments & Hypotheses

- **E4.1 — Length-penalty & grading sensitivity audit**: evaluate open-weight or API models on clinical case prompts under unadjusted vs length-adjusted rubrics. *H*: verbosity adjustments can invert rankings between concise and verbose reasoning settings without changing underlying clinical accuracy (directly testing the Gemini 4 §3.4 phenomenon).
- **E4.2 — Input representation ablation for medical imaging/documents**: compare naive downsampled single-window 2D input vs multi-window RGB packing / structured OCR+image input on a public medical benchmark. *H*: input representation engineering yields larger gains than prompt tuning alone on high-dynamic-range medical inputs.

### Exit Check

You can trace the evolution from Med-PaLM -> Med-Gemini -> MedGemma 1.5 -> Gemini 4, explain when to choose an open compact medical FM vs a frontier generalist API, and critique any medical FM benchmark on weighting, length bias, caching, and refusals.

---

## Phase 5: Clinical Reasoning, Agentic Workflows and Clinician-AI Collaboration

**Why this phase matters**: raw single-call accuracy is not clinical utility. Clinicians ask more about treatment and management than diagnosis; autonomous agents hit a steep last-mile reliability cliff (`90%+` sub-check accuracy yet `23–55%` strict `pass@1`); and randomized trials show physicians can fall prey to automation bias when shown plausible model errors. Designing verified, tool-augmented, clinician-in-the-loop systems is where medical AI succeeds or fails in practice.

**Goal**: understand multi-agent verification, tool and code execution for clinical data, agentic treatment/care-planning workflows, and evidence-based clinician-AI and patient-AI interaction design.

### Concepts

- **Multi-agent verification (orchestrator-researcher-critic)**: separating drafting, evidence gathering, and independent critique -> catches flawed clinical premises and ungrounded numbers (Gemini 4 §3.5), but adds latency and verbosity suited to asynchronous reviews (tumor boards, genetics) rather than point-of-care sync chat
- **Code execution as a clinical perception/analysis tool**: writing Python to crop/measure ECG pixel intervals, query SQL/FHIR EHRs, or audit genomics tables -> turns qualitative vision/text models into quantitative analysts (Gemini 4 §3.5, §4.1–4.2)
- **Last-mile reliability cliff (`pass@1` vs sub-check accuracy)**: multiplicative failure across sequential portal/EHR/deliverable checks -> requires deterministic rule checks, hold-on-ambiguity gates, and human sign-off
- **Clinician-AI collaboration & automation bias**: how clinicians edit AI-drafted radiology reports or diagnostic suggestions -> measure *clinician + AI* vs *clinician alone* and *AI alone*, not AI alone
- **Patient-centered communication**: translating complex imaging or guidelines into understandable, actionable, safe patient outputs (ReXplain video reports; Johns Hopkins clinician-governed coaching bank)
- **Agentic clinical decision support & subspecialty democratization**: orchestrating guidelines, patient history, and evidence for specialty treatment recommendations (e.g., breast cancer treatment agents)

### Readings

Books, courses, foundational papers and code for this phase: [Study Guide -> Phase 5](./study-guide.md#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration).

- [ ] [Collaboration between clinicians and vision–language models in radiology report generation](../../../papers/collaboration-between-clinicians-and-vision–language-models-in-radiology-report-generation/paper.pdf) (Nature Medicine 2025): empirical study of radiologist + VLM report drafting and error modes
- [ ] [ReXplain: Translating Radiology into Patient-Friendly Video Reports](https://arxiv.org/pdf/2410.00441): multimodal patient-facing translation of radiology findings
- [ ] [Towards Democratization of Subspeciality Medical Expertise](https://arxiv.org/pdf/2410.03741): expanding access to subspecialty clinical reasoning
- [ ] [Agentic systems for breast cancer treatment recommendations](https://arxiv.org/abs/2607.12051): multi-step agentic reasoning for oncology treatment planning
- [ ] [Capabilities of Gemini 4 in Medicine — §3.2, §3.5 & §4](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md): agentic FHIR/portal/SQL benchmarks, Antigravity orchestrator-critic + code + literature study, and Abridge/Practo/Johns Hopkins workflow audits
- [ ] [Training language models in simulation for psychiatric intake](https://arxiv.org/abs/2610.40476) and [ResidencyRL](https://arxiv.org/abs/2608.07418) (2026 arXiv): multi-turn RL against simulated patients; read the evaluator-independence caveat ([Notes](../02-paper-notes/psychiatric-intake-rl-simulation.md), [Notes](../02-paper-notes/residencyrl.md); both skimmed)
- [ ] [Towards Expert-level Medical AI for Real-time Video Consultations](https://arxiv.org/abs/2608.09861) (AMIE Video, 2026 arXiv): live audio-video multi-agent consult vs PCPs ([Notes](../02-paper-notes/amie-video-realtime-consultations.md); skimmed)
- [ ] [The Anatomy of a Personal Health Agent](https://arxiv.org/abs/2508.20148) (2025 arXiv): wearable-data agent with data-science, expert and coach sub-agents ([Notes](../02-paper-notes/personal-health-agent.md); abstract and introduction only)
- [ ] [Multimodal, Generative, and Agentic AI for Pathology (talk)](https://www.youtube.com/watch?v=tbJwdK48hJw&list=PLlMMtlgw6qNjROoMNTBQjAcdx53kV50cS&index=2): agentic workflows in computational pathology

### Hands-on Milestone

Build a minimal clinical verification harness (Draft -> Deterministic Tool/Calculator/Code Check -> Independent Critic with Primary-Source Citation Check) on a small set of synthetic or public clinical vignettes including planted flawed-premise and clean-control cases, measuring sensitivity *and* false-positive rate.

### Experiments & Hypotheses

- **E5.1 — Independent critic vs single-call on flawed-premise clinical prompts**: test whether an explicit critic step that checks claims against provided source snippets reduces unsupported claims and flawed-premise compliance without inflating false-positive flags on clean inputs. *H*: critic verification cuts unsupported claims significantly, while clean-order controls reveal any over-flagging trade-off.
- **E5.2 — Code execution for quantitative clinical measurements**: compare direct VLM estimation vs Python-assisted measurement on rendered clinical plots/ECGs or lab tables. *H*: code-assisted calculation reduces numeric/interval errors compared to direct visual readout.

### Exit Check

You can design an agentic clinical workflow that separates synchronous vs asynchronous compute budgets, enforces deterministic verification gates, includes clean negative controls, and defines how clinician oversight is evaluated.

---

## Phase 6: Clinical Validation, Deployment, Safety and Bio-to-Clinic Translation

**Why this phase matters**: a model moves medicine forward only when it survives contact with real hospitals, diverse populations, changing standards of care, and regulatory scrutiny — and when discoveries from molecular/biological AI actually translate into better screening, prognosis, or therapy for patients.

**Goal**: connect clinical ML models to prospective validation, dataset-shift monitoring, health-equity auditing, precision oncology, and the molecular/virtual-cell layer in [`virtual-cell-research`](../../virtual-cell-research/README.md).

### Concepts

- **Dataset shift detection & mitigation**: covariate, label, and concept shift across hospitals, scanners, and years -> continuous monitoring, local recalibration, and shift-aware training (LABDAPS 2025 review)
- **Fairness, subgroup equity & health-system disparities**: stratified performance across race, sex, age, socioeconomic status, and public vs private care (SUS) -> global AUC can hide severe harm in underserved subgroups
- **Prospective & randomized clinical evaluation**: moving from retrospective benchmarks (Rung 1–3) to prospective clinician-in-the-loop trials (Rung 4) measuring workflow time, diagnostic/management accuracy, and patient outcomes
- **Precision oncology & multimodal risk/response**: integrating clinical variables, imaging, pathology, and molecular/genomic data for early detection, risk stratification, and drug response prediction
- **Bio-to-clinic translation bridge**: linking protein/genomic/single-cell/spatial models ([`virtual-cell-research`](../../virtual-cell-research/README.md)) to clinical endpoints (variant reclassification, target discovery via Mendelian randomization, liquid biopsy early detection, digital pathology)

### Readings

Books, courses, foundational papers and code for this phase: [Study Guide -> Phase 6](./study-guide.md#phase-6-clinical-validation-deployment-safety-and-bio-to-clinic-translation).

- [ ] [The AI revolution: how multimodal intelligence will reshape the oncology ecosystem](https://www.nature.com/articles/s44387-025-00044-4) (Nature 2025): end-to-end multimodal clinical oncology vision
- [ ] [A multimodal machine learning model for the stratification of breast cancer risk](https://www.nature.com/articles/s41551-024-01302-7) (Nature BME 2024): combining imaging and clinical risk factors
- [ ] [Deep learning methods for drug response prediction in cancer: Predominant and emerging trends](../../../papers/deep-learning-methods-for-drug-response-prediction-in-cancer.pdf/paper.pdf) & [ML Prediction of Cancer Cell Sensitivity to Drugs](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0061318&type=printable): bridging pharmacogenomics to treatment response
- [ ] [TxGemma (`arXiv:2504.06196`, `arXiv:2406.06316`)](https://arxiv.org/pdf/2504.06196): therapeutic/drug-discovery specialist family built on Gemma
- [ ] [LABDAPS/USP dataset shift & fairness papers](../../usp-masters/advisors/chiavegatto.md) (*Strategies for detecting and mitigating dataset shift in ML for health predictions*, JBI 2025; *Fairness of ML algorithms*, JAMA Network Open 2023)
- [ ] Cross-links to [`virtual-cell-research`](../../virtual-cell-research/README.md): [Multimodal Diagnostic Proposal (cfDNA early cancer detection)](../../virtual-cell-research/00-plan/proposals/multimodal-diagnostic-proposal.md), [UNI](../../virtual-cell-research/02-paper-notes/uni-pathology-fm.md), [CONCH](../../virtual-cell-research/02-paper-notes/conch-pathology-vlm.md), [Prov-GigaPath](../../virtual-cell-research/02-paper-notes/prov-gigapath.md), [Glyph](../../virtual-cell-research/02-paper-notes/glyph.md)

### Hands-on Milestone

Write a clinical validation & deployment audit (model card + shift test + subgroup equity table + calibration plot + prospective trial design sketch) for one model trained in Phases 2–5, tested across a held-out site, time era, or demographic subgroup.

### Experiments & Hypotheses

- **E6.1 — Cross-region / cross-era shift audit on Brazilian public health data**: train a stage-at-diagnosis or time-to-treatment model on one macroregion/period of SUS/Onco-360 data and evaluate on a held-out macroregion/period before and after local recalibration. *H*: cross-region shift degrades calibration and subgroup PPV substantially even if rank discrimination stays moderate, and simple local recalibration recovers part of the calibration loss.

### Exit Check

You can design a Rung-3 safety audit and Rung-4 prospective evaluation plan for a clinical AI tool, specifying baselines, subgroup slices, shift monitors, governance/LGPD requirements, and failure-escalation paths.

---

## Cross-Cutting Tracks

These run in parallel across every phase.

### Evaluation Science and Strong Baselines

- Never judge a medical FM without a simple clinical/local baseline (clinical score, logistic/Cox, GBDT, or specialist encoder).
- Always inspect: split unit (patient/site/time), raw vs length/turn-adjusted scores, refusal rates, task-weighting sensitivity, and negative/clean controls (to measure false positives, not only sensitivity).

### Causal Inference and Confounding

- Core text already in repo: Hernán & Robins, [*Causal Inference: What If*](https://static1.squarespace.com/static/675db8b0dd37046447128f5f/t/677676888e31cc50c2c33877/1735816881944/hernanrobins_WhatIf_2jan25.pdf) ([`virtual-cell-research` note](../../virtual-cell-research/02-paper-notes/hernan-robins-causal-inference-what-if.md)) + [`books/causal-inference-with-python/`](../../../books/causal-inference-with-python/README.md).
- Distinguish risk prediction ("who is at risk?") from treatment recommendation ("what happens if we intervene?"), and recognize confounding by indication and immortal-time bias in EHRs.

### Interpretability and Clinical Trust

- "Decodable is not used" (see [Multimodal Diagnostic Proposal](../../virtual-cell-research/00-plan/proposals/multimodal-diagnostic-proposal.md)) and "fluent rationale is not grounded" (see [Gemini 4 partner audits](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md)).
- Prefer verifiable primary-source citations, deterministic calculations, and mechanistic/biological sanity checks over post-hoc narrative explanations.

### Ethics, Privacy, Equity and Regulation

- Patient-identifiable clinical data require institutional ethics approval, de-identification, and LGPD/HIPAA compliance; never send PHI to unapproved endpoints.
- Track subgroup equity (age, sex, race, region, public vs private access) and recognize the boundary between a foundational research model and a regulated medical device (SaMD / FDA / ANVISA).

---

## Appendix A: Repo Resource Inventory

Summary of existing repository locations mined to build v1 of this roadmap:

- **Root link index**: [`README.md`](../../../README.md) (`ML/AI & Healthcare`, `ML for Clinical Knowledge`, `Precision Health`, `Cancer`, `Causal Inference`, `Multimodal Machine Learning`, `Research & Laboratories`, `Central Resources`, `Jobs` -> `careers/research-scientist-health-ai-openaI.pdf`)
- **Personal curriculum**: [`learning-path.md`](../../../learning-path.md) (`Machine Learning in Biomedicine -> AI/ML in Healthcare`, `Biology Foundation Models`, `Deep Learning Foundation`, `Engineering`)
- **Local healthcare papers & technical reports**: [`papers/`](../../../papers/) (`medgemma/TECHNICAL_REPORT.md`, `mkb/README.md`, `sybil-.../report.md` & `paper.pdf`, `scalable-and-accurate-deep-learning-with-electronic-health-records/paper.pdf`, `dermatologist-level-classification-of-skin-cancer-with-deep-neural-networks/paper.pdf`, `detecting-cancer-metastases-on-gigapixel-pathology-images/paper.pdf`, `collaboration-between-clinicians-and-vision–language-models-in-radiology-report-generation/paper.pdf`, `deep-learning-in-medicine/paper.pdf`, `artificial-intelligence-in-healthcare-past-present-and-future/`, `a-review-of-challenges-and-opportunities-in-machine-learning-for-health/paper.pdf`, `deep-learning-methods-for-drug-response-prediction-in-cancer.pdf/paper.pdf`)
- **Local coursework**: [`courses/ai-for-medicine/ai-for-medical-diagnosis/`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md), [`courses/multimodal-machine-learning/`](../../../courses/multimodal-machine-learning/README.md), [`courses/agentic-ai/`](../../../courses/agentic-ai/README.md)
- **Cross-linked research notes**: [`research/virtual-cell-research/`](../../virtual-cell-research/README.md) (pathology FMs, `onco-360-foundation.md`, `multimodal-diagnostic-proposal.md`, `glyph.md`) and [`research/usp-masters/advisors/chiavegatto.md`](../../usp-masters/advisors/chiavegatto.md)

## Appendix B: Datasets and Benchmarks Cheat-Table

Full details, access tiers, and split caveats live in [`03-data/datasets.md`](../03-data/datasets.md).

| Dataset / Benchmark | Modality | Primary phase(s) | Access tier |
| --- | --- | --- | --- |
| NIH ChestX-ray / MIMIC-CXR | 2D Chest X-ray + reports | 0, 2, 4 | Public / Credentialed (PhysioNet) |
| EyePACS / ISIC / PTB-XL | Fundus / Dermoscopy / 12-lead ECG | 2, 4 | Public |
| NLST LDCT (Sybil) | 3D Chest CT + 6-yr cancer survival | 1, 2 | Controlled (NCI/CDAS) |
| MIMIC-IV | Longitudinal ICU/Hospital EHR (tables + notes) | 1, 3, 4 | Credentialed (PhysioNet) |
| SUS / DATASUS (`PySUS`) & Onco-360 | Brazilian public health & cancer epidemiology | 1, 3, 6 | Public (aggregate/de-identified) |
| HealthBench Professional / MLCR v1.1 | Clinician consults / scanned long charts | 4, 5 | Public external benchmarks |
| PhysicianBench / HealthAdminBench v2 / HealthAgentBench v2 / ClinSeek / DAYJOB | Interactive FHIR, web portals, imaging/EHR code agents | 4, 5 | Public/external agentic suites (some require MIMIC-IV) |

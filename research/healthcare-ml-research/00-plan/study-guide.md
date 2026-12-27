# Healthcare ML Study Guide: Books, Courses, Papers and Codebases

The companion to the [Healthcare ML Roadmap](./roadmap.md). The roadmap says *what* to learn and *why*. This guide says *where the fundamental principles live* — grounded in the books, courses, foundational papers, notebooks, and repositories already tracked in this repo ([`README.md`](../../../README.md), [`learning-path.md`](../../../learning-path.md), [`courses/`](../../../courses/), and [`papers/`](../../../papers/)).

To make this stick, practice each phase with the [Practice Guide](./practice-guide.md).

Every section links back to its matching roadmap phase.

## Table of Contents

- [Healthcare ML Study Guide: Books, Courses, Papers and Codebases](#healthcare-ml-study-guide-books-courses-papers-and-codebases)
  - [Table of Contents](#table-of-contents)
  - [How to Study a Clinical Model or Codebase](#how-to-study-a-clinical-model-or-codebase)
  - [Study Order at a Glance](#study-order-at-a-glance)
  - [Phase 0: Foundations](#phase-0-foundations)
  - [Phase 1: Healthcare Data, Modalities and Health-System Constraints](#phase-1-healthcare-data-modalities-and-health-system-constraints)
  - [Phase 2: Specialist Clinical Models — Medical Imaging, Screening and Prognosis](#phase-2-specialist-clinical-models--medical-imaging-screening-and-prognosis)
  - [Phase 3: Longitudinal EHR and Disease Trajectory Modeling](#phase-3-longitudinal-ehr-and-disease-trajectory-modeling)
  - [Phase 4: Generalist and Multimodal Medical Foundation Models](#phase-4-generalist-and-multimodal-medical-foundation-models)
  - [Phase 5: Clinical Reasoning, Agentic Workflows and Clinician-AI Collaboration](#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration)
  - [Phase 6: Clinical Validation, Deployment, Safety and Bio-to-Clinic Translation](#phase-6-clinical-validation-deployment-safety-and-bio-to-clinic-translation)
  - [Cross-Cutting Tracks](#cross-cutting-tracks)
  - [Appendix: Labs, Researchers and Communities in This Repo](#appendix-labs-researchers-and-communities-in-this-repo)

## How to Study a Clinical Model or Codebase

Reading a medical AI paper tells you the headline AUC or rubric score. Reading the preprocessing and evaluation code tells you whether the result would survive a real hospital. For every clinical repository or technical report in this guide (see [`papers/sybil-.../report.md`](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md) and [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) for local worked examples), trace six steps:

1. **Cohort & split contract**: what is the unit of splitting (patient, encounter, hospital, year)? What exclusion rules and temporal cutoffs were applied?
2. **Input representation**: how raw clinical objects (12-bit DICOM slices, gigapixel WSIs, FHIR tables, 12-lead ECGs, PDFs) become tensors or tokens. Most domain inductive bias lives here.
3. **Architecture & conditioning**: backbone, modality encoders/adapters, context window limits, and whether clinical metadata are fused or withheld at test time.
4. **Objective & calibration**: loss function (weighted BCE, survival/hazard loss, distillation, RL reward) and how raw logits become calibrated clinical probabilities or discrete actions.
5. **Metrics, baselines & slices**: simple clinical/tabular baselines compared, primary clinical metrics (sensitivity at fixed specificity, PPV, ECE, strict `pass@1`), refusal/failure logs, and subgroup/site slices.
6. **Stress-test it**: break one assumption (remove windowing, shuffle clinical metadata, test an unseen site/prevalence, inject a flawed premise) and predict the effect before running.

## Study Order at a Glance

| Step | Principle | Book / Course (in repo) | Foundational paper / note | Code / Notebooks (in repo) |
| --- | --- | --- | --- | --- |
| 1 | Clinical metrics, imbalance & patient-level splits | DeepLearning.AI *AI for Medicine* | *Myth of Generalisability* (Lancet) | [`courses/ai-for-medicine/ai-for-medical-diagnosis/`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/) |
| 2 | Core DL, Transformers & Multimodal ML | Prince *UDL*, Karpathy Zero-to-Hero, CMU Multimodal ML | Attention, ViT, Multimodal ML Survey | [`courses/attention-in-transformers/`](../../../courses/attention-in-transformers/), [`courses/multimodal-machine-learning/`](../../../courses/multimodal-machine-learning/) |
| 3 | Clinical data & public health systems | MIT 6.S897, Fiocruz SUS course | *Challenges & Opportunities in ML for Health* | `PySUS`, [`onco-360-foundation.md`](../../virtual-cell-research/03-data/onco-360-foundation.md) |
| 4 | Specialist medical imaging & risk models | Stanford CS231n, *AI for Medical Prognosis* | Skin Cancer CNN, CheXNet, Sybil | [`papers/sybil-.../report.md`](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md) |
| 5 | Longitudinal EHR & tabular baselines | UIUC *DL for Healthcare*, LABDAPS book | Deep EHR, JAMIA 2025 LLMs vs local ML, DT-Transformer | UIUC DL4H labs (`siripragadashashank/UIUC_Deep_Learning_Healthcare_Specialization`) |
| 6 | Generalist & multimodal medical FMs | Stanford CS336 *LM From Scratch*, Harvard AIM2 (Zitnik) | Med-PaLM, Med-Gemini, MedGemma 1.5, **Gemini 4 in Medicine** | [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) (`google-health/medgemma`), [`papers/mkb/README.md`](../../../papers/mkb/README.md) |
| 7 | Clinical agents, tool use & verification | [`courses/agentic-ai/`](../../../courses/agentic-ai/), [`courses/gen-ai/`](../../../courses/gen-ai/) | Clinician-VLM Radiology, Agentic Breast Cancer, Gemini 4 §3.5 | [`courses/agentic-ai/`](../../../courses/agentic-ai/) notebooks |
| 8 | Causal inference, shift & clinical translation | Hernán & Robins *What If*, Applied Biostatistics | LABDAPS Dataset Shift (2025), Multimodal Oncology | [`books/causal-inference-with-python/`](../../../books/causal-inference-with-python/README.md) |

---

## Phase 0: Foundations

Roadmap: [Phase 0](./roadmap.md#phase-0-foundations--clinical-medicine-biostatistics-ml-and-evaluation-pitfalls).

### Books and Courses (from repo)

Clinical & biostatistics:

- [ ] **[AI for Medicine Specialization](https://www.coursera.org/specializations/ai-for-medicine)** (DeepLearning.AI): [Diagnosis](https://www.coursera.org/learn/ai-for-medical-diagnosis) *(completed; local notes in [`courses/ai-for-medicine/ai-for-medical-diagnosis/`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md))*, [Prognosis](https://www.coursera.org/learn/ai-for-medical-prognosis), [Treatment](https://www.coursera.org/learn/ai-for-medical-treatment)
- [ ] **[Introduction to Applied Biostatistics: Statistics for Medical Research](https://www.edx.org/learn/biostatistics/osaka-university-introduction-to-applied-biostatistics-statistics-for-medical-research)** (Osaka University / edX)
- [ ] **[Applied Artificial Intelligence for Health Research](https://learninghub.kingshealthpartners.org/course/applied-artificial-intelligence-for-health-research)** (King's Health Partners)
- [ ] **Medical video channels (repo `Central Resources`)**: [MedCram](https://www.youtube.com/channel/UCG-iSMVtWbbwDDXgXXypARQ), [Strong Medicine](https://www.youtube.com/channel/UCFq5vPnNRNNNysLrktz4aSw), [Armando Hasudungan](https://www.youtube.com/user/armandohasudungan), [Dr. Najeeb Lectures](https://www.youtube.com/channel/UCPHpx55tgrbm8FrYYCflAHw) — quick clinical physiology & pathology refreshers when reading specialty cases

ML, statistics & causality:

- [ ] **Hernán & Robins, [*Causal Inference: What If*](https://static1.squarespace.com/static/675db8b0dd37046447128f5f/t/677676888e31cc50c2c33877/1735816881944/hernanrobins_WhatIf_2jan25.pdf)** (free PDF tracked in `learning-path.md`) + [`books/causal-inference-with-python/`](../../../books/causal-inference-with-python/README.md)
- [ ] **Prince, [*Understanding Deep Learning*](https://udlbook.github.io/udlbook)** (tracked in `learning-path.md` & [`books/understanding-deep-learning/`](../../../books/understanding-deep-learning/README.md))
- [ ] **Murphy, [*Probabilistic Machine Learning*](https://probml.github.io/pml-book)** & **Hastie, Tibshirani & Friedman, [*The Elements of Statistical Learning*](https://web.stanford.edu/~hastie/Papers/ESLII.pdf)**
- [ ] **Molnar, [*Interpretable Machine Learning*](https://christophm.github.io/interpretable-ml-book)**
- [ ] **[Practical Statistics for Data Scientists](../../../books/practical-statistics-for-data-scientists/README.md)** (local notes)

### Foundational Papers (from repo)

- [ ] [Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning](https://arxiv.org/pdf/1811.12808)
- [ ] [How to avoid machine learning pitfalls: a guide for academic researchers](https://arxiv.org/pdf/2108.02497)
- [ ] [The myth of generalisability in clinical research and machine learning in health care](https://www.thelancet.com/action/showPdf?pii=S2589-7500%2820%2930186-2)
- [ ] [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/pdf/2207.08815) — critical context for Phase 3 EHR baselines

### Local Notebooks & Code to Review

- [`courses/ai-for-medicine/ai-for-medical-diagnosis/ai-for-medicine-patient-overlap-and-data-leakage.ipynb`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/ai-for-medicine-patient-overlap-and-data-leakage.ipynb)
- [`courses/ai-for-medicine/ai-for-medical-diagnosis/ai-for-medicine-diagnosis-counting-labels-and-we.ipynb`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/ai-for-medicine-diagnosis-counting-labels-and-we.ipynb)
- [`courses/ai-for-medicine/ai-for-medical-diagnosis/data-exploration-and-image-pre-processing.ipynb`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/data-exploration-and-image-pre-processing.ipynb)

---

## Phase 1: Healthcare Data, Modalities and Health-System Constraints

Roadmap: [Phase 1](./roadmap.md#phase-1-healthcare-data-modalities-and-health-system-constraints).

### Courses and Guides (from repo)

- [ ] **[MIT 6.S897 Machine Learning for Healthcare](https://ocw.mit.edu/courses/6-s897-machine-learning-for-healthcare-spring-2019)** (OCW)
- [ ] **[MIT Collaborative Data Science for Healthcare](https://www.edx.org/learn/data-science/massachusetts-institute-of-technology-collaborative-data-science-for-healthcare)** (edX)
- [ ] **[AI in Healthcare Specialization](https://www.coursera.org/specializations/ai-healthcare)** (Stanford / Coursera)
- [ ] **[Data Analytics and Visualization in Health Care](https://www.edx.org/learn/data-analysis/rochester-institute-of-technology-data-analytics-and-visualization-in-health-care)** (RIT / edX)
- [ ] **[Introdução à Análise de Dados para pesquisa no SUS](https://cursosqualificacao.campusvirtual.fiocruz.br/hotsite/analise-dados-sus)** (Fiocruz)

### Codebases and Local References

| Focus | Resource | What to inspect |
| --- | --- | --- |
| Brazilian SUS data | [AlertaDengue/PySUS](https://github.com/AlertaDengue/PySUS) | Downloading, cleaning, and joining DATASUS tables (SIM, SIH, SIA, SINAN) |
| Brazilian oncology epidemiology | [`onco-360-foundation.md`](../../virtual-cell-research/03-data/onco-360-foundation.md) (`rafa-trindade/onco-360-foundation`) | Unit-of-analysis ladder, missingness traps, ecological vs individual joins |
| 3D CT/MRI & WSI input packing | [`papers/medgemma/TECHNICAL_REPORT.md`](../../../papers/medgemma/TECHNICAL_REPORT.md) (`google-health/medgemma`) | DICOMweb serving, Hounsfield multi-window RGB packing, 85-slice / 126-patch context math |
| 3D LDCT volume contract | [`papers/sybil-.../report.md`](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md) | Voxel spacing resampling, slice z-ordering, NLST metadata schema, censoring distribution |

---

## Phase 2: Specialist Clinical Models — Medical Imaging, Screening and Prognosis

Roadmap: [Phase 2](./roadmap.md#phase-2-specialist-clinical-models--medical-imaging-screening-and-prognosis).

### Courses and Talks (from repo)

- [ ] **[Deep Learning for Computer Vision (Stanford CS231n)](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16)**
- [ ] **[AI for Medical Diagnosis](https://www.coursera.org/learn/ai-for-medical-diagnosis)** & **[AI for Medical Prognosis](https://www.coursera.org/learn/ai-for-medical-prognosis)**
- [ ] **[Regina Barzilay: Deep Learning for Cancer Diagnosis and Treatment](https://www.youtube.com/watch?v=x0-zGdlpTeg&ab_channel=LexFridman)** (MIT / Sybil & Mirai context)
- [ ] **[AI in Healthcare @ Google Brain](https://www.youtube.com/watch?v=cvXVK8oqU4Q&ab_channel=AlexanderAmini)**

### Foundational Papers & Technical Reports (from repo)

- [ ] [Vision Transformer (ViT)](https://arxiv.org/abs/2010.11929) (tracked in `learning-path.md`)
- [ ] [Dermatologist-level classification of skin cancer](../../../papers/dermatologist-level-classification-of-skin-cancer-with-deep-neural-networks/paper.pdf)
- [ ] [CheXNet](https://arxiv.org/pdf/1711.05225)
- [ ] [Detecting Cancer Metastases on Gigapixel Pathology Images](../../../papers/detecting-cancer-metastases-on-gigapixel-pathology-images/paper.pdf)
- [ ] [Sybil (paper)](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/paper.pdf) + [Sybil Technical Report](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/report.md)
- [ ] Cross-linked pathology FMs in `virtual-cell-research`: [UNI](../../virtual-cell-research/02-paper-notes/uni-pathology-fm.md), [CONCH](../../virtual-cell-research/02-paper-notes/conch-pathology-vlm.md), [Prov-GigaPath](../../virtual-cell-research/02-paper-notes/prov-gigapath.md)

### Local Notebooks & Projects

- [`courses/ai-for-medicine/ai-for-medical-diagnosis/ai-for-medicine-densenet.ipynb`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/ai-for-medicine-densenet.ipynb)
- [`courses/ai-for-medicine/ai-for-medical-diagnosis/chest-x-ray-medical-diagnosis-with-deep-learning.ipynb`](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/chest-x-ray-medical-diagnosis-with-deep-learning.ipynb)
- [Breast Cancer Prediction project](https://github.com/imteekay/breast-cancer-prediction) & [Training ML Models for Cancer Tumor Classification](https://www.iamtk.co/training-ml-models-for-cancer-tumor-classification)

---

## Phase 3: Longitudinal EHR and Disease Trajectory Modeling

Roadmap: [Phase 3](./roadmap.md#phase-3-longitudinal-ehr-and-disease-trajectory-modeling).

### Books, Courses and Playlists (from repo)

- [ ] **[Deep Learning for Healthcare Specialization (UIUC / Coursera)](https://www.coursera.org/specializations/deep-learning-healthcare)** — [Health Data Science Foundation](https://www.coursera.org/learn/health-data-science-foundation), [Deep Learning Methods for Healthcare](https://www.coursera.org/learn/deep-learning-methods-healthcare), [Advanced Deep Learning Methods for Healthcare](https://www.coursera.org/learn/advanced-deep-learning-methods-healthcare), plus [public labs repo](https://github.com/siripragadashashank/UIUC_Deep_Learning_Healthcare_Specialization)
- [ ] **[LABDAPS/USP: Inteligência artificial, saúde e decisão (Book)](https://labdaps.fsp.usp.br/livro)**
- [ ] **[Machine Learning para Predições em Saúde (playlist)](https://www.youtube.com/playlist?list=PLpvV74h3lihLdYrlnhlx_phy4pFZeZsKx)** & **[Inteligência Artificial em Saúde (playlist)](https://www.youtube.com/playlist?list=PLAudUnJeNg4tvUFZ8tXQDoAkFAASQzOHm)**

### Foundational Papers (from repo)

- [ ] [Scalable and accurate deep learning with electronic health records](../../../papers/scalable-and-accurate-deep-learning-with-electronic-health-records/paper.pdf)
- [ ] [Large language models are less effective at clinical prediction tasks than locally trained machine learning models](https://academic.oup.com/jamia/article/32/5/811/8064348)
- [ ] [DT-Transformer](https://arxiv.org/abs/2605.14227)
- [ ] [TABPFN: A transformer that solves small tabular classification problems in a second](https://arxiv.org/pdf/2207.01848) (strong modern baseline for small clinical cohorts)

---

## Phase 4: Generalist and Multimodal Medical Foundation Models

Roadmap: [Phase 4](./roadmap.md#phase-4-generalist-and-multimodal-medical-foundation-models-anchor-track).

### Courses and Books (from repo)

- [ ] **[Harvard Artificial Intelligence in Medicine II (Marinka Zitnik)](https://zitniklab.hms.harvard.edu/AIM2)**
- [ ] **[CMU Multimodal Machine Learning](https://www.youtube.com/playlist?list=PL-Fhd_vrvisMYs8A5j7sj8YW1wHhoJSmW)** ([local notes](../../../courses/multimodal-machine-learning/README.md), [readings](https://cmu-multicomp-lab.github.io/mmml-course/fall2023/readings), [awesome-multimodal-ml](https://github.com/pliang279/awesome-multimodal-ml))
- [ ] **[Stanford CS336: Language Modeling From Scratch](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)** ([local notes](../../../courses/language-modeling-from-scratch/README.md)) + **[How to Scale Your Model](https://jax-ml.github.io/scaling-book)**
- [ ] **[Stanford CS25: Transformers United](https://www.youtube.com/playlist?list=PLoROMvodv4rNiJRchCzutFw5ItR_Z27CM)** (incl. [Biomedical Transformers](https://www.youtube.com/watch?v=nz7_wg5iOlA&list=PLoROMvodv4rNiJRchCzutFw5ItR_Z27CM&index=19))
- [ ] **[RLHF Book](https://rlhfbook.com)** & **[PPO / GRPO guide](https://yugeten.github.io/posts/2025/01/ppogrpo)** — relevant to medical RL post-training (e.g., MedGemma 1.5 RL/GRPO notebooks)

### Foundational Papers (from repo)

- [ ] [Foundations & Trends in Multimodal Machine Learning](https://arxiv.org/pdf/2209.03430) & [Scaling Laws for Native Multimodal Models](https://arxiv.org/pdf/2504.07951)
- [ ] [Med-PaLM](https://arxiv.org/pdf/2212.13138) -> [Med-PaLM 2](https://arxiv.org/pdf/2305.09617) -> [Med-PaLM M](https://arxiv.org/pdf/2307.14334) -> [Med-Gemini](https://arxiv.org/pdf/2404.18416) -> **[Capabilities of Gemini 4 in Medicine](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md)**
- [ ] [Can Generalist Foundation Models Outcompete Special-Purpose Tuning?](https://arxiv.org/pdf/2311.16452)
- [ ] [MedGemma 1.5](../../../papers/medgemma/TECHNICAL_REPORT.md) (`arXiv:2604.05081`) & [MKB](../../../papers/mkb/README.md)

### Codebases and Architectures to Inspect

| Model / Principle | Repo / Local Doc | What to look for |
| --- | --- | --- |
| Open multimodal medical FM | [google-health/medgemma](https://github.com/google-health/medgemma) ([local report](../../../papers/medgemma/TECHNICAL_REPORT.md)) | 3D CT/MRI slicing, windowing, WSI patching, LoRA SFT & GRPO notebooks, Vertex DICOMweb serving |
| Native multimodal scientific FM | [Shanghai-Academy-of-AI-For-Science/MKB](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB) ([local report](../../../papers/mkb/README.md)) | Native input encoders + native output decoders (SAM 3 segmentation branch) around shared LLM |
| Transformers from scratch | [`courses/attention-in-transformers/`](../../../courses/attention-in-transformers/README.md) | Attention mechanics, tokenization, masking |

---

## Phase 5: Clinical Reasoning, Agentic Workflows and Clinician-AI Collaboration

Roadmap: [Phase 5](./roadmap.md#phase-5-clinical-reasoning-agentic-workflows-and-clinician-ai-collaboration).

### Courses and Notebooks (from repo)

- [ ] [`courses/agentic-ai/`](../../../courses/agentic-ai/README.md): tool calling, planning with code, reflection, multi-agent workflows, and external evaluation (`eval.ipynb`, `reflection.ipynb`, `multi-agent-workflow.ipynb`, `planning-with-code.ipynb`)
- [ ] [`courses/gen-ai/`](../../../courses/gen-ai/README.md): Gemini function calling, RAG/grounding, structured output, and evaluation (`function-calling-with-the-gemini-api.ipynb`, `evaluation-and-structured-output.ipynb`, `building-an-agent-with-langgraph.ipynb`)
- [ ] **[AI For Medical Treatment](https://www.coursera.org/learn/ai-for-medical-treatment)** (DeepLearning.AI)

### Key Papers & Codebases (from repo + Gemini 4 references)

- [ ] [Collaboration between clinicians and vision–language models in radiology report generation](../../../papers/collaboration-between-clinicians-and-vision–language-models-in-radiology-report-generation/paper.pdf)
- [ ] [ReXplain](https://arxiv.org/pdf/2410.00441)
- [ ] [Agentic systems for breast cancer treatment recommendations](https://arxiv.org/abs/2607.12051)
- [ ] Agentic clinical benchmark repos cited in [Gemini 4 in Medicine](../02-paper-notes/capabilities-of-gemini-4-in-medicine.md): [microsoft/HealthAgentBench](https://github.com/microsoft/HealthAgentBench) and [Wisedocs-AI/medical-long-context-reasoning](https://github.com/Wisedocs-AI/medical-long-context-reasoning) (MLCR v1.1)

---

## Phase 6: Clinical Validation, Deployment, Safety and Bio-to-Clinic Translation

Roadmap: [Phase 6](./roadmap.md#phase-6-clinical-validation-deployment-safety-and-bio-to-clinic-translation).

### Courses, Programs and Talks (from repo)

- [ ] **[Healthcare's AI Future: Fei-Fei Li & Andrew Ng](https://www.youtube.com/watch?v=Gbnep6RJinQ&ab_channel=StanfordHAI)** & **[Microsoft: AI and the Future of Health](https://www.microsoft.com/en-us/research/blog/ai-and-the-future-of-health)**
- [ ] **[Medicina de Precisão e Análise de Dados na Saúde (Einstein)](https://ensino.einstein.br/pos_medicina_precisao_analise_dados_saude_p14796/p)**
- [ ] **[Cancer Biology Specialization](https://www.coursera.org/specializations/cancer-biology)** & **[Introduction to the Biology of Cancer](https://www.coursera.org/learn/cancer)**
- [ ] **[Machine Learning in Production](https://www.coursera.org/learn/introduction-to-machine-learning-in-production)** + [`README.md` ML Engineering drift/monitoring links](../../../README.md#ml-engineering)

### Key Papers & Bridges (from repo)

- [ ] [LABDAPS dataset shift & fairness papers](../../usp-masters/advisors/chiavegatto.md)
- [ ] [Multimodal oncology ecosystem](https://www.nature.com/articles/s44387-025-00044-4) & [Multimodal breast cancer risk](https://www.nature.com/articles/s41551-024-01302-7)
- [ ] [Virtual Cell Study Guide -> Phase 6 (Clinical Validation)](../../virtual-cell-research/00-plan/study-guide.md#phase-6-world-models-closed-loop-and-clinical-translation) — survival libraries (`lifelines`, `scikit-survival`), pathology FMs (`UNI`, `CONCH`, `Prov-GigaPath`, `TRIDENT`)

---

## Cross-Cutting Tracks

| Track | Repo books / courses / guides | Notes & Code |
| --- | --- | --- |
| Causal inference | Hernán & Robins *What If*; [`books/causal-inference-with-python/`](../../../books/causal-inference-with-python/README.md); [`README.md` Causal Inference](../../../README.md#causal-inference) | [`hernan-robins-causal-inference-what-if.md`](../../virtual-cell-research/02-paper-notes/hernan-robins-causal-inference-what-if.md) |
| Interpretability | Molnar *Interpretable ML*; [Glyph (StanfordMIMI)](../../virtual-cell-research/02-paper-notes/glyph.md) | [`E2.3a-glyph-mini-sae-concept-discovery`](../../virtual-cell-research/04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/README.md) |
| ML systems & scaling | [*Machine Learning Systems*](https://www.mlsysbook.ai), [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book) | [`learning-path.md` ML Systems](../../../learning-path.md#engineering) |
| Research craft | [`research/craft-of-research/`](../../craft-of-research/the-craft-of-ml-research.md), [`papers/how-to-read-papers-using-ai/Reading_Paper_Using_AI.pdf`](../../../papers/how-to-read-papers-using-ai/Reading_Paper_Using_AI.pdf) | [`research/README.md`](../../README.md) |

## Appendix: Labs, Researchers and Communities in This Repo

Tracked in root [`README.md`](../../../README.md#community) and [`research/README.md`](../../README.md#labs):

- **Labs**: [Microsoft Health Futures](https://www.microsoft.com/en-us/research/lab/microsoft-health-futures), [Stanford MARVL (Medical AI & Computer Vision)](https://marvl.stanford.edu), [Stanford Dept. of Biomedical Data Science](https://dbds.stanford.edu), [LABDAPS — FSP/USP](https://www.fsp.usp.br/labdaps), [Lee Lab of AI for bioMedical Sciences (UW)](https://suinlee.cs.washington.edu), [EPFL AI in Molecular Medicine (Bunne Lab)](https://www.bunnelab.com).
- **Researchers**: [Pranav Rajpurkar](https://pranavrajpurkar.com), [Shekoofeh Azizi](https://www.shekoofehazizi.com), [Eric Horvitz](https://erichorvitz.com), [Serena Yeung](https://ai.stanford.edu/~syyeung), [James Zou](https://www.james-zou.com), [Dr. Yejin Kim](https://yejinjkim.github.io), [Alexandre Chiavegatto Filho](../../usp-masters/advisors/chiavegatto.md).
- **Podcasts & career references**: [The AI Health Podcast](https://twitter.com/AIHealthPodcast), [Research Scientist, Health AI — OpenAI (job spec)](../../../careers/research-scientist-health-ai-openaI.pdf).

# Clinical LLMs, foundation models and EHR prediction

## Why this domain matters to a builder

Two different products hide under "clinical AI": language models that answer, summarize and advise, and predictive models over patient records that estimate risk. They are built, evaluated and sold differently. Feeds **P2**, **P4** (personalized medicine), **P7**, **P8** and **P9** (failures).

Frontier model results and agent evaluations are already covered in [healthcare-ml-research](../../healthcare-ml-research/README.md); start with the [Gemini 4 in Medicine note](../../healthcare-ml-research/02-paper-notes/capabilities-of-gemini-4-in-medicine.md) and the [insights file](../../healthcare-ml-research/01-foundations/insights-and-open-questions.md). This file does not redo them.

## Key reads

### 1. LLMs are less effective at clinical prediction than locally trained ML (Brown et al., JAMIA 2025)
[Article](https://academic.oup.com/jamia/article/32/5/811/8064348) · `Read:` full (main text; not the supplement) · primary

- **Main claim (source):** non-fine-tuned LLMs are weaker and less reliable than local ML for tabular clinical prediction.
- **Evidence (source):** AUROC on Vanderbilt discharge / MIMIC-IV ICU transfer: gradient boosting 0.847 / 0.894; GPT-4 0.629 / 0.602; GPT-3.5 0.537 / 0.517. LLM probabilities were badly calibrated; retrieval-selected examples did not close the gap. GPT-4 scored fairest on the chosen metrics, while performing far worse.
- **Limits:** two tasks, two centers, GPT-3.5 and GPT-4 only; no fine-tuning; one simple retrieval method. **(my take)** Current models should be retested before quoting this as true today.
- **Business implication (my take):** for risk scores, start with a boosted-tree baseline on local data. An LLM wrapper is not a prediction product.
- **What I would write from it:** "Your hospital does not need GPT to predict discharge", a P9 issue with a reproducible experiment on MIMIC-IV.

### 2. DT-Transformer: disease trajectory foundation model on a health system (Mass General Brigham, arXiv 2605.14227)
[arXiv](https://arxiv.org/abs/2605.14227) · `Read:` full (6 pages of main text and appendix; figures not viewed) · primary preprint, not peer reviewed

- **Main claim (source):** training at health system scale gives a path to clinical forecasting models.
- **Evidence (source):** about 2.2M parameters, 57.1M diagnosis entries, 1.7M patients, 11 hospitals. Median next-event AUC 0.871 (896 diseases) vs 0.657 for an age and sex baseline; 0.767 at 1 year, 0.706 at 3 years. On 2024 events it falls to **0.713**. Adding repeated diagnoses did not help.
- **Limits:** the headline 0.871 is next-event (median 42 days ahead). The "prospective" test is a retrospective temporal holdout. For death (0.693 vs 0.716) and pregnancy codes (0.672 vs 0.704) the model is below the demographic baseline; for neoplasms it barely beats it (0.657 vs 0.641). Diagnosis codes only; care outside the network is invisible. No comparison with a strong classical baseline, and no decision impact.
- **Business implication (my take):** a small model and a large private record are the asset; the moat is data access, not parameters.
- **What I would write from it:** P4: "What a patient forecast can and cannot tell you", using the drop from 0.871 to 0.713 as the lesson.

### 3. Reliability of LLMs as medical assistants for the general public (Bean et al., Nature Medicine 2026)
[DOI](https://doi.org/10.1038/s41591-025-04074-y) · `Read:` abstract (a publisher correction exists, [DOI](https://doi.org/10.1038/s41591-026-04404-8), not read) · primary

- **Main claim (source):** benchmark scores do not predict how people do when they use the model.
- **Evidence (source):** randomized, preregistered, 1,298 participants, ten scenarios. Models alone identified conditions in 94.9% of cases; people using the same models did so in fewer than 34.5%, no better than control.
- **Limits:** scenarios, not real illness; GPT-4o, Llama 3 and Command R+ are older models; abstract only.
- **Business implication (my take):** in consumer health the interface that elicits information is the product.
- **What I would write from it:** P9: "The model knew. The user did not get it."

### 4. Scalable and accurate deep learning with electronic health records (Rajkomar et al., npj Digital Medicine 2018)
[Local PDF](../../../papers/scalable-and-accurate-deep-learning-with-electronic-health-records/paper.pdf) · `Read:` partial (abstract, introduction, main results, limitations) · primary, industry and academic authors

- **Main claim (source):** deep models over raw FHIR-formatted records predict multiple events without site-specific harmonization.
- **Evidence (source):** 216,221 hospitalized adults at two US academic centers; in-hospital mortality AUROC 0.93 to 0.94 vs 0.85 to 0.86 for an augmented early warning score; roughly half the false alerts at 24 hours.
- **Limits (source):** retrospective; prospective trials needed to show care improves; no harmonization across sites, which limits transfer of a trained model from one site to another.
- **Business implication (my take):** the sellable number is alerts per true case, and proof still requires deployment.
- **What I would write from it:** the history thread of P8: what was promised in 2018 and what was prospectively shown since.

### 5. NOHARM: medical safety benchmark and physician-AI teaming study (arXiv 2512.01241)
[arXiv](https://arxiv.org/abs/2512.01241) · `Read:` abstract (and the first introduction lines) · primary preprint

- **Main claim (source):** widely used AI tools can give consultation advice with potential for severe harm.
- **Evidence (source):** 1,100 tasks, 10 specialties; potential severe harm in up to 24.6% of cases, omissions over 80% of severe errors; in a randomized study of 101 physicians, AI help improved performance, but physicians often dropped good AI suggestions.
- **Limits:** potential harm on a benchmark, not observed patient harm. Figures differ from the AI Index summary of NOHARM (11.8 to 14.6 severe recommendations per 100 cases), a different measure and possibly a different version; cite the version you read.
- **Business implication (my take):** evaluate omissions, and design the review step; "human in the loop" does not by itself capture the gain.
- **What I would write from it:** P9: "The dangerous answer is the one with something missing."

## Catalogue

### Medical LLM capability (benchmarks and dialogue)
- [Large Language Models Encode Clinical Knowledge](https://arxiv.org/pdf/2212.13138) : Med-PaLM; introduced MultiMedQA and human evaluation axes. Flan-PaLM reached 67.6% on MedQA; Med-PaLM still inferior to clinicians. Partial read (abstract and introduction).
- [[Paper] Can Generalist Foundation Models Outcompete Special-Purpose Tuning? Case Study in Medicine](https://arxiv.org/pdf/2311.16452) : Medprompt; prompting alone took GPT-4 to 90.2% on MedQA, weakening the case for special-purpose tuning. Authors note memorization cannot be ruled out. Partial read.
- [[Paper] Capabilities of Gemini Models in Medicine](https://arxiv.org/pdf/2404.18416) : Med-Gemini; 91.1% on MedQA, multimodal and long-record tasks; vendor self-reported. Note: it says expert re-labeling found 7.4% of MedQA questions have quality issues or ambiguous answers. Partial read (first pages).
- [[Paper] Capabilities of Gemini Models in Medicine](https://arxiv.org/abs/2404.18416) : abstract page of the same Med-Gemini paper. (title only)
- [Journal Club Debate: Capacidades dos modelos Gemini na medicina](https://www.youtube.com/watch?v=qj-4_dP6BQw) : journal club debate in Portuguese on the Gemini medicine paper. (title only)
- [Towards Democratization of Subspeciality Medical Expertise](https://arxiv.org/pdf/2410.03741) : AMIE in subspecialist cardiology, 204 real cases; AMIE rated better than general cardiologists on 5 of 10 domains and equal on the rest; vendor co-authored. Abstract read.

### EHR prediction and patient trajectories
- [[Paper] Scalable and accurate deep learning with electronic health records](../../../papers/scalable-and-accurate-deep-learning-with-electronic-health-records/paper.pdf) : key read 4. Partial read.
- [[Paper] Large language models are less effective at clinical prediction tasks than locally trained machine learning models](https://academic.oup.com/jamia/article/32/5/811/8064348) : key read 1. Full read.
- [[Paper] DT-Transformer: A Foundation Model for Disease Trajectory Prediction on a Real-world Health System](https://arxiv.org/abs/2605.14227) : key read 2. Full read.

### Multimodal medical foundation models
- [[Paper] Medical multimodal foundation models in clinical diagnosis and treatment: Applications, challenges, and future directions](https://www.sciencedirect.com/science/article/abs/pii/S0933365725002003) : review of multimodal foundation models in diagnosis and treatment; map for P2 and P4. (title only) Local complements: [MedGemma 1.5 report](../../../papers/medgemma/TECHNICAL_REPORT.md) and [MedGemma supplement note](../../healthcare-ml-research/02-paper-notes/medgemma-nature-medicine-supplement.md).
- [Multimodal Generative AI: the Next Frontier in Precision Health](https://www.microsoft.com/en-us/research/quarterly-brief/mar-2024-brief/articles/multimodal-generative-ai-the-next-frontier-in-precision-health) : multimodal generative AI for precision health (vendor view); feeds P4. (title only)

### Courses and data tooling
- [[Course] Collaborative Data Science for Healthcare](https://www.edx.org/learn/data-science/massachusetts-institute-of-technology-collaborative-data-science-for-healthcare) : MIT course on collaborative work with real clinical data. (title only)
- [[Course] Data Analytics and Visualization in Health Care](https://www.edx.org/learn/data-analysis/rochester-institute-of-technology-data-analytics-and-visualization-in-health-care) : analytics and visualization in health care. (title only)
- [PySUS: Library to download, clean and analyze openly available datasets from Brazilian Universal health system, SUS](https://github.com/AlertaDengue/PySUS) : downloads and cleans open SUS datasets; the raw material for a Brazilian experiment of your own. (title only)

## Gaps and web sources

**Not covered by the README list (my take):** randomized evidence, safety and failure studies, ambient documentation, proprietary models in production, regulation, reimbursement, and who buys. Adoption and market figures are in [ai-in-healthcare-overview.md](./ai-in-healthcare-overview.md).

All accessed 2026-12-27. Key reads 3 and 5 are web additions.

| Source | Type | What it adds |
| --- | --- | --- |
| [JAMA Netw Open 2024, LLM and physician diagnostic reasoning RCT](https://doi.org/10.1001/jamanetworkopen.2024.40969) (abstract) | primary | 50 physicians; LLM access 76% vs 74% (difference 2 points, 95% CI -4 to 8), while the LLM alone scored 16 points above conventional resources. |
| [Nature Medicine 2026, LLM decision support cluster RCT in Kenya](https://doi.org/10.1038/s41591-026-04503-6) (abstract) | primary | 9,691 patients; treatment failure 2.2% vs 2.0%, adjusted OR 0.77 (95% CI 0.55 to 1.08): safe, no significant benefit. |
| [JAMA Intern Med 2021, Epic Sepsis Model external validation](https://doi.org/10.1001/jamainternmed.2021.2626) (abstract) | primary | A widely deployed proprietary EHR model: AUROC 0.63, 67% of sepsis cases not identified. This is version 1: a 2026 multisite study of version 2 reports AUROC 0.82 to 0.92 but PPV only 0.13 to 0.26 ([JAMA Netw Open 2026](https://doi.org/10.1001/jamanetworkopen.2026.0181), abstract; different sepsis definition, so not a clean before/after). |
| [NEJM AI 2025, ambient scribe RCT](https://doi.org/10.1056/aioa2501000) (abstract) | primary | Modest, product-dependent time savings; clinically significant inaccuracies noted occasionally. |

**Still missing:** prospective evidence for trajectory foundation models; a current-generation LLM vs boosted trees comparison; external validations of EHR vendor models after 2021.

## Claims worth testing

1. **"For structured EHR prediction, local classical ML still beats general LLMs."** Wrong if a current LLM without local training matches AUROC and calibration of boosted trees on several tasks and sites.
2. **"Physician plus LLM is often worse than the LLM alone on reasoning tasks, because of interface and behavior."** Wrong if trials with real cases show the pair consistently at or above the better of the two.
3. **"Medical exam scores do not predict real-world usefulness."** Wrong if benchmark ranking reliably predicts outcomes of randomized user or clinical studies.
4. **"Trajectory models lose much of their advantage on future data and hard endpoints."** Wrong if an externally validated model keeps its next-event level of discrimination on a later year and another system, and beats demographics on mortality.
5. **"Omissions, not fabrications, are the main clinical safety risk of LLM advice."** Wrong if audits of real deployed outputs find commission errors causing most severe harm.

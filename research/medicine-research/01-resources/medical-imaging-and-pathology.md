# Medical imaging and pathology

## Why this domain matters to a builder

Imaging is where regulated medical AI mostly lives. In the FDA's AI-enabled device list, 1,295 of 1,709 entries (76%) sit on the Radiology panel (my count of the [FDA table](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-enabled-medical-devices), accessed 2026-12-27; latest decision date 2026-09-30). It is also the area with the best prospective evidence, so it shows what "proof" costs.

Feeds: **P5** (main), **P7** (screening, surgery), **P2**, **P8**, **P9**.

The short version **(my take)**: detecting a finding is close to commodity. The hard parts are proving a patient outcome, fitting the reading workflow, and getting someone to pay.

## Key reads

### 1. MASAI: AI-supported mammography screening, randomised (Lancet, 2026)
[Gommers et al.](https://doi.org/10.1016/s0140-6736(25)02464-x)
- **Read:** abstract.
- **Main claim (source):** AI used to triage exams to single or double reading, plus detection support, was non-inferior to standard double reading on interval cancers.
- **Evidence (source):** Swedish randomised trial, 105,934 women. Interval cancers 1.55 vs 1.76 per 1,000 (ratio 0.88, 95% CI 0.65-1.18). Sensitivity 80.5% vs 73.8% (p=0.031). Specificity 98.5% in both arms.
- **Limits:** **(source)** non-inferiority design with a 20% margin. **(my take)** "12% fewer interval cancers" is not a proven reduction: the interval includes 1. One country, no mortality endpoint. The comparator is double reading, so workload savings do not transfer directly to single-reading systems.
- **Business implication (my take):** the sellable result is "same or better safety with less reading time". Value depends on who pays for reading.
- **What I would write:** P5 opener: what a randomised trial of medical AI can and cannot claim.

### 2. PRAIM: nationwide implementation in Germany (Nature Medicine, 2025)
[Eisemann et al.](https://doi.org/10.1038/s41591-024-03408-6) ([free full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11922743/))
- **Read:** partial (abstract, parts of methods, discussion and competing interests, via Europe PMC XML).
- **Main claim (source):** AI-supported double reading detected more cancers without raising recalls.
- **Evidence (source):** 463,094 women, 12 sites, 119 radiologists. Detection 6.7 vs 5.7 per 1,000 (+17.6%, 95% CI +5.7 to +30.8). Recall 37.4 vs 38.3 per 1,000. DCIS detection 1.4 vs 0.8 per 1,000.
- **Limits (source):** observational; radiologists chose when to use the AI, adjusted with propensity weighting; possible extra overdiagnosis; interval cancers not yet known. **Funded by the vendor (Vara)**, which took part in design, analysis and writing.
- **Business implication (my take):** the product design matters as much as the model: a "normal" tag on the worklist plus a safety net that fires only after the radiologist says normal.
- **What I would write:** P5/P7: workflow design as the moat, with the DCIS question as the honest caveat.

### 3. Clinicians plus vision-language models for chest X-ray reports (Nature Medicine)
[Tanno et al.](../../../papers/collaboration-between-clinicians-and-vision–language-models-in-radiology-report-generation/paper.pdf), DOI 10.1038/s41591-024-03302-1
- **Read:** partial (abstract, start of results, discussion and limitations).
- **Main claim (source):** AI-drafted reports are often judged preferable or equivalent to clinician reports, and clinician editing improves them.
- **Evidence (source):** 27 radiologists (US and India). Preferable or equivalent by half or more of the panel: 56.1% of intensive-care reports, 77.7% of in/outpatient, 94% of normal cases. Clinically significant errors in AI reports only 22.8%, in human reports only 14.0%, in both 24.8% (in/outpatient).
- **Limits (source):** retrospective data, frontal views, no time saving measured; authors call the model research-only. Google-funded.
- **Business implication (my take):** report drafting is a plausible product for normal studies. The time-saving claim, which is what a buyer pays for, is exactly what was not measured.
- **What I would write:** P5 section on generative radiology: "human reports have errors too, so what is the bar?"

### 4. FastGlioma: finding residual brain tumour during surgery (Nature, 2024)
[Kondepudi et al.](https://doi.org/10.1038/s41586-024-08169-3)
- **Read:** abstract.
- **Main claim (source):** a foundation model on label-free optical microscopy scores tumour infiltration in fresh tissue in under 10 seconds.
- **Evidence (source):** prospective multicentre test cohort (n=220), AUC 92.1%; in a head-to-head prospective study (n=129) it beat image-guided and fluorescence-guided adjuncts.
- **Limits (my take):** diagnostic accuracy, not survival or extent of resection from a randomised comparison. Needs a specific microscope, so adoption is a hardware sale. I did not check conflicts or regulatory status.
- **Business implication (my take):** AI tied to a new signal (an instrument) is more defensible than AI on images everyone already has.
- **What I would write:** P7 surgery story, contrasted with the navigation RCT below.

### 5. CheXNet: the "radiologist-level" template (arXiv, 2017)
[Rajpurkar et al.](https://arxiv.org/pdf/1711.05225)
- **Read:** partial (abstract, introduction, limitations, headline results).
- **Main claim (source):** a 121-layer CNN exceeds average radiologist F1 for pneumonia on frontal chest X-rays.
- **Evidence (source):** trained on ChestX-ray14 (112,120 images); test set of 420 images, 4 radiologists; F1 0.435 (CI 0.387-0.481) vs 0.387 (CI 0.330-0.442).
- **Limits (source):** frontal views only, no patient history. **(my take)** the confidence intervals overlap widely, one radiologist's upper bound reaches the model's lower one, and labels come from a public dataset, not confirmed diagnosis. Preprint.
- **Business implication (my take):** a benchmark win is a fundraising artefact, not clinical evidence.
- **What I would write:** P5/P9: from CheXNet (2017) to MASAI (2026), how the standard of evidence moved.

## Screening and surgery: trial evidence for P5 and P7

| Question | Design | Result | Source (read) |
|---|---|---|---|
| Lung nodules on low-dose CT | Single-centre RCT, 911 people | Lung-RADS-positive nodules 16.9% vs 10.3%; follow-up CT recommended 15.3% vs 7.4%; reading time not different; **no cancers in either arm** | [AJR 2026](https://doi.org/10.2214/ajr.26.34552) (abstract) |
| AI anatomical navigation in colorectal surgery | Multicentre RCT, 90 patients | Surgeons recognised nerves faster; **intraoperative and postoperative outcomes not improved** | [BJS 2025](https://academic.oup.com/bjs/article/112/6/znaf121/8169752) (partial) |

Colonoscopy and mammography evidence is in [cancer.md](cancer.md). **(my take)** The lung CT trial is a clean example of the gap: more findings and more follow-up scans, with benefit still unknown.

## Catalogue

### Chest X-ray, general imaging and reviews

- [[Paper] CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning](https://arxiv.org/pdf/1711.05225) - the 2017 "radiologist-level" preprint; Key read 5 (partial).
- [[Paper] Deep Learning in Medical Image Analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC7442218/pdf/nihms-1617552.pdf) - review chapter on deep learning in medical imaging and why clinical implementation is hard (abstract).

### Skin and video-based diagnosis

- [[Paper] Dermatologist-level classification of skin cancer with deep neural networks](../../../papers/dermatologist-level-classification-of-skin-cancer-with-deep-neural-networks/paper.pdf) - Esteva et al. 2017, the landmark classifier: 129,450 images, on par with 21 dermatologists (abstract). Local copy.
- [[Paper] Dermatologist–level classification of skin cancer with deep neural networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC8382232/pdf/nihms-1724608.pdf) - PMC copy of the same Esteva paper, so count it once as evidence (abstract).
- [Uncovering early predictors of cerebral palsy through the application of machine learning: a case-control study](https://bmjpaedsopen.bmj.com/content/bmjpo/8/1/e002800.full.pdf) - ML on perinatal registry data for cerebral palsy risk (tabular, not imaging): case-control, AUC 0.81, mean sensitivity 0.46 (abstract).
- [Development and Validation of a Deep Learning Method to Predict Cerebral Palsy From Spontaneous Movements in Infants at High Risk](https://watermark.silverchair.com/groos_2022_oi_220608_1656698661.11703.pdf?token=AQECAHi208BE49Ooan9kkhW_Ercy7Dm3ZL_9Cf3qfKAc485ysgAAAzEwggMtBgkqhkiG9w0BBwagggMeMIIDGgIBADCCAxMGCSqGSIb3DQEHATAeBglghkgBZQMEAS4wEQQM1jHKezBOqHeyGBSVAgEQgIIC5IKGlXjEvmbfHnrMFH3WqDX3nEMySJWaqxi9RQk-_fsW1yrXRseVGAYSDEElc6gPIbMpTmJ4hHCYzQhvIQ4igHIgJCq6U_8git_LEJR2GLAS3VE8HjBUsH0pqmhWDJ24P6WW94jgn9ZL3nPTrZX2nU6uL_ZFtDAo64muDnJ54N0NPgrxUQJOCyKz65neeKqVVM8mO6F60HFzbBuPapBMKVlTVpyB3UfDtVw7VuCPdFNyiQ8A7Z7EmzWR7rXL93pg2KztZ2-0qWqN8upA0XgN4N01LOFsanLZIf6TaZ5TTjpaAuWtgSrwurxJW5Wh3A2a6zr8SrfpGq92muV3XHJ4CtElyitZ1z9BKjZDkSrQSv9jpG8Of0ngOna4xCDwIMJ6CmaV9cajxs9ARCzmUlWyNxiVenwXCLR1z-x_W9QEeuTT58BUB9fRVStPKngy-7IG4IWbOaxAP8sLa50CtUkBPtOnichM0pdJWkuDYvOv_ylqDzoGjT6VVPk_wLVjJPGlisp9V0ZLea7gDI5OuHOfcDTO6rjWwynkUNAHZYM_dHCkBG0rFSlqxKarpOUMRR0Z6RqPJiAFzYGBnTBs2kpI0Ax5UD1Dhk2wxRcu7z8UALf-riLDXIzJZDXp_o8dHZW2HL5809Kt6k5OFiV5ovUenCXBLCDBhZC1I9r6bQD9M-CvDCBFP2vVNNUzIlT2ARGgluxXP_BOp3dQFSy3V5dwWR2vHhqj8_WFjn7kLPAiqNtjotcwYYPXrMg7mROH--dC3fwzZ608O5KXiZo717_1ftjNrWfQ-SYpq2nkkxIAln4NmoGsuIZgqHaTwZvmacMt-q0y6TQRSRkKVRhIWtF0XjVcjzlqfmOOwmF8ehdsmMnovU1pL_vDGqj2TSVMpkgG3oQ6dHR-6OAzAlvsNtV_QsFxiWUCof9MSXafhQGGWaCoyTvXwK2Iy7lEwYYzu1H0WvpywrJD1SNqa4gcgo-KHZOInjVj) - deep learning on infant movement videos to predict cerebral palsy, with external validation; a cheap camera as the sensor. Link carries an expiring token; stable DOI 10.1001/jamanetworkopen.2022.21325 (abstract).

### Vision-language models and radiology reports

- [[Paper] Collaboration between clinicians and vision–language models in radiology report generation](../../../papers/collaboration-between-clinicians-and-vision–language-models-in-radiology-report-generation/paper.pdf) - Key read 3; local PDF (partial).
- [[Paper] Multimodal Healthcare AI: Identifying and Designing Clinically Relevant Vision-Language Applications for Radiology](https://arxiv.org/pdf/2402.14252) - design study with 13 radiologists and clinicians on four VLM use concepts; useful for product scoping (abstract).
- [[Paper] ReXplain: Translating Radiology into Patient-Friendly Video Reports](https://arxiv.org/pdf/2410.00441) - turns radiology findings into patient video reports; proof of concept rated by 6 radiologists (abstract).

### Pathology

- [Multimodal, Generative, and Agentic AI for Pathology](https://www.youtube.com/watch?v=tbJwdK48hJw&list=PLlMMtlgw6qNjROoMNTBQjAcdx53kV50cS&index=2) - talk on multimodal, generative and agentic AI for pathology (title only).

### People and labs

- [Medical AI and Computer Vision Lab](https://marvl.stanford.edu) - Stanford medical AI and vision lab (title only).
- [Pranav Rajpurkar](https://pranavrajpurkar.com) - Rajpurkar, CheXNet first author and medical AI researcher (title only).

### Related local material

- [Detecting cancer metastases on gigapixel pathology images](../../../papers/detecting-cancer-metastases-on-gigapixel-pathology-images/paper.pdf) - 92.4% of tumours found at 8 false positives per image on Camelyon16, vs 73.2% sensitivity for a pathologist searching exhaustively; preprint (abstract).
- [Prov-GigaPath note](../../virtual-cell-research/02-paper-notes/prov-gigapath.md) - whole-slide foundation model (abstract-level note).
- [CONCH note](../../virtual-cell-research/02-paper-notes/conch-pathology-vlm.md) - pathology vision-language model (abstract-level note).

## Gaps and web sources

The README list does not cover:
- Any randomised or prospective screening evidence (added above).
- Reimbursement and procurement. Secondary reporting says only two Category I CPT codes for newer AI start in January 2026 ([Radiology Business](https://radiologybusiness.com/newsletter/2025-12-27/ai-inching-closer-autonomous-function-fda-clears-dozens-new-radiology-ai-tools-lawmakers-propose); search summary only, verify against the CMS fee schedule).
- Surgical robotics and video AI, and what surgical AI vendors actually sell.
- External-validation failures and dataset shift in imaging (needed for P9).
- Post-market performance and monitoring of cleared devices.
- Rare-disease diagnosis from images (P7).

Web sources added (all accessed 2026-12-27):
- [MASAI interval cancer paper](https://doi.org/10.1016/s0140-6736(25)02464-x) - primary, abstract.
- [PRAIM](https://pmc.ncbi.nlm.nih.gov/articles/PMC11922743/) - primary, partial, vendor-funded.
- [AJR lung nodule RCT](https://doi.org/10.2214/ajr.26.34552) - primary, abstract.
- [BJS navigation RCT](https://academic.oup.com/bjs/article/112/6/znaf121/8169752) - primary, partial.
- [FastGlioma](https://doi.org/10.1038/s41586-024-08169-3) - primary, abstract.
- [FDA AI-enabled device list](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-enabled-medical-devices) - primary (regulator).

## Claims worth testing

1. **In screening, AI's proven value today is workload and detection, not fewer deaths.** Wrong if a randomised trial shows lower mortality or a statistically superior drop in interval or advanced cancers with AI.
2. **More detection is not automatically benefit.** Wrong if follow-up of the lung CT or PRAIM-type cohorts shows the extra findings turn into fewer late-stage cancers without more false positives or indolent diagnoses.
3. **Radiology has the most cleared AI but little dedicated payment, so revenue comes from provider budgets.** Wrong if CMS or major payers reimburse a broad set of imaging AI and that drives most vendor revenue.
4. **Workflow design predicts real-world effect better than model AUC.** Wrong if implementations with the same model and different workflows give the same outcomes, or if AUC ranking predicts deployment results.

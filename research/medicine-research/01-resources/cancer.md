# Cancer: detection, screening and treatment

## Why this domain matters to a builder

Cancer is where AI claims are most emotional and where endpoints are most easily confused: finding more is not the same as fewer deaths. It also has large markets on both sides (screening tests and drugs).

Feeds: **P7** (main), **P4** (drug response, treatment choice), **P5** (mammography, lung CT), **P9**, **P2**.

## Key reads

### 1. Sybil: future lung cancer risk from one low-dose CT (JCO, 2023)
[Mikhael et al.](https://ascopubs.org/doi/pdfdirect/10.1200/JCO.22.01345) ([local copy](../../../papers/sybil-a-validated-deep-learning-model-to-predict-future-lung-cancer-risk-from-a-single-low-dose/paper.pdf))
- **Read:** full main text via the [Europe PMC copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC10419602/) (not supplements).
- **Main claim (source):** a 3D CNN predicts lung cancer risk up to 6 years ahead from the image alone.
- **Evidence (source):** 1-year AUC 0.92 (NLST held-out), 0.86 (Massachusetts General), 0.94 (Chang Gung, Taiwan). 6-year C-index 0.75 / 0.81 / 0.80. At equal sensitivity on a nodule subset, false-positive rate 8% vs 10% for Lung-RADS. Code and weights public.
- **Limits (source):** entirely retrospective; few Black or Hispanic patients; claims about never-smokers are speculative. **(my take)** AUC drops when visible cancers are removed (2-year 0.81), so part of the short-term score is detection, not forecasting.
- **Business implication (my take):** risk stratification (who to scan, how often) is the product, not nodule finding. It needs a prospective trial before anyone can safely skip a scan.
- **What I would write:** P7: "prediction is not detection", and why open weights change who can build.

### 2. NHS-Galleri: randomised trial of a multi-cancer blood test (2026)
[GRAIL results release](https://grail.com/press-releases/grail-reports-full-results-from-nhs-galleri-trial-demonstrating-substantial-reduction-in-stage-iv-cancer-diagnoses-at-2026-asco-annual-meeting/) and [independent commentary, BJC Reports](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434815/)
- **Read:** release partial (figures extracted); commentary full.
- **Main claim:** **(source, company)** fewer stage IV diagnoses with annual testing. **(source, commentary)** the primary goal was not met.
- **Evidence (source):** 142,250 people aged 50-77. Primary endpoint, combined stage III+IV in 12 cancers: rate ratio 1.03 (95% CI 0.92-1.14), **not met**. Stage IV (secondary): 0.86 (0.744-0.998), "nominally" significant. Specificity 99.55%, positive predictive value 52.0%, sensitivity 54.7% for the 12 cancers and 30.7% for all.
- **Limits (source):** no mortality endpoint; lead-time bias; commentary notes the disclosed results lean favourable. Company-sponsored.
- **Business implication (my take):** strong analytical performance did not deliver the pre-set clinical endpoint. This is the most useful 2026 story about diagnostics economics: payers buy outcomes. The ML classifier part is my background knowledge, not from these two pages.
- **What I would write:** P9 and P7: "the test worked, the trial did not".

### 3. Colonoscopy: AI detects more, and may change the doctor
[Budzyń et al., Lancet Gastroenterol Hepatol 2025](https://doi.org/10.1016/s2468-1253(25)00133-5), with [a meta-analysis of 38 RCTs](https://doi.org/10.1007/s12029-025-01353-2) and [one restricted to high-performing settings](https://doi.org/10.1007/s12328-026-02493-z)
- **Read:** abstracts of all three.
- **Main claim (source):** computer-aided detection raises adenoma detection; after AI was introduced, unaided detection fell.
- **Evidence (source):** 38 RCTs, 29,745 participants: adenoma detection rate RR 1.19 (1.14-1.25), miss rate RR 0.52. Where control detection was already at least 35%: RR 1.137, **no significant gain in advanced adenomas** (RR 1.018, 0.921-1.125), and no clear effect at 50% or more. Deskilling study: unaided detection 28.4% to 22.4% (1,443 patients, four centres in Poland).
- **Limits (source/my take):** the deskilling study is retrospective and observational, three months either side; the authors say AI "might" reduce skill. The meta-analyses measure adenomas, not colorectal cancer or deaths. Real-world studies are mixed, per a [2026 pragmatic study](https://doi.org/10.1016/j.dld.2026.07.083) that itself found a gain (34.4% vs 30.7%, abstract).
- **Business implication (my take):** the benefit concentrates in weaker performers, so segment the market by baseline quality. Deskilling is a real procurement and liability question.
- **What I would write:** P7/P9: the best-trialled medical AI and its two open problems.

### 4. Deep learning for drug response prediction (Frontiers in Medicine, 2023)
[Partin et al.](https://www.frontiersin.org/articles/10.3389/fmed.2023.1086097/full) ([local copy](../../../papers/deep-learning-methods-for-drug-response-prediction-in-cancer.pdf/paper.pdf))
- **Read:** abstract.
- **Main claim (source):** many promising deep models exist (61 curated), but no standard framework compares them.
- **Evidence (source):** survey of single-drug response models.
- **Limits (my take):** pre-2023; mostly preclinical data; abstract only, so I did not check its view on patient translation.
- **Business implication (my take):** a benchmark and data problem before a model problem. Cell-line accuracy is not a clinical product.
- **What I would write:** P4: why "personalised cancer treatment by AI" is still early.

### 5. Agentic LLMs for breast cancer treatment recommendations (arXiv, 2026)
[de Almeida et al.](https://arxiv.org/abs/2607.12051)
- **Read:** abstract.
- **Main claim (source):** agentic systems give relevant recommendations but are not safe unsupervised.
- **Evidence (source):** 72 real cases, 1,147 case-specific rubrics, 7 pipelines; best global score 0.594; more tools and autonomy sometimes hurt. Oncologist review found wrong or missing recommendations, citation errors and overconfidence.
- **Limits (my take):** preprint under review, small single set of cases, rubric score is not a patient outcome.
- **Business implication (my take):** sell this as a tumour-board assistant with verification, and budget for evaluation built with oncologists.
- **What I would write:** P4/P8: how to evaluate a clinical agent before claiming anything.

## Screening trials at a glance

| Modality | Best evidence here | What is still missing |
|---|---|---|
| Mammography | [MASAI RCT](https://doi.org/10.1016/s0140-6736(25)02464-x): interval cancers 1.55 vs 1.76 per 1,000, non-inferior (details in [imaging](medical-imaging-and-pathology.md)) | mortality, overdiagnosis |
| Colonoscopy | many RCTs, adenoma detection up | interval cancer and mortality |
| Lung CT | [single-centre RCT](https://doi.org/10.2214/ajr.26.34552): more nodules, no cancers yet in either arm | stage shift, mortality |
| Blood multi-cancer | NHS-Galleri: primary endpoint missed | longer follow-up, mortality |

## Catalogue

### Early detection, risk and diagnosis

- [[Paper] Sybil: A Validated Deep Learning Model to Predict Future Lung Cancer Risk From a Single Low-Dose Chest Computed Tomography](https://ascopubs.org/doi/pdfdirect/10.1200/JCO.22.01345) - Key read 1.
- [[Paper] Machine Learning Prediction of Cancer Cell Sensitivity to Drugs Based on Genomic and Chemical Properties](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0061318&type=printable) - PLOS ONE 2013, predicts cell-line IC50 from genomic and drug features (R2 0.72 in cross-validation, 0.64 blind test); this is drug response, not detection (abstract).
- [[Paper] Evaluating EHR Foundation Models for Early Pancreatic Cancer Detection](https://media.licdn.com/dms/document/media/v2/D4E1FAQEDeQJU1iZ7tw/feedshare-document-sanitized-pdf/B4EZ474tziHYBE-/0/1779121185005?e=1779757200&v=beta&t=uMixuAouFGSzzAU5KJ4Nyf95oKhFSuWj7JdOM5CLKrA) - EHR foundation models for early pancreatic cancer detection; signed LinkedIn link that may have expired (title only).
- [[Paper] A multimodal machine learning model for the stratication of breast cancer risk](https://www.nature.com/articles/s41551-024-01302-7) - multimodal mammography plus ultrasound model, 5,025 patients; on 191 prospectively collected breasts, 90.1% accuracy vs 92.7% for preliminary pathology (abstract).
- [Breast Cancer Prediction: project](https://github.com/imteekay/breast-cancer-prediction) - personal breast cancer prediction project (title only).
- [Training ML Models for Cancer Tumor Classification](https://www.iamtk.co/training-ml-models-for-cancer-tumor-classification) - write-up on training tumour classifiers (title only).

### Drug response, treatment choice and resistance

- [[Paper] Deep learning methods for drug response prediction in cancer: Predominant and emerging trends](https://www.frontiersin.org/articles/10.3389/fmed.2023.1086097/full) - Key read 4, survey of 61 deep learning models (abstract).
- [[Paper] Agentic systems for breast cancer treatment recommendations](https://arxiv.org/abs/2607.12051) - Key read 5, agentic treatment recommendations (abstract).
- [[Paper] The AI revolution: how multimodal intelligence will reshape the oncology ecosystem](https://www.nature.com/articles/s44387-025-00044-4) - review on multimodal AI and the oncology ecosystem (title only).
- [Tumour heterogeneity and resistance to cancer therapies](https://www.nature.com/articles/nrclinonc.2017.166) - review: tumour heterogeneity fuels drug resistance; the biology a model has to beat (abstract).

### Biology of cancer: courses, talks and references

- [Introduction to the Biology of Cancer](https://www.coursera.org/learn/cancer) - intro course on cancer biology (title only).
- [Understanding Prostate Cancer](https://www.coursera.org/learn/prostate-cancer) - prostate cancer course (title only).
- [Understanding Cancer Metastasis](https://www.coursera.org/learn/cancer-metastasis) - metastasis course (title only).
- [What Causes Cancer?](https://www.youtube.com/watch?v=UlHK3Y_c5Wo&ab_channel=UniversityofCaliforniaTelevision%28UCTV%29) - lecture on causes (title only).
- [What is Cancer?](https://www.youtube.com/watch?v=2X5kw3mVk08&ab_channel=UniversityofCaliforniaTelevision%28UCTV%29) - lecture on what cancer is (title only).
- [How is Cancer Diagnosed?](https://www.youtube.com/watch?v=oSOJbu5uqJE&ab_channel=UniversityofCaliforniaTelevision%28UCTV%29) - lecture on diagnosis (title only).
- [Cancer: Winning the War](https://www.youtube.com/playlist?list=PL504E935D23E00B4B) - lecture playlist (title only).
- [The Emperor of All Maladies: A Biography of Cancer](https://www.youtube.com/watch?v=D4BGYf2Nkks&ab_channel=GBHForumNetwork) - talk on The Emperor of All Maladies, history for book framing (title only).
- [Cancer.Net](https://www.cancer.net) - patient-facing reference site (title only).

### Research careers, people and open questions

- [Ask a Researcher: Working in a Cancer Research Lab](https://www.youtube.com/watch?v=YJ8Fk6iLxdg&list=TLPQMjUwNDIwMjIX07N_vVhBIQ&index=5&ab_channel=NationalCancerInstitute) - what working in a cancer lab is like (title only).
- [Regina Barzilay: Deep Learning for Cancer Diagnosis and Treatment](https://www.youtube.com/watch?v=x0-zGdlpTeg&ab_channel=LexFridman) - Regina Barzilay interview; she is a Sybil senior author (title only).
- [Porque mesmo com a ciência avançando tanto, ainda não temos uma cura para o câncer?](https://threadreaderapp.com/thread/1512474043290632194.html) - Portuguese thread on why there is no cure yet (title only).
- [As a computer science graduate student, I am motivated to do cancer research. How significantly can computer scientists contribute to cancer research? Where are such research institutes where I can pursue a PhD?](https://www.quora.com/As-a-computer-science-graduate-student-I-am-motivated-to-do-cancer-research-How-significantly-can-computer-scientists-contribute-to-cancer-research-Where-are-such-research-institutes-where-I-can-pursue-a-PhD) - how computer scientists can contribute; a likely reader question (title only).
- [How can I contribute to cancer research as a computer engineering student if I have basic knowledge in artificial Intelligence?](https://www.quora.com/How-can-I-contribute-to-cancer-research-as-a-computer-engineering-student-if-I-have-basic-knowledge-in-artificial-Intelligence) - same question from a computer engineering student (title only).
- [What kind of knowledge gaps in molecular biology make cancer a big problem for researchers?](https://www.quora.com/What-kind-of-knowledge-gaps-in-molecular-biology-make-cancer-a-big-problem-for-researchers) - knowledge gaps in molecular biology (title only).
- [Cancer Research Demystified](https://www.youtube.com/c/CancerResearchDemystified/featured) - channel explaining lab research (title only).
- [Obenauf Lab](https://www.obenauflab.com) - cancer research lab site (title only).

### Related local notes

- [Multiomics not superior to clinical variables](../../virtual-cell-research/02-paper-notes/multiomics-not-superior-clinical-pancancer-screening.md) - UK Biobank: blood proteomics AUC 0.75 vs clinical variables 0.74, pan-cancer.
- [cfDNA colorectal cancer and confounders](../../virtual-cell-research/02-paper-notes/cfdna-crc-confounder-aware-validation.md) - AUC 0.92 falls to 0.83 with confounder-matched validation.
- [Foundation models for cancer outcomes](../../virtual-cell-research/02-paper-notes/scfm-cancer-outcomes-evaluation.md) - little advantage over simple baselines (abstract-level note).
- [Compass immunotherapy response](../../virtual-cell-research/02-paper-notes/compass-immunotherapy.md) - retrospective cohorts (abstract-level note).

## Gaps and web sources

The README list does not cover:
- Screening trials and endpoint design (added above).
- Business of oncology AI and diagnostics: pricing, coverage, FDA status of multi-cancer tests, revenue. Not researched here.
- Surgical assistance and intraoperative diagnosis (see [imaging](medical-imaging-and-pathology.md)).
- Rare-disease diagnosis (P7).
- Treatment-side clinical evidence: no prospective trial of AI-chosen therapy was searched.

Web sources added (all accessed 2026-12-27):
- [MASAI](https://doi.org/10.1016/s0140-6736(25)02464-x) - primary, abstract.
- [GRAIL NHS-Galleri release](https://grail.com/press-releases/grail-reports-full-results-from-nhs-galleri-trial-demonstrating-substantial-reduction-in-stage-iv-cancer-diagnoses-at-2026-asco-annual-meeting/) - primary, **company self-reported**.
- [BJC Reports commentary](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434815/) - secondary, full.
- [Budzyń deskilling study](https://doi.org/10.1016/s2468-1253(25)00133-5) - primary, abstract.
- [38-RCT meta-analysis](https://doi.org/10.1007/s12029-025-01353-2), [high-detection meta-analysis](https://doi.org/10.1007/s12328-026-02493-z) - secondary, abstracts.
- [Pragmatic CADe study](https://doi.org/10.1016/j.dld.2026.07.083) - primary, abstract.
- [AJR lung nodule RCT](https://doi.org/10.2214/ajr.26.34552) - primary, abstract.

Not verified: the peer-reviewed NHS-Galleri publication (a secondary page lists NEJM, 2026; I did not open it).

## Claims worth testing

1. **Surrogate wins in cancer screening often fail to become late-stage or mortality wins.** Wrong if AI or multi-cancer screening trials with those endpoints mostly succeed.
2. **AI assistance helps weak performers most and can erode unaided skill.** Wrong if randomised or longitudinal studies show equal gains at high baseline and no drop in unaided performance.
3. **Risk prediction (Sybil-like) will matter more commercially than detection.** Wrong if prospective trials cannot safely lengthen screening intervals, or buyers only pay for detection.
4. **Oncology response models do not beat clinical variables by enough to change treatment.** Wrong if a prospective, externally validated model changes therapy and improves survival.

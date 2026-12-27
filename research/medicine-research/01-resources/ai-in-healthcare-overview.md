# AI in Healthcare: overview and state of the field

## Why this domain matters to a builder

This is the map: where AI is in use, who pays, what has clinical evidence. Feeds **P1** (deep overview), **P2** (deep medicine x AI), **P8** (state of AI in healthcare) and **P9** (failures); partly **P7**.

Short version **(my take)**: adoption is broad, evidence on patient outcomes is thin, and the two are often reported as if they were one thing.

## Key reads

### 1. Stanford AI Index 2026, chapter 6 "Medicine"
[PDF](https://hai.stanford.edu/assets/files/ai_index_report_2026_chapter_6_medicine.pdf) · `Read:` full (text extraction of all pages; figures not viewed as images) · secondary synthesis of primary studies and FDA data

- **Main claim (source):** strong model performance "has not consistently translated into real-world clinical impact".
- **Evidence (source):** ambient scribes had the broadest adoption of any clinical AI category in 2025; 1,357 AI/ML devices authorized by December 2025, 1,039 (76.6%) in radiology; an analysis of 1,016 authorizations found only 2.4% of devices *with clinical studies* backed by randomized data (Singh et al. 2025); a review of 500+ studies found nearly half used exam-style questions and only 5% real clinical data; on NOHARM, leading LLMs produced 11.8 to 14.6 severely harmful recommendations per 100 cases.
- **Limits:** the deployment outcomes it lists (scribe time savings up to 83%, sepsis mortality reductions of 17% to 18.7%) are reported by the adopting health systems or tool developers, mostly not randomized. "258 devices in 2025" counts only through September 2025 (see the FDA list under Gaps). **(my take)** OpenEvidence's 40% physician adoption is a company claim.
- **Business implication (my take):** what spreads fits an existing workflow with a clinician checking the output. Authorization is not adoption, and adoption is not proof of benefit.
- **What I would write from it:** the backbone of P8, structured as three separate ledgers: authorized, used, shown to help patients.

### 2. Generative AI adoption is more widespread than predictive AI at US hospitals (ONC authors, Health Affairs Scholar, 2026)
[Open full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13784291) · `Read:` partial (abstract, introduction, methods, main results; not the discussion or appendix) · primary

- **Main claim (source):** in 2025, 81% of US non-federal acute care hospitals used AI; generative AI (77%) passed predictive AI (66%).
- **Evidence (source):** 2025 AHA IT Survey, 2,203 hospitals analyzed, 55% response rate, weighted. Ambient documentation 73%; inpatient risk prediction 70%. Epic use and health-system affiliation were the strongest predictors of adoption; hospitals in the most socially deprived areas adopted less.
- **Limits:** self-reported by one respondent per hospital; "uses AI" says nothing about volume, quality or effect.
- **Business implication (my take):** the EHR vendor is the distribution channel. A startup selling a feature the EHR can bundle is exposed; 85% of generative AI adopters still use third-party models, so the door is not closed.
- **What I would write from it:** "Who actually owns the hospital's AI?" Note that this 81% (hospitals) is a different measure from the AMA's 81% (physicians, below).

### 3. Menlo Ventures, 2026: The State of AI in Healthcare (November 2026)
[Report](https://menlovc.com/perspective/2026-the-state-of-ai-in-healthcare/) · `Read:` partial (web page; main findings and selected sections) · investor survey, secondary

- **Main claim (source):** healthcare AI spend grew 2.5x to $3.7B; drug discovery and patient-facing work are now growing fastest.
- **Evidence (source):** Morning Consult survey of 550 US executives (September 2026) plus Menlo's market estimates. Scribes $950M; coding and billing $600M; clinical copilots $550M (5.5x); patient engagement $450M (4.5x); life sciences $30M to $700M; payers only $150M. Microsoft and Epic took 68% of new scribe dollars. 84% of surveyed pharma R&D leaders expect AI to cut at least a year from new programs.
- **Limits:** a VC with portfolio interests (it marks its own investments, which include companies named in the report, such as Anthropic, OpenEvidence and Chai); spend figures are estimates; the "year saved" is an expectation, not a measurement. The page gives $700M for life sciences AI spend and $600M for pharma external spend on AI in drug discovery: different scopes, do not mix.
- **Business implication (my take):** plain scribing is turning into a bundled feature; procurement is slowing, so evaluation evidence becomes a sales asset.
- **What I would write from it:** "The scribe wedge is closing. What is next?" and the expectation side of P6.

### 4. Generative AI clinical decision support in primary care, cluster-randomized trial (Nature Medicine, June 2026)
[Article DOI](https://doi.org/10.1038/s41591-026-04503-6) · [University of Birmingham summary](https://www.birmingham.ac.uk/news/2026/ai-clinical-support-tool-improved-clinician-decisions-in-real-world-primary-care-trial) · `Read:` abstract (plus the press summary) · primary

- **Main claim (source):** LLM assistance was safe but did not reduce 14-day treatment failure.
- **Evidence (source):** 16 facilities in Kenya, 103 clinical officers, 9,691 patients. Failure 2.2% with AI vs 2.0% control; adjusted odds ratio 0.77 (95% CI 0.55 to 1.08, P = 0.13). The adjusted estimate points the other way from the raw rates, and neither is significant.
- **Limits:** one provider network; rare outcome, so low power (the press summary says more than 100,000 patients may be needed for modest effects); full paper not read.
- **Business implication (my take):** "better notes and plans" and "healthier patients" are different products with different price tags.
- **What I would write from it:** the anchor case of P8/P9: what a real outcome trial of an LLM looks like.

### 5. Jiang et al., Artificial intelligence in healthcare: past, present and future (2017)
[Local PDF](../../../papers/artificial-intelligence-in-healthcare-past-present-and-future/paper.pdf) · `Read:` partial (abstract, introduction, devices/disease focus and deployment hurdles) · primary review

- **Main claim (source):** AI will assist rather than replace physicians in the foreseeable future; regulation and data exchange are the main deployment hurdles.
- **Evidence (source):** literature survey, with stroke as the worked example; presents IBM Watson as a pioneer system.
- **Limits:** pre-LLM, narrative review.
- **Business implication (my take):** the two hurdles it names are still where products stall.
- **What I would write from it:** the "what did we predict in 2017?" opening of P1: scoring its claims against 2026.

## Catalogue

### State of the field, reviews and surveys
- [[Paper] Artificial intelligence in healthcare: past, present and future](https://svn.bmj.com/content/svnbmj/2/4/230.full.pdf) : the 2017 baseline (key read 5); local copy linked above. Partial read.
- [[Paper] Medical deep learning—A systematic meta-review](https://www.sciencedirect.com/science/article/pii/S0169260722002565?via%3Dihub) : review of reviews, useful to map medical deep learning by subfield. (title only)
- [[Paper] Opportunities and obstacles for deep learning in biology and medicine](https://royalsocietypublishing.org/doi/10.1098/rsif.2017.0387) : broad review of deep learning in biology and medicine with its obstacles; bridge between the bio and clinic halves of P1. (title only)
- [[Paper] Deep learning for healthcare: review, opportunities and challenges](https://watermark.silverchair.com/bbx044.pdf?token=AQECAHi208BE49Ooan9kkhW_Ercy7Dm3ZL_9Cf3qfKAc485ysgAAA0wwggNIBgkqhkiG9w0BBwagggM5MIIDNQIBADCCAy4GCSqGSIb3DQEHATAeBglghkgBZQMEAS4wEQQMQ2-7mTx2wplagxXZAgEQgIIC_zHCUwGjE8hQ82MCrBKVwsCS1q5zpR2eGYgCruIlBx6Uz8NFqhaNjJFvOcs7ayAZcfmC9tPi_kfMf5vF9o5jjs-lpvqwS87nhaYMeHXX2cGqSSoAZVC2YYOvjmBPbMdsVNy9yvpFpIikO6Qi4OIx0V_itE7QxGfojUTHKBebd2kt6aLN4bO73rGSX-I_Q9ElPT3v7sdrjTnfrSBAR5K5XfCGE2JwlXEOfcyxnboQoELcCALtFszLF9Xb8EDciu_qXIDEFunAPQwScasT1a5IGqhSVRolejeRZuLCTu2XxpBBLEwcsPkzwgQVpJifpG10TbWPFTQzIyPX_KQDUyR9e9VFnHMs-goG1vLnT-HZQKEP-aLTAnY6zDBhICGLLfx66JQR9DRVHZGzKRJ_p9j2FVjJ107l0Ru1Lk0WrWptBCz5p-g-luZfEndVTpuAMPf_r3wQxhJuCn4luYj_RtSOR3sM7MxsJzS_-JBQgqmjAwMDElFjVOok2r7lYU0M2xU3r_YhJCCBhxAd7s_PsNkPNj-j9QcrEw_jQ0RxHGlv-t3mpmStrIuBBBQBBLdTbJJgMN9I0S9TS6rSaHL0W2VmHVvYXckM8QcuEmpMHVqjuysYYcbgBTr8gIP4HE40VLBUIzFZNHEeOi0tL2TLdorAabXGAhcxysfl4_h-S0FNNQsGx3M56h22quLenkeixWmVH7GpXcnTNdEYH44Nt4U5Kq_PqeI5Hz53eo_hN9LgGOeLANC7Z4nNmYtNrGMrKEbMUERJJMZrEjgglcPd9fydFLKXhL_KBJ-ha1CkgQmxoOD0nkjLS4qdwjiOWNpheNzaNkJGzj8fIn-CK0U3C28APP4kWJRK3HCkJyHwWpMNJsQNPgbR94NhDykOGkzJJVR_k7QHNfVIOd_MunbPCCWi0kdxmIMzFlbCCnHUvz0KMNpLIsPZuHVmXPb5VJqdLdX9Sx56hYl37tKLGu3W-oWI89Ts1eK01T60gZ7ki3DKLf0Afc1BMZmy9hkCcAVt6oCZ) : review of deep learning for healthcare. The URL carries an expiring access token and may no longer resolve. (title only)
- [[Paper] Deep Learning in Medicine](../../../papers/deep-learning-in-medicine/paper.pdf) : short primer (Heilbroner and Miotto, CJASN 2023) on why EHR, omics, imaging and wearables data are hard; good P1/P2 framing. Only the first page opened.
- [AI and the Future of Health](https://www.microsoft.com/en-us/research/blog/ai-and-the-future-of-health) : Microsoft Research view of AI for health (vendor). (title only)
- [Microsoft Health Futures](https://www.microsoft.com/en-us/research/lab/microsoft-health-futures) : Microsoft's health research lab, a source of vendor work to track. (title only)

### Talks on the future of AI in health
- [AI in Healthcare @ Google Brain](https://www.youtube.com/watch?v=cvXVK8oqU4Q&ab_channel=AlexanderAmini) : industry research view on clinical AI. (title only)
- [Healthcare's AI Future: A Conversation with Fei-Fei Li & Andrew Ng](https://www.youtube.com/watch?v=Gbnep6RJinQ&ab_channel=StanfordHAI) : two prominent researchers on where health AI goes; framing for P2. (title only)
- [AI Aspirations Healthcare Futures](https://www.youtube.com/watch?v=Bn5M6hT3W1E) : talk on AI and healthcare futures. (title only)
- [The AI Health Podcast](https://twitter.com/AIHealthPodcast) : interview source for practitioner angles. (title only)

### AI for scientific discovery (upstream of medicine; P1, P3)
- [AI Case Studies for Natural Science Research](https://www.youtube.com/watch?v=rfPQ2y857eM&ab_channel=MicrosoftResearch) : case studies of AI in natural science. (title only)
- [How AI Is Unlocking the Secrets of Nature and the Universe](https://www.youtube.com/watch?v=0_M_syPuFos&ab_channel=TED) : popular talk, narrative hooks. (title only)
- [Will AI Spark the Next Scientific Revolution?](https://www.youtube.com/watch?v=7wznuB0sKlw) : the "scientific revolution" thesis to test. (title only)
- [Fei-Fei Li & Demis Hassabis: Using AI to Accelerate Scientific Discovery](https://www.youtube.com/watch?v=KHFmIknP_Hc&ab_channel=StanfordHAI) : Fei-Fei Li and Demis Hassabis on AI for discovery. (title only)
- [Demis Hassabis, AI to Accelerate Scientific Discovery](https://www.youtube.com/watch?v=u1dl_keFK4w&ab_channel=Axial) : Hassabis on accelerating discovery. (title only)
- [Demis Hassabis, AI for Science](https://www.youtube.com/watch?v=Q2JmdyqLqiw&ab_channel=Axial) : Hassabis on AI for science. (title only)
- [Science is the great giver](https://www.gatesnotes.com/European-Innovation) : funder's view of science as a driver of progress. (title only)
- [The Age of AI has begun](https://www.gatesnotes.com/The-Age-of-AI-Has-Begun) : widely read 2023-era statement of AI's promise, a claim to check against evidence. (title only)

### Courses: AI in medicine
- [[Course] Machine Learning for Healthcare](https://www.edx.org/learn/machine-learning/massachusetts-institute-of-technology-machine-learning-for-healthcaregit) : end-to-end ML for healthcare course. (title only)
- [[Course] Artificial Intelligence in Medicine II — Harvard (Zitnik)](https://zitniklab.hms.harvard.edu/AIM2) : graduate AI-in-medicine course, research frontier. (title only)
- [[Course] AI for Medicine Specialization](https://www.deeplearning.ai/courses/ai-for-medicine-specialization) : DeepLearning.AI three-course specialization. (title only) Local notes exist for the diagnosis course: [README](../../../courses/ai-for-medicine/ai-for-medical-diagnosis/README.md).
- [AI for Medical Diagnosis](https://www.coursera.org/learn/ai-for-medical-diagnosis) : diagnosis from imaging; feeds P5. (title only)
- [AI for Medical Prognosis](https://www.coursera.org/learn/ai-for-medical-prognosis) : risk and prognosis models; feeds P4. (title only)
- [AI For Medical Treatment](https://www.coursera.org/learn/ai-for-medical-treatment) : treatment effect estimation; feeds P4. (title only)
- [[Course] Applied Artificial Intelligence for Health Research](https://learninghub.kingshealthpartners.org/course/applied-artificial-intelligence-for-health-research) : applied AI for health research. (title only)

### Foundations: statistics, reading and writing science
- [[Course] Introduction to Applied Biostatistics: Statistics for Medical Research](https://www.edx.org/learn/biostatistics/osaka-university-introduction-to-applied-biostatistics-statistics-for-medical-research) : the statistics needed to judge the trials cited in the book. (title only)
- [How to read and understand a scientific paper: a guide for non-scientists](https://blogs.lse.ac.uk/impactofsocialsciences/2016/05/09/how-to-read-and-understand-a-scientific-paper-a-guide-for-non-scientists) : reading guide; useful for a "how to read a health AI claim" issue. (title only)
- [Writing in the Sciences](https://www.coursera.org/learn/sciwrite) : writing craft for the newsletter. (title only)

### Brazil and Portuguese-language resources
- [Machine Learning para Predições em Saúde](https://www.youtube.com/playlist?list=PLpvV74h3lihLdYrlnhlx_phy4pFZeZsKx) : ML for health predictions, in Portuguese. (title only)
- [Inteligência Artificial em Saúde](https://www.youtube.com/playlist?list=PLAudUnJeNg4tvUFZ8tXQDoAkFAASQzOHm) : AI in health lectures, in Portuguese. (title only)
- [[Book] Inteligência artificial, saúde e decisão — LABDAPS/USP](https://labdaps.fsp.usp.br/livro) : LABDAPS/USP book on AI, health and decision-making. (title only)
- [Lab of big data and predictive analysis in healthcare](https://www.fsp.usp.br/labdaps) : USP lab for big data and predictive analysis in health; local collaborators and sources. (title only)

### Labs
- [Lee Lab of AI for bioMedical Sciences](https://suinlee.cs.washington.edu) : Su-In Lee's lab, explainable AI in biomedicine. (title only)

### Medical knowledge channels (domain literacy for engineers)
- [Armando Hasudungan](https://www.youtube.com/user/armandohasudungan) : illustrated physiology and disease. (title only)
- [John Gilmore M.D.](https://www.youtube.com/channel/UCqBho4rDGlST_PY5I2Bh9yQ) : medical lectures. (title only)
- [Dr. Najeeb Lectures](https://www.youtube.com/channel/UCPHpx55tgrbm8FrYYCflAHw) : long-form basic sciences. (title only)
- [MedCram - Medical Lectures Explained CLEARLY](https://www.youtube.com/channel/UCG-iSMVtWbbwDDXgXXypARQ) : clinical topics explained. (title only)
- [Nabil Ebraheim](https://www.youtube.com/user/nabilebraheim) : orthopedics. (title only)
- [Strong Medicine](https://www.youtube.com/channel/UCFq5vPnNRNNNysLrktz4aSw) : clinical reasoning and internal medicine. (title only)

## Gaps and web sources

**Not covered by the README list (my take):** business model and reimbursement, procurement, regulation, randomized outcome evidence, documented failures, patient-facing AI, liability, and anything on adoption outside the US.

All accessed 2026-12-27. The four web key reads above are part of this list.

| Source | Type | What it adds |
| --- | --- | --- |
| [FDA list of AI-enabled medical devices](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-enabled-medical-devices) (page current as of 2026-12-09) | primary | My own count of the table: 1,709 entries with decision dates through 2026-09-30; 1,295 radiology (about 76%); 335 dated 2025; 276 dated January to September 2026. FDA says the list is not comprehensive. The page now says "Super Intelligence (SI)-enabled" under Executive Order 14434, so search both terms. |
| [Lancet 2026, MASAI interval cancer analysis](https://doi.org/10.1016/S0140-6736(25)02464-X) (abstract via Europe PMC) | primary | Randomized mammography screening: interval cancers 1.55 vs 1.76 per 1,000 (ratio 0.88, 95% CI 0.65 to 1.18): non-inferior, not superior; sensitivity 80.5% vs 73.8%, same specificity. Strongest success story found here for P5/P7. |
| [NEJM AI 2025, ambient scribe randomized trial](https://doi.org/10.1056/aioa2501000) (abstract) | primary | 238 physicians: Nabla cut time-in-note 9.5%; DAX showed no significant change (-1.7%). Much smaller than health system self-reports. |
| [JAMA Intern Med 2021, external validation of the Epic Sepsis Model](https://doi.org/10.1001/jamainternmed.2021.2626) (abstract) | primary | AUROC 0.63; missed 67% of sepsis cases while alerting on 18% of hospitalizations. Core P9 case. This is version 1: a 2026 multisite study of version 2 reports AUROC 0.82 to 0.92 but PPV only 0.13 to 0.26 ([JAMA Netw Open 2026](https://doi.org/10.1001/jamanetworkopen.2026.0181), abstract; different sepsis definition, so not a clean before/after). |
| [AMA 2026 physician AI survey, ASCO Post summary](https://ascopost.com/news/march-2026/ama-survey-finds-rapid-growth-in-physician-ai-adoption/) | secondary | 1,692 physicians; 81% use AI in practice vs 38% in 2023; research summarization 39%. The AMA PDF returned HTTP 403, so it was not read. |
| [FDA Clinical Decision Support Software guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software) (dated January 2026; landing page only) | primary | Defines when decision support is not a device; the landing page does not mention LLMs. Read the guidance itself before writing about it. |
| [CMS ACCESS model](https://www.cms.gov/priorities/innovation/innovation-models/access) | primary | Voluntary 10-year Original Medicare model, started 2026-07-05, paying for technology-supported chronic care against outcome targets. The page does not mention AI. A reimbursement door to watch. |

Related local work: [healthcare-ml-research hub](../../healthcare-ml-research/README.md), its [Gemini 4 in Medicine note](../../healthcare-ml-research/02-paper-notes/capabilities-of-gemini-4-in-medicine.md) and [cross-paper insights](../../healthcare-ml-research/01-foundations/insights-and-open-questions.md). The clinical LLM side is in [clinical-llms-and-ehr.md](./clinical-llms-and-ehr.md).

**Still missing:** primary sources for non-US adoption (including Brazil), EU AI Act and ANVISA status, liability.

## Claims worth testing

1. **"Healthcare AI adoption is running ahead of outcome evidence."** Wrong if most of the highest-adoption categories (scribes, inpatient risk prediction, imaging support) have randomized trials showing patient outcome gains.
2. **"For most builders the real competitor is the EHR vendor."** Wrong if third-party share of hospital generative AI and new scribe spend holds or grows in the 2026 AHA survey and 2027 market reports.
3. **"LLM decision support improves process measures, not hard outcomes."** Wrong if an adequately powered randomized trial shows a significant reduction in mortality, admission or treatment failure.
4. **"Vendor and health system self-reports overstate scribe benefits compared with trials."** Wrong if multicenter randomized trials reproduce time savings of the size reported in deployments.
5. **"Regulatory authorization is a weak signal of clinical value."** Wrong if a representative audit of recent authorizations finds most have prospective clinical evidence.

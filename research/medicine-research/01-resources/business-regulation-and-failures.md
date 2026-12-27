# Business, Regulation and Failures

## Why this domain matters to a builder

A model only becomes a product if someone is allowed to sell it, someone pays for it, and it keeps working at the customer's site. This domain covers those three gates.
Feeds **P9** (failures), **P8** (state of AI in healthcare) and **P6** (time-to-market), with some material for P2 and P3.

How it was read: web pages were read through a fetch tool that returns a summary of the page, so "partial" below means exactly that. PubMed items are abstracts. Quotes and numbers should be re-checked against the original before publishing.

## Key reads

### 1. Epic Sepsis Model, before and after
- [External Validation of a Widely Implemented Proprietary Sepsis Prediction Model (Wong et al., JAMA Intern Med 2021)](https://pubmed.ncbi.nlm.nih.gov/34152373/)
- [Multicenter Prospective Validation of an Updated Proprietary Sepsis Prediction Model (Wong et al., JAMA Netw Open 2026)](https://doi.org/10.1001/jamanetworkopen.2026.0181)
- **Read:** abstract (both).
- **Main claim (source):** v1 had poor discrimination and calibration at one health system. v2 discriminates better across four systems but still has low positive predictive value, high alert burden and large site-to-site variation.
- **Evidence (source):** v1: 38,455 hospitalizations, AUROC 0.63, missed 67% of sepsis cases while alerting on 18% of hospitalizations. v2: 227,091 encounters, encounter-level AUROC 0.82 to 0.92, PPV 0.13 to 0.26.
- **Limits (my take):** v1 is one academic system and a retrospective design. The two studies use different sepsis definitions, so 0.63 and 0.82 are not a clean before/after. Neither abstract shows whether patient outcomes changed.
- **Business implication (my take):** A model bundled by the EHR vendor spreads through distribution before independent evidence exists. Local validation and monitoring is a real service to sell.
- **What I would write (my take):** P9: "Better AUROC, same alarm problem". Anyone still quoting only the 0.63 is telling a 2021 story.

### 2. A biased risk algorithm
- [Dissecting racial bias in an algorithm used to manage the health of populations (Obermeyer et al., Science 2019)](https://pubmed.ncbi.nlm.nih.gov/31649194/)
- **Read:** abstract.
- **Main claim (source):** A widely used commercial algorithm was biased because it predicted cost as a stand-in for illness.
- **Evidence (source):** At equal risk score, Black patients were sicker. Fixing the disparity would raise the share of Black patients getting extra help from 17.7% to 46.5%.
- **Limits (my take):** One algorithm and one setting. The abstract does not say what was deployed afterwards.
- **Business implication (my take):** The label is a product decision. Billing data is easy to get and encodes who had access to care, not who is sick.
- **What I would write (my take):** P9 centerpiece, with a checklist for choosing a target variable.

### 3. The myth of generalisability
- [Futoma et al., Lancet Digital Health 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7444947/) (README link, opened through the PubMed Central copy)
- **Read:** partial (about the first two thirds of the body).
- **Main claim (source):** Demanding broad geographic generalisability can hide cases where a locally built model is useful. Ask how, when and why a system works, and monitor it.
- **Evidence (source):** Viewpoint. Argument and hypothetical examples (an ICU mortality model that really learns withdrawal-of-care decisions; an infection model that fails at a hospital without antibiotic stewardship).
- **Limits (source and my take):** No experiments. The authors still require temporal generalisability (it must work prospectively at that site).
- **Business implication (my take):** It argues for selling a pipeline (local training, validation, monitoring) over a universal model. That costs more per customer and needs services revenue.
- **What I would write (my take):** P2 or P9: "Your model is local, price it that way". Pairs with read 1.

### 4. Gaps and risks of AI in the life sciences
- [Rachel Thomas, fast.ai, 2024](https://rachel.fast.ai/posts/2024-09-10-gaps-risks-science)
- **Read:** partial (fetch summary of the full post).
- **Main claim (source):** Missing data, proxies, brittle real-world performance, weak mechanistic understanding, competition-driven focus and undervalued data work limit AI in science.
- **Evidence (source):** Essay citing other studies, for example that over 12% of wild animals in ImageNet-1k are mislabeled (Luccioni and Rolnick 2023).
- **Limits (my take):** A 2024 opinion piece, more about research than clinical products. Its cited studies were not opened.
- **Business implication (my take):** Defensibility sits in generating data nobody has, not in the architecture.
- **What I would write (my take):** P1 and P9: a "where the data is missing" map as a startup idea filter.

### 5. Do AI-discovered drugs succeed in the clinic?
- [Jayatunga et al., Drug Discovery Today 2024](https://pubmed.ncbi.nlm.nih.gov/38692505/)
- **Read:** abstract.
- **Main claim (source):** AI-discovered molecules show early signs of clinical potential.
- **Evidence (source):** Phase I success 80 to 90%, above historic averages. Phase II about 40%, comparable to historic averages, on a limited sample.
- **Limits (my take):** BCG authors, a first analysis of AI-native company pipelines, with likely selection and definition effects. It says nothing about Phase III, approval or elapsed time.
- **Business implication (my take):** So far the visible gain is in drug-like properties, not in picking the right biology, which is where value is made or lost.
- **What I would write (my take):** P6 and P3. Do not claim that AI cut time-to-market for an approved drug: nothing opened for this file shows that.

### 6. How the FDA treats models that change
- [FDA AI/SI-enabled medical devices page](https://www.fda.gov/medical-devices/digital-health-center-excellence/artificial-intelligence-enabled-medical-devices) and [PCCP final guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligence)
- **Read:** partial (both).
- **Main claim (source):** Over 1,700 devices authorized as of September 2026. A Predetermined Change Control Plan (PCCP), final since August 2025, lets a maker pre-authorize planned model changes (510(k), De Novo, PMA) without a new submission for each.
- **Evidence (source):** Regulator's own page and guidance. The page now says "Super Intelligence (SI)-enabled", formerly AI, citing Executive Order 14434.
- **Limits (my take):** Authorization is not adoption, payment or proof of patient benefit. The FDA list is not exhaustive (per search summary of the page).
- **Business implication (my take):** Write the update plan into the first submission. Search for both "AI" and "SI" when doing regulatory research.
- **What I would write (my take):** P8: "1,700 authorizations, how many get paid?"

## Failure case file

| Case | What happened | Lesson (my take) | Source and depth |
|---|---|---|---|
| Epic Sepsis Model | See key read 1 | Validate locally; measure alert load, not only AUROC | abstracts above |
| Cost-as-need algorithm | See key read 2 | Audit the label | abstract above |
| COVID-19 imaging models | 62 studies passed quality screening; none was of potential clinical use. Some compared adult COVID images with child non-COVID images | Dataset construction beats architecture (also P5) | [University of Cambridge news](https://www.cam.ac.uk/research/news/machine-learning-models-for-diagnosing-covid-19-are-not-yet-suitable-for-clinical-use), partial; paper [doi](https://doi.org/10.1038/s42256-021-00307-0) not opened |
| IBM Watson Health | Launched 2015, about $4B of acquisitions, data and analytics assets sold to Francisco Partners in 2022, price undisclosed. The CEO acknowledged IBM had been too optimistic | Acquiring data companies does not produce a clinical product | [Fierce Healthcare](https://www.fiercehealthcare.com/tech/ibm-sells-watson-health-assets-to-investment-firm-francisco-partners), partial, secondary |
| Babylon | Virtual care company, SPAC valuation $3.5B in 2021 (other outlets say $4.2B), US entities filed Chapter 7 in August 2023. Centene plans not renewing represented nearly half of 2022 revenue, per the company | Customer concentration and losses kill before model quality does | [Healthcare Dive](https://www.healthcaredive.com/news/Babylon-Chapter-7-bankruptcy/691218/), partial, secondary |
| Qubit Pharmaceuticals | Quantum and AI drug discovery company announced closure in December 2026 with seven owned programs. No reason given | A platform plus owned pipeline is expensive to carry | [Fierce Biotech](https://www.fiercebiotech.com/biotech/quantum-focused-biotech-qubit-closes-after-6-years), partial, secondary |
| UnitedHealth / nH Predict | Lawsuit **alleges** an algorithm was used to deny Medicare Advantage post-acute care; company disputes it. Contract claims survived, discovery ongoing, no merits ruling found | Models used to deny care create litigation and discovery exposure | Search summaries only, **not opened**: [Becker's](https://www.beckerspayer.com/payer/judge-allows-lawsuit-over-unitedhealth-medicare-advantage-ai-denials-to-move-forward/) (403). Verify before writing |

Watson for Oncology's reported unsafe recommendations came up only in search summaries and are not verified here.

## How money is made

| Model | Who pays | Examples (from pages opened) | Main risk (my take) |
|---|---|---|---|
| Sell or license design software to pharma | Pharma R&D | Chai (Pfizer license, Lilly and Novartis deals), OpenProtein.AI (cloud subscription, private cloud, partnering; no royalties) | Buyers build in-house; open models |
| Partnerships with milestones plus own pipeline | Pharma, then drug sales | Recursion, Isomorphic, Profluent (BioMarin) | Milestones are contingent; trials are expensive |
| Own therapeutics company | Investors until approval | Generate (GB-0895 in Phase 3), insitro, Calico, Altos | Binary clinical risk |
| Clinical software with payment code | Medicare, insurers | SaMS (below) | Rates and rules are interim |
| Sell to providers, employers, plans | Their budgets | Digital health (B2B, B2B2C, D2C) | Long sales cycles; concentration (Babylon) |
| Philanthropy and public funding | Donors, agencies | Biohub, FutureHouse, Convergent FROs, Align | Not a venture outcome |

**Capital (2026):**
- Isomorphic Labs: $2.1B Series B in May ([company release](https://www.isomorphiclabs.com/press/isomorphic-labs-funding), partial), then $5B Series C in November ([Fierce](https://www.fiercebiotech.com/biotech/isomorphic-labs-raises-5b-series-c-months-after-21b-round), partial). Fierce notes no human data yet.
- Chai Discovery: $400M Series C at $3.8B ([Fierce](https://fiercebiotech.com/biotech/chai-brews-400m-series-c-fuel-ai-used-lilly-novartis-and-pfizer), partial).
- Generate:Biomedicines: $400M IPO, trading since February 2026, down 21% on debut ([search summary](https://news.bgov.com/capital-markets/flagship-backed-generate-bio-falls-6-3-after-400-million-ipo), not opened).
- Recursion FY2025 (**company-reported**): revenue $74.7M, net loss $644.8M, cash and restricted cash $753.9M, runway into early 2028 ([release](https://www.biospace.com/press-releases/recursion-reports-fourth-quarter-and-full-year-2025-financial-results-and-provides-business-update), partial).
- US digital health: $11.1B across 358 deals in Q1 to Q3 2026, 164 M&A deals, no IPO since August 2025 ([Rock Health](https://rockhealth.com/insights/q3-2026-market-update-crystallizing-fifteen-years-of-digital-health), partial; a venture fund's own data).

**Reimbursement (US):** For CY 2027 CMS renames algorithm-based "SaaS" to "Software as a Medical Service" (SaMS), places these services in New Technology APCs in hospital outpatient payment as an interim step with rates held at 2026 levels, and moves 14 lab-test analyses off the lab fee schedule ([Baker Donelson on the OPPS final rule](https://www.bakerdonelson.com/cms-releases-cy-2027-hospital-outpatient-prospective-payment-system-and-ambulatory-surgical-center-final-rule-key-changes-and-implications-for-providers), partial, secondary). The physician fee schedule side is in the [Federal Register, 9 Nov 2026](https://www.federalregister.gov/documents/2026/11/09/2026-22743/medicare-and-medicaid-programs-cy-2027-payment-policies-under-the-physician-fee-schedule-and-other) (not opened, blocked). (my take) "Authorized" and "paid" are separate projects; plan both.

**Regulation in three markets:**

| Market | State as of 2026-12-27 |
|---|---|
| US (FDA) | PCCP final (read 6). January 2026 updates to clinical decision support and general wellness guidance loosen some oversight ([search summary of law-firm notes](https://www.arnoldporter.com/en/perspectives/advisories/2026/01/fda-cuts-red-tape-on-clinical-decision-support-software), not opened) |
| EU (AI Act) | Digital Omnibus in force 27 July 2026. Annex III high-risk rules apply from 2 December 2027, product-embedded ones from 2 August 2028 ([Commission](https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai), partial). Medical devices fall in the second group ([Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/), partial, written before adoption). Official Journal text not opened |
| Brazil (ANVISA) | [RDC 657/2022](https://www.gov.br/anvisa/en/rules-and-regulations/arquivos/rdc_657_2022-e.pdf/@@display-file/file) governs software as a medical device (pages 1 to 8 read). Wellness and purely administrative software are out. In-house class I and II software used only by the health service needs no registration but needs validation records. Significant clinical changes need an alteration petition. Its [revision, including AI/ML, is on the 2026-2027 agenda](https://www.gov.br/anvisa/pt-br/assuntos/regulamentacao/agenda-regulatoria/agenda-2026-2027/arquivos/lista_preliminar/produtos_para_saude_lista_preliminar_detalhada.pdf/@@download/file) (preliminary list, read) |
| Brazil (AI law) | PL 2338/2023: passed the Senate; on 16 December 2026 the Chamber approved urgency (298 to 154), with no merit vote yet and no rapporteur text presented ([Mobile Time](https://mobiletime.com.br/noticias/16/12/2026/camara-urgencia-votar-ia), partial, press) |

## Catalogue

### README: translation, risk and investing
- [[Paper] The myth of generalisability in clinical research and machine learning in health care](https://www.thelancet.com/action/showPdf?pii=S2589-7500%2820%2930186-2): why local models can be the right product; see key read 3 (publisher link returned 403, read via PubMed Central).
- [AI for Business Transformation: Lessons from Healthcare](https://www.youtube.com/watch?v=8C-XiXB67_Q): adoption lessons for business readers. (title only)
- [What VCs Look for When Investing in Bio and Healthcare](https://www.youtube.com/watch?v=t1AHFTCj4yo): investor lens for founders. (title only)
- [[Article] Gaps and Risks of AI in the Life Sciences](https://rachel.fast.ai/posts/2024-09-10-gaps-risks-science): see key read 4.

Company lines below come from the homepage only and are self-descriptions.

### AI drug discovery: software, partnerships and pipelines
- [Chai Discovery](https://www.chaidiscovery.com): molecular design models and software; pharma licenses and collaborations; the clearest "sell the tool" case.
- [Isomorphic Labs](https://www.isomorphiclabs.com): DeepMind spin-off with a drug design engine; partnerships plus own programs.
- [Recursion](https://www.recursion.com): public company, own oncology and rare disease pipeline plus pharma partnerships.
- [Valence Labs](https://www.valencelabs.com): Recursion's AI research arm; research as a unit inside a drug company.
- [insitro](https://www.insitro.com): causal AI on human genetics and cell data to pick targets and design therapeutics.
- [Generate:Biomedicines](https://generatebiomedicines.com): generative protein therapeutics; GB-0895 in Phase 3, a concrete test of the thesis.
- [Latent Labs](https://www.latentlabs.com): generative models for antibodies, macrocycles and mini-binders offered through a platform; venture backed.
- [Profluent](https://www.profluent.bio): AI-designed proteins and gene editors (OpenCRISPR); design platform and a BioMarin partnership.
- [OpenProtein.AI](https://www.openprotein.ai): protein design cloud; subscription, private cloud or partnering.
- [Dyno Therapeutics](https://www.dynotx.com): AI-designed gene delivery; business model not stated on the homepage.
- [EvolutionaryScale](https://www.evolutionaryscale.ai): ESM protein models, API and open weights; the site says it is now part of Biohub.

### Aging and cell biology (long-horizon capital)
- [Calico](https://www.calicolabs.com): aging biology and drug development.
- [Altos Labs](https://www.altoslabs.com): cell rejuvenation; no business model stated.

### Nonprofit and open science
- [Biohub](https://biohub.org): AI-powered biology, imaging and disease research; now home of ESM.
- [FutureHouse](https://www.futurehouse.org): nonprofit building AI agents for research.
- [Convergent Research](https://www.convergentresearch.org): launches time-limited Focused Research Organizations to build public goods.
- [The Align Foundation](https://alignbio.org): open labeled datasets and benchmarks; sponsors listed include NSF and Schmidt Sciences.
- [Arcadia](https://www.arcadiascience.com): evolution-based discovery with openly built tools; funding model not stated on the homepage.

## Gaps and web sources

**What the README does not cover:** regulation in any market, reimbursement, pricing and sales, liability, failures of deployed products, shutdowns, Brazil. All 19 companies are homepages, weighted to discovery; none covers clinical software or payers.

**Still open:**
- Brazil: who pays for health software (ANS, SUS, CONITEC) was not researched.
- No randomized outcome evidence collected here (needed to balance P9, belongs to P7/P8).
- Deployment study of Google's retinopathy system (Beede et al., CHI 2020) is a good P9 candidate, not opened.
- No survey of malpractice liability.

**Web sources added** are linked inline above, all accessed 2026-12-27:
- Primary (accessed 2026-12-27): PubMed abstracts 34152373, 31649194, 38692505 and doi 10.1001/jamanetworkopen.2026.0181; PubMed Central PMC7444947; FDA device page and PCCP guidance; European Commission AI Act page; ANVISA RDC 657 and agenda list; company homepages; Isomorphic release; Recursion release (self-reported).
- Secondary (accessed 2026-12-27): University of Cambridge news, Fierce Biotech, Fierce Healthcare, Healthcare Dive, Mobile Time, Baker Donelson, Gibson Dunn, Rock Health.
- Seen only in search summaries, not opened (accessed 2026-12-27): Becker's, Bloomberg Government, Arnold & Porter.

## Claims worth testing

1. **Distribution beats validation:** most widely deployed clinical models shipped by EHR vendors lack independent multisite evidence at rollout. *Wrong if* a sample of deployed models shows most had published external validation before broad use.
2. **Authorization is not payment:** only a small share of the 1,700+ authorized devices have a dedicated payment code or payment. *Wrong if* matching the FDA list to CMS codes shows a large share is separately paid.
3. **AI helps Phase I, not yet Phase II:** *Wrong if* an updated, independent cohort with preregistered definitions shows AI-discovered molecules beating matched Phase II rates.
4. **Healthcare AI failures are mostly target, data and business failures, not architecture:** *Wrong if* coding a set of 20+ documented failures finds model capacity as the main cause in a large share.
5. **Local beats universal:** a simple locally trained or recalibrated model matches or beats a vendor's universal one at most sites. *Wrong if* a multisite prospective comparison shows the universal model winning at most sites.

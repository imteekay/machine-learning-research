# Drug discovery and development

## Why this domain matters to a builder

Drug R&D is where "AI will change medicine" meets a hard external test: trials and regulators. A model can speed up one step (a target, a molecule, a hypothesis) without changing how long or how likely the rest is. Feeds **P3** and **P6**, and supports P1, P8 and P9.

**State on 2026-12-27 (my take, from the sources below):**

- A computationally designed new molecule **has** reached approval: lirafugratinib (FDA, 2026-09-23), designed with molecular dynamics. Its discovery paper does not mention AI or machine learning.
- I found **no approved drug whose target and molecule were both discovered or designed by AI**. This is a negative search result, not a proof.
- Looser "AI-assisted" approvals exist: baricitinib for COVID-19 (repurposing, US) and Mprosevir (China, developer and state-media account only).
- The leading fully AI case, rentosertib, is in Phase 3. Primary completion is estimated for late 2029 (registry date seen in search results).
- No controlled evidence that AI shortens total development time. The Phase 1 success advantage is contested; Phase 2 shows no clear advantage in the newest audit.

## Key reads

### 1. What "AI-Discovered" Means in the Clinic: An Audit of 107 AI-Derived Drug Candidates
[Tancev, AI Chemistry 1(4):23, 2026-12-18](https://mdpi.com/3042-6723/1/4/23) (accessed 2026-12-27)

- **Read:** partial (abstract, intro, methods and results excerpts).
- **Main claim (source):** current AI success rates "cannot yet serve as evidence for AI methods."
- **Evidence (source):** 107 molecules followed to 2026-11. Phase 1 success 71% (35/49) vs industry median 54%, ranging 69% to 90% depending on how failures are counted. Phase 2 progression 28% (7/25) vs 32%. After multiple-comparison correction the Phase 1 gap from the median is not significant. Excess concentrates on already-validated targets. Two molecules approved (lirafugratinib; dexmedetomidine, a reformulation), one under review (zasocitinib). Only 6 of 107 have a peer-reviewed design paper, all by developers.
- **Limits (source and my take):** single independent author, LLM-assisted coding with human checks, small strata, no matched controls, new journal (issue 4 of volume 1). Treat it as a strong checklist, not the last word.
- **Business implication (my take):** "AI-discovered" is not a diligence category. Ask what the model did, how novel the target is, and how failures are counted.
- **What I would write:** a P3/P9 piece, "Before you quote the 80-90% number".

### 2. A generative AI-discovered TNIK inhibitor for IPF: a randomized phase 2a trial
[Xu et al., Nature Medicine 2025](https://pubmed.ncbi.nlm.nih.gov/40461817/) (full text read via [Europe PMC XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12353801/fullTextXML), accessed 2026-12-27)

- **Read:** partial (abstract, results, discussion, start of methods).
- **Main claim (source):** rentosertib was safe and tolerable and warrants longer, larger trials.
- **Evidence (source):** 71 patients, 12 weeks. Primary endpoint was safety. FVC change at 60 mg once daily +98.4 ml (95% CI 10.9 to 185.9) vs placebo -20.3 ml (95% CI -116.1 to 75.6); FVC was a secondary endpoint.
- **Limits (source):** small arms, all participants in China, short follow-up, 16 of 71 discontinued; liver-related adverse events drove several discontinuations. Treatment-related adverse events: 77.8% at 60 mg vs 29.4% placebo.
- **Limits (my take):** sponsor-involved trial with many company authors. Only 67% of the 60 mg arm completed, vs 88% on placebo.
- **Business implication (my take):** this is what a serious proof point looks like, and it is still early. An AI-found target is a new-biology bet, with new-biology risk.
- **What I would write:** P3 anchor example, with the efficacy signal and the liver signal side by side.

Timeline claim, company-reported: about 18 months from target discovery to preclinical candidate ([Ren et al., Nature Biotechnology](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11738990/fullTextXML), abstract read), and under 30 months to the end of Phase 0/1 (Xu et al.). Neither has a matched control. Phase 3 (about 320 patients, 52 weeks, 47 sites in China) started dosing on 2026-09-09 ([company release](https://www.prnewswire.com/news-releases/insilico-medicine-doses-first-patient-in-genesis-ipf-3-the-worlds-first-phase-iii-trial-of-a-generative-ai-driven-innovative-drug-302873749.html), accessed 2026-12-27; [NCT07687459](https://clinicaltrials.gov/study/NCT07687459), seen in search results only).

### 3. Baricitinib for COVID-19: the best AI-assisted speed case
[Richardson et al., Lancet 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7137985) and [Smith et al., Frontiers in Pharmacology 2021](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2021.709856/pdf) (both read via Europe PMC XML, accessed 2026-12-27)

- **Read:** Richardson full (short letter); Smith partial; trials below abstract only.
- **Main claim (source):** a knowledge graph plus human experts picked an approved arthritis drug as a candidate that could block viral entry and reduce inflammation.
- **Evidence (source):** identified in 48 hours, work done January 2020, published February 2020. FDA emergency authorization with remdesivir on [2020-11-19](https://www.fda.gov/news-events/press-announcements/coronavirus-covid-19-update-fda-authorizes-drug-combination-treatment-covid-19). [ACTT-2](https://pubmed.ncbi.nlm.nih.gov/33306283/): median recovery 7 vs 8 days (1,033 patients). [COV-BARRIER](https://pubmed.ncbi.nlm.nih.gov/34480861/): primary endpoint **not** met (27.8% vs 30.5%, p=0.18); 28-day mortality 8% vs 13% (key secondary endpoint, nominal p=0.0018).
- **Limits (source and my take):** authors are BenevolentAI employees or advisers; the method is expert-guided search, not autonomous or generative. Safety and dosing were already known. Full FDA approval came in May 2022 (date from search results; [Lilly release](https://investor.lilly.com/node/47221) returned 403). No counterfactual shows how much later others would have tried it.
- **Business implication (my take):** AI's fastest route to patients so far is asking better questions about drugs that already exist. The catch is commercial: repurposing generics rarely pays for the trials.
- **What I would write:** the core of P6.

### 4. Discovery of lirafugratinib (RLY-4008)
[Schönherr et al., PNAS 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10861881) (read via Europe PMC XML, accessed 2026-12-27)

- **Read:** partial (significance, abstract; full text keyword-searched).
- **Main claim (source):** long-timescale molecular dynamics exposed a motion difference between FGFR2 and FGFR1 that allowed a selective inhibitor.
- **Evidence (source):** about 250-fold selectivity over FGFR1 and 5,000-fold over FGFR4 in vitro. The [FDA approved it on 2026-09-23](https://www.fda.gov/drugs/resources-information-approved-drugs/fda-approves-lirafugratinib-previously-treated-unresectable-locally-advanced-or-metastatic) for previously treated FGFR2-rearranged cholangiocarcinoma: single-arm trial, n=116, response rate 46%, median duration 11.8 months.
- **Limits (my take):** physics-based simulation, not generative AI. Validated target, narrow population, no randomized comparison. The FDA page does not say whether approval was accelerated.
- **Business implication (my take):** compute pays off when it solves a specific, known chemistry problem (selectivity) on a target the clinic already trusts.
- **What I would write:** P3 sidebar, "The computer-designed drug that did arrive is not the one the hype describes".

### 5. How successful are AI-discovered drugs in clinical trials? A first analysis
[Jayatunga et al., Drug Discovery Today 2024](https://pubmed.ncbi.nlm.nih.gov/38692505/) (accessed 2026-12-27)

- **Read:** abstract only.
- **Main claim (source):** early signs of clinical potential.
- **Evidence (source):** Phase 1 success 80-90%, above historical averages; Phase 2 about 40%, comparable to average, on a limited sample.
- **Limits:** authors' cohort is AI-native biotechs; see read 1 for the re-audit.
- **Business implication (my take):** this is the source of the number in pitch decks. Phase 1 mostly tests safety, not whether the drug works.
- **What I would write:** the "then vs now" table for P3.

## Catalogue

### Reviews, books, courses
- [Deep learning in drug discovery: an integrative review](https://github.com/imteekay/machine-learning-research/blob/master/papers/deep-learning-in-drug-discovery-an-integrative-review-and-future-challenges/paper.pdf): broad map of tasks and methods; [local PDF](../../../papers/deep-learning-in-drug-discovery-an-integrative-review-and-future-challenges/paper.pdf). (title only)
- [A review of transformers in drug discovery and beyond](https://www.sciencedirect.com/science/article/pii/S2095177924001783): architecture-centred survey. (title only)
- [Deep Generative Models for Drug Design and Response](https://arxiv.org/pdf/2109.06469): 2021 review with a primer on molecular representations. (abstract only)
- [Deep Learning for Molecules & Materials](https://dmol.pub): free online book, best on-ramp for an ML engineer. (contents page only)
- [Learn Computer-Aided Drug Design from First Principles](https://learn-cadd.vercel.app): interactive course from docking to DMPK. (front page only)
- [Intro to ML in Drug Discovery](https://www.youtube.com/watch?v=j-oLfEm7xD8): introductory lecture. (title only)
- [Introduction to AI in Drug Discovery](https://www.youtube.com/watch?v=7NgPGh0E0XE): introductory talk. (title only)
- [Accelerating drug discovery with AI](https://www.youtube.com/watch?v=-hl0jpwWbV4): overview talk. (title only)
- [The biggest AI breakthrough in medicine & drug discovery](https://www.youtube.com/watch?v=s3rNDndvav0): popular framing, useful to test against evidence. (title only)

### Generative chemistry and molecular design
- [Machine learning-aided generative molecular design](https://www.nature.com/articles/s42256-024-00843-5): review of generative design workflows. (title only)
- [Generative models for molecular discovery: recent advances and challenges](https://wires.onlinelibrary.wiley.com/doi/epdf/10.1002/wcms.1608): survey of methods and open problems; [local PDF](../../../papers/generative-models-for-molecular-discovery/paper.pdf). (title only)
- [Generative Models of Molecular Structures](https://www.youtube.com/watch?v=15bHUOjp6IU&list=PLoVkjhDgBOt3NyXcTGg_fi-H8qBzNnKgk&index=15): lecture. (title only)
- [Generative Models for Real-World Drug Discovery](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-223.pdf): Berkeley thesis on making generative models usable in practice. (title only)
- [Learning to Plan Chemical Syntheses](https://www.semanticscholar.org/reader/ef8ab2a0be51a0cd04c2c0f01adfae956a2a84af): synthesis planning, the step between a designed and a made molecule. (title only)

### Property prediction and evaluation
- [Transfer learning with graph neural networks, multi-fidelity setting](https://www.nature.com/articles/s41467-024-45566-8): using cheap screening data to improve expensive-property prediction. (title only)
- [Discovering New Molecules Using Graph Neural Networks](https://www.youtube.com/watch?v=fzSL7MWfXtQ): GNN screening talk. (title only)
- [Leveraging Molecular ML + Property Prediction in Drug Design](https://www.youtube.com/watch?v=wisrT2_EYrA): applied property prediction. (title only)
- [Polaris: assessing ML for real-world drug discovery](https://www.youtube.com/watch?v=Tsz_T1WyufI): industry-led benchmarking effort. (title only)
- [MAMMAL: multi-modal architecture for biomedical discovery](https://www.nature.com/articles/s44386-026-00047-4): foundation model across proteins, molecules and omics. (title only)

### Screening, phenotypes and antibiotics
- [A Deep Learning Approach to Antibiotic Discovery](http://rivaslab.org/teaching/MCB128_AIMB/downloads/Stokes20.pdf): halicin. 8 antibacterial hits among 23 tested predictions from more than 107 million molecules, mouse efficacy, no human data. (abstract only)
- [Automated analysis of vascularization images](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7904235): image-based readout for cancer drug screening. (title only)

### AlphaFold 3 and structure-based design
- [Towards Rational Drug Design with AlphaFold 3](https://www.youtube.com/watch?v=AE35XCN5NuU): talk. (title only)
- [AlphaFold3: what's next in computational drug discovery? Part 1](https://medium.com/@leowossnig/alphafold3-whats-next-in-computational-drug-discovery-2da534c0845e): practitioner commentary. (title only)
- [Using AI models to power drug design (Isomorphic Labs)](https://www.isomorphiclabs.com/articles/using-bespoke-ai-models-to-power-drug-design): company interview, 2024. Describes workflow, gives no outcome numbers.
- [Behind the scenes at Isomorphic Labs](https://vimeo.com/1127619333/2a63980585): company video. (title only)

### Industry, companies and business
- [How AI and accelerated computing are transforming drug discovery](https://www.ft.com/partnercontent/nvidia/how-ai-and-accelerated-computing-are-transforming-drug-discovery.html): paid partner content by Nvidia on FT, read it as vendor marketing. (title only)
- [Why AI Labs Could Become Drug Companies](https://www.youtube.com/watch?v=MlasZDbo5YQ): business-model thesis. (title only)
- [Can AI agents discover the next drugs? Nicole Fitzgerald](https://www.youtube.com/watch?v=FlN6x-zdGE8): agentic discovery. (title only)
- [The State of AI in Drug Discovery 2025](https://webinars.liebertpub.com/e/the-state-of-ai-in-drug-discovery-2025/portal/stage): webinar, likely behind registration. (title only)
- [AI-Driven Drug Discovery Using Digital Biology](https://www.youtube.com/watch?v=27JMkAleyNw): talk. (title only)
- [Digital Biology with insitro's Daphne Koller](https://www.youtube.com/watch?v=79qJLY-30ao): founder view. (title only)
- [AI-First: Daphne Koller's plan to revolutionize drug discovery](https://www.youtube.com/watch?v=ukEaOOn9ZaE): founder view. (title only)
- [Daphne Koller: Biomedicine and Machine Learning](https://www.youtube.com/watch?v=xlMTWfkQqbY&ab_channel=LexFridman): long founder interview. (title only)
- [Starkly Speaking](https://portal.valencelabs.com/starklyspeaking): paper discussion series on ML for drug discovery. (title only)

## Gaps and web sources

**What the README list does not cover:** clinical trial outcomes, regulation, repurposing, approvals, deal economics, and failures. It is mostly methods.

Related local notes: [LLMs for drug discovery](../../virtual-cell-research/02-paper-notes/survey-llms-drug-discovery.md), [Drug Discovery Has No Magic Wands](../../virtual-cell-research/02-paper-notes/drug-discovery-no-magic-wands.md) (CEO opinion essay), [DrugReflector active learning](../../virtual-cell-research/02-paper-notes/active-learning-drugreflector.md).

Web sources added (those linked above, plus these), all accessed 2026-12-27:

| Source | Type | What it adds |
|---|---|---|
| [Oliver Wyman, 2026-10-28](https://www.oliverwyman.com/our-expertise/perspectives/health/2026/oct/biopharma-ai-drug-development-challenges.html) | secondary, consultancy | As of June 2026: Phase 1 74% vs 52%, Phase 2 45% vs 29% (BIO 2011-2020), AI-native firms as proxy. Disagrees with the Tancev audit on Phase 2 |
| [Cross-sectional analysis of 129 AI-enabled assets](https://sciencedirect.com/science/article/abs/pii/S0305737226001374) | primary, **not opened** (403) | Cited by Tancev: Phase 1 77.8%, Phase 2 19.5% |
| [Wellcome/BCG, 2023](https://wellcome.org/reports/unlocking-potential-ai-drug-discovery) | secondary, landing page read | **Modelled** 25-50% time and cost savings up to preclinical stage (stage scope from search summary); not measured |
| [Takeda on zasocitinib](https://www.takeda.com/newsroom/newsreleases/2026/fda-priority-review-zasocitinib-psoriasis/) | primary, company | Priority Review, decision expected Q1 2027, not approved. The release does not mention AI. It is often called "AI-designed"; Tancev describes free-energy calculations |
| [Global Times on Mprosevir, 2026-09-03](https://www.globaltimes.cn/page/202609/1369691.shtml) | secondary, state media | China conditional approval, "AI-assisted" (AI used in virtual screening with a DNA-encoded library); 3.5 years from candidate discovery to end of trials. No NMPA or peer-reviewed source opened |
| [FDA draft guidance on AI for regulatory decisions, 2025-01](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/considerations-use-artificial-intelligence-support-regulatory-decision-making-drug-and-biological) | primary, regulator | Risk-based credibility framework; the page opened still shows draft |
| [FDA-EMA good AI practice principles](https://www.ema.europa.eu/en/documents/other/guiding-principles-good-ai-practice-drug-development_en.pdf) | primary, **PDF not readable** | Ten principles, January 2026 (from search results) |

See also [medical breakthroughs 2024-2026](./medical-breakthroughs.md): the 2026 round-up says almost every drug in it was developed before the recent AI advances (context for P3 and P6).

**Still missing:** primary sources on programs that failed or were dropped (Recursion REC-994, BenevolentAI BEN-2293, Exscientia DSP-1181 appeared only in search summaries; verify before use), deal values versus milestones actually paid, and cost per approval.

## Claims worth testing

**Proposed P6 title:** "Did AI get a life-saving drug to patients faster? One real repurposing case, and no proven discovery case yet." The original premise, "How AI reduced time-to-market for a life-saving drug", holds only in a weak form (baricitinib: a faster hypothesis) and should not be stated as fact.

1. **AI's clearest time saving so far is in choosing what to test, not in testing it.** Wrong if: a matched comparison shows AI-designed molecules moving from first-in-human to approval significantly faster.
2. **The Phase 1 advantage is mostly project selection (safer, validated targets).** Wrong if: a cohort matched on target precedent, modality and area still shows a significant Phase 1 gap.
3. **AI has not improved Phase 2 efficacy success.** Wrong if: a pre-registered count, with all stops included, shows AI-derived molecules beating matched controls with enough programs to exclude chance.
4. **No target-and-molecule-from-AI drug will be approved before 2030.** Wrong if: regulators approve one earlier. Rentosertib is the one to watch.

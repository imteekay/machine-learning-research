# Editorial plan

An evergreen book, released as a paid newsletter, one issue at a time. Facts in this plan come from the [resource notes](../01-resources/); each note says how much of each source was read. State of evidence as of 2026-12-27.

## 1. Reader and value

**Reader**: a software or ML engineer, or a founder, moving into bio or health.

| The reader's problem | What the newsletter gives |
| --- | --- |
| "I can't tell real results from announcements." | An evidence grade on every claim: benchmark, retrospective, prospective, randomized, company-reported |
| "I don't know where software creates value here." | Maps of who pays, what is regulated, and where the bottleneck is |
| "I don't have 40 hours to read papers." | Curation: the few sources that matter, and what they do not show |
| "What should I build or learn next?" | An original take that ends in a decision rule |

Two issue types, following the value split the project is built on:

- **Researched curation**: saves the reader time on one topic.
- **Original thinking**: a position of yours that someone could disagree with.

**Recurring angle (proposed):** *follow the evidence ladder and the money*. For every success story, ask how far up the ladder it got (benchmark → retrospective → prospective → randomized outcome) and who pays for it. Much health AI coverage stops at the first rung.

## 2. Book outline

| Part | Question | Posts |
| --- | --- | --- |
| I. The landscape | How do biology, medicine and AI fit together, and what is the current state? | P1, P2, P8 |
| II. Where AI works, and how well | What has evidence behind it? | P5, P7, P3, P6, P4 |
| III. Where it fails | What breaks, and why? | P9 |
| IV. Building a business | Regulation, reimbursement, data, time-to-market | new: B1, B2 |

## 3. Post cards

### P1. Life Science, Medicine, AI: A Deep Overview

- **Type**: curation. **Reader question**: what are the fields, and where do I fit?
- **Angle**: one map across scales (molecule, cell, tissue, patient, health system) with the data, the customer and the maturity at each scale.
- **Claim to verify**: maturity and money differ sharply by scale; being strong at one says little about another. *Wrong if* the same kind of company and evidence succeeds across scales.
- **Sources**: [overview](../01-resources/ai-in-healthcare-overview.md), [biology foundations](../01-resources/biology-foundations-and-virtual-cell.md), [unified theory note](../../../a-unified-theory-of-ai-in-biomedicine.md).
- **Gap**: market size per scale.

### P2. Deep Medicine x AI: What and Why?

- **Type**: original. **Reader question**: what is AI in medicine actually for?
- **Angle**: separate three goals that get mixed: cheaper work, better detection, better patient outcomes.
- **Claim to verify**: LLM decision support and similar tools improve process measures more readily than hard outcomes. A Kenya cluster trial (9,691 patients) found it safe but with no significant drop in treatment failure. *Wrong if* adequately powered trials show significant outcome gains.
- **Sources**: [clinical LLMs](../01-resources/clinical-llms-and-ehr.md), [overview](../01-resources/ai-in-healthcare-overview.md).
- **Gap**: "Deep Medicine" is also Eric Topol's book title. It has not been read; read it before using the name.

### P3. How generative AI is revolutionizing drug discovery

- **Type**: curation. **Reader question**: what has AI changed in the pipeline, and what has it not?
- **Angle**: walk the pipeline stage by stage. "Revolutionizing" is stronger than the evidence: retitle to *What generative AI has changed in drug discovery, and what it has not*.
- **Claim to verify**: the clearest gain is in choosing and designing what to test, not in passing clinical trials. A December 2026 audit of 107 molecules finds a Phase 1 edge that is not significant after correction, and no Phase 2 edge. A consultancy analysis disagrees on Phase 2: show both.
- **Sources**: [drug discovery](../01-resources/drug-discovery-and-development.md), [proteins](../01-resources/proteins-and-molecular-design.md). Lead examples: rentosertib (Phase 3), lirafugratinib (approved, computational design, no AI mentioned in the discovery paper).
- **Gap**: failed programs from primary sources.

### P4. Personalized medicine powered by AI

- **Type**: original. **Reader question**: is individualized treatment an ML problem yet?
- **Angle**: *The best-proven personalization needs no AI.* PREPARE, a genotype lookup, cut adverse drug reactions (21.0% vs 27.7%). Baby KJ's treatment is a single-patient gene editing case, not an AI result.
- **Claim to verify**: no ML-guided individualization has beaten that on patient outcomes. *Wrong if* a randomized trial shows a larger effect in comparable patients.
- **Sources**: [genomics](../01-resources/genomics-and-precision-medicine.md), [cancer](../01-resources/cancer.md).
- **Gap**: payer coverage, non-European and Brazilian data, a search for ML-guided treatment trials.

### P5. Computer vision in radiology

- **Type**: curation. **Reader question**: what works on real patients?
- **Angle**: radiology has most of the authorized devices (1,295 of 1,709 in our count of FDA's table), so ask which have outcome evidence and who pays.
- **Claim to verify**: proven value today is detection and workload, not fewer deaths. MASAI (105,934 women): interval cancers non-inferior, not superior; sensitivity 80.5% vs 73.8%. *Wrong if* a randomized trial shows lower mortality or superior advanced-cancer reduction.
- **Sources**: [imaging](../01-resources/medical-imaging-and-pathology.md).
- **Gap**: reimbursement codes, external-validation failures.

### P6. AI and time-to-market for a life-saving drug

- **The original premise holds only in a weak form.** No approved drug was found with both an AI-discovered target and molecule (a search result, not proof of absence).
- **Proposed title**: *Did AI get a life-saving drug to patients faster? One real repurposing case, and no proven discovery case yet.*
- **Type**: original. **Reader question**: should I believe time-saving claims?
- **Story**: baricitinib for COVID-19, an AI-assisted hypothesis in about 48 hours, later trials. COV-BARRIER missed its primary endpoint and still showed lower mortality. Then rentosertib's company-reported timelines, without a matched control.
- **Claim to verify**: AI's measured time saving is in hypothesis and candidate selection, not in trials. *Wrong if* matched AI-designed molecules reach approval significantly faster.
- **Sources**: [drug discovery](../01-resources/drug-discovery-and-development.md).
- **Gap**: primary source for the May 2022 approval date; Lilly release was not readable.

### P7. Success stories: early detection, rare disease, surgery

- **Type**: curation. Consider **three issues**, since the evidence differs.
- **Angle**: rank each story by evidence rung.
  - Detection: MASAI (randomized); PRAIM (observational, vendor-funded); colonoscopy adenoma detection up across 38 trials, with one observational study suggesting deskilling.
  - Counter-case: NHS-Galleri missed its primary stage III/IV endpoint (a blood test trial, useful as a lesson on endpoints).
  - Rare disease: DeepRare beats Exomiser on 168 cases; no patient outcomes.
  - Surgery: navigation trial gave faster recognition and no better outcomes.
- **Claim to verify**: few "success stories" reach patient outcomes. *Wrong if* most of the cited cases have randomized outcome gains.
- **Sources**: [imaging](../01-resources/medical-imaging-and-pathology.md), [cancer](../01-resources/cancer.md), [genomics](../01-resources/genomics-and-precision-medicine.md).

### P8. State of AI in Healthcare

- **Type**: curation, refreshed yearly. **Reader question**: who is adopting what, and who is paying?
- **Angle**: adoption is ahead of outcome evidence, and incumbents take much of the new spend. ONC: 81% of US hospitals used AI in 2025. Menlo (investor estimate): $3.7B spend in 2026; Microsoft and Epic took 68% of new scribe dollars.
- **Claim to verify**: for many builders the real competitor is the EHR vendor. *Wrong if* third-party share holds or grows.
- **Sources**: [overview](../01-resources/ai-in-healthcare-overview.md), [business](../01-resources/business-regulation-and-failures.md).
- **Gap**: non-US and Brazilian adoption.

### P9. Failures of AI in Healthcare

- **Type**: original. **Reader question**: how will my product fail?
- **Angle**: a failure taxonomy (wrong label, wrong validation, alarm load, no buyer) with one case each: cost-as-need algorithm, Epic sepsis (both versions), COVID imaging models, Babylon, Watson Health.
- **Claim to verify**: most documented failures come from target, data and business choices, not model architecture. *Wrong if* coding 20+ failures finds model capacity is the main cause in a large share.
- **Sources**: [business and failures](../01-resources/business-regulation-and-failures.md), [clinical LLMs](../01-resources/clinical-llms-and-ehr.md).
- **Gap**: several cases rest on secondary press; Watson for Oncology's unsafe advice is unverified.

### New: B1. Authorized is not paid

- **Type**: original. FDA authorization, CMS payment, EU AI Act dates and ANVISA rules in one builder's checklist.
- **Claim to verify**: only a small share of authorized AI devices are separately paid. *Wrong if* matching the FDA list to CMS codes shows a large share. This is a piece of original analysis a paying reader could not easily get elsewhere.

### New: B2. How money is made in AI bio and health

- **Type**: curation. Software licensing, partnerships with milestones, own pipeline, payment codes, provider budgets.
- **Sources**: [business](../01-resources/business-regulation-and-failures.md).

## 4. Suggested publishing order

| # | Issue | Why here |
| --- | --- | --- |
| 1 | P6 (reframed) | Sharp, original, shows the method: test the premise |
| 2 | P5 | Strongest evidence base so far |
| 3 | P9 | High value to builders, material is ready |
| 4 | P3 | Builds on the P6 research |
| 5 | B1 | Original analysis; needs the code-matching work first |
| 6 | P8 | Needs non-US data |
| 7–8 | P7, P4 | Need the gaps above closed |
| 9–10 | P1, P2 | Write the overview after the parts, so it summarizes what you learned |

## 5. Before publishing any issue

1. Open the full source for every number used; many were read as abstracts or page summaries.
2. Label company-reported figures.
3. Re-check anything time-sensitive (trial status, approvals, regulation, funding).
4. State the strongest counter-argument.

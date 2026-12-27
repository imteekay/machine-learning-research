# Genomics and precision medicine

## Why this domain matters to a builder

Feeds **P4** (personalized medicine) and the rare disease diagnosis part of **P7**; also **P1**, **P8**, **P9**. **(my take)** It is where the gap between model capability and a paid, reimbursed product is easiest to see: variant models improve quickly, while the money sits in tests, evidence and payers.

## Key reads

### 1. An agentic system for rare disease diagnosis with traceable reasoning (DeepRare)
[Nature, 2026](https://doi.org/10.1038/s41586-025-10097-9) (P7, P4). **Read:** partial (abstract, introduction and results overview, discussion excerpt, limitations; via Europe PMC PMC12999473).
- **Main claim (source):** an LLM multi-agent system with more than 40 tools ranks rare disease diagnoses better than prior methods.
- **Evidence (source):** phenotype-only tasks: average Recall@1 of 57.18%, 23.79 points above the next best method. With exome data, 69.1% vs 55.9% for Exomiser on 168 cases. Experts agreed with 95.4% of reasoning chains (checked across 180 cases).
- **Limits:** **(source)** it targets patients already suspected of a rare disease; screening to raise suspicion is future work. **(my take)** Retrospective cases, not a prospective test of time to diagnosis or outcomes.
- **Counter-evidence (source):** a [benchmark on 5,213 published case reports](https://doi.org/10.1038/s41431-026-02054-5) (EJHG 2026, abstract and part of discussion read) found the best plain LLM ranked the right diagnosis first in 23.6% of cases, Exomiser (phenotype-only) in 35.5%. It did not test DeepRare.
- **Business implication (my take):** the value is in the tools and knowledge around the model, not the model alone. A product has to beat Exomiser, which is open source, on the buyer's own cases.
- **What I would write:** "The LLM is not the diagnostician": plain LLMs lose to a classic tool; tool-using agents reportedly win; neither has shown patient outcomes.

### 2. Patient-specific in vivo gene editing to treat a rare genetic disease (baby KJ)
[NEJM, 2025](https://doi.org/10.1056/NEJMoa2504747) (P4). **Read:** abstract; plus a [commentary](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12572943/) (partial).
- **Main claim (source):** a customized base-editing therapy was designed, approved and given to one infant with severe CPS1 deficiency, a disease with an estimated 50% mortality in early infancy.
- **Evidence (source):** two infusions at about 7 and 8 months. In the 7 weeks after the first, more dietary protein tolerated and the nitrogen-scavenger dose halved; no serious adverse events.
- **Limits (source):** one patient, short follow-up; the authors say longer follow-up is needed. **(my take)** This is not an AI result. Do not present it as one.
- **Business implication:** **(source)** the commentary argues scaling needs patient identification (including newborn sequencing), reusable design platforms and infrastructure. **(my take)** The business is the platform and the evidence pipeline, not the single drug.
- **What I would write:** "N-of-1 is real; N-of-1,000 is the engineering problem", with the FDA draft pathway (see Gaps).

### 3. A 12-gene pharmacogenetic panel to prevent adverse drug reactions (PREPARE)
[Lancet, 2023](https://doi.org/10.1016/s0140-6736(22)01841-4) (P4). **Read:** abstract.
- **Main claim (source):** genotype-guided prescribing reduces clinically relevant adverse drug reactions.
- **Evidence (source):** 6,944 patients in seven European countries, cluster-randomised crossover. Among those with an actionable result: 21.0% vs 27.7% (OR 0.70, 95% CI 0.54-0.91).
- **Limits (source):** open-label; 97.7% self-reported European, Mediterranean or Middle Eastern ethnicity; loss to follow-up 11.0% (study) vs 7.9% (control).
- **Business implication (my take):** the strongest "personalized medicine works" evidence found here needs no AI: genotype plus a guideline lookup. The hard part is workflow and payment.
- **What I would write:** open P4 with this, then ask what AI adds on top of a lookup table.

### 4. Genomic language models: opportunities and challenges
[Benegas et al., arXiv 2407.11435](https://arxiv.org/pdf/2407.11435) (P1, P4). **Read:** partial (abstract, applications, start of development section).
- **Main claim (source):** DNA language models are promising for functional constraint, sequence design and transfer learning, but large genomes make them hard to train and evaluate.
- **Evidence (source):** review. It cites two studies in which several gLMs generally did not beat non-gLM baselines on human genome tasks (frozen embeddings), and notes only 3.3% of bases in the human reference were found significantly constrained.
- **Limits:** **(source)** those comparisons did not test full fine-tuning. **(my take)** 2024 review; newer models are not covered.
- **Business implication (my take):** "we trained a bigger DNA model" is not a moat; labelled data and a validated task are.
- **What I would write:** why the protein language model playbook transfers poorly to DNA (pairs with [Carroll's essay](https://andrewcarroll.github.io/2026/05/26/genome-foundation-models.html)).

### 5. AlphaGenome
[Avsec et al., preprint PDF](https://storage.googleapis.com/deepmind-media/papers/alphagenome.pdf) (P4, P1). **Read:** partial (abstract, introduction, discussion). Local note: [alphagenome](../../virtual-cell-research/02-paper-notes/alphagenome.md). Company self-reported.
- **Main claim (source):** one model predicts regulatory tracks and variant effects from 1 Mb of DNA.
- **Evidence (source):** matches or exceeds the strongest available external models on 24 of 26 variant-effect evaluations (preprint).
- **Limits (source):** distal elements beyond 100 kb, tissue specificity, human and mouse only, not benchmarked on personal genome prediction, limited for complex traits. The [announcement](https://deepmind.google/discover/blog/alphagenome-ai-for-better-understanding-the-genome) says API access is for non-commercial research and predictions are not validated for clinical use.
- **Business implication (my take):** you cannot build a commercial product on that API as announced; check current terms.
- **What I would write:** "Predicting what a variant does to a molecule is not predicting what it does to a person", with the [Sasse per-individual failure](../../virtual-cell-research/02-paper-notes/sasse-2023-enformer-per-individual.md) (an Enformer result, mean per-gene R = 0.01).

## Catalogue

### Orientation and courses (genomics and genetics)

- [Machine Learning for Genomics](https://www.youtube.com/playlist?list=PLypiXJdtIca6dEYlNoZJwBaz__CdsaoKJ) — MIT 6.047/6.878 (2020): the classic computational genomics syllabus. (title only)
- [MIT Deep Learning in Life Sciences](https://www.youtube.com/playlist?list=PLypiXJdtIca5sxV7aE3-PS9fYX3vUdIOX) — MIT deep learning in life sciences (2021): lectures linking model families to genomic tasks; predates most genomic foundation models. (title only)
- [[Course] Introduction to Genomic Data Science](https://www.edx.org/learn/bioinformatics/the-university-of-california-san-diego-introduction-to-genomic-data-science) — UC San Diego intro course on finding signals in DNA; entry point for engineers. (title only)
- [Introduction to Genomic Technologies](https://www.coursera.org/learn/introduction-genomics) — Johns Hopkins short course on the measurement technologies (sequencing and friends) behind genomic data. (title only)
- [Classical papers in molecular genetics](https://www.coursera.org/learn/papers-molecular-genetics) — University of Geneva course reading the founding molecular genetics papers. (title only)
- [Genetics: The Fundamentals](https://www.edx.org/learn/genetics/massachusetts-institute-of-technology-genetics-the-fundamentals) — MIT genetics fundamentals (listed twice in the README); URL returned 404 on 2026-12-27. (title only)
- [[Course] Genetics: Analysis and Applications](https://www.edx.org/learn/genetics/massachusetts-institute-of-technology-genetics-analysis-and-applications) — MIT genetics analysis course; URL returned 404 on 2026-12-27. (title only)
- [[Course] Genomic Medicine Gets Personal](https://www.edx.org/learn/bioinformatics/georgetown-university-genomic-medicine-gets-personal) — Georgetown course on genetic testing, its ethics and counselling; good patient-side vocabulary for P4. (title only)
- [[Course] Essentials of Genomics and Biomedical Informatics](https://www.edx.org/learn/biomedical-sciences/israelx-essentials-of-genomics-and-biomedical-informatics) — Course for clinicians on genomics and biomedical informatics; shows what clinical buyers are taught. (title only)
- [Genomics Papers](https://github.com/jtleek/genomicspapers) — Jeff Leek group's curated genomics paper list; a shortcut to the statistical genomics canon. (README intro)
- [Aplicações de Deep Learning a Genética](https://www.youtube.com/watch?v=GiL6RnXLjvI) — Portuguese video on where deep learning applies in genetics; a possible on-ramp for PT-speaking readers. (title only)
- [Cell Biology: Transport and Signaling](https://www.edx.org/learn/cellular-biology/massachusetts-institute-of-technology-cell-biology-transport-and-signaling) — MIT course on transport and signaling; the URL returned 404 on 2026-12-27. (title only)

### Deep learning for genomics: reviews

- [Genomic Language Models: Opportunities and Challenges](https://arxiv.org/pdf/2407.11435) — Berkeley review of genomic language models: what they do well (constraint, design, transfer) and where they do not beat baselines. Key read above (partial).
- [An Overview of Deep Generative Models in Functional and Evolutionary Genomics](https://www.annualreviews.org/content/journals/10.1146/annurev-biodatasci-020722-115651) — Review of VAEs/GANs in functional and evolutionary genomics; background for generative design. (abstract)
- [Transformer Architecture and Attention Mechanisms in Genome Data Analysis: A Comprehensive Review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10376273) — 2023 survey of transformers in genome analysis (2019-2023 studies); a map of tasks, pre-dates Evo 2 and AlphaGenome. (abstract and conclusion)
- [Deep Learning for Genomics: From Early Neural Nets to Modern Large Language Models](https://www.mdpi.com/1422-0067/24/21/15858) — Long 2023 review from early nets to LLMs, with practical advice on matching architecture to genomic task. (abstract)
- [A review of multimodal deep learning methods for genomic-enabled prediction in plant breeding](https://academic.oup.com/genetics/article/228/4/iyae161/7876340) — Multimodal genomic prediction in plant breeding: a reminder that agriculture is a genomic ML market outside health. (abstract and conclusion)
- [[Article] Genome Foundation Models](https://andrewcarroll.github.io/2026/05/26/genome-foundation-models.html) — Practitioner essay: genomic foundation models beat specialists only conditionally; most useful today to developers, less as off-the-shelf tools. Read in full.
- [Data and resource needs for machine learning in genomics](https://www.youtube.com/watch?v=kjQ-8LFkeaA&ab_channel=NationalHumanGenomeResearchInstitute) — NHGRI session (2021) on data and resource gaps for genomic ML; useful for the 'data is the bottleneck' argument. (title only)

### Sequence models and regulatory design

- [AlphaGenome: advancing regulatory variant effect prediction with a unified DNA sequence model](https://storage.googleapis.com/deepmind-media/papers/alphagenome.pdf) — DeepMind's AlphaGenome paper: 1 Mb of DNA in, regulatory tracks and variant effects out. Key read above (partial).
- [AlphaGenome: AI for better understanding the genome](https://deepmind.google/discover/blog/alphagenome-ai-for-better-understanding-the-genome) — DeepMind announcement: states the non-commercial API terms and the limits (not validated for clinical use or personal genomes). Read.
- [[Paper] Sequence modeling and design from molecular to genome scale with Evo](http://rivaslab.org/teaching/MCB128_AIMB/downloads/Nguyen24.pdf) — Evo: genome-scale sequence modelling and design from prokaryotic data. (title only)
- [[Paper] DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome](http://rivaslab.org/teaching/MCB128_AIMB/downloads/Ji21.pdf) — DNABERT: the early BERT-for-DNA paper that started the k-mer tokenization line. (title only)
- [[Paper] Designing synthetic regulatory elements using the generative AI framework  DNA-Diffusion](https://www.nature.com/articles/s41588-025-02441-6.epdf?sharing_token=53y8IvPhYfq0ZTmy0QJpRdRgN0jAjWel9jnR3ZoTv0P5wDQIGfy7FJrfwjPqNvr1zRvkWoH8vACly1kiOQ9iZynAyRBgild2HtTvGc5yF6sg51GMBao_B0YWTpr4-wmY29Js7lrQFTV1H6w95z3FF0VJ6zeRJjbMz4C2MoC9xUU%3D) — DNA-Diffusion: generates 200 bp cell-type-specific regulatory elements, tested with a 5,850-element STARR-seq library; relevant to gene therapy design. (abstract, Nature Genetics 2026 record)
- [[Paper] gReLU: a comprehensive framework for DNA sequence modeling and design](https://www.nature.com/articles/s41592-025-02868-z) — gReLU: open framework for training, interpreting and designing with DNA sequence models; tooling a builder can use now. (abstract)
- [Large language models for genomics](https://github.com/raphaelmourad/LLM-for-genomics-training) — Hands-on tutorial: pretrain and fine-tune a small DNA language model on a sample of the human genome. (README)
- [[Notebook] Deep Learning in Genomics Primer](https://colab.research.google.com/drive/17E4h5aAOioh5DiTo7MZg4hpL6Z_0FyWr) — Colab primer for a first genomics deep learning model (sign-in wall). (title only)

### Variant calling, editing and precision health

- [[Paper] DeepSomatic: Accurate somatic small variant discovery for multiple sequencing technologies](https://www.biorxiv.org/content/10.1101/2024.08.16.608331v1.full.pdf) ([code](https://github.com/google/deepsomatic)) — DeepSomatic: deep-learning somatic variant caller for short and long reads; published version in Nature Biotechnology (2026), which reports it beats existing callers. (abstract of published version; the bioRxiv PDF itself not opened) Code: see same line.
- [Jennifer Doudna: The Exciting Future of Genome Editing](https://www.youtube.com/watch?v=D4FOtJoqoKM) — Doudna interview on genome editing on Eric Topol's channel; context for the editing side of precision medicine. (title only)
- [Defining precision health: a scoping review protocol](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7888329/pdf/bmjopen-2020-044663.pdf) — Scoping review protocol that separates 'precision health' from 'precision medicine'; no results, only the definition problem. (abstract)

Related local notes: [Evo 2](../../virtual-cell-research/02-paper-notes/evo2.md), [Evo 2 blind spots](../../virtual-cell-research/02-paper-notes/evo2-variant-effect-blind-spots.md), [Borzoi](../../virtual-cell-research/02-paper-notes/borzoi.md), [genomic LM benchmarking](../../virtual-cell-research/02-paper-notes/genomic-language-benchmarking-livingmodels.md), [paralog pathogenicity (COL4)](../../virtual-cell-research/02-paper-notes/population-scale-pathogenic-variants.md), [SRSF3 de novo variants](../../virtual-cell-research/02-paper-notes/splicing-factor-denovo-variants.md), [ABI2 hotspot](../../virtual-cell-research/02-paper-notes/abi2-tyr491cys-denovo.md), [variant effects foundations](../../virtual-cell-research/01-foundations/human-genetics-and-variant-effects.md), [deep learning in genomics primer](../../../papers/a-primer-on-deep-learning-in-genomics/paper.pdf).

## Gaps and web sources

The README is strong on sequence modelling and courses. It has almost nothing on clinical utility, rare disease diagnosis, pharmacogenomics, polygenic scores, personalized therapies, regulation, payment or companies. All sources below accessed 2026-12-27.

**Rare disease diagnosis (P7)**
- [100,000 Genomes pilot, NEJM 2021](https://doi.org/10.1056/NEJMoa2035790). Primary, abstract. 4,660 participants from 2,183 families; diagnosis in 25% of probands (35% for likely monogenic disorders, 11% for likely complex); 14% of diagnoses needed research plus automated approaches.
- [popEVE, Nature Genetics 2025](https://doi.org/10.1038/s41588-025-02400-1). Primary, abstract and part of discussion (PMC12695638). Calibrated missense scores across the proteome; 123 novel candidate genes in a developmental disorder cohort; can prioritize from the child's exome alone. Candidates, not confirmed diagnoses.
- [AI-MARRVEL, NEJM AI 2024](https://doi.org/10.1056/aioa2300009). Primary, abstract. Random-forest classifier; reports doubling solved cases against benchmarked methods in three cohorts.

**Personalized therapies and risk (P4)**
- [FDA plausible mechanism framework announcement, 2026-02-23](https://www.fda.gov/news-events/press-announcements/fda-launches-framework-accelerating-development-individualized-therapies-ultra-rare-diseases). Primary (regulator). Draft guidance for individualized therapies. I did not verify whether it has been finalized since.
- [Martin et al., Nature Genetics 2019](https://doi.org/10.1038/s41588-019-0379-x). Primary, abstract. Polygenic risk scores were several times more accurate in people of European ancestry. Old figure; check for newer work before quoting as current.
- Individualized neoantigen mRNA therapy in melanoma (intismeran plus pembrolizumab, phase 3, Merck and Moderna): [Healio, 2026-10-23](https://www.healio.com/news/hematology-oncology/20261023/personalized-mrna-vaccine-reduced-melanoma-recurrence-risk-42-after-surgery). Secondary; company-sponsored trial. 1,137 patients; recurrence-free survival HR 0.58 (95% CI 0.45-0.75); overall survival immature. Trial paper not read.

**Business (P4, P8)**
- [GeneDx Q3 2026 results, SEC exhibit](https://www.sec.gov/Archives/edgar/data/0001818331/000162828026072172/exhibit991-q32026pressrele.htm). Primary, company-reported. Exome and genome results up 25% year over year, their revenue up 12% (32,134 results, $110.4M). Total revenue $123.1M, GAAP net loss $12.3M; full-year growth targets lowered. **(my take)** Volume growing faster than revenue suggests lower revenue per test; the release as read gives no cause.
- Tempus Q3 2026: a search summary reports revenue of $411.5M (diagnostics $303.5M, data and applications about $108M) and a GAAP net loss of about $15M ([search hit](https://last10k.com/sec-filings/tem/0001193125-26-442619.htm), not opened; the Business Wire release returned 403). Secondary and **unverified**; check the filing before use.
- [23andMe sale, NBC News](https://www.nbcnews.com/business/business-news/anne-wojcicki-buy-back-23andme-data-305-million-rcna212927). Secondary. Chapter 11 in March 2025; assets to Wojcicki's nonprofit for $305M (announced 2025-06-13, then pending court approval); company had struggled to generate recurring revenue.
- [NHGRI sequencing cost data](https://www.genome.gov/about-genomics/fact-sheets/DNA-Sequencing-Costs-Data). Primary, but the page text gives no current figure and was last updated 2023; cost excludes interpretation. Do not quote a genome price from it without opening the data file.

Key read sources not in the README (DeepRare, the EJHG benchmark, the baby KJ paper and commentary, PREPARE) are primary publications, also accessed 2026-12-27.

**Still missing:** payer coverage and billing codes, newborn genome sequencing results, prospective trials of AI diagnosis, non-European and Brazilian data.

## Claims worth testing

1. **Plain LLMs do not beat classic phenotype tools at ranking rare disease diagnoses.** Wrong if: a general model with no external tools beats Exomiser on top-1 on a held-out, post-cutoff case set.
2. **The best-proven personalized medicine today needs no machine learning.** Wrong if: a randomized trial shows an ML-guided individualization with a larger effect on a patient outcome than PREPARE-style genotype lookup, in comparable patients.
3. **Revenue per test is falling in clinical sequencing, so volume growth overstates business growth.** Wrong if: several labs' filings over 4 or more quarters show revenue per test flat or rising while volume grows.
4. **Better variant-effect benchmarks have not yet translated into higher diagnostic yield.** Wrong if: reanalysis of unsolved cohorts with a new model adds confirmed (not candidate) diagnoses at a clearly higher rate than periodic reanalysis without it.

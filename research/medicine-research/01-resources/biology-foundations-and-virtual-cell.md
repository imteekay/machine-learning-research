# Biology foundations and the virtual cell

## Why this domain matters to a builder

Feeds **P1** (deep overview) and **P2** (deep medicine x AI), with support for **P3** (drug discovery), **P4** and **P9** (failures). **(my take)** For an engineer moving into bio, the costly mistakes come less from model choice than from not knowing how data were measured, what counts as a fair split and which trivial baseline to beat. The virtual cell is the clearest live example.

## Key reads

### 1. Opportunities and obstacles for deep learning in biology and medicine
[Ching et al., preprint](https://www.biorxiv.org/content/10.1101/142760v1.full.pdf) (2017 version of the review) (P1, P2, P9). **Read:** partial (abstract, data limitations, conclusions).
- **Main claim (source):** deep learning beat prior methods on many tasks but had not transformed the study of human disease or definitively solved these problems.
- **Evidence (source):** broad review of patient classification, fundamental biology and treatment; obstacles include scarce and noisy labels, interpretability and privacy.
- **Limits (my take):** predates transformers in biology and AlphaFold 2; use it as a baseline for what changed, not as current state.
- **Business implication (source):** clinicians and biologists will demand evidence of new mechanisms or improved patient outcomes, not benchmark gains.
- **What I would write:** a "2017 vs 2027 scorecard" for P1: which obstacles fell and which remain.

### 2. A guide to machine learning for biologists
[Greener et al., Nature Reviews Molecular Cell Biology](https://hfenglab.org/NRev21.pdf) (P1, P9). **Read:** partial (introduction, choosing classical vs deep methods, data leakage section).
- **Main claim (source):** classical ML should generally be explored first; deep learning needs large, structured data.
- **Evidence (source):** review with worked reasoning; shows how related samples across train and test (same patient, homologous proteins) inflate results.
- **Limits (my take):** pre-LLM era; no foundation model guidance.
- **Business implication (my take):** leakage is a due-diligence item: ask any bio-AI vendor how the split handles relatedness.
- **What I would write:** "Five questions that expose a bio-AI demo" (split, baseline, relatedness, metric, new data).

### 3. How to build the AI virtual cell
[EPFL summary](https://aimm.epfl.ch/blog/how-to-build-the-ai-virtual-cell) of Bunne et al. (P1, P2). **Read:** full (summary page); the paper itself is covered in the [local note](../../virtual-cell-research/02-paper-notes/ai-virtual-cell-priorities.md) ([PDF](../../virtual-cell-research/papers/how-to-build-the-virtual-cell-with-ai.pdf)).
- **Main claim (source):** multi-scale, multimodal models could simulate cells and enable in-silico experiments, if the community builds data, benchmarks and open infrastructure.
- **Evidence:** **(source)** 42-author perspective; no results.
- **Limits:** **(source, separate work)** [a 2025 Nature Methods study](../../virtual-cell-research/02-paper-notes/deep-learning-vs-linear-baselines.md) found no deep model beat simple baselines at predicting perturbation effects (local note, written from abstract-level access); a [position paper](../../virtual-cell-research/02-paper-notes/virtual-cells-need-context.md) argues coverage of biological contexts, not scale, is the bottleneck.
- **Business implication (my take):** sell a narrow, validated prediction in a measured context, not "a virtual cell".
- **What I would write:** "The virtual cell: a destination, not yet a product."

### 4. On training data for bio AI models
[Bauer LeSavage, Dimension Research, 2026-06-03](https://research.dimensioncap.com/p/on-training-data-for-bio-ai-models) (P3, P1). **Read:** partial (most of the essay; a middle section was cut off). Author writes for an investment firm's research publication.
- **Main claim (source):** in biology, data quality and context matter more than raw scale; the LLM playbook does not transfer directly.
- **Evidence (source):** argument, with the PDB behind AlphaFold as the curated exception.
- **Limits (my take):** opinion, no controlled experiment; "quality" is hard to measure before training.
- **Business implication (source):** data generators with traceable protocols, metadata and batch controls gain pricing power and may move from vendor to partner.
- **What I would write:** "Where an engineer can build a company in bio without training a model." **(my take)**

### 5. Frontier models fold proteins with recall, not reasoning
[Jonathan Ouyang, LessWrong, 2026-12-06](https://www.lesswrong.com/posts/u28kGyDTnA8kGvpjW/frontier-models-fold-proteins-with-recall-not-reasoning) (P9, P3). **Read:** full post. Individual, not peer reviewed; reports tests on Claude Mythos models (made by Anthropic, the maker of the assistant that wrote this note).
- **Main claim (source):** general frontier models' protein folding performance comes from memorization plus local-structure heuristics.
- **Evidence (source):** on post-cutoff proteins, 42% of top-ranked long-range contacts were real, vs 86% for ESMFold2 and 92% for Boltz-2; secondary structure accuracy 79% vs 94% and 97%.
- **Limits:** **(source)** the model still recognized many post-cutoff proteins. **(my take)** Small single-author study; the opposing vendor and benchmark claims it cites were not read.
- **Business implication (my take):** general models are more credible as orchestrators of specialist tools than as replacements, which the author also suggests.
- **What I would write:** how to test for recall before believing a "model X now does Y in biology" headline.

Web links in Key reads accessed 2026-12-27.

## Catalogue

### ML practice and pitfalls in biology

- [Opportunities and obstacles for deep learning in biology and medicine](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5938574/pdf/rsif20170387.pdf) — The large community review of deep learning in biology and medicine. Read via the preprint (see Key reads and below), not from this link. (title only)
- [[Paper] Opportunities and obstacles for deep learning in biology and medicine](https://www.biorxiv.org/content/10.1101/142760v1.full.pdf) — Preprint of the Ching et al. review; same work as the published link above. (partial: abstract, data limitations, conclusions)
- [Ten quick tips for machine learning in computational biology](https://biodatamining.biomedcentral.com/articles/10.1186/s13040-017-0155-3) — Ten common ML mistakes in computational biology (splits, imbalance, simplest model first, PR curve/MCC). A ready checklist. (tip headings and abstract, via Europe PMC)
- [Machine learning and complex biological data](https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1689-0) — Short editorial: ML on biological data also needs biological knowledge; flags confounders, imbalance and dimensionality. Read in full via Europe PMC.
- [A guide to machine learning for biologists](https://hfenglab.org/NRev21.pdf) — Guide to ML for biologists, strong on data leakage between related samples. Key read above (partial).
- [Next-Generation Machine Learning for Biological Networks](https://www.cell.com/action/showPdf?pii=S0092-8674%2818%2930592-0) — Cell primer on ML for biological networks, with drug discovery and synthetic biology opportunities. (abstract)
- [[Paper] Causal Inference for Computational Biology](https://summit.sfu.ca/_flysystem/fedora/2023-05/etd22427.pdf) — SFU thesis on causal inference for computational biology; background for perturbation causality. (title only)

### Virtual cell, perturbation and frontier models

- [[Article] How to Build the AI Virtual Cell](https://aimm.epfl.ch/blog/how-to-build-the-ai-virtual-cell) — EPFL summary of the AI Virtual Cell vision paper. Key read above; local note: [ai-virtual-cell-priorities](../../virtual-cell-research/02-paper-notes/ai-virtual-cell-priorities.md). Read in full.
- [[Article] Scientists Are Pursuing the Dream of a "Virtual Cell" — TIME](https://time.com/article/2026/11/20/scientists-are-pursuing-the-dream-of-a-virtual-cell) — TIME feature on the virtual cell push; the site returned HTTP 406, not read. (title only)
- [[Video] AI Virtual Cell and Spatial Proteomics](https://www.youtube.com/watch?v=Ifc1FDdDlvw) — Emma Lundberg on AI virtual cells and spatial proteomics. (title only)
- [Efficiently Exploring Combinatorial Perturbations From High Dimensional Observation](https://www.youtube.com/watch?v=8ZjqsgsPV_0) — Talk on choosing combinatorial perturbations from high-dimensional readouts (active experiment design). (title only)
- [[Article] Frontier models fold proteins with recall, not reasoning](https://www.lesswrong.com/posts/u28kGyDTnA8kGvpjW/frontier-models-fold-proteins-with-recall-not-reasoning) — Student experiment: frontier models' apparent protein folding is largely recall. Key read above (full).
- [[Video] When Do Biological Reasoning Models Use Their Inputs? — Ada Fang](https://www.youtube.com/watch?v=Ghe8qlSt6xE) — Talk on whether biological reasoning models actually use their inputs; pairs with the recall-vs-reasoning question. (title only)
- [Biomedical Transformers](https://www.youtube.com/watch?v=nz7_wg5iOlA&list=PLoROMvodv4rNiJRchCzutFw5ItR_Z27CM&index=18) — Stanford CS25 talk on biomedical transformers (Vivek Natarajan, 2023). (title only)
- [[Article] wilstc on X](https://x.com/wilstc/status/2130833458947907718) — Post on X; content needs JavaScript and was not read. (title only)
- [[Article] On Training Data for Bio AI Models](https://research.dimensioncap.com/p/on-training-data-for-bio-ai-models) — Essay: biological models need context-rich, clean data more than scale, and data generators can capture value. Key read above (partial).
- [[Course] GenAI for Biology — MIT (Berger, Alm)](https://bergerlabmit.github.io/GenAI4Bio/calendar.html) — MIT GenAI for Biology (Berger, Alm) schedule: a current syllabus covering protein LMs, DNA CNNs, VAEs, SAEs. (schedule page only)

### Bioinformatics and computational biology

- [[Course] Introduction to Bioinformatics and Computational Biology — Harvard](https://liulab-dfci.github.io/bioinfo-combio/) — Harvard STAT115 course notes on bioinformatics (Liu lab), a structured route through sequencing-era methods. (opening section only)
- [Foundations of Computational and Systems Biology](https://ocw.mit.edu/courses/7-91j-foundations-of-computational-and-systems-biology-spring-2014) — MIT 7.91J computational and systems biology: alignment, motifs, structure, networks. (title only)
- [MIT Systems Biology](https://ocw.mit.edu/courses/8-591j-systems-biology-fall-2014) — MIT 8.591J systems biology: genetic networks and synthetic biology. (title only)
- [Systems Biology and Biotechnology](https://www.coursera.org/specializations/systems-biology) — Mount Sinai systems biology specialization (omics, dynamical and network modeling). (title only)
- [[Course] MO640 - Biologia Computacional](https://www.youtube.com/playlist?list=PLf62OlGffu12Vju0L7IgKB2WJh0x3YDGV) — Unicamp MO640 computational biology lectures (Portuguese); the playlist describes 2025 final project talks. (title only)
- [Understanding life via computational bioinformatics](https://www.youtube.com/watch?v=KH_ZxNu9vj4&ab_channel=OrangeCountyACMChapter) — Talk introducing computational bioinformatics. (title only)
- [[Article] What is bioinformatics?](https://www.nataliegill.io/writing/2026-11-what-is-bioinformatics) — Essay: the core of bioinformatics is judging how data were generated and whether analyses can be trusted. (partial)
- [Data Science for Biologists](https://www.youtube.com/playlist?list=PLMrJAkhIeNNQz4BMoGSsN8cbt8pHlokhV) — Data science for biologists video series. (title only)
- [Bioinformatics Toolkit](https://github.com/evanpeikon/Bioinformatics_Toolkit) — Open collection of bioinformatics tutorials and project guides. (README intro)
- [Bioinformatics](https://seen-politician-a47.notion.site/ccd895cfaee94849bc9c405a4143b4f5?v=8ca8b89a8be54d7c800a1dfe9780abfc) — Notion bioinformatics resource board; needs JavaScript. (title only)
- [[Article] How anyone can teach themselves bioengineering](https://kakama-content-sharing.notion.site/How-anyone-can-teach-themselves-bioengineering-how-I-did-it-too-7a256c2aa5704e87bd5985cad1fed4ce) — Personal account of self-teaching bioengineering; matches the reader moving into bio. Needs JavaScript. (title only)
- [Jean Fan lab](https://jef.works) — Jean Fan lab at Johns Hopkins: methods for spatially resolved omics. (home page only)
- [Multiomics Reading Group](https://multiomics-reading-group.github.io) — Weekly reading group on ML for multi-omics; a way to track the frontier and meet people. (home page only)
- [Books on Computational Molecular Biology](https://mitpress.mit.edu/books/series/computational-molecular-biology) — MIT Press computational molecular biology series; site returned 403. (title only)

### Biology and chemistry foundations

- [The Most Important Concept in Biology](https://www.youtube.com/watch?v=diKGuE7CDsY) — Animated introduction to the central dogma; the fastest first step for an engineer. (title only)
- [[Course] MIT 7.01SC Fundamentals of Biology](https://www.youtube.com/playlist?list=PLF83B8D8C87426E44) — MIT 7.01SC fundamentals of biology lectures. (title only)
- [Introductory Biology](https://ocw.mit.edu/courses/7-016-introductory-biology-fall-2018) — MIT 7.016 intro biology (biochemistry, molecular biology, genetics, with health applications). (title only)
- [Introduction to Biology - The Secret of Life](https://www.edx.org/learn/biology/massachusetts-institute-of-technology-introduction-to-biology-the-secret-of-life) — MIT 'Secret of Life' intro biology; the URL now shows a generic edX biology listing. (title only)
- [Molecular Biology - Part 1: DNA Replication and Repair](https://www.edx.org/learn/molecular-biology/massachusetts-institute-of-technology-molecular-biology-part-1-dna-replication-and-repair) — MIT DNA replication and repair; URL returned 404 on 2026-12-27. (title only)
- [Cell biology by the numbers](https://book.bionumbers.org) — Cell Biology by the Numbers: sizes, concentrations and energies for back-of-envelope checks on model claims. (title only)
- [AP Biology](https://www.khanacademy.org/science/ap-biology) — Khan Academy AP biology; prerequisite refresher. (title only)
- [AP Chemistry](https://www.khanacademy.org/science/ap-chemistry-beta) — Khan Academy AP chemistry; prerequisite refresher. (title only)
- [Intro to Biology](https://www.khanacademy.org/science/biology) — Khan Academy introductory biology; prerequisite refresher. (title only)
- [Intro to Chemistry](https://www.khanacademy.org/science/chemistry) — Khan Academy introductory chemistry; prerequisite refresher. (title only)
- [Organic Chemistry](https://www.khanacademy.org/science/organic-chemistry) — Khan Academy organic chemistry; prerequisite refresher. (title only)

Related local notes: [Virtual Cell Challenge](../../virtual-cell-research/02-paper-notes/virtual-cell-challenge-turing-test.md), [ML in the life sciences has a data problem](../../virtual-cell-research/02-paper-notes/ml-life-sciences-data-problem.md), [drug discovery has no magic wands](../../virtual-cell-research/02-paper-notes/drug-discovery-no-magic-wands.md), [AI virtual cells survey](../../virtual-cell-research/02-paper-notes/ai-virtual-cells-survey-ruan.md), [biology of the cell](../../virtual-cell-research/01-foundations/biology-of-the-cell.md), [virtual cell foundations](../../virtual-cell-research/01-foundations/virtual-cell-foundation.md), [open questions](../../virtual-cell-research/01-foundations/insights-and-open-questions.md).

## Gaps and web sources

- The README covers learning material and method reviews well. For P1 and P2 it lacks: what the field has delivered to patients, the market and funding picture, regulation, and who pays. Other domain files should supply these.
- Much of the list is courses and videos that were not watched; they are a study path, not citable evidence.
- The virtual cell material is research-stage. No revenue, customer or clinical evidence for virtual cell products was searched for or found here.
- "Deep Medicine" (P2) is also the title of Eric Topol's book; it is not in this list and was not read.
- No new web sources were added for this domain beyond the README links and local notes. Sources reached through mirrors (accessed 2026-12-27): [Ten quick tips](https://doi.org/10.1186/s13040-017-0155-3) and [Xu and Jackson](https://doi.org/10.1186/s13059-019-1689-0) via Europe PMC, both primary publications.

## Claims worth testing

1. **For predicting responses to unseen genetic perturbations, simple baselines still match deep models.** Wrong if: an independent, preregistered benchmark (for example a held-out-context round of the Virtual Cell Challenge) shows deep models beating mean and linear baselines by a margin larger than seed and replicate noise.
2. **More biological contexts help more than more cells.** Wrong if: at matched context coverage, adding cells keeps improving out-of-context accuracy more than adding contexts at matched cell count.
3. **General LLMs fold proteins mainly by recall.** Wrong if: on a set with verified no-homolog, post-cutoff structures and no tools, a general model approaches specialist contact accuracy.
4. **In bio AI, durable value accrues to proprietary data generation more than to model architecture.** Wrong if: over several years, model-only companies with public data sign larger or more renewed deals than data-generating ones.

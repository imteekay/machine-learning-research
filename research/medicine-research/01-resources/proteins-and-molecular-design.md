# Proteins and molecular design

## Why this domain matters to a builder

This is where ML has its strongest, most measurable results in biology: predicting structure and designing new proteins. It is also where "it works on the benchmark" and "it makes a medicine" are furthest apart. Feeds **P3** (main) and **P1**; supplies context for P6 and P9. The 2024 Chemistry Nobel went to David Baker (design) and to Demis Hassabis and John Jumper (structure prediction) ([Nobel press release](https://www.nobelprize.org/prizes/chemistry/2024/press-release/), seen in search results, accessed 2026-12-27).

## Key reads

### 1. Highly accurate protein structure prediction with AlphaFold
[Jumper et al., Nature 2021](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8371605/fullTextXML); [local PDF](../../../papers/highly-accurate-protein-structure-prediction-with-alphafold/paper.pdf), [local notes](../../../papers/alphafold/TECHNICAL_REPORT.md)

- **Read:** partial (abstract, CASP14 results, limitations).
- **Main claim (source):** structure prediction with atomic accuracy, competitive with experiment in a majority of cases.
- **Evidence (source):** blind CASP14 test, median backbone accuracy 0.96 Å r.m.s.d.95 vs 2.8 Å for the next method.
- **Limits (source):** accuracy drops substantially below about 30 sequences of alignment depth; much weaker for chains whose shape depends on contacts with other chains.
- **Business implication (my take):** a structure is now a cheap input. Value moved to what you do with it.
- **What I would write:** why this problem fell first: blind benchmark, decades of public data, clear metric.

### 2. Accurate structure prediction of biomolecular interactions with AlphaFold 3
[Abramson et al., Nature 2024](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11168924/fullTextXML)

- **Read:** partial (abstract, results excerpts, model limitations).
- **Main claim (source):** one diffusion model predicts complexes of proteins, nucleic acids, small molecules and ions, beating many specialised tools.
- **Evidence (source):** much better protein-ligand accuracy than docking tools on the PoseBusters set; better antibody-antigen prediction than AlphaFold-Multimer.
- **Limits (source):** chirality violations (4.4% on the benchmark), clashing atoms, limited coverage of conformations, hallucination; antibody results improve with many model seeds.
- **Business implication (my take):** interaction prediction is the drug-relevant step, and it is weaker than single-chain folding. Licensing terms matter too; open alternatives exist ([Boltz-1 note](../../virtual-cell-research/02-paper-notes/boltz-1.md)).
- **What I would write:** "What AlphaFold 3 can and cannot tell a drug team" (P3).

### 3. De novo design of protein structure and function with RFdiffusion
[Watson et al., Nature 2023](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10468394/fullTextXML)

- **Read:** partial (abstract and results excerpts).
- **Main claim (source):** a diffusion model on protein backbones solves many design tasks, including binders, from simple specifications.
- **Evidence (source):** hundreds of designs tested in the lab; a cryo-EM structure of a designed binder to influenza haemagglutinin nearly identical to the design.
- **Limits (my take):** much of the headline comparison is in silico success judged by AlphaFold2. A binder is not a drug: no immunogenicity, pharmacokinetics or clinical evidence here.
- **Business implication (my take):** design shifts cost from searching huge libraries to testing small sets. The wet lab remains the bottleneck and the moat.
- **What I would write:** from predicting proteins to writing them.

### 4. Evaluating generalization in protein-ligand cofolding methods
[Škrinjar et al., Nature Structural & Molecular Biology 2026](https://doi.org/10.1038/s41594-026-01797-5) (accessed 2026-12-27)

- **Read:** abstract only.
- **Main claim (source):** current cofolding methods "largely memorize ligand poses from their training data", hindering de novo drug design.
- **Evidence (source):** Runs N' Poses benchmark, 2,600 protein-ligand systems released after the methods' training cutoff; four methods.
- **Limits:** retrospective, from the abstract alone.
- **Counterweight (source, abstract only):** a prospective [eLife 2026 study](https://doi.org/10.7554/elife.110475) found AF3, Boltz-2 and Chai-1 each placed more than 50% of new Mac1 ligand poses within 2 Å, but missed common conformational rearrangements.
- **Business implication (my take):** validate on your own novel chemistry before trusting a leaderboard.
- **What I would write:** a P9-style box on leakage and memorisation.

### 5. No, AlphaFold has not completely solved protein folding
[Claus Wilke, 2025](https://blog.genesmindsmachines.com/p/no-alphafold-has-not-completely-solved) (accessed 2026-12-27)

- **Read:** full (opinion essay by a researcher, not peer-reviewed).
- **Main claim (source):** static structure for well-behaved proteins is not the folding problem.
- **Evidence (source):** cites the AlphaFold database FAQ and studies on mutation stability and fold-switching proteins (not opened by me).
- **Limits (my take):** secondary; follow the cited papers before quoting numbers.
- **Business implication (my take):** dynamics, mutation effects and disordered regions are open product space, and also where data is scarce.
- **What I would write:** the "what is still unsolved" section of P3.

## Catalogue

### Structure prediction and AlphaFold
- [Understanding AlphaFold, Dame Janet Thornton](https://www.youtube.com/watch?v=lxgaILSZEbU): structural biologist's view. (title only)
- [Review and discussion of AlphaFold3](https://www.youtube.com/watch?v=qjFgthkKxcA): paper walkthrough. (title only)
- [Fold-switching proteins by combining AlphaFold2](https://www.youtube.com/watch?v=rgGceDDnIEo): the hard case of one sequence, two folds. (title only)
- [AlphaFold3: A foundation model for biology](https://harrisbio.substack.com/p/alphafold3-a-foundation-model-for): what AF3 means for TechBio. (intro only)
- [DeepMind AlphaFold 3](https://www.youtube.com/watch?v=Mz7Qp73lj9o&ab_channel=TwoMinutePapers): short popular summary. (title only)
- [AlphaFold](https://www.youtube.com/watch?v=P_fHJIYENdI): Veritasium explainer, good for reader onboarding (listed twice in the README). (title only)
- [DeepMind AlphaFold video](https://www.youtube.com/watch?v=FYVf0bRgO5Q): overview. (title only)
- [AlphaFold 3 deep dive](https://www.youtube.com/watch?v=Or3iq4_9-wA): technical walkthrough. (title only)
- [No, AlphaFold has not completely solved protein folding](https://blog.genesmindsmachines.com/p/no-alphafold-has-not-completely-solved): see key read 5.
- [Open-source protein structure AI aims to match AlphaFold](https://www.nature.com/articles/d41586-025-03546-y): news on open alternatives. (title only)

### Protein language models
- [Simulating 500 million years of evolution with a language model (ESM3)](https://evolutionaryscale-public.s3.us-east-2.amazonaws.com/research/esm3.pdf): generated a working fluorescent protein at 58% identity to known ones; developer paper. (abstract of the Science version only)
- [Biological structure and function emerge from scaling unsupervised learning to 250 million sequences](https://www.pnas.org/doi/full/10.1073/pnas.2016239118): the ESM-1b paper. (title only)
- [Same paper, PDF view](https://www.pnas.org/doi/epdf/10.1073/pnas.2016239118): same content. (title only)
- [The ESM-1b protein language model](https://www.youtube.com/watch?v=nXaqAEBtItc): video. (title only)
- [Evolutionary-scale prediction of atomic-level protein structure](http://rivaslab.org/teaching/MCB128_AIMB/downloads/Lin23.pdf): ESMFold, structure from a single sequence, far faster than alignment-based methods. (abstract only)
- [Learning the protein language: evolution, structure, and function](http://rivaslab.org/teaching/MCB128_AIMB/downloads/BeplerBerger21.pdf): conceptual introduction. (title only)
- [ProGen2](http://rivaslab.org/teaching/MCB128_AIMB/downloads/Nijkamp23.pdf): scaling limits of generative protein language models. (title only)
- [Protein Embeddings: ESM and ProteinBERT](https://medium.com/@aynr/protein-embeddings-unlocking-protein-secrets-with-deep-learning-esm-and-protbert-ac1951c31d2f): beginner article. (title only)
- [Multiple Sequence Alignment in AlphaFold2](https://www.chrishayduk.com/p/understanding-protein-language-models): part I of a clear series. (title only)
- [Encoder-only Transformers as Continuous Fuzzy String Matching](https://www.chrishayduk.com/p/understanding-protein-language-models-e1a): part II. (title only)
- [Structure Prediction without MSA in ESMFold](https://www.chrishayduk.com/p/understanding-protein-language-models-40b): part III. (intro only)

Local: [ESM technical report](../../../papers/esm/TECHNICAL_REPORT.md).

### Protein design and generative methods
- [AI Text2Protein and the molecule programming challenge](https://medium.com/310-ai/mpm4-ai-text2protein-breakthrough-tackles-the-molecule-programming-challenge-870045a8c1ad): company post, treat claims as self-reported. (title only)
- [Deep generative models for biomolecular engineering](https://www.youtube.com/watch?v=4A51MwTuctk): lecture. (title only)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747): the method behind many newer design models. (abstract only)
- [SE(3)-Stochastic Flow Matching for Protein Backbone Generation](https://arxiv.org/abs/2310.02391): FoldFlow. (abstract only)
- [Diving Into Protein Design with SE(3) Flow Matching](https://chekmenev.me/posts/protein_discovery): long engineer's walkthrough of FoldFlow-2. (intro only)
- [AI-driven protein design](https://www.nature.com/articles/s44222-025-00349-8): review of the design toolkit. (title only)
- [AI for molecular modeling and protein design](https://www.youtube.com/watch?v=6utofVMSaIw): talk. (title only)
- [Making biology programmable](https://www.youtube.com/watch?v=f5N6PU93L0I): vision talk. (title only)
- [How AI is saving billions of years of human research time](https://www.ted.com/talks/max_jaderberg_how_ai_is_saving_billions_of_years_of_human_research_time): TED talk, popular framing from an Isomorphic leader. (title only)

### Broader ML for biochemistry
- [So where are we with deep learning for biochem?](https://www.ladanuzhna.xyz/writing/deep-learning-for-biochem): sharp argument that data and measurement, not architectures, limit progress (circa 2022).
- [ProteinML 101](https://kidger.site/thoughts/just-know-stuff-protein-ml): 2025 list of what a protein-ML engineer should know. (intro only)
- [Geometric Deep Learning for Protein Understanding](https://www.youtube.com/watch?v=h7Rifw0Nuv4): talk. (title only)
- [The revolution in high-throughput proteomics and AI](https://www.science.org/doi/10.1126/science.ads5749): Topol on measuring thousands of plasma proteins to forecast health; relevant to P4. (abstract only)
- [Machine Learning for Molecule Simulations reading group](https://molss-reading-group.github.io/MolSS): sampling and simulation. (title only)

### Tools, resource lists and labs
- [Melodia: Python library for protein structure analysis](https://watermark.silverchair.com/btae468.pdf?token=AQECAHi208BE49Ooan9kkhW_Ercy7Dm3ZL_9Cf3qfKAc485ysgAAA4swggOHBgkqhkiG9w0BBwagggN4MIIDdAIBADCCA20GCSqGSIb3DQEHATAeBglghkgBZQMEAS4wEQQMVNfSCiowdD1a6WnjAgEQgIIDPsK_bI3A6IGF7cjZqL-1PehaqGZsY0AwhsIWIAc5Qa0rKYxHgeqnDIClLsf0Ey_I6ps6u545OlMuxBXd7yIO3xB0N0EMbsq5qYVSHqnuiqu2-LShlZxwk0ICGlLuJDR0ROgvGT837Lh72d2Eax_WuXzx6bkr9L2eUBifW8x4fULkCBqFtvhySkJwwvIIYd46Pi8bgM-XeQZI1DjwxN4KuHG15xkQpbdGvMmYpSGJvJefQTnY_YzF94F7zheUVj4s3JRYpKPtbxhG-6ba525xHNpMiFOy7gIbdn2X3JlH7LlQu6qE77E27t43nzyGujAvZEMl0Fir4TXs59Syp-c7Ss6MkCe1eh_VQtzdA3R00o7MHNy2fL_ES_Vkjdf1WcAB4nWQogaw_xZyOptjJxUJfLZyUYkEHpvfiSDx7f6Xr0F9w-gy-2tSemDG7Bp0xGjJJqA3oDZ8KZlR1hINXtCFG9qHIMy0425YFsGJY8nsTyZ2ULFlP2aeH1nnvUY_3O9r7KN_hKZhauxn5qkV5aSY1owVH9GDraYyRf-5JxpqVVAiovkzoqwa5YJXlMgflbK1S-004q_vtlNO2E9Wijy6qjiNUoot3QKybZogrumKSAuuvZwRRtAbvDdt7pZFyqxfEp6G7ofjR-MHNlinTq9rku2zu3znlFWI7j-nny465XasRL04KJXzjHXOAjpc0Ww4Ns-xnS24kVACj_ioBQ4XWSsHMUSdZfttGBWE4AL-64Ll7avyn9U64iEf9grCct3Hu1Dub8wMcwbXzjN7OPb3FLTlT8-zLTgWFmuMXpI7PV4wYRzt61APV3OCDfoq21XTr9Qn-nTaiNESDsClOvL49ZqYPTwFunCYkfR-jhgH06vc6wdB9XXV5jgIqdD5z1JXv8g4XJV3BTTj5SpGhomM9LkHgkDtZwzqMzJClbtkQArncyzLAKoX2kLx2_8t5u69rqCV6mSVDPwoeiJjVcl0uK8UmnCnk8MvHyN6odT-u_osm7aihSojxqKHBRJxdS3eB3gXq4qdNb8qVMGACMNpH4x_bp0qPvKGCOKJV0Lncer6H3HeLHVbrD6KPvWv5_g8JirNW5RDe5umOhuD1rFJ): analysis tooling; the link carries an access token and may have expired. (title only)
- [Biomolecular Modeling and Design Resources](https://abeebyekeen.com/categories/resources): resource list. (title only)
- [Papers on machine learning for proteins](https://github.com/yangkky/Machine-learning-for-proteins): curated paper list. (title only)
- [Papers on protein design using deep learning](https://github.com/Peldom/papers_for_protein_design_using_DL): curated paper list. (title only)
- [Protein Structure & Structural Bioinformatics](https://www.proteinstructures.com): tutorial site. (title only)
- [Baker Lab](https://www.bakerlab.org): design (RFdiffusion lineage). (title only)
- [Zhang Lab](https://zhanggroup.org): structure prediction tools. (title only)
- [Zhang lab at MIT](https://www.zlab.bio): molecular tool engineering. (title only)
- [The Programmable Biology Group](https://www.chatterjeelab.com): generative design of protein therapeutics. (title only)

### Books
- [Introduction to Protein Structure](https://www.goodreads.com/book/show/651485.Introduction_to_Protein_Structure): the classic primer; start here. (title only)
- [Molecular Modelling: Principles and Applications](https://www.goodreads.com/book/show/1012202.Molecular_Modelling): force fields and methods. (title only)
- [Structural Bioinformatics](https://www.goodreads.com/book/show/737881.Structural_Bioinformatics): reference text. (title only)
- [Computational Structural Biology](https://www.goodreads.com/book/show/8005370-computational-structural-biology): methods reference. (title only)
- [Molecular Modelling and Simulation](https://www.goodreads.com/book/show/11639171-molecular-modeling-and-simulation): simulation textbook. (title only)
- [Computational Methods for Protein Structure Prediction and Modeling](https://www.goodreads.com/book/show/651517.Computational_Methods_for_Protein_Structure_Prediction_and_Modeling): pre-deep-learning methods, useful as history. (title only)
- [Understanding Molecular Simulation](https://www.goodreads.com/book/show/258137.Understanding_Molecular_Simulation): theory of simulation algorithms. (title only)
- [The Art of Molecular Dynamics Simulation](https://www.goodreads.com/book/show/5345626-the-art-of-molecular-dynamics-simulation): hands-on MD. (title only)
- [Protein Actions: Principles and Modeling](https://www.goodreads.com/book/show/34740617-protein-actions): function and mechanism. (title only)
- [Computational Protein Design](https://www.goodreads.com/book/show/31237121-computational-protein-design): design methods. (title only)

## Gaps and web sources

**Not covered by the README:** antibody design, whether designed proteins succeed in people, business models (platform vs pipeline), licensing and IP of models, biosecurity.

All accessed 2026-12-27.

| Source | Type | What it adds |
|---|---|---|
| [Chai-2 preprint, 2025](https://doi.org/10.1101/2025.07.05.663018) | primary, company preprint, abstract only | Self-reported 16% hit rate in de novo antibody design across 52 targets, at least one binder for 50% of targets |
| [Generate:Biomedicines, 2025-12-01](https://www.prnewswire.com/apac/news-releases/generatebiomedicines-to-initiate-global-phase-3-studies-of-gb-0895-a-long-acting-anti-tslp-antibody-for-severe-asthma-engineered-with-ai-302628300.html) | primary, company release | AI-**optimized** (not designed from scratch) anti-TSLP antibody going to Phase 3, about 1,600 patients; "within just four years" is the company's claim. TSLP is an already known target |
| [eLife Mac1 co-folding study](https://doi.org/10.7554/elife.110475) | primary, abstract only | Prospective test of co-folding, see key read 4 |
| [NanoFold note](../../virtual-cell-research/02-paper-notes/nanofold.md), [flow matching review note](../../virtual-cell-research/02-paper-notes/flow-matching-bio-review.md) | local | Small-data structure benchmark; method review |

I found no approved protein therapeutic designed from scratch by AI, but I did not search this exhaustively. Other AI-designed antibodies reported in early trials (Absci, BigHat) appeared only in search summaries; verify before use.

## Claims worth testing

1. **Structure prediction is largely commoditised; defensible value is in proprietary experimental data and the test loop.** Wrong if: companies with only public data and open models reach clinical candidates at comparable rates.
2. **Cofolding models do not yet generalise to truly novel ligands.** Wrong if: prospective tests on post-cutoff, dissimilar chemistry show accuracy holding near familiar-chemistry levels.
3. **De novo design has moved the bottleneck from finding binders to everything after binding.** Wrong if: hit rates on hard targets stay near zero in independent labs, or designed binders pass Phase 1 and 2 at clearly higher rates.
4. **The first successful "AI proteins" will optimise known biology, not open new biology.** Wrong if: the first AI-designed protein approvals are against targets with no prior clinical precedent.

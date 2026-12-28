# Virtual Cell Research

**North star**: build a **multi-omic, context-aware virtual cell** that predicts how cells respond to perturbations, then scale it to a tissue-level world model for healthcare.

- **Master's (years 1–2)**: adding epigenetic context (scATAC-seq) to single-cell foundation models reduces out-of-distribution error when predicting knockout responses, compared with RNA-only models.
- **PhD (years 3–7)**: a spatially aware generative model beats isolated-cell models at predicting perturbation responses, especially at tissue borders.

Details are in the [research proposal](./00-plan/proposals/research-proposal.md).

## Folder Layout

The numbered folders follow the research loop: **plan → learn → read papers → pick data → run experiments → log**.

| Folder / file | What goes here |
| --- | --- |
| [`00-plan/`](./00-plan/) | Proposal, roadmap and study guide. Defines the goals, phases and hypotheses |
| [`01-foundations/`](./01-foundations/) | Background primers on biology, multi-omics and the virtual-cell concept |
| [`02-paper-notes/`](./02-paper-notes/) | One note per paper. Start from [`_template.md`](./02-paper-notes/_template.md) |
| [`03-data/`](./03-data/) | Dataset catalogue and notes on data access and preprocessing |
| [`04-experiments/`](./04-experiments/) | One file per experiment (`E<id>-<slug>/`). Start from [`_template.md`](./04-experiments/_template.md) |
| [`05-synthetic-sandbox/`](./05-synthetic-sandbox/) | **Synthetic / mock** data for learning what data types look like. Not evidence; kept apart from `04-experiments/` |
| [`papers/`](./papers/) | Source PDFs. Each one should have a matching note in `02-paper-notes/` |
| [`glyph-mini/`](./04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/) | Minimal PoC of [Glyph](./02-paper-notes/glyph.md) (SAE concepts → association → replication → DML), with tests. Python package (uv) |
| [`research-log.md`](./research-log.md) | Dated log of progress, findings and next steps, newest first |

## Index

### 00-plan: What to do and why

| File | Purpose |
| --- | --- |
| [research-proposal.md](./00-plan/proposals/research-proposal.md) | Motivation, plus the Master's and PhD goals, hypotheses, metrics and data |
| [roadmap.md](./00-plan/roadmap.md) | Phases 0–6 with concepts, readings, milestones, falsifiable experiments (EX.Y) and exit checks |
| [study-guide.md](./00-plan/study-guide.md) | For each roadmap phase: books, foundational papers and codebases to study |
| [practice-guide.md](./00-plan/practice-guide.md) | How to practice each phase: recall questions, from-memory drills, exit tests, tracker |

### 01-foundations: Background knowledge

| File | Purpose | Roadmap phase |
| --- | --- | --- |
| [virtual-cell-foundation.md](./01-foundations/virtual-cell-foundation.md) | What a virtual cell is, what made it possible, and multimodality | 0 |
| [computational-oncology.md](./01-foundations/computational-oncology.md) | Cancer biology essentials and oncology data types | 0, 5, 6 |
| [multi-omics-integration.md](./01-foundations/multi-omics-integration.md) | Integration strategies (vertical, horizontal, diagonal, mosaic), feature selection and tools | 3 |
| [protein-localization-latent-representation.md](./01-foundations/protein-localization-latent-representation.md) | Protein localization and representation learning | 2, 5 |
| [biology-of-the-cell.md](./01-foundations/biology-of-the-cell.md) | Cell biology, regulation, assays and measurement for ML researchers | 0, 1 |
| [single-cell-ml-foundations.md](./01-foundations/single-cell-ml-foundations.md) | What the single-cell foundation-model literature teaches (recipe, baselines, pitfalls) | 2 |
| [perturbation-and-causality.md](./01-foundations/perturbation-and-causality.md) | Perturbation data, priors, OT/flow/diffusion/sets, causal framing, metrics | 4, 6 |
| [causality-across-biological-scales.md](./01-foundations/causality-across-biological-scales.md) | Multi-level causation: upward/downward causality, feedback and emergence, implications for virtual-cell design (from two opinion posts, not data) | 4, 5, 6 |
| [aixbio-roadmap-mapping.md](./01-foundations/aixbio-roadmap-mapping.md) | What a public beginner AIxBio roadmap adds to this research, what it lacks, and what was incorporated | 0, 2, 6 |
| [virtual-cell-challenge-2026.md](./01-foundations/virtual-cell-challenge-2026.md) | Top-3 winners of the Virtual Cell Challenge 2026: architecture, data learnings, biological insights | 4 |
| [spatial-proteomics-and-multimodal-tissue-models.md](./01-foundations/spatial-proteomics-and-multimodal-tissue-models.md) | Multiplex imaging, DINO/iBOT pretraining, marker-panel tokens, early fusion, frozen-encoder evaluation (C-index, ABMIL) | 5 |
| [multimodal-and-spatial.md](./01-foundations/multimodal-and-spatial.md) | Multimodal, spatial and histology modelling | 3, 5, 6 |
| [human-genetics-and-variant-effects.md](./01-foundations/human-genetics-and-variant-effects.md) | Allele classes, NMD and compensation, constraint, splicing factors, saturation mutagenesis, paralogs, position effects, hotspots, tandem repeats: variants vs. knockouts (from six AJHG 2026 papers) | 3, 4, 6 |
| [insights-and-open-questions.md](./01-foundations/insights-and-open-questions.md) | Cross-paper synthesis: insights I1-I30, tensions, ranked experiments | all |

### 02-paper-notes: Paper deep dives

| Note | Paper | Roadmap phase |
| --- | --- | --- |
| [ai-bytes-nature-methods.md](./02-paper-notes/ai-bytes-nature-methods.md) | *Making AI approachable, one byte at a time* (Nature Methods 2026; metadata only, not read) | 0 |
| [biological-foundation-models-ma-zou.md](./02-paper-notes/biological-foundation-models-ma-zou.md) | *Biological foundation models* (Ma & Zou, Nature Methods 2026; metadata only, not read) | 0, 2 |
| [de-novo-protein-design-review-2026.md](./02-paper-notes/de-novo-protein-design-review-2026.md) | *The past, present and future of de novo protein design* (Nature 2026; metadata only, not read) | 6 |
| [dna-to-expression-deep-learning-review.md](./02-paper-notes/dna-to-expression-deep-learning-review.md) | *Predicting gene expression from DNA sequence using deep learning models* (Nat Rev Genet 2025; metadata only, not read) | 2, 3, 6 |
| [self-driving-labs-review.md](./02-paper-notes/self-driving-labs-review.md) | *The past, present and future of self-driving laboratories* (Nat Rev Chem 2026; metadata only, not read) | 6 |
| [stanford-rna-3d-folding-kaggle.md](./02-paper-notes/stanford-rna-3d-folding-kaggle.md) | *Template-based RNA structure prediction advanced through a blind code competition* (bioRxiv 2025; abstract only) | 6, Evaluation Science |
| [sousa-2023-hybrid-identifiability.md](./02-paper-notes/sousa-2023-hybrid-identifiability.md) | *Exploring Identifiability in Hybrid Models of Cell Signaling Pathways* (BSB 2023; abstract only) | 4 |
| [sousa-2025-hybrid-signaling-thesis.md](./02-paper-notes/sousa-2025-hybrid-signaling-thesis.md) | *Exploring Hybrid Modeling of Cell Signaling Pathways* (USP thesis, 2025) | 4 |
| [tognetti-2021-breast-cancer-signaling.md](./02-paper-notes/tognetti-2021-breast-cancer-signaling.md) | *Deciphering the signaling network of breast cancer improves drug sensitivity prediction* (Cell Systems 2021) | 4 |
| [boltz-1.md](./02-paper-notes/boltz-1.md) | *Boltz-1: democratizing biomolecular interaction modeling* (Nature Methods 2026, open access) · [code](https://github.com/jwohlwend/boltz/releases/tag/v1.0.0) | Molecular layer (0, 4/6) |
| [nanofold.md](./02-paper-notes/nanofold.md) | *NanoFold: Designing Reproducible Protein Structure Benchmarks through Principled Sampling* (arXiv 2026, NeurIPS E&D) · [code](https://github.com/ChrisHayduk/nanoFold-Competition) · [data](https://huggingface.co/datasets/ChrisHayduk/nanofold-public) | Evaluation Science |
| [clamp-mechanistic-probe-scfm.md](./02-paper-notes/clamp-mechanistic-probe-scfm.md) | *A Mechanistic Probe of Regulatory Structure in Single-Cell Foundation Models* (CLAMP; ICLR 2027 submission, anonymous, not peer-reviewed) · code not released | 2, 4 |
| [cellens.md](./02-paper-notes/cellens.md) | *Human-Guided Causal Knowledge Injection for Virtual Cells* (arXiv 2026) · [E4.9](./04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md) | 4 |
| [causal-ml-single-cell-genomics.md](./02-paper-notes/causal-ml-single-cell-genomics.md) | *Causal machine learning for single-cell genomics* (arXiv 2310.14935 v1, 2023) | 4 |
| [ai-virtual-cells-survey-ruan.md](./02-paper-notes/ai-virtual-cells-survey-ruan.md) | *A Survey of AI Virtual Cells* (Preprints.org 2026, not peer-reviewed) | 4, 6 |
| [cina-causal-inference-with-attention.md](./02-paper-notes/cina-causal-inference-with-attention.md) | *Towards Causal Foundation Model: on Duality between Optimal Balancing and Attention* (ICML 2024) | 4 |
| [tabpfn-cfm-causal-foundation-model.md](./02-paper-notes/tabpfn-cfm-causal-foundation-model.md) | *A Causal Foundation Model for Structure and Outcome Prediction* (arXiv 2606.26467 v1, ICML 2026 FMSD workshop) | 4 |
| [lcd-clipr-latent-causal-diffusions.md](./02-paper-notes/lcd-clipr-latent-causal-diffusions.md) | *Latent causal diffusions for single-cell perturbation modeling* (PNAS 2026; arXiv 2601.15341) | 4 |
| [scldm-latent-diffusion.md](./02-paper-notes/scldm-latent-diffusion.md) | *Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models* (ICML 2026) | 4 |
| [perturbnet.md](./02-paper-notes/perturbnet.md) | *PerturbNet predicts single-cell responses to unseen chemical and genetic perturbations* (Mol Syst Biol 2025) | 4 |
| [causalgrn.md](./02-paper-notes/causalgrn.md) | *CausalGRN: deciphering causal gene regulatory networks from single-cell CRISPR screens* (bioRxiv 2025, abstract only) | 4 |
| [cradle-vae.md](./02-paper-notes/cradle-vae.md) | *CRADLE-VAE: Enhancing Single-Cell Gene Perturbation Modeling with Counterfactual Reasoning-based Artifact Disentanglement* (AAAI 2025) | 4 |
| [celcomen.md](./02-paper-notes/celcomen.md) | *Celcomen: spatial causal disentanglement for single-cell and tissue perturbation modeling* (Nature Communications 2026) | 5, 4 |
| [sccvae.md](./02-paper-notes/sccvae.md) | *Learning genetic perturbation effects with variational causal inference* (SCCVAE, PLOS Comput Biol 2026) | 4 |
| [zo1-retrieval-not-pretraining.md](./02-paper-notes/zo1-retrieval-not-pretraining.md) | *Retrieval, not pretraining: Zo-1 sets the state of the art in single-cell perturbation prediction* (arXiv 2026) · [weights (gated)](https://huggingface.co/zolabs/zo1) | 2, 4, 6 |
| [cellgemma.md](./02-paper-notes/cellgemma.md) | *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma* (DeepMind preprint 2026) · [weights](https://huggingface.co/google/cellgemma-e4b) | 2, 4, 6 |
| [virtues-m2.md](./02-paper-notes/virtues-m2.md) | *A multimodal foundation model for tissue proteomics and morphology in cancer* (arXiv 2026) · [code](https://github.com/bunnelab/virtues-m2) | 5 |
| [virtual-tissues-virtues.md](./02-paper-notes/virtual-tissues-virtues.md) | *The Virtual Tissues foundation model resolves spatial proteomics across scales* (Nature 2026) | 5 |
| [xaira-continual-learning-prm.md](./02-paper-notes/xaira-continual-learning-prm.md) | *Continual Learning for Virtual Cell Models* (Xaira blog, 2026-12-15): PRM memory layer on [X-Cell](./02-paper-notes/x-cell.md); not peer-reviewed | 4, 6 |
| [splicing-factor-denovo-variants.md](./02-paper-notes/splicing-factor-denovo-variants.md) | *De novo variants in the essential splicing factor gene SRSF3 cause variable developmental phenotypes* (AJHG 2026) | 4, 6 |
| [deep-crispr-mutagenesis-liver-cancer-risk.md](./02-paper-notes/deep-crispr-mutagenesis-liver-cancer-risk.md) | *Deep CRISPR mutagenesis predicts cancer risk in Li-Fraumeni syndrome* (AJHG research letter 2026): TP53 saturation-mutagenesis score vs. patient outcomes | 4, 6 |
| [population-scale-pathogenic-variants.md](./02-paper-notes/population-scale-pathogenic-variants.md) | *Population-scale genomics reveals divergent pathogenicity of variant classes across paralogous collagen IV genes* (AJHG 2026) | 4, 6 |
| [sox3-position-effect.md](./02-paper-notes/sox3-position-effect.md) | *Position effect at the SOX3 locus by an interchromosomal insertion causes hereditary spastic paraplegia* (AJHG 2026), **correction notice only**: CTCF sites, nested CRISPR deletions and inversions in iPSCs | 3 |
| [abi2-tyr491cys-denovo.md](./02-paper-notes/abi2-tyr491cys-denovo.md) | *Recurrent de novo ABI2 p.Tyr491Cys variants define a neurodevelopmental syndrome with corpus callosum hypoplasia and white matter abnormalities* (AJHG research letter 2026) | 6 |
| [pentanucleotide-repeat-architecture.md](./02-paper-notes/pentanucleotide-repeat-architecture.md) | *The genetic architecture of pentanucleotide repeat variation* (AJHG 2026): long-read PNTR catalog, motif diversity and haplotypes (full title truncated in the file name) | 3, 6 |
| [glyph.md](./02-paper-notes/glyph.md) | *Glyph: An Interpretability Engine for AI-Driven Scientific Discovery from Clinical Data* (arXiv 2026) · [code](https://github.com/StanfordMIMI/Glyph) · [PoC](./04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/) | 2, 6 |
| [disease-foundation.md](./02-paper-notes/disease-foundation.md) | *Disease Foundation* (arXiv 2612.41372 v1, 2026; not peer-reviewed): abdominal-CT disease segmentation learned from reports; off-domain, no POC · [code](https://github.com/MrGiovanni/DiseaseFoundation) | 5, 6, Evaluation Science |
| [genomic-language-benchmarking-livingmodels.md](./02-paper-notes/genomic-language-benchmarking-livingmodels.md) | *Genomic Language Benchmarking* (Living Models blog, 2026-12-01): gLM benchmarks, label/task-signal checklists | Evaluation Science, 3 |
| [causal-variants-botanic1-benchmark.md](./02-paper-notes/causal-variants-botanic1-benchmark.md) | Botanic-1 causal-variant zero-shot benchmark (report page) | Evaluation Science |
| [dnallmmark.md](./02-paper-notes/dnallmmark.md) | DNALLM-Mark leaderboard · [code](https://github.com/zhangtaolab/dnallmmark) | Evaluation Science |
| [plantcad2.md](./02-paper-notes/plantcad2.md) | PlantCAD2 plant gLM + zero-shot leaderboard (bioRxiv 2025) | Evaluation Science |
| [xi-beer-2018-targetfinder-leakage.md](./02-paper-notes/xi-beer-2018-targetfinder-leakage.md) | Xi & Beer 2018: TargetFinder split leakage (PLOS Comput Biol) | Evaluation Science |
| [sasse-2023-enformer-per-individual.md](./02-paper-notes/sasse-2023-enformer-per-individual.md) | Sasse et al. 2023: Enformer across individuals (bioRxiv) | Evaluation Science, 3 |

PDFs without a note yet:
- [How to build the virtual cell with AI](./papers/how-to-build-the-virtual-cell-with-ai.pdf)
- [Virtual cells: predict, explain, discover](./papers/virtual-cells-predict-explain-discover.pdf)
- [Virtual cells need context, not just scale](./papers/virtual-cells-need-context-not-just-scale.pdf)

### 03-data: Datasets

| File | Purpose |
| --- | --- |
| [datasets.md](./03-data/datasets.md) | ENCODE, CELLxGENE, GENCODE, Ensembl, OpenCell and Genomas SUS: how they fit together, plus gaps for the proposal |
| [onco-360-foundation.md](./03-data/onco-360-foundation.md) | Evaluation of the Onco-360 Brazilian cancer epidemiology dataset (not multi-omic): what it can and cannot do, problems, targets, plan |

### 04-experiments: Experiments

| Experiment | Question | Verdict |
| --- | --- | --- |
| [E0.4](./04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/README.md) | Can a minimal virtual cell predict unseen knockouts? (code: [`vcell/`](./04-experiments/perturbation-and-causality/E0.4-minimal-virtual-cell/)) | H rejected |
| [E2.3a](./04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/README.md) | Does a Glyph-style pipeline (SAE → association → replication → DML) recover known truth on synthetic data? (code: [`glyph-mini/`](./04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/)) | H1–H5 supported |

## Suggested Reading Order

1. [research-proposal.md](./00-plan/proposals/research-proposal.md): the goal
2. [virtual-cell-foundation.md](./01-foundations/virtual-cell-foundation.md): the core concept
3. [roadmap.md](./00-plan/roadmap.md): North Star, Concept Dependency Map, Hypothesis Ladder
4. Work through each roadmap phase together with the matching [study-guide.md](./00-plan/study-guide.md) section
5. Use the other foundations notes and [datasets.md](./03-data/datasets.md) as references when a phase calls for them

## Conventions

- **New paper**: put the PDF in `papers/` (kebab-case title), copy `02-paper-notes/_template.md`, link the note from the roadmap phase it serves, and add a row to the index above.
- **New experiment**: copy `04-experiments/_template.md` to `E<id>-<slug>/` using the roadmap's experiment ID. Write the hypothesis, null and success criterion **before** running.
- **Claims**: tag statements as **(paper)**, **(code)** or **(my take)**.
- **Every session**: add an entry to [research-log.md](./research-log.md) covering what I did, what I learned and what comes next.
- **Links**: use relative links (`../00-plan/roadmap.md#...`) so they keep working in previews and on GitHub.

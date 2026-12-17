# Genomic Language Benchmarking: how to build and trust gLM evals (Living Models blog)

> Living Models (with Vincent Cabeli, Jean du Terrail). *Genomic Language Benchmarking*. Substack, 2026-12-01. [Post](https://livingmodels.substack.com/p/genomic-language-benchmarking) · Botanic-1 [report](https://huggingface.co/spaces/living-models/botanic1-report) · [technical report (bioRxiv v3)](https://www.biorxiv.org/content/10.64898/2026.09.04.749355v3)

Conventions: **(paper)** = stated in the post; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim. Numbers come from the post unless a linked-note says otherwise. The post is written by the authors of the model it ranks first (Botanic-1), so every headline comparison is vendor-authored.

- **Roadmap phase(s)**: [Evaluation Science](../00-plan/roadmap.md#evaluation-science) · [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: read (blog post in full); linked resources read to the depth stated in [Resources](#resources)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: a practitioner's account of benchmarking Botanic-1, an encoder-only plant genomic language model (gLM), against six third-party benchmarks, plus two checklists for building trustworthy gLM tasks.
- **Why it matters for the virtual cell**: DNA-sequence models are the input layer for regulatory and variant-effect predictions (see [Borzoi](./borzoi.md), [AlphaGenome](./alphagenome.md)). The post is a compact catalogue of how DNA-model evals go wrong (leaky splits, trivial baselines, protocol choices that move rankings), which transfers directly to single-cell FM evals in [evaluation metrics](../01-foundations/evaluation-metrics-for-biology-models.md).
- **Main claim (paper)**: a benchmark is only as good as its labels and its baselines. Evaluation protocol (probe vs fine-tune, which layer, which scoring rule) can reorder models, so protocols must be fixed before testing, and every task needs trivial baselines and a seed-noise check.

## 2. Problem it solves

(paper) gLM evaluation is harder than LLM evaluation for four reasons:
1. DNA output is not human-readable, so you cannot eyeball quality.
2. Most uses consume encoder **embeddings**, not generated DNA.
3. Downstream tasks are endless (variant effect, accessibility, TF binding, expression, conservation...).
4. Datasets must be stitched together from siloed databases, so labels pass through chains of older benchmarks ("potentially lossy").

Biological ground truth is also noisy: context-dependent chromatin and expression, unexplained heritability, poorly reproduced eQTLs, batch effects.

## 3. Method (the authors' evaluation recipe)

**Four questions per label (paper)**: Is it a genome property or condition-specific? Does local sequence plausibly determine it? Is it experimental or tool-predicted? What does the evidence actually show?

**Checklist 1, labels (paper)**
- Full provenance: species, assembly, source file + checksum, publication, code pinned to a commit.
- Explicit label semantics (e.g. "observed in at least one condition" vs "in at least two tissues").
- Ideally two independent experimental assays per positive label.

**Checklist 2, task signal (paper)**
- Freeze the task **before** testing any gLM.
- Run trivial baselines: GC content or coding overlap, k-mer model, annotation-only model, randomly initialised network. A simple baseline far above chance signals a shortcut.
- Require the task to separate model sizes by more than seed noise.
- Require low redundancy with existing tasks (task-task correlation across checkpoints).
- Subsample to balance signal and compute cost.

**Process (paper)**: AI coding agents (Claude Code, Codex) do most preprocessing, provenance, baselines and test runs; humans sign off on new tasks because agents rarely catch protocol-level flaws. Training-time evals run per checkpoint (see the ops post in Resources).

## 4. Data

No new training data. Evaluation sets discussed are listed in section 5. A causal-variant dataset (experimentally validated plant causal mutations) is to be released at PAG; see [causal-variants-botanic1-benchmark](./causal-variants-botanic1-benchmark.md).

## 5. Evaluation and results

### Benchmarks discussed

| Benchmark | Design | Metric / aggregate | Botanic-1 result (paper, author-run unless noted) |
| --- | --- | --- | --- |
| Botanic-1 dev suite ([preprint](https://www.biorxiv.org/content/10.64898/2026.09.04.749355)) | 9 families / 22 tasks (variant effects, annotation, molecular phenotyping), linear or XGBoost probes on frozen embeddings; some tasks from PlantCAD2 and AgroNT | "balanced score" Sbal | used to steer training; Sbal definition not confirmed by me (full text unread) |
| [DNALLM-Mark](./dnallmmark.md) | 47 tasks (plant/animal/microbe): core promoter, histone marks, expression (regression), splice sites; same fine-tuning pipeline for every model | rank-based sum vs total fine-tuning PFLOPs | 1st on plant and microbe, 4th on animal; all three sizes 1st overall. Author ran Botanic-1, NTv3, PlantCAD2-L; others from the leaderboard; some models could not run all 47 tasks |
| RiceBenchmark (Zhejiang Lab) | 26 rice datasets, 5 categories, plus 5 AgroNT tasks; local motifs to population-level selective sweeps | no official aggregate; author adds **mean rank** with 95% resampling CIs | last layer: Botanic-1-L > PlantCAD2-L > OneGenome-Rice (pangenome-trained 1.25B MoE). Best-of-4 layers per dataset, **selected on the test split**, improves rank further |
| [PlantCAD2](./plantcad2.md) zero-shot leaderboard | 20 tasks: 3 conservation, 1 SV, 8 masked start/stop/splice recovery, 8 core vs non-core; scoring from pretraining probabilities | mean percentile rank | wins 3 tasks (PlantCAD2.5-L, unreleased: 9; Evo2 20B: 8). Conservation uses the author's "corrected" LLR (preprint pending). Worst: maize stop codon 0.275 vs 0.410 PlantCAD2-L, while an **always-most-frequent-stop-codon baseline gets 0.466**, above every model |
| NTv3 H3K4me3 (from SeiPlant) | predict H3K4me3 in 4 plant species with no species-specific track training; NTv3 uses its A. thaliana head; Botanic-1 gets a 2-layer head on frozen embeddings trained on A. thaliana only | Pearson r, held-out chromosomes | ties NTv3 and both far above SeiPlant, with 8 kb input vs NTv3's 1 Mb. NTv3 values read off a figure; single seed; H. vulgare dropped (SeiPlant baseline not reproducible) |
| CROP-1 (Biographica) | expression across 234 tissue descriptors, 6 species, 5,000 bp DNA + TF expression context; test = known/new gene x known/new context | median per-gene Pearson across contexts | see below |

**CROP-1 numbers (paper)**: CROP-1 400M 0.858; Botanic-1-S DNA-only 0.529; Botanic-1-S + TF-context head 0.880 (95% CI 0.876-0.883); head sized to match CROP-1 (409M) 0.852; random-init Botanic-1-S 0.549 vs 0.782 pretrained; never-seen genes 0.530 vs 0.505 (known contexts), 0.442 vs 0.410 (new contexts). **86% of test genes are training genes**, and a 3-nearest-neighbour regression on each gene's own training labels (no DNA) gets **0.716**, beating every DNA-only baseline.

### Documented failure modes the post cites

- **TargetFinder (Xi & Beer 2018)**: random CV inflates enhancer-promoter prediction; F1 0.84 drops to 0.13 under chromosome-sorted CV. Details in [xi-beer-2018-targetfinder-leakage](./xi-beer-2018-targetfinder-leakage.md).
- **Pathogenicity predictors (Grimm 2015)**: train/test share proteins, enabling shortcut learning. Source not read (see Resources).
- **Enformer across individuals (Sasse 2023, Huang 2023)**: genome-wide correlation hides wrong-direction predictions per gene across people. Details in [sasse-2023-enformer-per-individual](./sasse-2023-enformer-per-individual.md).
- **Single-cell FMs vs linear baselines** (Nature Methods s41592-025-02772-6): cited, not read.
- **LLM analogues**: SWE-bench solutions in git history; HumanEval accepting incorrect programs.

### Conclusion (paper)
Pretrained backbones are the best DNA encoders for sequence-to-label tasks (match or beat from-scratch). The field needs a CASP-style shared evaluation; AlphaFold relied on pre-existing PDB and CASP.

## 6. Critical analysis

- Limitations (paper): single seeds with bootstrap CIs; several third-party values read from figures; PlantCAD2 conservation rescored with an unpublished method; layer selection on the test split is acknowledged in the caption.
- Weaknesses I see (my take):
  - Vendor-authored comparison: the model's authors chose the protocol, ran the baselines and report the ranking. The post's own fairness rule (same tuning budget for every model) is broken by test-split layer selection.
  - A baseline that beats every model (stop-codon 0.466) and a no-DNA kNN that beats DNA-only models (0.716) show the same thing: the post's checklist 2 is not yet applied to the third-party benchmarks it ranks on.
  - Mixed-source leaderboards (11 leaderboard values + own runs; unreleased PlantCAD2.5-L) are not reproducible end to end.
  - The post's NTv2 and NTv3 links point to the same URL; one is probably wrong.
  - The Botanic-1 technical report footnotes an evaluation-code bug that affected Sbal-test point estimates (authors say limited impact on ranking). I only saw the footnote.
- What would change my mind: the causal-variant set, candidate list and curation audit released with per-model CIs, and Sbal/22-task definitions confirmed from the full text; multi-seed re-runs of the third-party ranks.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: supports the "controls first" stance used in perturbation evals ([PerturBench](./perturbench.md), [Systema](./systema.md)) and extends it to sequence models: trivial baselines + entity-grouped splits + seed noise.
- Hypotheses worth testing:
  - **H**: on a DNA-sequence task, a k-mer / GC / random-init baseline is within seed noise of a pretrained gLM on at least one standard task. (Proposed in the roadmap under [Evaluation Science](../00-plan/roadmap.md#evaluation-science).)
  - **H**: reported gLM ranks change when the layer or probe is chosen on validation instead of test.

## 8. Related work

[Borzoi](./borzoi.md), [AlphaGenome](./alphagenome.md), [survey-transformers-genome-language-models](./survey-transformers-genome-language-models.md), [survey-tokenization-genomics](./survey-tokenization-genomics.md), [scfm-benchmark-ontology-metrics](./scfm-benchmark-ontology-metrics.md), [PEREGGRN](./peregrn-expression-forecasting-benchmark.md).

## Resources

Read depth per linked resource (so later notes do not over-trust it):

| Resource | Depth | Note |
| --- | --- | --- |
| [Causal-variants report page](https://living-models-botanic1-report.static.hf.space/causal-variants.html) | read; charts JS-rendered, numbers not seen | [note](./causal-variants-botanic1-benchmark.md) |
| [DNALLM-Mark repo](https://github.com/zhangtaolab/dnallmmark) | README read; task list and leaderboard not seen | [note](./dnallmmark.md) |
| [PlantCAD2 preprint](https://www.biorxiv.org/content/10.1101/2025.08.27.672609) | ~20% verbatim, rest model-summarised | [note](./plantcad2.md) |
| [Xi & Beer 2018](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006625) | read in full | [note](./xi-beer-2018-targetfinder-leakage.md) |
| [Sasse 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10055057/) | ~60% | [note](./sasse-2023-enformer-per-individual.md) |
| [Botanic-1 technical report v3](https://www.biorxiv.org/content/10.64898/2026.09.04.749355v3) | abstract + footnotes only | Sbal and 22 tasks unconfirmed |
| [RiceBenchmark](https://huggingface.co/datasets/ZhejiangLab/RiceBenchmark) | dataset card only; viewer fails with a CastError (mixed schemas); no split/label/metric docs; 35.6 GB; CC BY 4.0 | check the [preprint](https://sciety.org/articles/activity/10.64898/2026.04.21.719822) and GitHub repo before use |
| [PlantCAD2 zero-shot leaderboard](https://huggingface.co/spaces/plantcad/plantcad2-zeroshot-leaderboard) | not read (JS-rendered Space) | open in a browser |
| ["Running a frontier AI research lab"](https://livingmodels.substack.com/p/running-a-frontier-ia-research-lab) | read; ops post, no benchmarks or numbers | per-checkpoint eval via Slurm + Snakemake, MLflow; eval results gate which experiments run next |
| Grimm 2015 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/25684150/)), Huang 2023 ([Nat Genet](https://www.nature.com/articles/s41588-023-01574-w)), sc-FM vs linear ([Nat Methods](https://www.nature.com/articles/s41592-025-02772-6)), AgroNT ([Commun Biol](https://www.nature.com/articles/s42003-024-06465-2)) | not read (cookie gate / login redirect) | claims above come from the post only |
| [NTv3](https://www.biorxiv.org/content/10.64898/2025.12.22.695963v2), [SeiPlant](https://github.com/compbioNJU/SeiPlant), [CROP-1](https://doi.org/10.64898/2026.10.23.761389), [OneGenome-Rice](https://sciety.org/articles/activity/10.64898/2026.04.21.719822), [Botanic-1 HF Space](https://huggingface.co/spaces/living-models/botanic1-report) | not read | details from the post only |
| [Critique on X](https://x.com/CRISPR_LuCas/status/2102878373160906938), [HN thread](https://news.ycombinator.com/item?id=50636511) | not read | commentary on AI-biology claims |

# scvi-tools: a Python library for probabilistic analysis of single-cell omics data

> Gayoso A., Lopez R., Xing G., et al. *A Python library for probabilistic analysis of single-cell omics data*. Nature Biotechnology 40:163–166 (2022). DOI: 10.1038/s41587-021-01206-w · Code: github.com/scverse/scvi-tools

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Written from background knowledge; unverified numbers marked.

- **Roadmap phase(s)**: [Phase 0](../00-plan/roadmap.md#phase-0-foundations), [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: probabilistic deep generative models (scVI, totalVI, scANVI, MultiVI, CellAssign) had separate codebases. **(paper)**
- **Gap**: a shared, tested framework to build and reuse them. **(paper)**
- **Approach**: PyTorch + PyTorch Lightning + Pyro, AnnData in/out, a `BaseModelClass` and modular `VAE` building blocks (encoder, decoder, likelihood, covariates). **(paper)**
- **Results**: reimplementations match or beat original speed; a growing model zoo. **(paper)**
- **Implications**: the toolkit to extend for the Master's NB-decoder perturbation models. **(my take)**

## 1. TL;DR

- **What**: a library where each model is a VAE with a count likelihood (NB/ZINB/Poisson), batch covariates and a standard API.
- **Why it matters for the virtual cell**: scVI is the strongest classical baseline and the template for CPA, scGen-like and conditional generative perturbation models. Its NB decoder is what E0.1 tests.
- **Main claim**: a modular probabilistic framework scales to million-cell data and unifies many tasks. **(paper)**

## 2. Problem it solves

Reproducible, scalable amortized variational inference for single-cell counts.

## 3. Method

- **scVI**: z ~ N(0,I); decoder gives the NB mean as library-size × softmax(f(z, batch)); dispersion per gene; ELBO with amortized encoder. **(paper)**
- **Library size** modeled as a latent variable (log-normal prior) so depth is not confused with biology. **(paper)**
- **Conditioning**: batch as a covariate fed to encoder and decoder. Batch is *removed* by marginalizing the covariate at inference. **(paper)**
- **Related models**: scANVI (semi-supervised labels), totalVI (RNA+protein), MultiVI (RNA+ATAC), PeakVI, scArches (query mapping). **(paper)**

## 4. Data

Tutorial datasets and benchmarks, e.g. PBMC, pancreas, retina. *(unverified list)*

## 5. Evaluation and results

Benchmarked on integration (scIB) and imputation; competitive with Harmony and Seurat. **(paper)**

## 6. Critical analysis

- Limitations (paper): batch covariates must be categorical, large models need GPUs. **(paper)**
- Weaknesses I see: over-correction risk: if disease correlates with batch, conditioning on batch removes disease signal ([E1.1](../04-experiments/measurement-and-batch-effects/E1.1-integration-without-erasing-disease/README.md)). **(my take)**
- What would change my mind: integration that preserves a known disease signal at the donor level across all studies.

## 7. Relevance to my research

- E0.1 uses scVI with Poisson / NB / ZINB likelihoods. Exit check "derive the ELBO with an NB decoder" starts here.
- Hypotheses worth testing: *an NB decoder improves held-out log-likelihood over Gaussian-on-log1p, and ZINB gives no gain on UMI data* ([E0.1](../04-experiments/measurement-and-batch-effects/E0.1-count-likelihoods/README.md)).

## 8. Related work

[Scanpy/AnnData](./scanpy-anndata.md), [scPoli](./scpoli.md), [CPA](./cpa.md), [scGen](./scgen.md).

## Resources

- Docs: https://docs.scvi-tools.org

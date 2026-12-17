# STATE: Arc's set-based state-transition model for perturbations across contexts

> Adduri AK, Gautam D, Bevilacqua B, ..., Goodarzi H, Roohani YH (32 authors; list checked in Europe PMC). *Predicting cellular responses to perturbation across diverse contexts with State*. Cell 189(19):5914-5931.e20 (2026; first published 2026-08-31), DOI 10.1016/j.cell.2026.07.052, PMID 42673963 (not open access, no PMCID). Preprint: bioRxiv 10.1101/2025.06.26.661135 (2025-06-27; not retrievable, see below) · Code: [ArcInstitute/state](https://github.com/ArcInstitute/state) (weights under non-commercial license)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim. This note is **abstract-only**: the full text was not retrieved (paywall / rate limit), so no claim below comes from the methods or results sections.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only). Citation, authors and the published abstract were checked against the Europe PMC record on 2026-12-10. The Cell full text is paywalled and the bioRxiv page returned a Cloudflare challenge, which I did not work around. No methods or results section has been read.
- **Read on**: 2026-11-25; record re-checked 2026-12-10

## 1. TL;DR

- **What**: two modules: State Embedding (SE, a cell-embedding model trained on large observational data) and State Transition (ST, a transformer over *sets* of control cells that outputs the perturbed set), trained with distributional losses. **(paper / Arc materials)**
- **Why it matters for the virtual cell**: the current reference architecture: it treats a perturbation as a map between populations and explicitly targets generalization across contexts. Every thesis model must be compared to it. **(my take)**
- **Main claim**: the **published Cell abstract** says State "improved discrimination of effects on large datasets by more than 30%" and identified differentially expressed genes across genetic, signaling and chemical perturbations "with significantly improved accuracy compared with baselines", with cell embeddings trained on observational data from 167 million cells, and introduces Cell-Eval. **(paper, abstract-only)** The earlier figures in this note (~50% better discrimination on Tahoe-100M, ~2x DE-gene recovery, "first to consistently beat linear baselines") come from an Arc announcement about the preprint; they **do not match the published abstract's 30%** and should be treated as preprint-era numbers until the full text is read. **(Arc announcement, unverified)**

## Research summary

- **Context (already known)**: Perturbation models mostly act per cell and often fail to beat linear baselines on new contexts. **(paper)**
- **Gap (not known)**: Whether modeling perturbations as population-level transitions generalizes across cell contexts. **(paper)**
- **Hypothesis / what they try to determine**: That a set-based transformer over control cells, with pretrained cell embeddings, predicts perturbed distributions across contexts. **(paper)**
- **Approach (how they investigated)**: State Embedding plus State Transition trained with distributional losses on Tahoe-100M, Parse PBMC and Replogle-Nadig, evaluated with Cell-Eval. Cell text not retrieved. **(paper / Arc materials)**
- **Results (what they found)**: Arc reports ~50% better perturbation discrimination and ~2x DE-gene recovery on Tahoe-100M; not checked against the Cell paper. **(Arc announcement)**
- **Implications (what it means)**: Reference architecture to beat, but gains need checking after removing average perturbation effects. **(my take)**

## 2. Problem it solves

Perturbation responses are heterogeneous and context-dependent; per-cell models ignore population structure and fail on new cell lines. **(paper)**

## 3. Method

ST: bidirectional transformer over a sampled set of control cells + perturbation embedding, trained with MMD/energy-type distribution loss; SE: pretrained cell embeddings (~167M observational cells) used as input/output space. Details from Arc materials, abstract-level. **(paper)**

## 4. Data

Tahoe-100M (drugs × 50 cancer lines), Parse PBMC cytokines, Replogle-Nadig Perturb-seq; >100M perturbed cells total. **(Arc announcement; not in the published abstract, which mentions only the 167M observational cells)**

## 5. Evaluation and results

Cell-Eval suite (DE overlap, perturbation discrimination, Pearson Δ); compared with linear and mean baselines. Exact Cell numbers not retrieved (403).

## 6. Critical analysis

- Limitations (paper): not retrieved.
- Weaknesses I see (my take): gains are largest on Tahoe, where many drugs share generic responses; whether they survive Systema-style residualization is the key question. Non-commercial license limits reuse. **(my take)**
- What would change my mind: STATE failing to beat a linear model on held-out *cell lines* in Replogle after residualization.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: the strongest RNA-only baseline for E4.1; STATE's 'context' is only the control-cell set, so H1 is precisely 'STATE + ATAC > STATE'. **(my take)**
- Hypotheses worth testing (each could become an experiment in `../04-experiments/`): (1) *H*: adding ATAC-derived embeddings to ST's control-set tokens lowers E-distance on held-out contexts in Perturb-multiome; falsified if paired Wilcoxon p > 0.05. (2) *H*: STATE's DE-recovery advantage drops by >50% after removing the average perturbation effect (E4.4).

## 8. Related work

LPM ([note](large-perturbation-model-lpm.md)), X-Cell ([note](x-cell.md)), SCALE ([note](scale-transport.md)), CellFlow.

## Resources

- Arc manuscript page: https://arcinstitute.org/manuscripts/State
- Repo: https://github.com/ArcInstitute/state

## Verification note (2026-12-10)

- Confirmed from the Europe PMC abstract: State is trained on single-cell data to predict perturbation effects across sets of cells; >30% better discrimination on large datasets; better DE-gene identification across genetic, signaling and chemical perturbations; embeddings from 167M observational cells identify strong perturbations in contexts with no observed perturbations; Cell-Eval is introduced. **(paper, abstract-only)**
- **Not verified**: the ">100M perturbed cells" training figure; the Tahoe, Parse and Replogle-Nadig dataset list; any claim about the decoder. A table I am working from mentions a concurrent 2026 audit reporting a low-rank attention bottleneck in the decoder; I have found no source for it in this repo or in what I could read, so it is **unverified** and is not used as evidence here.

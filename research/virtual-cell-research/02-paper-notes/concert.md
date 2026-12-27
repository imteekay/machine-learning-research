# CONCERT: niche-aware perturbation responses in spatial transcriptomics

> Lin X., Kong Z., Fu B., Ghosh S., Kellis M., Zitnik M. *CONCERT predicts niche-aware perturbation responses in spatial transcriptomics*. bioRxiv 2025.11.08.686890 (2025). Code: github.com/mims-harvard/CONCERT (MIT; data/checkpoints on request).

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Read the GitHub README (summary-level), not the paper; no metric values are given there.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed (README level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: perturbation models are mostly dissociated; tissue context shapes response. **(README)**
- **Approach**: niche-aware generative model: a Gaussian-process VAE learns spatial kernels; each perturbation gets a spatial effect field plus a gain that sets how strongly the local microenvironment reshapes the response; temporal variant for time courses; decoder separates basal expression from perturbation terms. **(README)**
- **Data**: SPAC-seq CRISPR screen (hundreds of knockouts; five sections within-niche), Perturb-map lung tumor sections, MERFISH colitis (DSS) time course, brain stroke sections, Perturb-FISH for interpretability. **(README)**
- **Results**: "outperforms" dissociated counterfactual models, spatial perturbation models and neighbor-averaging on response magnitude and gene ranking (no numbers); reconstructs the colitis time course (day-9 peak, resolution by day 21) at unmeasured timepoints; predicts stroke responses under lesion sizes and 3D geometries photothrombosis cannot produce; imputation vs Tangram, SpatialScope, SpaIM. **(README)**
- **Implications**: the closest prior to the PhD spatial hypothesis. **(roadmap)**

## 1. TL;DR

- **What**: spatial counterfactual perturbation model.
- **Why it matters for the virtual cell**: it operationalizes "context changes response" with a learnable niche gain.
- **Main claim**: niche-aware models predict perturbation responses better than isolated-cell ones. **(README)**

## 2–5. Problem, method, data, results

As above.

## 6. Critical analysis

- Limitations (README): needs a CUDA GPU (pinned CUDA 11.8, no Blackwell); data and checkpoints on request; model directories duplicated. **(README)**
- Weaknesses I see: no numbers visible; "outperforms" needs mean/neighbor-averaging baselines under Systema-style correction; few perturbation datasets with true spatial context. **(my take)**
- What would change my mind: a held-out-section test where niche gain explains response variance beyond cell type.

## 7. Relevance to my research

- Baseline/related work for [E5.1](../04-experiments/spatial-and-tissue/E5.1-niche-context/README.md) and E5.2.
- Hypotheses worth testing: *the niche-gain term is larger at tissue borders than in homogeneous interiors* (the PhD hypothesis).

## 8. Related work

[Nicheformer](./nicheformer.md), [scVIVA](./scviva.md), [NicheCompass](./nichecompass.md).

## Resources

- https://github.com/mims-harvard/CONCERT

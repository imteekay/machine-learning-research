# CausalGRN: causal gene regulatory networks from single-cell CRISPR screens (abstract only)

> Yu B, Liu D, Qi G, Huangfu D, Hsu L, Shojaie A, Sun W. *CausalGRN: deciphering causal gene regulatory networks from single-cell CRISPR screens*. bioRxiv preprint, first published 2025-12-31, DOI [10.64898/2025.12.30.692369](https://doi.org/10.64898/2025.12.30.692369) (v1 per the tracker link), not peer-reviewed. Europe PMC preprint record PPR1229534 (not open access in Europe PMC, no PMCID). Code: [yub-hutch/CausalGRN](https://github.com/yub-hutch/CausalGRN) (link from the Virtual Cell Lab tracker; **not inspected, not run**).

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim. **This note is abstract-only.** The abstract and metadata come from the Europe PMC preprint record. The bioRxiv full-text page is behind a Cloudflare challenge, which I did not work around, so no methods, data, baselines, metrics or results were read.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a framework that infers a causal gene regulatory network from single-cell CRISPR screens in three steps: correct spurious partial correlations in sparse scRNA-seq with an "adaptive thresholding correction" to get an undirected graph, orient the graph with observed perturbation outcomes, then predict the downstream effects of unseen perturbations by propagating through the directed network. **(paper, abstract-only)**
- **Why it matters for the virtual cell**: a graph-based, interpretable alternative to deep perturbation models, with the same unseen-perturbation target. **(my take)**
- **Main claim**: it "substantially outperforms existing approaches" in network reconstruction accuracy and unseen-perturbation prediction across simulations and "diverse experimental datasets". **(paper, abstract-only)** The comparators, datasets, metrics, margins and any uncertainty are **unverified**.

## Research summary

- **Context**: large single-cell CRISPR screens could map causal GRNs, but scRNA-seq outputs are hard to turn into reliable causal conclusions. **(paper, abstract-only)**
- **Approach**: see TL;DR. **(paper, abstract-only)**
- **Results / implications**: not read. The abstract's claims are the authors' and are not checked here.

## 6. Critical analysis

- **Limitations**: none read.
- **Questions I would ask of the full text (my take)**: what assumptions does orientation by perturbation outcomes need (causal sufficiency, acyclicity, perfect interventions; compare [causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md))? Which baselines were used, and does the comparison include observational and DE-based rankings, which [CausalBench](https://arxiv.org/abs/2210.17283) found hard to beat? Is "network propagation" prediction compared with a mean or linear baseline on unseen perturbations ([deep-learning-vs-linear-baselines](deep-learning-vs-linear-baselines.md))?

## 7. Relevance to my research

- It is the third graph-first method in this table next to [lcd-clipr-latent-causal-diffusions](lcd-clipr-latent-causal-diffusions.md) (direct effects from a learned drift). A fair comparison needs both on one dataset with ground truth; no such evidence exists here. **(my take)**
- No hypothesis stated: with abstract-only access I cannot form a falsifiable one beyond what the full text would let me specify.

## Resources

- [bioRxiv DOI](https://doi.org/10.64898/2025.12.30.692369) · [code](https://github.com/yub-hutch/CausalGRN) · [Virtual Cell Lab tracker entry](https://github.com/xianglin226/Benchmarking-Single-Cell-Perturbation)

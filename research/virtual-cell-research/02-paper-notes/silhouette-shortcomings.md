# Shortcomings of silhouette in single-cell integration benchmarking

> Rautenstrauch P., Ohler U. *Shortcomings of silhouette in single-cell integration benchmarking*. Nature Biotechnology 44(6):954–958 (2026), Brief Communication. DOI: 10.1038/s41587-025-02743-4 · Preprint: *Metrics Matter: Why We Need to Stop Using Silhouette in Single-Cell Benchmarking* (bioRxiv 2025.01.21.634098)

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Source read: the bioRxiv preprint text, through the fetch tool's extraction (not the PDF, not the supplement). The Nature Biotechnology version is paywalled and was not read, so numbers or claims may differ from the published version. The paper reports mostly figures; no numeric score tables were visible to me.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (preprint main text via fetch tool; supplement and published version not read)
- **Read on**: 2026-11-30

## Research summary

- **Context**: single-cell data now mix sites, donors and technologies, which creates *nested* batch effects (samples within a group look more alike than samples across groups). Integration benchmarks score batch removal and bio-conservation, and silhouette metrics (scib "Batch ASW", cell-type ASW) became the dominant choice for both. **(paper)**
- **Gap**: whether silhouette can score batch removal when batches are nested. **(paper)**
- **Approach**: simulated data (Splatter) with five scenarios (strong, intermediate, mild nested batch effect, none, overcorrected) and real NeurIPS 2021 BMMC Multiome RNA with four integration levels (none, batch-aware HVG, liam default, liam with adversarial scaling 5). Four batch metrics (Batch ASW, iLISI, CiLISI, BRAS) and four bio-conservation metrics (cLISI, cell-type ASW, NMI, ARI). **(paper)**
- **Results**: Batch ASW returned near-maximal, nearly identical scores across all simulated scenarios, including the overcorrected one, and on the real subset it favored the less-integrated solutions. CiLISI paired with ARI, and the proposed BRAS, ranked scenarios correctly and flagged overcorrection. Cell-type ASW discriminated poorly (non-convex clusters under strong batch effects). **(paper)**
- **Implications**: do not use silhouette to score integration. Pair local batch mixing (CiLISI/iLISI/kBET) with cell-type-level ARI/NMI, always include an unintegrated baseline, and look for metric outliers before averaging into one score. **(paper)**

## 1. TL;DR

- **What**: a critique showing silhouette-based batch metrics are structurally unable to measure batch removal under nested batches, plus two replacements (CiLISI and BRAS).
- **Why it matters for the virtual cell**: integration rankings decide which pooled data a model trains on and which backbone gets chosen. A metric that rewards poor integration corrupts both.
- **Main claim**: "silhouette-based integration metrics are inadequate and should not be used to evaluate integration." **(paper)**

## 2. Problem it solves

Silhouette compares a cell's mean distance to its own cluster (a_i) with its mean distance to the *nearest other* cluster (b_i). With batch labels as clusters, the nearest other "cluster" can be a sample from the same group, so the score sits near 0 (good mixing) even when the whole group is separated from the others. The metric can reach its maximum regardless of true integration quality, and the flaw is in the definition, so it applies to every silhouette-based batch metric. **(paper)** Also, averaging in scIB-style overall scores lets one unreliable metric inflate a method's total. **(paper)**

## 3. Method

- Simulation design: four samples, three cell types, two groups, no integration applied; the varying batch strength stands in for integration success, so the correct metric ranking is known by construction. **(paper)**
- CiLISI: iLISI computed per cell type, which accounts for cell-type imbalance. Implemented by the authors. **(paper)**
- BRAS (batch removal adapted silhouette): b_i becomes the mean distance to any other cluster (default) or the furthest cluster (variant); uses absolute silhouette values and cosine distance, which the authors found more discriminative than Euclidean. **(paper)**
- Metrics scaled to 0–1; ARI/NMI computed on Leiden clusters with the resolution optimized. **(paper)**

## 4. Data

Splatter v1.26.0 simulations (five scenarios); NeurIPS 2021 BMMC Multiome (RNA only), four-sample, two-site subset relabeled Samples 1–4 for the main figure; full dataset in the supplement (not read). **(paper)** No new dataset for [datasets](../03-data/datasets.md).

## 5. Evaluation and results

Qualitative: score trajectories across scenarios/integration levels. Batch ASW flat and near maximal across scenarios; CiLISI+ARI and BRAS track the known order and show the overcorrection signature (high batch removal, low bio-conservation). I did not see numeric tables. **(paper)** Baselines: the unintegrated case is the reference; there is no baseline in the sense of competing metrics beyond iLISI/CiLISI/BRAS.

## 6. Critical analysis

- Limitations (paper): simplified simulation (four samples, three cell types); real-data demo is a small subset of one dataset type (RNA, NeurIPS); ARI/NMI depend on tuning the clustering resolution; BRAS and CiLISI are new and not independently validated; preprint at the time of reading.
- Weaknesses I see (my take): local-mixing metrics (iLISI/kBET/CiLISI) depend on neighborhood size and kNN construction, which the paper does not sweep in what I read. The "ground truth" ranking of scenarios assumes the unintegrated, strong-effect case is always worse, which is true in the simulation but not guaranteed when batches carry biology (compare [drifting islands](./drifting-islands-embedding-metrics.md), which argues the reverse risk, over-mixing).
- What would change my mind: a real nested dataset where silhouette-based scores agree with an independent downstream outcome (e.g. held-out-study label transfer) better than CiLISI does.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: E1.1 and E2.5 both rank integrations/embeddings; their metric must not be silhouette-only.
- Hypotheses worth testing:
  - **H1 (extends E1.1)**: on a public multi-site atlas (HLCA subset or NeurIPS BMMC), the rank order of 5 integrators (PCA, Harmony, scVI, scANVI, scPoli) by Batch ASW differs from the order by CiLISI, and the CiLISI order matches held-out-study cell-type label-transfer accuracy better (Spearman). Null: both orderings track label transfer equally.
  - **H2 (extends E2.5)**: Batch ASW of zero-shot scFM embeddings (Geneformer, scGPT) is within 0.05 of scVI while CiLISI separates them by more than 0.2. Null: the two metrics give the same gap.
  - **H3**: replicating the simulation (Splatter, overcorrected case) shows Batch ASW does not drop for a "collapse everything to one point" embedding. If it does drop, my implementation differs from the paper.

## 8. Related work

[Informed batch correction](./informed-batch-correction.md), [drifting islands of embedding metrics](./drifting-islands-embedding-metrics.md), [scIB-E](./scib-e-intra-celltype-conservation.md), [batch effects in scFMs](./batch-effects-scfm-barrier.md).

## Resources

- https://doi.org/10.1038/s41587-025-02743-4 · https://www.biorxiv.org/content/10.1101/2025.01.21.634098

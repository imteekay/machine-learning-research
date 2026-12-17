# Systematic benchmark of spatially variable gene (SVG) detection methods

> Li Z., Patel Z. M., Song D., Yasa S. N., Cannoodt R., Yan G., Li J. J., Pinello L. *Systematic benchmarking of computational methods to identify spatially variable genes*. Genome Biology 26:285 (2025). DOI: 10.1186/s13059-025-03731-2 (open access; PMC12445034) · Hosted: openproblems.bio/results/spatially_variable_genes

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read from the Europe PMC full-text XML (about 67,000 characters). Supplementary tables (S1–S4) and figures were not available; per-method numbers beyond those quoted in the text are unknown.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling), [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context) (spatial ATAC), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (main text; supplement not seen)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: 14 SVG methods benchmarked on 96 spatial datasets with six metric families (ranking accuracy, classification, p-value calibration, scalability, downstream spatial-domain clustering, spatial ATAC applicability). **(paper)**
- **Why it matters for the virtual cell**: SVGs are the standard "spatial signal" label; if spatial FMs or niche models claim to capture spatial structure, SVG-style ground truth with realistic simulation and a calibration check is a template for testing it, and Moran's I is a baseline any spatial model must beat.
- **Main claim**: SPARK-X is best on average across metrics, Moran's I is a strong and under-used baseline, most methods are poorly calibrated, and SVP detection for spatial ATAC is unsolved. **(paper)**

## 2. Problem it solves

No ground truth exists in real tissue, and earlier simulations used predefined clusters or a few geometric patterns, inflating performance. The authors treat SVG detection as continuous gene ranking, not binary classification. **(paper)**

## 3. Method

- Simulation: scDesign3 fits a GP expression model of each gene as a function of space, shuffles mean parameters to create a non-spatial model, and mixes the two to produce genes of graded spatial variability. 50 real datasets across nine technologies and 18 tissue types serve as references. **(paper)**
- Metrics: Kendall correlation between estimated and true spatial variability (ranking), auPRC (classification), K-S distance of null p-values from uniform (calibration, via shuffled spots on Visium olfactory bulb and Xenium colon), memory and time over 100 to 40,000 spots (100 genes), downstream clustering. **(paper)**
- Downstream: top 2,000 SVGs vs 2,000 HVGs as features for Leiden, BayesSpace and Banksy on 32 annotated samples (DLPFC 12, OSCC 12, HER2 8), scored with ARI by rank within sample-algorithm; spatial ATAC (mouse embryo E12.5, E13.5, E15.5) scored by CHAOS (spatial continuity; no ground truth), top 20,000 peaks, all-peaks baseline. **(paper)**

## 4. Data

50 simulated datasets from real references (96 datasets in total counting the 32 domain-annotated and spatial ATAC sets plus others per the abstract; the breakdown to exactly 96 was not itemized in what I read). DLPFC (Visium, manual layers L1–6 and WM), HPV-negative OSCC, HER2-positive breast tumors, spatial ATAC-seq mouse embryo. **(paper)** For [datasets](../03-data/datasets.md): DLPFC with layer labels is the standard domain-detection set.

## 5. Evaluation and results

- Ranking: SPARK-X mean Kendall 0.88, SpatialDE2 0.81, nnSVG 0.80, Moran's I 0.76 (fourth). SPARK-X also top in auPRC. Methods fail on different patterns: SPARK-X, nnSVG, Moran's I and Spanve are weak for genes expressed in a small area, SpatialDE2, SPARK and Sepal are strong there but weak on another pattern. **(paper)**
- Calibration: only SPARK and SPARK-X give well-calibrated p-values. Six methods (SpatialDE, Spanve, SOMDE, scGCO, nnSVG, BOOST-GP) are over-conservative; four (SpaGFT, GPcounts, SpaGCN, Moran's I) are anti-conservative per the text. Recommendation: select a top-k by score rather than by p-value. **(paper)**
- Scalability: SOMDE best, then SPARK-X; SPARK needed about 250 GB at 20,000 spots and SpatialDE about 150 GB at 40,000; BOOST-GP took 3 days at 15,000 spots. **(paper)**
- Domain detection: most SVG sets beat HVGs; Moran's I best (mean rank 6.5), then SpatialDE2 (6.6), nnSVG (6.8); SpaGCN, scGCO, BOOST-GP, SOMDE, Sepal did not beat HVGs. **(paper)**
- Spatial ATAC: SpatialDE2 mean CHAOS 0.104, all peaks 0.105, so specialized SVP methods are needed. **(paper)**
- Overall average rank: SPARK-X 4.3, SpaGFT 5.4, Moran's I third. **(paper)**
- Baseline: HVG (domain detection) and Moran's I; simple baselines are included.

## 6. Critical analysis

- Limitations (paper): rotation invariance and sensitivity to tissue orientation not evaluated; spatial ATAC has no ground truth (CHAOS is a proxy); spatial proteomics not covered; each simulation is only as realistic as scDesign3.
- Weaknesses I see (my take): (a) the true-spatial-variability label is the simulator's GP-mixing weight, so methods using GP kernels (SPARK-X, SpatialDE2) are close to the generating model, an advantage that may not carry to real tissue; (b) ARI against manual layer annotations rewards methods that recover annotated layers, not novel spatial structure; (c) the rank aggregation averages quantities of different meaning (accuracy, calibration, memory); (d) Kendall 0.88 vs 0.76 gaps are not accompanied by uncertainty in the text I read.
- What would change my mind: the ranking holds on data with an independent ground truth (e.g. genes with known zonation, such as liver zonation markers or cortical layer markers).

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): E5.1/E5.4 (spatial context, masked-spot prediction) need a spatial-signal baseline; Moran's I is cheap, and the calibration protocol (shuffle spots, K-S distance) is a template for null tests of any spatial model score.
- Hypotheses worth testing (public: DLPFC Visium, 12 samples):
  - **H1**: Moran's I computed on a kNN spatial graph for 2,000 top-scoring genes yields higher Leiden ARI on DLPFC than HVGs in at least 9 of 12 samples. Null: under 7 of 12.
  - **H2 (null test for spatial embeddings)**: for Novae or Nicheformer embeddings of DLPFC, the Moran's I of embedding dimensions drops to the shuffled-spot null level when spot coordinates are permuted; if it does not drop, the embedding's spatial structure comes from expression alone. Null: remains above the shuffled null.
  - **H3**: top-2,000-by-score selection and p-value-threshold selection of SVGs give different downstream ARI for nnSVG (over-conservative) but not for SPARK-X (calibrated). Null: equal.

## 8. Related work

[SAFFRON spatial FM evaluation](./spatial-fm-multiscale-evaluation.md), [Novae](./novae.md), [Nicheformer](./nicheformer.md), [Spatial omics ML/DL review](./ml-dl-spatial-omics-review.md), [harmonised benchmarking of FMs](./harmonised-benchmarking-fms-sc-spatial.md).

## Resources

- https://link.springer.com/article/10.1186/s13059-025-03731-2 · https://pmc.ncbi.nlm.nih.gov/articles/PMC12445034/ · https://openproblems.bio/results/spatially_variable_genes

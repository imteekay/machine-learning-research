# SCENIC+: enhancer-driven GRN inference from single-cell multiome

> Bravo González-Blas C., et al. *SCENIC+: single-cell multiomic inference of enhancers and gene regulatory networks*. Nature Methods (2023). DOI: 10.1038/s41592-023-01938-4 · PMC10482700 · Code: https://github.com/aertslab/scenicplus

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Source: PMC full text, first ~100k of ~273k characters; benchmark details after the time/memory analysis not read. Repo not opened. Full author list not captured.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: read (main text; Methods partly)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: Pipeline that infers eRegulons (TF, target regions, target genes) from joint scATAC and scRNA, in three steps: pycisTopic (candidate enhancers), pycisTarget (motif enrichment), and gradient-boosting links. (paper)
- **Why it matters for the virtual cell**: It supplies the regulatory priors (TF to enhancer to gene) that multiome-aware models need, and is the reference eGRN method to compare learned attention or embeddings against. (my take)
- **Main claim**: Outperforms CellOracle, Pando, SCENIC, FigR and GRaNIE on a set of ENCODE-cell-line benchmarks, and recovers known regulators across PBMC, melanoma states, cortex and Drosophila eye. (paper)

## 2. Problem it solves

(paper) Linking TFs to enhancers and genes jointly, using more than 30,000 motifs, with cell-type-specific eRegulons rather than expression-only regulons.

## 3. Method

- Candidate enhancers from differentially accessible regions and topics (topics reported more enriched for functional enhancers than DARs). (paper)
- Motif enrichment via cisTarget (ranking-recovery) and DEM (Wilcoxon); both reported to beat Homer. Motif collection from 29 sources, clustered; covers 1,553 human, 1,357 mouse, 467 fly TFs. (paper)
- eRegulons from TF expression, binding-site accessibility, and gene expression; GRNBoost2-style importance scores. Extras: Boolean GRN simulation of TF knockdown, and GRN velocity. (paper)

## 4. Data

(paper) PBMC multiome (9,409 cells); eight ENCODE cell lines (simulated multiome); melanoma, nine cell lines (936 pseudo-multiome cells); mouse cortex (19,485 cells) and human cortex (84,159 cells); Drosophila eye-antennal disc (3,104 pseudocells); mouse OPC to oligodendrocyte (4,435 cells). Accessions not captured.

## 5. Evaluation and results

- ENCODE: only method to separate all cell lines in PCA of regulon scores; best precision and recall against 157 TF-knockdown gene sets; region-to-gene links averaged correlation 0.25 with Hi-C; expression prediction correlation averaged 0.61. (paper)
- Melanoma: in silico SOX10 knockdown shifts cells toward a mesenchymal-like state, consistent with SOX10 knockdown RNA-seq. (paper)
- Baselines are other GRN tools; no deep-learning or mean-baseline comparison. (paper/my take)

## 6. Critical analysis

- Limitations (paper): no standardized ground truth; knockdown gene sets include indirect effects; Hi-C resolution limited; biased toward activation, weaker for repressors; very small datasets (80 cells) perform poorly.
- Weaknesses I see (my take): knockdown-set benchmark is partly circular with the motif and expression evidence; simulated multiome for ENCODE lines may flatter methods; perturbation simulation is shown only qualitatively in melanoma.
- What would change my mind: eRegulon-based prediction of held-out CRISPR perturbation effects beating a ridge baseline on TF expression.

## 7. Relevance to my research

- Phase 3 multi-omics context: do regulatory priors help perturbation prediction?
- Mini-experiments:
  1. Use SCENIC+ eRegulons from public 10x PBMC multiome as the gene-set prior for a GEARS-style graph on a perturbation dataset. Falsifiable: no gain over GO-graph or random graph on held-out perturbations.
  2. Test the activator bias: for TFs with known repressor roles in ENCODE knockdown sets, the fraction of correctly signed predicted targets is not above 50%.
  3. Shuffle region-to-gene links within TAD-sized windows; falsifiable: knockdown-set precision does not drop, meaning the enhancer layer adds nothing over TF-gene links.

## 8. Related work

[CellOracle](celloracle.md); [CellRank 2](cellrank-2.md); [chromBERT](chrombert.md); [perturb-multiome](perturb-multiome.md); [GET](get-general-expression-transformer.md).

## Resources

- Code/docs: https://github.com/aertslab/scenicplus · https://scenicplus.readthedocs.io
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC10482700

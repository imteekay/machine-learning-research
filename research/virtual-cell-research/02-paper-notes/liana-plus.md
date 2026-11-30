# LIANA+: all-in-one framework for cell-cell communication inference

> Dimitrov D., et al. *LIANA+ provides an all-in-one framework for cell–cell communication inference*. Nature Cell Biology 26(9):1613–1622 (2024). DOI: 10.1038/s41556-024-01469-w · PMC11392821 · Code: https://github.com/saezlab/liana-py

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Source: PMC full text, first ~100k of ~171k characters; supplementary notes not read. Repo not opened. Full author list not captured.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: read (main text; supplement not read)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: A scalable framework re-implementing ligand-receptor (LR) methods with a consensus, plus spatial local and global metrics (MISTy-based), cross-condition analysis (PyDESeq2, Tensor-cell2cell, MOFA+), and causal sub-networks (CORNETO) linking CCC to TFs; built on OmniPath and BioCypher. (paper)
- **Why it matters for the virtual cell**: A tissue-level virtual cell needs a cell-cell signalling layer; LIANA+ is the standard, and its own admissions show that LR-based ground truth is weak. (my take)
- **Main claim**: One integrative framework covers single-cell, spatial and multi-omic CCC; spatially agnostic LR predictions only weakly reflect co-localization. (paper)

## 2. Problem it solves

(paper) Fragmented CCC tools, inconsistent prior knowledge resources, and lack of spatial and multi-omic (including metabolite) support.

## 3. Method

(paper) Eight LR methods in the legend (the Results text says nine; unresolved in what I read) plus consensus. Spatial local: eight metrics, default spatially weighted cosine similarity, Gaussian weights (bandwidth 150, cutoff 0.1). Global: MISTy multi-view random forests. Interactions in under 10% of spots or cells are filtered by default. Knowledge: OmniPath, MetalinksDB, CollecTRI.

## 4. Data

(paper) Murine Parkinson's model (three mice, MALDI-MSI metabolomics plus Visium); human myocardial infarction (28 Visium slides, 29 snRNA samples); breast cancer Visium (four slides); five slide-tags datasets; five cross-condition atlases; six heart failure atlases.

## 5. Evaluation and results

(paper) Runtime tested on simulated data of 1,000 to 100,000 cells. Co-localization against slide-tags snRNA as indirect ground truth: spatially agnostic LR predictions weakly reflect it. Condition classification with random forest AUROC and weighted F1. Integration of single-cell and spatial data improved prediction reliability across heart failure atlases. Exact metric values were not captured.

## 6. Critical analysis

- Limitations (paper): prior knowledge limited and biased; dissociated data capture co-expression, not protein or function; spatial data capture only co-localization; systematic benchmarks are pending for lack of ground truth; hypothesis generation tool.
- Weaknesses I see (my take): no causal validation of inferred interactions; consensus of methods that share inputs may inflate agreement.
- What would change my mind: perturbation of a ligand (CRISPR or knockout) recovering the predicted downstream receiver-cell response.

## 7. Relevance to my research

- Mini-experiments:
  1. On a public slide-tags or Visium dataset, compare LR scores for contact-dependent vs secreted pairs against distance; falsifiable: secreted pairs show no weaker distance decay than contact pairs.
  2. Use CCC scores as input features to predict held-out cell-type composition shifts in the heart atlas; falsifiable: no gain over cell-type proportions alone.
  3. Check whether a spatial scFM embedding ([Nicheformer](nicheformer.md)) neighbor-averaged recovers the same top LR pairs as LIANA+ local metrics (rank overlap not above random-pair null).

## 8. Related work

[CellChat-style CCC in Einstein-Siemens](einstein-siemens-cci.md); [NicheCompass](nichecompass.md); [scviva](scviva.md); [CINEMA-OT](cinema-ot.md).

## Resources

- Code/docs: https://github.com/saezlab/liana-py · https://liana-py.readthedocs.io
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11392821

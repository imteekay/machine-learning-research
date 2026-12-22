# Virtual Cell Foundation

- What made AI Virtual Cell possible:
  - Measuring (Single-Cell Sequencing): Captures snapshots of RNA expression — the dynamic "language" of the cell—one cell at a time.
  - Changing (CRISPR Perturbations): Allows precise genome-wide edits, turning individual genes on or off to observe how the cell responds.
  - Understanding (AI Models): Uses foundation models trained on cellular RNA data to predict how cells behave and evolve.
  - e.g. of a perturbation via CRISPR: Virtual cell-based engineering could enable targeted modifications (turning genes on and off) to pancreatic beta cells to create individualized beta cell replacement therapies for type 1 diabetes. [1]
- Virtual cells enable:
  - Virtual patient simulation: Simulating first is the gold standard, where complex simulations guide investment decisions prior to real-world manufacturing.
  - Virtual patient (trillion cells) -> virtual cell (single cell)
  - Many diseases are caused by cells behaving abnormally
  - Virtual experimentation: single-cell perturbation - understanding how the effects of an intervention propagate throughout the cell
  - Virtual cell models to simulate, predict, and steer cell behavior: a representation model that simulates the biological functions and interactions of a cell
- Virtual cell multimodality: DNA defines potential, RNA captures active instructions, proteins execute function, and imaging shows spatial structure
  - Proteins -> Complexes -> Pathways -> Cells
  - DNA: 1D sequences
  - RNA/protein expression: sparse high-dimensional count matrices
  - Microscopy: spatial 2D/3D images
  - Metabolic/Signaling networks: dynamic graphs
  - Foundation models integrates heterogeneous and partially overlapping data
  - Types of behaviors and dynamics: cell division, cell differentiation, cell migration, response to extrinsic and intrinsic perturbations
- Cell Biology Representations (modalities)
  - Different scales: temporal (time) and spatial (size) scales
  - The importance of good datasets: fit-for-purpose datasets were the primary driver of rapid innovation (e.g. ImageNet/AlexNet, Internet/LLMs, PDB/AlphaFold)
  - Each foundation model (of each scale) learns its own distinct UR
    - Because there is a hierarchical linking, the lower scale is aggregated and fed into the next higher scale (e.g., molecular interactions feed into cell states, and cell states feed into tissue-level multicellular organizations)
    - Multi-modal integration: bridge different dataset modalities within the same and across scales (same biological sample, tissue slice, or individual cell) — the model learns how the different modalities overlap
  - **Molecular**: genomics, phenotypic information, DNA, RNA, and proteins — molecules and their structures found within individual cells
  - **Cellular**: spatial molecular localization and quantity - individual cells, as spatial collections of those interacting molecules and structures
    - Measurements: transcriptome (single-cell RNA sequencing), chromatin accessibility (scATAC-seq), chromatin modification, transcription factor binding, and proteome
    - Imaging technologies measure cell morphology at subcellular resolution:
      - Live-cell imaging: proteins in living cells
      - Cryoelectron microscopy: biomolecular structures
      - Super-resolution microscopy: molecular processes
  - **Multicellular**: spatial information - how individual cells interact with one another and the non-cellular environment in a tissue (spatial proximity, combine into tissues, organs, and whole organisms)
- Virtual cell state: proteins, lipids, ions
  - We can't measure the whole complexity of a cell
  - We use the central dogma of molecular biology: DNA -> RNA -> Proteins 
    - We can measure RNA (RNA-seq (RNA sequencing))
    - We can measure Proteins
  - In cells, complex behavior emerges from a myriad of molecular interactions [1]
- How to build virtual cells
  - Sequence the smalles organisms (Mycosplasma bacterium)
  - Simulate the behavior of each of the ~600 genes estimated to be in the genome
  - Model DNA, RNA, Protein -> Molecular representation -> Cellular representation -> Multicellular representation
  - Two main components
    - A universal multi-modal multi-scale biological state representation
    - A set of VIs (Virtual Instruments), which are neural networks that manipulate or decode these representations.
  - UR (Universal Representation) is the output of an AIVC: an embedding
  - VI (Virtual Instrument) is a neural network that takes a UR and produce a desired output
    - **Decoder VIs**: take a UR as an input and produce human-understandable output, for example, a cell type label or a synthetic microscope image
      - **Classification**: Predicting discrete labels, such as cell types, tissue states, or disease presence.
      - **Regression & Property Prediction**: Estimating continuous values or structural properties, such as specific gene expression levels, protein structures, or drug responses.
      - **Reconstruction**: Generating synthetic readouts, such as a simulated fluorescence microscope image or single-cell transcriptomes from label-free imaging.   
    - **Manipulator VIs**: take a UR as an input and produce another UR as an output, for example, an altered cell state after perturbation
      - **Perturbation Simulation**: Predicting how a cell's UR shifts after applying a chemical drug or a genetic mutation (like a CRISPR knockout).
      - **Dynamic Trajectories**: Modeling temporal biological processes, such as cell differentiation, division, or migration from a progenitor state to a mature state.
  - Any built VI can be shared with the community and be reused by different teams
- ML Architectures
  - Vision transformers and CNNs are widely applicable to biological images
  - Autoencoders and transformers have been successfully applied for learning representations for sequence based data
- Spatial Biology
  - Cancer biology: immune resistance must be understood in the spatial context of the cellular neighborhood to identify the specific cell states and gene signatures involved
  - Malignant cells within a tumor can engage in active immune evasion by either blocking immune infiltration,133 evading immune recognition, or dampening immune cell function.

## Generalization

### Biological modalities

| Modality Layer | Primary Architectures & Encoders | Core Biological Domain | What it Contributes to the Virtual Cell |
| --- | --- | --- | --- |
| **Genomics & Epigenetics** | Sequence transformers (Enformer, Borzoi), genomic DNA encoders | Regulatory access & chromatin state | Governs non-coding DNA rules, enhancer-promoter looping, and whether target genes are physically accessible for transcription. |
| **Proteins** | Protein language models (ESM, AlphaFold 3, Boltz-1/1x, Evoformer) | Structural physics & 3D binding | Predicts 3D folding, binding pocket geometries, mutation impacts, and target interaction sites (MIT-licensed cofolding + inference-time physical steering via [Boltz-1](../02-paper-notes/boltz-1.md)). |
| **Small Molecules** | Graph Neural Networks (GNNs), chemical language models (SMILES/SELFIES transformers) | Chemical space & pharmacophores | Represents chemical structures, functional groups, and binding affinity to candidate target proteins. |
| **Post-Translational Cascade** | Biochemical network models, phosphorylation encoders | Instantaneous signaling dynamics | Captures rapid, non-transcriptional biochemical events (seconds-to-minutes scale) such as kinase inhibition, degradation, and protein activation. |
| **Single-Cell Expression** | Single-cell foundation models (scBERT, Geneformer, Gene-space transformers) | Cell state & gene co-expression | Maps steady-state transcriptomic landscapes (scRNA-seq), cell-state transitions, and cell fate trajectory manifolds. |
| **Cellular Networks & Spatial TME** | Graph Neural Networks, Spatial transformers (10x Visium, Xenium, MERFISH encoders) | Biochemical conservation & microenvironment | Models gene regulatory networks (GRNs), protein-protein interaction (PPI) topology, and cell-to-cell paracrine signaling across physical tissue coordinates. |

Foundation models approach generalization compositionally: learn independent representations of the drug's chemical features, its protein target's 3D structure, and the target cell's baseline gene regulatory network.

$$\text{Novel Intervention} = \text{Novel Chemical Structure} \to \text{Known Target Protein} \to \text{Perturbed Pathway Graph}$$

### 1. Zero-Shot Generalization

- **Definition**: Predicting the outcome of an intervention on a cell type, drug, or cellular context that the model has never encountered in the training data.
- **In the Virtual Cell Context**: Suppose the model was trained entirely on perturbation experiments using kinase inhibitors, metabolic drugs, and immunotherapies across various lung and breast cancer cell lines. You now introduce a completely novel compound (say, a newly synthesized PROTAC degrader) tested on a completely new patient-derived tumor xenograft that was never part of the training set.
- **How it works**: The model does not need training data for this specific drug-cell pair. Instead, it relies on shared semantic and structural features. It maps the chemical structure of the new drug (e.g., via a molecular encoder) and recognizes that it binds to Protein Target $X$, which the model does know. It then evaluates Target $X$’s position within the pre-learned cellular interaction graph and predicts the downstream single-cell state shift and macroscopic tumor shrinkage entirely out-of-the-box (zero-shot).

### 2. One-Shot (or Few-Shot) Generalization

- **Definition**: Predicting the outcome of a novel intervention after being shown only a single (or very few) experimental data points for that specific intervention or cell context.
- **In the Virtual Cell Context**: Suppose you test the new drug on a tumor cell line at just one single time point or one single dosage (the "one shot"), and you want the model to predict the full continuous response across all unmeasured dosages, temporal horizons, and combination therapies, or predict how that drug will behave on a different metastatic lesion of the same tumor.
- **How it works**: The single experimental observation acts as an anchor or in-context prompt. The virtual cell takes this sparse, highly limited empirical data point and uses its pre-trained prior (its understanding of cellular manifold geometry and gene regulatory networks) to rapidly "fill in the blanks." Rather than learning the biological system from scratch, the model uses the single data point to calibrate its latent space, allowing it to accurately extrapolate the broader dose-response curve or combinatorial effects.

To see how this works in practice, let’s strip away the high-dimensional complexity and look at a **toy example** involving a single signaling pathway: a drug inhibiting a kinase to slow down a tumor cell's growth.

---

A simple example of how a chemical, protein, and single-cell models interact with each other and simulate a drug inhibiting a kinase to slow down a tumor cell's growth.

### Step 1: The Independent Modalities (Foundation Encoders)

Imagine three separate foundation models, each trained strictly on its own data type:

1. **The Chemical Model (Molecule):** Trained on millions of molecular structures. It reads a drug's chemical SMILES string and outputs a 4-dimensional vector representing its properties.
   * *Example Drug $A$ (Known):* Vector `[0.9, 0.1, 0.0, 0.2]`

2. **The Protein Model (Target):** Trained on protein sequences and 3D structures. It reads a protein's amino acid sequence and outputs a vector.
   * *Target Protein (Kinase X):* Vector `[0.85, 0.15, 0.0, 0.1]`

3. **The Single-Cell Model (Transcriptome):** Trained on thousands of gene expression profiles. It reads cell states.
   * *Tumor Cell State:* High expression of proliferation genes (`Gene_Target = 50`).

### Step 2: Cross-Modal Alignment in the Latent Space

By itself, the chemical model doesn't know biology, and the protein model doesn't know chemistry. **Alignment** is the bridge that forces their latent spaces to speak the same language.

During training, the system learns a **binding function** (often via contrastive learning or cross-attention). It discovers a geometric rule: *If a molecule's vector has a high cosine similarity with a protein's vector, binding occurs.*

* Notice that Drug $A$'s vector (`[0.9, 0.1, 0.0, 0.2]`) closely aligns with Kinase X (`[0.85, 0.15, 0.0, 0.1]`). The model learns: **Drug $A$ binds to Kinase X.**

### Step 3: The Zero-Shot Intervention (Unseen Experiment)

Now, a chemist synthesizes a **brand-new Drug $B$** that has *never* been tested in a lab. It was not in the training data.

1. **Projection:** You feed Drug $B$ into the Chemical Model. It outputs a vector: `[0.88, 0.12, 0.0, 0.22]`.
2. **Zero-Shot Alignment:** The shared latent space evaluates Drug $B$. Even though the model has never seen Drug $B$ before, its vector lands extremely close to Drug $A$ in the latent space because they share similar chemical backbone structures (pharmacophores).
3. **The Interventional Cascade:**
   * **Step A (Binding):** The model calculates that Drug $B$'s vector overlaps with Kinase X. *Prediction:* Drug $B$ inhibits Kinase X.
   * **Step B (Graph Propagation):** The model checks the intracellular network graph. Kinase X normally activates Growth Gene $Y$. Inhibiting Kinase X turns off Gene $Y$.
   * **Step C (Manifold Shift):** The Single-Cell model takes this perturbation and shifts the cell's expression profile along its learned trajectory. *Final Prediction:* Tumor cell gene expression drops from 50 to 10, indicating cell shrinkage/apoptosis.

### Why it Works Zero-Shot

The model didn't need training data for *Drug $B$ on this tumor cell*. Instead, it decomposed the problem:

$$\text{Drug } B \xrightarrow{\text{Latent Similarity}} \text{ Behaves like Drug } A \xrightarrow{\text{Known Pathway}} \text{ Inhibits Kinase X } \xrightarrow{\text{Cell Manifold}} \text{ Tumor Shrinkage}$$

## Caveats from the paper notes

- The universal representation (UR) plus virtual instruments (VI) framework and the three scales come from a perspective with no experiments ([ai-virtual-cell-priorities](../02-paper-notes/ai-virtual-cell-priorities.md)); it names no baseline a virtual cell must beat, so treat it as vocabulary, not a result.
- The zero-shot toy example above is illustrative and uses made-up vectors. Real evidence is less favorable: zero-shot scGPT and Geneformer embeddings lost to HVG on all cell-type metrics across 5 datasets ([zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md)), and a linear rank-normalised pipeline is near FMs ([simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md)). A closer working example of knowledge-based zero-shot drug response is [vcworld](../02-paper-notes/vcworld.md) (chemical perturbations, one data source).
- "Embeddings plus manipulators give a world model" is contested: [vcwm-three-gaps](../02-paper-notes/vcwm-three-gaps.md) (abstract-only) argues representation is not dynamics and multimodality is not multiscale, and [virtual-cells-need-context](../02-paper-notes/virtual-cells-need-context.md) (full text) argues the bottleneck is context coverage, not scale; its scLDM test on a 22M-cell primary CD4+ T cell Perturb-seq (held-out donor-timepoint contexts) finds DEG recall of only about 0.09 and DEG-F1 rising with the number of contexts a perturbation was seen in (below 0.1 at 3 or fewer, about 0.19 at 8), not with cell count (r = 0.11). vcwm-three-gaps is not verified from full text.
- Fit-for-purpose data and a stated goal matter: see [virtual-cells-predict-explain-discover](../02-paper-notes/virtual-cells-predict-explain-discover.md) (predict, explain, discover with lab-in-the-loop falsification). Open questions and experiments: [insights-and-open-questions.md](insights-and-open-questions.md).

## Resources

- [1] [How to build the virtual cell with artificial intelligence](../papers/how-to-build-the-virtual-cell-with-ai.pdf)

## Observational + perturbational corpora (from the Arc Virtual Cell Atlas note)

(note) [arc-virtual-cell-atlas](../02-paper-notes/arc-virtual-cell-atlas.md): ~600M cells mixing scBaseCount (observational, >500M), Tahoe-100M (drug perturbations) and Challenge screens, versioned by release tag (counts and organism totals changed between releases). **Why it matters for the virtual cell**: the corpus is mostly observational, so whether observational pretraining helps perturbation prediction is an empirical question, and results are only reproducible with a pinned tag. Falsifiable: adding scBaseCount pretraining does not improve unseen-drug prediction beyond Tahoe fine-tuning.

## Atlas roles on the path to a model (from the HCA review note)

(note, abstract-level) [hca-census-to-foundation-model](../02-paper-notes/hca-census-to-foundation-model.md): atlas goals progress from cell census, to multi-modal 3D maps, to genotype→phenotype maps, to 4D developmental maps, to foundation models. **Why it matters for the virtual cell**: it matches the roadmap ladder (cell → tissue → patient) and flags genotype→phenotype as the clinically relevant output. Caveat: the model rung is still an aim, not an achievement, per zero-shot benchmarks.

## Cross-scale simulators (from the digital-organism note)

(note, secondary-source) [ai-digital-organism](../02-paper-notes/ai-digital-organism.md): a perspective on linking DNA, protein, cell, tissue and health-outcome models into one simulator, framed as an architecture problem (authors have a financial interest in GenBio AI). **Why it matters for the virtual cell**: names the ladder and its evaluation/causality risks. Falsifiable: a cell-level model adds value to patient-level prediction only for mechanistically coupled diseases.

## Validation and regulation of preclinical virtual cells (from the reviews note)

(note, secondary/unverified) [virtual-cell-pharmacology-reviews](../02-paper-notes/virtual-cell-pharmacology-reviews.md): reviews on virtual cells in pharmacology and preclinical research (technical paths, validation, regulation); a secondary summary says DL perturbation predictors often fail to beat linear baselines. **Why it matters for the virtual cell**: translation needs a validation and regulatory story. Open check: how many reviewed claims include a mean/linear baseline.

## Closed-loop discovery (from the closed-loop review placeholder)

(note, unread) [closed-loop-target-discovery-virtual-cell](../02-paper-notes/closed-loop-target-discovery-virtual-cell.md): source inaccessible; related work reports a ~3x PPV gain from closing the loop in T-cell activation. Falsifiable: an acquisition-driven loop finds more hits per round than random at equal budget (E6.3).

## Closed-loop hit-rate gains (from the DrugReflector note)

(note, abstract-level) [active-learning-drugreflector](../02-paper-notes/active-learning-drugreflector.md): an active-learning loop on transcriptomic signatures raised phenotypic hit rate 13–17× in two hematological campaigns. **Why it matters for the virtual cell**: it is the best-evidenced model-in-the-loop result. Falsifiable: active selection beats a one-shot predictor trained on the same initial data (E6.3).

## Hit-oriented acquisition (from the Many Needles note)

(note, abstract-level) [many-needles-active-hit-discovery](../02-paper-notes/many-needles-active-hit-discovery.md): Probability-of-Hit ranks candidates by posterior probability of exceeding a threshold; up to 6.4% gain on Schmidt IL-2. **Why it matters for the virtual cell**: the loop objective should be hits, not fit. Falsifiable: gains shrink as base hit rate rises (E6.3).

## Agents as model designers (from the CellForge note)

(note, abstract-level) [cellforge](../02-paper-notes/cellforge.md): a multi-agent system designs, trains and evaluates perturbation predictors on six datasets, competitive with hand-crafted models. **Why it matters for the virtual cell**: the harness is what makes agentic design trustworthy; the agent needs verifiable scoring. Falsifiable: agent-designed models converge to mean shift on unseen perturbations under Systema-corrected metrics.

## Soft vs hard evaluation of agents (from the CellVoyager note)

(note, abstract-level) [cellvoyager](../02-paper-notes/cellvoyager.md): an agent generating scRNA-seq analyses; 80% of hypotheses rated interesting by the original authors. **Why it matters for the virtual cell**: author ratings are soft; verifiable scorecards are the stronger evidence. Falsifiable: hypotheses validated on held-out data are fewer than those rated interesting.

## Agents and verifiers (from the Biomni note)

(note, secondary-source) [biomni](../02-paper-notes/biomni.md): a general biomedical agent over ~150 tools and 59 databases mined from ~2,500 papers, benchmarked against experts on part of the domain. **Why it matters for the virtual cell**: agents help where a cheap verifier exists. Falsifiable: success falls sharply for tasks with no cheap verifier.

## Use agents where a verifier exists (from the CompBioBench note)

(note, secondary-source) [compbiobench-agentic-systems](../02-paper-notes/compbiobench-agentic-systems.md): agents solve well-scoped, verifiable computational-biology tasks (reported >80% for top agents, unverified). **Why it matters for the virtual cell**: delegate verifiable steps (QC, replication), not open-ended biology. Falsifiable: agent accuracy tracks whether a numeric checker exists.

## Ingredients beyond scale (from the multimodal AI virtual cells review note)

(note, secondary-source) [survey-multimodal-ai-virtual-cells](../02-paper-notes/survey-multimodal-ai-virtual-cells.md): progress needs multimodal data, causal perturbation information, biological understanding and continuous validation, not only larger models. Falsifiable: each ingredient adds measurable held-out gain in an ablation (E4/E5).

## A tractable whole-cell testbed (from the virtual yeast note)

(note, secondary-source) [survey-virtual-yeast](../02-paper-notes/survey-virtual-yeast.md): a perspective on data, modelling and experiments for a virtual yeast (press: eight LLM-coordinated modules). **Why it matters for the virtual cell**: yeast deletion libraries are a high-coverage ground truth. Falsifiable: a model trained on part of the yeast knockout library generalizes to unseen deletions above a mean baseline.

## Development as a world-model testbed (from the virtual embryos note)

(note, aggregator-level) [survey-virtual-embryos](../02-paper-notes/survey-virtual-embryos.md): predictive embryo models combining single-cell and spatial data; the related NeurIPS Virtual Embryo Challenge has mutant-perturbation and forecasting tracks. Falsifiable: a spatio-temporal model predicts mutants better than interpolating wild-type stages.

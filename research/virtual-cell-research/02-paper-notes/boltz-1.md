# Boltz-1: open-source biomolecular complex structure prediction and inference-time steering

> Jeremy Wohlwend, Gabriele Corso, Saro Passaro, Noah Getz (equal contribution), Mateo Reveiz, Menghua Wu, Ken Leidal, Wojtek Swiderski, Liam Atkinson, Tally Portnoi, Itamar Chinn, Jacob Silterra, Tommi Jaakkola & Regina Barzilay. *Boltz-1: democratizing biomolecular interaction modeling*. Nature Methods, Open Access (published 2026-12-21). [PDF](../papers/boltz-1-democratizing-biomolecular-interaction-modeling.pdf) · DOI: [10.1038/s41592-026-03389-z](https://doi.org/10.1038/s41592-026-03389-z) · Code: [jwohlwend/boltz (v1.0.0, MIT)](https://github.com/jwohlwend/boltz/releases/tag/v1.0.0) · Kernel: [latkins/trifast](https://github.com/latkins/trifast) · Archive: [Zenodo](https://doi.org/10.5281/zenodo.23786039)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo (not inspected here); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: Adjacent to [Phase 0 / Virtual Cell Foundation](../01-foundations/virtual-cell-foundation.md) (molecular/protein layer) and [Phase 4/6 Explain & Discover](../00-plan/roadmap.md) (structural verification, as referenced in [virtual-cells-predict-explain-discover](./virtual-cells-predict-explain-discover.md) and [vcr-agent-mechanistic-reasoning](./vcr-agent-mechanistic-reasoning.md)). Not a single-cell perturbation paper.
- **Status**: read (full text of publisher HTML read verbatim: Abstract, Main, Results, Discussion, Methods, Data/Code availability, Extended Data captions; Supplementary Algorithms 1–5 PDF and exact figure-table numbers not stated in prose were not read; code repository not inspected).
- **Read on**: 2026-12-22

## 1. TL;DR

- **What** (paper): **Boltz-1**, an MIT-licensed open-source AlphaFold3-class cofolding model (training code, inference code, weights, data pipeline, and PDB benchmark splits) for arbitrary biomolecular complexes (proteins, DNA, RNA, small molecules), plus **Boltz-steering** (yielding **Boltz-1x**), an inference-time Feynman–Kac + gradient guidance algorithm that enforces physical validity, and unified **pocket conditioning**.
- **Why it matters for the virtual cell** (my take): It supplies an open, commercially usable structural-biology primitive for the molecular layer (protein–ligand / protein–protein complex geometry and pocket-guided docking), and provides a clean methodological lesson outside cells: **standard geometric accuracy metrics (lDDT, DockQ) hide severe physical invalidity (only 27–58% of base cofolding poses pass PoseBusters checks)**, and **post-hoc / inference-time constraint steering** can raise physical validity to 97% without retraining. However, static 3D complex prediction does not model cellular state, transcriptional regulation, or perturbation transport.
- **Main claim** (paper): Boltz-1 approaches (and often matches) AlphaFold3 across polymer and protein–ligand benchmarks at roughly one-quarter the training compute, while Boltz-1x raises PoseBusters physical validity from 43% to 97% without sacrificing geometric accuracy.

## 2. Problem it solves

(paper, Main) AlphaFold3 popularized all-atom cofolding of arbitrary biomolecular complexes, but was released under a non-commercial license without training code or data pipelines. Separately, ML cofolding models frequently emit physically invalid structures—steric clashes, wrong chirality/stereochemistry, nonplanar rings, and hallucinated overlapping chains—that geometric scores barely penalize but that break downstream analyses such as molecular dynamics. Users also often know a subset of binding-pocket residues a priori and need memory-efficient inference for large complexes.

## 3. Method

(paper, Methods) Follows the AlphaFold3 two-resolution (heavy atoms + tokens) trunk + diffusion denoising architecture, with no input structural templates, plus eight targeted modifications:

1. **Dense taxonomy-based MSA pairing** (Methods, Supp. Alg. 1): round-robin reuse of sequences within taxonomies that contain multiple distinct sequences to keep paired MSA rows dense, improving interchain coevolutionary signal for heteromers with uneven depth.
2. **Unified cropping** (Methods, Supp. Alg. 2): interpolates between spatial and contiguous cropping by adding contiguous sequence neighborhoods around tokens ranked by spatial distance, sampling neighborhood size uniformly in $[0, 40]$ tokens (0 = spatial, half budget = contiguous).
3. **Robust unified pocket conditioning** (Methods, Supp. Alg. 3): instead of maintaining a separate fine-tuned pocket model that assumes all residues within 6 Å are known, Boltz-1 provides a binary token feature for a geometrically sampled subset of residues within 6 Å of a random binder in 30% of training steps (supporting small molecules, proteins, and nucleic acids in one model).
4. **Architecture tweaks** (Methods, *Architectural modifications*): reorders MSA module operations (`OuterProductMean` moved after `MSATransition` so updated single representations propagate to pair representations) and adds standard residual connections in `DiffusionTransformer` layers (`a <- a + AttentionPairBias(a)` then `a <- a + ConditionedTransitionBlock(a)`). **Caveat (paper)**: validated only on smaller-sized architectures during development; no full-scale ablations were run due to compute cost.
5. **Kabsch diffusion interpolation & EDM loss weighting** (Methods): adds Kabsch rigid alignment between noisy and denoised coordinates at every reverse-diffusion step to prevent out-of-distribution drift under rigidly aligned MSE loss (paper notes this matters mainly on small datasets where models overfit, and is not critical for full-scale Boltz-1). Uses EDM weighting $(\hat{t}^2 + \sigma_{\text{data}}^2)/(\hat{t}\sigma_{\text{data}})^2$.
6. **Decoupled trunk-initialized confidence model** (Methods): trained separately from the structure model by initializing a full copy of the trunk (AtomAttentionEncoder, MSA module, 48-layer PairFormer) from EMA trunk weights, augmented with recurrently aggregated reverse-diffusion token features (zero-initialized output heads).
7. **Efficiency optimizations** (Methods): dense block-sparse sequence-local atom attention (32×128), caching structure/timestep-independent attention pair biases across samples and denoising steps, hierarchical greedy chain/atom symmetry matching (capped at 100 chain / 1,000 ligand permutations), MSA + triangular chunking, and **Trifast**, a Triton online-softmax kernel reducing triangular self-attention memory from $O(n^3)$ to $O(n^2)$ (Extended Data Fig. 4c).
8. **Boltz-steering → Boltz-1x** (Methods, Supp. Alg. 5): builds on Feynman–Kac diffusion steering (Singhal et al., ICML 2025) and backward universal guidance to sample from $p_{\text{target}}(\mathbf{x}_0) \propto p_\theta(\mathbf{x}_0)\exp(-\lambda E(\mathbf{x}_0))$. Combines gradient updates on $E_t(\hat{\mathbf{x}}_t)$ at each step with importance-weighted particle resampling every 3 timesteps. $E_t$ sums 7 flat-bottom constraint potentials with time-dependent weights: tetrahedral chirality, E/Z bond stereochemistry, planar double bonds, RDKit distance-bounds internal geometry, cross-chain steric clashes ($t < t_{\text{clash}}$), time-scheduled symmetric overlapping-chain repulsion (5.0 Å → 1.0 Å), and interchain covalent bond distance (< 2 Å). A custom pocket-steering potential can be added on top of trunk pocket conditioning.

## 4. Data

- **Training** (paper, Results & Methods):
  - All PDB structures released before **2021-09-30** (same cutoff as AlphaFold3), resolution ≤ 9 Å, biological Assembly 1 from mmCIF, following AF3 cleaning (ligand exclusion list, clashing chains removed).
  - ~270,000 high-confidence AlphaFold2 protein monomers from the OpenFold distillation set (Ahdritz et al. 2024).
  - MSAs via `colabfold_search` / MMseqs2 (`uniref30_2302`, `colabfold_envdb_202108`) with UniProt taxonomy labels; RDKit ETKDGv3 conformers for Chemical Component Dictionary ligands.
  - Training schedule: 3 stages on **128 A100 GPUs for 20 days** (68,000 steps, batch size 128; first 53k steps 50/50 PDB/OpenFold at 384 tokens / 3,456 atoms; last 15k steps PDB-only at 512 tokens / 4,608 atoms; ~1/4 of AF3's ~150k steps × batch 256).
- **Validation split** (paper, Methods): 553 structures released 2021-09-30 to 2023-01-13, resolution < 4.5 Å, < 40% sequence identity to training clusters (MMseqs2), small-molecule Tanimoto ≤ 0.8 where present, ≤ 1,024 valid polymer residues.
- **Test / evaluation split** (paper, Results & Methods): PDB entries released **2024-01-01 to 2024-12-31**, resolution < 4.5 Å, < 40% sequence identity to training polymer chains (for interfaces, at least one chain dissimilar from training), **noncovalent ligands only** (due to baseline limitations). Additional novelty splits: cumulative ≤20%, ≤30%, ≤40% sequence identity, and a whole-chain Foldseek TM-align structural cluster split (`TM-score < 0.5`, 60% bidirectional coverage).

## 5. Evaluation and results

- **Baselines & protocol** (paper, Results): AlphaFold3, Chai-1, Protenix, Boltz-1, and Boltz-1x. All models run with identical precomputed MSAs (up to 16,384 sequences), 200 sampling steps, 10 recycling rounds, 5 stochastic samples per target; confidence-selected top-1 scored. Per-target lDDT (Fig. 2a) retains targets with 5 predictions across all compared methods; DockQ v2 (Fig. 2b) averages within sequence-cluster (or antigen-name) groups with equal group weighting.

| Benchmark / metric | Cohort | AlphaFold3 | Boltz-1 | Boltz-1x | Chai-1 / Protenix | Ref |
| --- | --- | --- | --- | --- | --- | --- |
| Intraprotein lDDT | n = 979 targets | 0.87 | 0.85 | 0.85 | 0.83–0.87 range | Fig. 2a (paper) |
| DNA lDDT | n = 104 targets | 0.80 | 0.74–0.77 range | 0.74–0.77 range | 0.74–0.77 range | Fig. 2a (paper) |
| RNA lDDT | n = 51 targets | 0.63 | 0.58 | 0.59 | Chai-1 0.55 / Protenix 0.58 | Fig. 2a (paper) |
| Intraligand lDDT | n = 411 targets | 0.90–0.92 range | 0.90–0.92 range | 0.90–0.92 range | 0.90–0.92 range | Fig. 2a (paper) |
| Ligand–protein interface lDDT | n = 633 targets | 0.69 | 0.66 | 0.65 | 0.63–0.64 | Fig. 2a (paper) |
| Protein–protein DockQ > 0.23 / > 0.49 | 981 interfaces (400 clusters) | Slightly ahead on avg | ~0.71–0.76 / ~0.60–0.69 across all models | Same range | Same range | Fig. 2b (paper) |
| Physical validity (PoseBusters checks) | Full eval set | ~58% | 43% | **97%** | Chai-1 ~27% | Fig. 3b (paper) |
| Pocket conditioning (ligand–protein lDDT) | n = 409 targets (10 excluded) | — | Base 0.515 → +pocket 0.581 | +pocket + steering **0.59** | — | Fig. 3c (paper) |

- **Subcategories & distribution shift** (paper, Results, Fig. 2b, Extended Data Figs. 1–3):
  - **Antibody–antigen** (123 interfaces, 53 targets, 39 antigen groups): larger gap between AlphaFold3 and all open models, especially on unseen antigens (exact table values in Fig. 2b not printed in prose).
  - **Sequence & structural novelty** (Extended Data Fig. 1–2): accuracy degrades as novelty increases (strongest drop on the TM < 0.5 structural split), concentrated in **intermolecular interfaces** (protein–protein, ligand–protein) while single-chain monomer lDDT stays comparatively stable.
  - **Confidence calibration** (Extended Data Fig. 3): confidence-selected top-1 consistently beats the 5-sample average across modalities, with positive correlation between predicted confidence and observed lDDT.
- **Case study: androgen-receptor (AR) antiandrogen resistance** (paper, Results, Fig. 4):
  - Explicitly qualified by the authors as an *illustrative, hypothesis-generating case study*, not a validated mutational-effect predictor.
  - For AR F877L bound to enzalutamide/apalutamide, **Boltz-1 fails to predict the conformational shift**, yet the confidence difference (mean absolute difference in predicted distance error vs wild type) separates F877L from the 18 other F877X mutations and shows minimal shift for the nonresistant negative control bicalutamide.
  - In silico deep mutational scan (> 4,300 AR LBD mutations with bicalutamide) ranks known resistance mutations W742L (13th) and W742C (20th), top 0.5%.
- **Baselines assessment** (my take): Strong domain baselines (AF3, Chai-1, Protenix under matched MSA and sampling budgets), with sequence-cluster and structural-fold novelty splits. For the AR case study, no external variant-effect or physics baseline (e.g., FoldX, Rosetta, ESM) is compared.

## 6. Critical analysis

- **Limitations (paper)**:
  - Architectural changes were only ablated on smaller models, not the final full-scale run (Methods).
  - Nucleic acid and protein–nucleic acid performance remains limited by scarce and heterogeneous experimental training data (Results).
  - Larger accuracy gap to AlphaFold3 on antibody–antigen complexes (especially unseen antigens) and substantial degradation on structurally novel (TM < 0.5) interfaces (Results, Extended Data Fig. 1).
  - Evaluation excludes covalent ligands (Methods).
  - Boltz-steering is sensitive to per-potential hyperparameters and pocket steering alone cannot override trunk features (Results, Methods).
  - Boltz-1 predicts static 3D coordinates, not binding affinities (the Discussion notes Boltz-2 addresses affinity with separate data/objectives), and in the AR case study it misses the actual F877L conformational change.
- **Weaknesses I see (my take)**:
  - **No full-scale ablations**: because MSA pairing, unified cropping, MSA/transformer reordering, and confidence fine-tuning were not individually ablated at full scale, we cannot attribute which change accounts for closing the gap to AF3 at 1/4 compute.
  - **Circularity risk in Boltz-steering evaluation**: the PoseBusters validity checks (bond lengths/angles, chirality, stereochemistry, clashes) directly mirror the flat-bottom constraint potentials engineered into Boltz-steering. Moving from 43% to 97% confirms the optimizer satisfies its own constraints without hurting lDDT, not that steered poses are physically accurate on unchecked observables (e.g., realistic energetics, solvated dynamics, or true bound conformational ensembles).
  - **Interface evaluation filter**: interfaces in the main 2024 split require only *at least one* chain to be < 40% identical to training, so the other partner can be seen; the stricter structural-novelty split (Extended Data Fig. 1) is the more honest measure of true OOD interaction generalization, and shows the sharpest drop.
  - **Case study leakage nuance**: while AR F877L crystal structures postdate 2021-09-30, the W742L-bicalutamide agonist complex (Bohl et al. 2005, ref. 28) predates the training cutoff by 16 years, so the DMS hit for W742L is not leak-free.
  - **Runtime/memory comparison caveat**: Extended Data Fig. 4a,b uses `n = 1` run per method and length across different codebases, which the caption itself calls indicative rather than controlled.
- **What would change my mind**: independent multi-target validation of Boltz-1x poses inside downstream MD simulations or free-energy perturbation (FEP) pipelines showing that steering fixes downstream physics rather than only passing PoseBusters checks; and a rigorous benchmark of Boltz-1 confidence shifts against established ddG / variant-effect predictors on post-cutoff mutations.

## 7. Relevance to my research

- **Relation to the [research proposal](../00-plan/proposals/research-proposal.md)**:
  - Boltz-1 operates at the **molecular 3D interaction layer** (proteins, nucleic acids, small molecules), which sits one scale below my Master's (multi-omic scATAC+scRNA perturbation prediction) and PhD (spatial tissue-level perturbation world model) hypotheses.
  - Where it connects: (1) as an open-source, MIT-licensed **structural primitive / verifier** if a future "Explain" or drug-perturbation workflow needs target–ligand geometry or mutation-pocket sanity checks (analogous to [VCR-Agent](./vcr-agent-mechanistic-reasoning.md) using Boltz-2 for DTI verification, or the "Explain via structure tools" tier in [virtual-cells-predict-explain-discover](./virtual-cells-predict-explain-discover.md)); (2) as an **evaluation & generative-modeling lesson** that mirrors our single-cell findings—aggregate metrics (lDDT/DockQ) can mask severe domain-validity violations (43% physical validity) just as raw Pearson $\Delta$ masks generic mean-shift shortcuts ([I1](../01-foundations/insights-and-open-questions.md#i1-every-claim-needs-a-baseline-that-cannot-learn-the-thing-you-claim), [I2](../01-foundations/insights-and-open-questions.md#i2-the-systematic-variation-shortcut-inflates-perturbation-metrics)), and structural-novelty splits expose interface generalization failures hidden by sequence-similarity splits ([I24](../01-foundations/insights-and-open-questions.md#i24-benchmark-design-is-part-of-the-result-split-by-similarity-component-report-a-budget-normalised-curve-and-show-seed-noise)).
- **POC decision — why no POC is warranted**:
  - Training or fine-tuning Boltz-1 requires 128-A100-class compute, and running inference on PDB complexes does not test any open decision in [`04-experiments/README.md`](../04-experiments/README.md) or the Master's/PhD roadmap.
  - The core algorithmic novelty (Boltz-steering via Feynman–Kac particle resampling + flat-bottom 3D physical potentials) targets atomic geometry constraints (chirality, bond bounds, steric clashes) that have no direct analogue in single-cell count/embedding perturbation models where the hard bottleneck is OOD biological mean/context transfer ([E4.1](../04-experiments/perturbation-and-causality/E4.1-context-conditioned-perturbation/README.md), [E4.3](../04-experiments/perturbation-and-causality/E4.3-distributional-drug-response/README.md), [LEARNINGS](../04-experiments/LEARNINGS.md)), not constraint satisfaction on generated coordinates.
  - Therefore, per the workflow's POC gate, no experiment is created. If a later drug-perturbation phase tests unseen small molecules and asks whether structure-derived binding features improve over SMILES/MoA baselines, Boltz-1/Boltz-2 can be evaluated as a frozen feature/verifier arm then.

## 8. Related work

- (paper) Direct comparators: AlphaFold3 (Abramson et al., *Nature* 2024), Chai-1 (bioRxiv 2024), Protenix (bioRxiv 2025); earlier ML docking DiffDock and NeuralPLexer; physical-validity benchmark PoseBusters (Buttenschoen et al., *Chem. Sci.* 2024); inference-time diffusion steering RFdiffusion, DecompDiff, Feynman–Kac steering (Singhal et al., ICML 2025), backward universal guidance (Bansal et al., ICLR 2024).
- (paper) Downstream ecosystem built on Boltz-1: BoltzDesign1, CyclicBoltz1, CryoBoltz, BoltzGen, Boltz-2 (affinity prediction), SAIR (> 1M synthetic protein–ligand structures).
- (my take) Related notes in this repo: [nanofold.md](./nanofold.md) (protein structure benchmark design & similarity splits), [vcr-agent-mechanistic-reasoning.md](./vcr-agent-mechanistic-reasoning.md) (uses Boltz-2 as a DTI verifier), [virtual-cells-predict-explain-discover.md](./virtual-cells-predict-explain-discover.md) (places AlphaFold/Boltz in the molecular-explanation layer).

## Resources

- [Nature Methods Open Access article](https://www.nature.com/articles/s41592-026-03389-z) · [Local PDF](../papers/boltz-1-democratizing-biomolecular-interaction-modeling.pdf)
- [GitHub jwohlwend/boltz v1.0.0](https://github.com/jwohlwend/boltz/releases/tag/v1.0.0) · [Trifast kernel](https://github.com/latkins/trifast) · [Zenodo archive](https://doi.org/10.5281/zenodo.23786039)
- Unverified items: exact Fig. 2b antibody–antigen table values and Supplementary Algorithms 1–5 (not in the HTML body); actual training/inference code in `jwohlwend/boltz` (not inspected).

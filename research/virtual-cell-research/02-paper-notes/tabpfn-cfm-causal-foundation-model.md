# TabPFN-CFM: one PFN for causal structure (with latent confounding) and observational, interventional and counterfactual outcomes

> Zhu M, Mansoldo M, Wang C-H, Groha S. *A Causal Foundation Model for Structure and Outcome Prediction*. arXiv:2606.26467 **v1** (submitted 2026-06-25, cs.LG, CC BY 4.0, 20 pages). Workshop paper: 43rd ICML Workshop on Foundation Models for Structured Data, PMLR 306 (2026), per the arXiv comment and the PDF footer. [arXiv](https://arxiv.org/abs/2606.26467) · [PDF](../papers/tabpfn-cfm-causal-foundation-model.pdf) · Code: the text mentions "our codebase" but gives no URL; none inspected. Authors are at the University of Cambridge and GSK.ai.
>
> Not the same paper as [mappfn](mappfn.md) (a different in-context perturbation-map model).

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) (causal-inference track)
- **Status**: read. Text extracted from the PDF; I read the abstract, Sections 1 to 5, Tables 1, 2, 4 to 7 and parts of Appendices A, D and F. I did not read Appendices E, G, H or Tables 12 to 17 in detail. I did not verify the proofs (Appendices A, B).
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a Prior-Data Fitted Network (extending TabPFNv2 and Do-PFN) trained on synthetic structural causal models to predict (a) a causal graph as an acyclic directed mixed graph, so bidirected edges stand for latent confounding, and (b) outcome distributions for observational, interventional and counterfactual queries, optionally conditioned on a known graph. **(paper)**
- **Why it matters for the virtual cell**: it is the most direct recent example of amortized causal structure plus outcome prediction in one model, and it is the natural counterpart to CInA. But its prior caps at 35 nodes, with one binary treatment and one outcome. **(my take)**
- **Main claim**: it beats structure and outcome baselines on synthetic and two real tabular datasets. **(paper)** The tables show a more mixed picture (Section 5).

## Research summary

- **Context**: ML models now make causal predictions of interventions or of structure, but not both, and existing deep structure learners do not predict confounding. **(paper)**
- **Gap**: a single model for structure and all three levels of Pearl's hierarchy that can use a known graph when available. **(paper)**
- **Approach**: Bayesian PFN. Sample SCMs from a prior (random Erdős-Rényi or scale-free DAGs, hidden nodes, random neural-network functions, varied noise), generate observational data and a counterfactual with fixed noise, and train with an outcome cross-entropy plus a graph binary-cross-entropy loss over adjacency, ancestral and bidirected matrices (Eq. 7). The graph input is zeroed half the time so the model works with and without it. **(paper)**
- **Results**: see Section 5.
- **Implications**: amortized structure plus outcome prediction works on tables from the same prior family and two small real sets; transfer to high-dimensional biology is untested. **(my take)**

## 2. Problem it solves

Estimate causal structure and effects from observational data without re-fitting per dataset, and report confounding explicitly. **(paper)**

## 3. Method

- **Setting**: an SCM with observed covariates X, a **binary treatment T** and **outcome Y**; queries are observational P(y | x, T = t), interventional P(y | x, do(T = 1 - t)), and counterfactual (conditioning also on the observed outcome). **(paper)**
- **Architecture**: encoder for the fit set, query and graph (adjacency A, bidirected C, ancestral R); row and column attention; attention flows from fit set and graph to the query but not back, so predicted structure does not depend on the query; an MLP head gives logits over discretized outcome buckets and a decoder predicts every edge. Feature grouping, ensembling and random augmentations are dropped because the graph indexes variables. **(paper)**
- **Prior limits**: up to 1,600 fit samples and 33 covariates (35 nodes). Acyclic only; cyclic and time-series settings are stated future work. **(paper)**
- **Training cost**: final model 10.24 hours versus 8.52 for the base model (hardware not stated in the text I read). **(paper, Appendix F)**

## 4. Data

- **Synthetic**: 500 datasets per setting drawn from the prior (in-distribution) and from an OOD prior using random Fourier functions as nonlinearities; n = 1024 fit samples for the main tables. **(paper)**
- **Real**: Amazon Sales and Law School Admissions, with established graphs and DoWhy-generated counterfactuals taken from Robertson et al. (2025). No biological data. **(paper)**

## 5. Evaluation and results

Baselines: S-, T-, X- and DR-learners built on TabPFNv2.5 and Do-PFN for outcomes; FCI, GES, LiNGAM, PC and AVICI for structure (only FCI predicts confounding; the learners cannot give counterfactuals). Mean squared error for outcomes and AUROC for structure. **(paper)** All numbers below are the authors' own, copied from the tables in the PDF.

| Setting | Result (paper) |
|---|---|
| OOD synthetic outcomes (Table 1), MSE | Interventional 0.765 (0.739 with graph) vs best baseline 0.885 (DR-learner); observational 0.537 vs S-learner 0.565; counterfactual 0.607 (0.572 with graph) |
| OOD synthetic structure (Table 2), AUROC adjacency | 0.889 vs PC 0.685, AVICI 0.623; confounding 0.828 vs FCI 0.563 |
| Amazon Sales (Table 4), MSE | Interventional 0.455 vs Do-PFN 0.593 and T-learner 0.964; **observational 0.013 vs T-learner 0.001** (baselines are better) |
| Law School (Table 5), MSE | Interventional 0.904 (0.896 with graph) vs **Do-PFN 0.900**; counterfactual 0.124 |
| Amazon structure (Table 6), AUROC | Adjacency 0.708 vs AVICI 0.698; **ancestral 0.701 vs AVICI 0.872** |
| Law School structure (Table 7), AUROC | Adjacency 0.886 vs GES 0.627 |

The authors state that in the observational setting the model is "comparable to the baselines". **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: acyclic graphs only; cyclic and time-series settings left as future work; OOD tested on one function family.
- **Weaknesses I see (my take)**:
  - The abstract's "improved performance over both structural and outcome baselines" is not uniform: AVICI wins ancestral AUROC on Amazon Sales, Do-PFN edges it on Law School interventional MSE, and the baselines are better on Amazon observational MSE.
  - No seeds, intervals or repeated training runs appear in the text I read; results are means over 500 synthetic datasets from one trained model, and the real-data tables come from one dataset each.
  - Two real datasets with small graphs; scale of the prior (35 nodes) is far from genome-scale expression data (thousands of genes), and the setting is one binary treatment and one outcome, unlike combinatorial or dose-response perturbations.
  - The learners are given TabPFNv2.5 as a base, which the authors say likely explains the observational parity.
- **What would change my mind**: structure and interventional-outcome accuracy that holds on held-out SCM families with latent confounding that is absent from the prior, with seeds and intervals.

## 7. Relevance to my research

- It supplies the concrete design (ADMG with bidirected confounding edges, joint structure and outcome losses, optional graph input) for an amortized causal baseline in Phase 4. **(my take)**
- Hypothesis worth testing **(my take, untested)**: **H-a (shared with [CInA](cina-causal-inference-with-attention.md))**, an amortized estimator trained on one SCM family loses accuracy relative to a per-dataset estimator when test SCMs add latent confounding or a new function family. Null: no relative loss. Only abstract synthetic SCMs are needed; the authors' model is not released in the text I read, so a test would use my own small amortized estimator, not theirs.

## 8. Related work

[cina-causal-inference-with-attention](cina-causal-inference-with-attention.md), [causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md), [mappfn](mappfn.md), [cellens](cellens.md).

## Resources

- [arXiv](https://arxiv.org/abs/2606.26467) · [local PDF](../papers/tabpfn-cfm-causal-foundation-model.pdf)

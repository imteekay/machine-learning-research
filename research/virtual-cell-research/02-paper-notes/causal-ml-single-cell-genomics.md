# Causal machine learning for single-cell genomics: the default cellSCM and where it breaks

> Tejada-Lapuerta A\*, Bertin P\*, Bauer S, Aliee H, Bengio Y, Theis FJ (\* equal contribution). *Causal machine learning for single-cell genomics*. arXiv:2310.14935 **v1** (submitted 2023-10-23, cs.LG / q-bio.GN, CC BY 4.0, 35 pages, 7 figures, 3 tables, 1 box). [PDF](../papers/causal-ml-single-cell-genomics.pdf) · [arXiv](https://arxiv.org/abs/2310.14935) · Code: the authors link a Colab notebook (not opened or run). No journal reference is listed on the arXiv page; I did not verify a later published version.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (full text of v1 extracted from the PDF; figures were not viewed, only their captions; the reference list was not checked)
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a perspective that names the model behind most causal single-cell methods, the **default cellSCM** (an acyclic structural causal model over gene-expression levels at acquisition time, with perfect single-target interventions), and critiques each assumption from cell biology. **(paper)**
- **Why it matters for the virtual cell**: it gives a checklist of how a perturbation model's causal assumptions can fail (latent variables, time, cycles, imperfect interventions, non-independent mechanisms) and a clear statement of what evaluation would separate "wrong assumptions" from "wrong inference". **(my take)**
- **Main claim**: three open problems remain: generalising to unseen environments, keeping models interpretable, and learning causal kinetic (dynamic) models. **(paper)**

## Research summary

- **Context (already known)**: single-cell omics plus perturbation screens can measure the causal role of genes, but the data are high dimensional and cells are complex systems. Most ML in the field is statistical learning on one fixed distribution and may not generalise when conditions change. **(paper)**
- **Gap (not known)**: whether the SCM framework that the ML community is adapting to high-dimensional data matches the biology it is applied to. **(paper)**
- **Hypothesis / what they try to determine**: which assumptions of the default cellSCM hold biologically, and which research directions address the ones that do not. **(paper)**
- **Approach (how they investigated)**: a perspective with background on causal inference in genetics, a formal definition of a causal model as a pair (graph-based model, interventional model), assumption-by-assumption analysis, and one small synthetic experiment (Figure 2). No benchmark of published methods. **(paper)**
- **Results (what they found)**: the default cellSCM ignores unobserved variables, time and cycles, and its independent-mechanisms assumption fails for expression levels. A three-gene toy simulation shows a perfect intervention on G1 changes the observed P(G3 | G2) when time is abstracted away (Fig. 2). **(paper)**
- **Implications (what it means)**: causal methods need testing on downstream tasks in unseen environments and on simulations where assumptions are known to hold. **(paper)**

## 2. Problem it solves

Causal ML methods for single-cell data inherit a simplified SCM. Without stating what that model assumes about cells, it is unclear why a method fails in unseen contexts. **(paper)**

## 3. Method

A conceptual framework, not a new algorithm. **(paper)**
- **Causal model** (Box 1): a pair of a graph-based model g (a generative model over expression space with parameters, typically including an adjacency matrix) and an interventional model h that maps an intervention and the current parameters to intervened parameters.
- **Default cellSCM**: variables are expression levels at acquisition time; structural assignments X_i := f_i(PA_i, U_i) with independent noise; graph must be acyclic. The paper stresses the graph is not a gene regulatory network (Table 1): nodes are RNA amounts, edges aggregate all non-gene-mediated processes, cycles are disallowed, time is abstracted away.
- **Perturbations as interventions**: the simple view treats CRISPR knockouts as perfect interventions that remove a node's dependence on its parents. The richer view allows several targets, uncertain targets and partial removal of dependence (Fig. 1D).
- **Interventional-model capacity** (Section on generalisation, Fig. 4): the authors propose a definition of the capacity of h and discuss sparsity of change across environments (the Sparse Mechanism Shift assumption) as the control knob.

Assumption audit **(paper)**:

| Assumption of the default cellSCM | Paper's assessment |
|---|---|
| No unobserved variables | Violated; latent causal variables are discussed as a remedy |
| Time abstracted away | Violated; dynamic and kinetic SCMs are proposed (the third open problem) |
| Acyclic | Violated by feedback and autoregulation |
| Perfect, known-target interventions | Violated by off-target effects, uncertain knockout success, multiple guides per gene, unknown drug mechanisms |
| Independent causal mechanisms (ICM) | Holds to first approximation for production and degradation rates (Table 3), fails for expression levels when static mechanisms are imposed on a temporal process |

## 4. Data

None. The synthetic experiment in Fig. 2 uses a three-gene chain G1 → G2 → G3 with simulated dynamics. **(paper)** Nothing to add to [datasets](../03-data/datasets.md).

## 5. Evaluation and results

Not an empirical benchmark; empirical sections are not applicable beyond the Fig. 2 toy simulation, whose parameters and seeds I did not inspect. **(paper)**

The conclusion states that, without ground truth or identifiability guarantees, causal approaches must be tested on downstream tasks and experimentally validated. If a causal method fails in an unseen environment, one cannot tell whether the assumptions or the inference procedure is at fault. Telling these apart requires evaluating on simulated data where the assumptions are known to hold. **(paper)**

Data-bias discussion: batch correction can remove biological signal; replicates are a calibration tool because all variability among them is technical; confounder capacity should be set so it reflects only technical variability. Epistemic uncertainty is suggested to mark where predictions can be trusted in the experimental design space (Fig. 5). **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: the model is still exposed to unknown confounders because of partial observability; the authors note validation has been hard because of the lack of perturbation data, so none of the proposed directions is shown to work.
- **Weaknesses I see (my take)**:
  - It predates the 2025 to 2026 perturbation foundation models. It names no CPA, GEARS or similar method, and the extracted text has no mention of SCCVAE, scConCRL, DCD-FG, Bicycle or AVICI (zero hits for each name). A table that cites this review as the source for SCCVAE and scConCRL is therefore not supported by this arXiv v1 body text; the reference list was not inspected, so a citation under another form is not excluded.
  - The "simulate where assumptions hold" recommendation is stated but not carried out here.
  - The Fig. 2 argument is a single toy chain and shows a failure mode, not its frequency in real data.
- **What would change my mind**: a real Perturb-seq benchmark where a model that relaxes one assumption (for example cycles or imperfect interventions) beats an otherwise identical default-cellSCM model on held-out interventions.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): it supplies the vocabulary (graph-based model vs interventional model, perfect vs imperfect interventions) for the causal framing of the Master's perturbation model and for [E4.9](../04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md)-style tests.
- Hypotheses worth testing **(my take, untested)**:
  - **H-a**: on abstract synthetic SCMs where the knockout is imperfect (partial removal plus off-target edges), a method that assumes perfect interventions loses accuracy on unseen-target effects that an imperfect-intervention variant keeps. Null: no difference. A test would use only simulated data, so it needs no biological inputs.
  - **H-b**: sparse-shift capacity (limit on how many mechanisms change per environment) improves transfer to unseen environments only when the true shift is sparse; otherwise it hurts.

## 8. Related work

[perturbation-cell-tissue-atlas](perturbation-cell-tissue-atlas.md), [cellens](cellens.md), [interpretation-extrapolation-perturbation-review](interpretation-extrapolation-perturbation-review.md), [cinema-ot](cinema-ot.md).

## Resources

- [arXiv abstract](https://arxiv.org/abs/2310.14935) · [local PDF](../papers/causal-ml-single-cell-genomics.pdf)

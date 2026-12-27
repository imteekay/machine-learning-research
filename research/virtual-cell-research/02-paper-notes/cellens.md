# CELLens: Human-guided editing of virtual-cell causal graphs

> Pengcheng Wang, Changjian Chen, Zhuo Tang, You Wu, Long Wang, Feng Yu and Kenli Li. *Human-Guided Causal Knowledge Injection for Virtual Cells* (2026 preprint). [Local PDF](../papers/cellens.pdf) · [arXiv:2608.08430v1](https://arxiv.org/abs/2608.08430v1) · [Author repository](https://github.com/hnu-vis/CELLens)

- **Roadmap phase**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction-notes)
- **Status**: read; code not audited or run
- **Read on**: 2026-12-09

## 1. TL;DR

- **What (paper):** CELLens gives experts three linked views to inspect and modify a concept-level graph and the gene groups behind it.
- **Why it matters (my take):** Graph structure and concept definitions are different modeling assumptions. The interface makes both editable and shows how those choices change the simulator.
- **Main claim (paper):** The workflow supported refinement and candidate discovery in a rice case study and received positive expert feedback. This is a visual analytics design study, not a perturbation prediction benchmark.

## 2. Problem it solves

**(paper)** Automatically inferred graphs can have missing, spurious or ambiguous links. Even a plausible-looking link can connect poorly defined concepts. Reviewing only the edges hides errors in which genes belong to each node.

## 3. Method

- **Graph and simulator (paper, PDF §3):** WGCNA groups co-expressed genes; the first principal component of each group summarizes its activity across cells. PC infers concept relationships. CausCell conditions a diffusion expression model on a structural causal model over those concepts. For a virtual intervention, the system changes a discretized concept state, propagates changes through the SCM, and decodes simulated expression.
- **Map (paper, PDF §5.1 and Fig. 4):** Gene scatterplots sit inside concept regions. A global similarity/layout optimization and local overlap adjustment precede Voronoi-based region construction. Border contact and left-to-right placement encode directed links. GO enrichment summarized by an LLM supplies editable labels. Experts can add, remove, or redirect links.
- **Paths (paper, PDF §5.2):** Breadth-first search finds shortest candidate paths in a graph augmented with undirected PC associations. The score is the absolute target concept response divided by hop count. The concept response averages signed changes among the top 5% of member genes by absolute change. An undirected segment is an association; saliency does not identify a causal path.
- **Membership (paper, PDF §5.3 and Fig. 5):** Within each concept, K-means groups genes using concatenated multi-hot GO terms and simulated expression change, with L2 normalization and elbow-based selection of K. Experts can move a cluster to another concept or split it out as a new one. The refined graph and groupings inform retraining.

## 4. Data

**(paper, PDF §6.1.1)** The [rice single-cell multi-omics atlas](../03-data/datasets.md#rice-single-cell-multi-omics-atlas) profiled 116,564 cells across eight organs. CELLens used expression only: 115,393 retained cells, 2,000 highly expressed genes and 15 initial concepts.

## 5. Evaluation and results

- **Refinement (paper, PDF §6.1.1 and Figs. 6–7):** One expert, with the authors operating the interface, split a microtubule-related cluster from a mixed concept, regrouped two photosynthesis clusters, and added two links. In the test-set **simulation**, mean expression for the biosynthesis-and-stimulus group was 0.131 (95% CI 0.127–0.134) with the initial model after the intervention, 0.156 (0.151–0.160) in the no-intervention control, and 0.162 (0.158–0.165) with the refined model after the intervention. Friedman omnibus p < 0.001 across the three conditions. The paper does not report a separate pairwise test for the refined model versus control in that comparison.
- **Candidate discovery (paper, PDF §6.1.2):** The same expert used the refined model to prioritize candidate rice regulatory relationships. The authors report literature support for one proposed gene pair in the context of grain chalkiness; another suggested relationship was not verified. These are two analytical tasks on the same rice case, not two independent dataset validations.
- **Feedback (paper, PDF §7):** Five experts were interviewed, including three who had participated in design. Feedback was positive; only the case-study expert performed the guided case analysis.

## 6. Critical analysis

- **Limitations (paper):** One modality modeled at a time; dense neighborhoods can crowd the map; independent use and learning curve were not assessed in the guided case study.
- **Weaknesses (my take):** The graph edits and membership edits were bundled, so the change in simulation cannot be attributed to either alone. The paper tests alignment with the expected direction after editing, not prediction against an independently measured intervention. Observational PC does not generally identify a unique DAG even under its standard assumptions, and an association used for path display does not resolve orientation. A responsive gene can be a consequence rather than a regulator; GO labels and saliency help triage hypotheses, not prove mechanisms.
- **What would change my mind (my take):** Compare matched edge-only, membership-only, and combined edits on independently measured responses kept out of edit selection; report transfer to held-out targets separately from graph or annotation agreement.

## 7. Relevance to my research

**(my take)** Keep model-generated explanations for proposing edits and independent outcomes for scoring them. The work motivates [I23](../01-foundations/insights-and-open-questions.md#i23-model-counterfactuals-propose-graph-edits-independent-outcomes-test-them) and [E4.9](../04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md), a narrower test of edge selection on abstract simulated graphs, not a replication of CELLens.

## 8. Related work

- [CausCell](https://doi.org/10.1038/s41467-025-62008-1): the graph-conditioned generative model cited by CELLens.
- [Elements of Causal Inference](./peters-janzing-scholkopf-elements-of-causal-inference.md): assumptions behind structural models and intervention transfer.

## Resources

- [PDF v1](https://arxiv.org/pdf/2608.08430v1) · [HTML v1](https://arxiv.org/html/2608.08430v1). Section and figure numbers above follow the PDF; the HTML rendering numbers them differently.
- [CELLens source](https://github.com/hnu-vis/CELLens) (linked by the authors; implementation claims above are from the paper).

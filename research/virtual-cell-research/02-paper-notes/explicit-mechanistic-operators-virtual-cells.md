# Explicit mechanistic operators in virtual cells: a falsification framework (Perspective)

> Mikolaj Stanczak, Sarfaraz K. Niazi. *Explicit Mechanistic Operators in Predictive Virtual Cells: Evidence, Failure Modes, and a Minimum Falsification Framework for Single-Cell Perturbation Prediction*. Cells (MDPI) 15(18), 1711 (2026). DOI: 10.3390/cells15181711 · Code: none stated

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: read (sections 1-10 and conclusions; about 60k chars of references and tail not read)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: (paper) A critical Perspective (single-author literature selection, not a systematic review) plus a staged protocol (Stages 0-4) to test whether a biologically specified mechanistic operator adds predictive information beyond capacity-matched controls.
- **Why it matters for the virtual cell**: (my take) It formalizes what "mechanistic" must beat; a clean experimental-design template.
- **Main claim**: (paper) Simple controls remain competitive on several OOD tasks; whether a specified topology adds information is unestablished. No stage has been executed and there are no new results.

## 2. Problem it solves

(paper) Whether a mechanistic-rule model predicts OOD perturbation responses better than strong simple, relational, transport-based and learned-dynamical comparators, with an operator-isolation criterion separating operators from structured architectures, relational priors, causal models, geometric regularizers and simulated features.

## 3. Method

(paper) Mechanistic predictive gain (MPG), a normalized score difference between hybrid and the best validation-selected isolation control (not information-theoretic). Minimum testable hybrid for the unfolded protein response: ten-state ODE, intervention operators, count observation model, rank-three discrepancy. Four isolation controls: late fusion, validation-frozen hard-rewiring ensemble, capacity-matched static network, capacity-matched learned-dynamical operator. Paired resampling, multiple comparisons with the best, matched compute.

## 4. Data

(paper) Discusses Adamson UPR (K562), Norman, Replogle, Sci-Plex, Tahoe-100M (preprint), scPerturb. Proposes new K562 data: 12 stressor-dose conditions (tunicamycin, thapsigargin, 6 doses each; 8/2/2 train/val/test), 6 cultures, 336 perturbed and 48 control wells, 16 CRISPRi targets (3 primary known-action classes: HSP90B1, SEL1L, MBTPS2), 120-gene confirmatory panel.

## 5. Evaluation and results

(paper) No results. Design values: MPG threshold 0.25 (sensitivity 0.15, 0.35) with lower bound above zero against all four controls; alpha 0.05/4; discrepancy share bound 0.30; at least 200 admissible rewirings. Literature cited: Ahlmann-Eltze et al. (no deep model beat simple baselines on tasks examined); a 27-method, 29-dataset benchmark; scArchon; PerturbODE. Baselines are central (mean, ridge, encoders, TxPert, PrePR-CT, CMonge).

## 6. Critical analysis

- Limitations (paper): single-author selection; feasibility unknown; UPR is a favorable case; one context and one OOD axis; existence claim ("no study isolates a specified operator") is exposed to one missed study; full protocol is costly; thresholds are untested design choices.
- Weaknesses I see (my take): no data, so it is a proposal; capacity ledger (about 6,000 parameters) matching is hard to verify in practice; no registry record yet.
- What would change my mind: Stage 0/1 synthetic recovery and variance pilot results.

## 7. Relevance to my research

- (my take) Supplies a falsification vocabulary (isolation controls, MPG) I can apply to any structured-prior model, e.g. GEARS graph vs capacity-matched random graph.
- Hypotheses worth testing:
  1. On Norman 2019, GEARS with its GO graph does not beat GEARS with a degree-preserving random rewired graph (200 draws) by more than seed variance on delta Pearson; falsified if it does.
  2. On Adamson UPR (via scPerturb), a ridge on gene embeddings matches a 10-state-style structured model for UPR-module delta; falsified if a capacity-matched structured model beats ridge with paired lower bound above zero.
  3. On Replogle K562 essential, validation-selected best simple model is within 0.25 normalized MPG of any structured model tested; falsified otherwise.

## 8. Related work

(paper) TxPert, PrePR-CT, CMonge, STATE (preprint), latent causal diffusion, PerturbODE, LazyNet, CLAMP, CellBox, scGPT, scFoundation, Geneformer, UCE; roadmaps/surveys of AI virtual cells.

## Resources

- https://doi.org/10.3390/cells15181711
- Supplementary S1: https://www.mdpi.com/article/10.3390/cells15181711/s1

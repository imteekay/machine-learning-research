# MapPFN: in-context learning of causal perturbation maps

> Sextro M, Kłos W, Dernbach G. *MapPFN: Learning Causal Perturbation Maps in Context*. arXiv 2601.21092 (v3, 2026-05-07; no venue stated). Project page: https://marvinsxtr.github.io/MapPFN

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Read via arXiv HTML (first ~100k of ~135k characters, model-extracted); repo not opened.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: read (method and results tables as extracted; last ~35k characters unread)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: **(paper)** A prior-fitted network (PFN): an MMDiT trained with conditional flow matching on synthetic causal systems, which predicts a post-knockout cell distribution from observational cells plus K context (treatment, interventional cells) pairs, with no gradient updates at test time.
- **Why it matters for the virtual cell**: **(my take)** It is a concrete in-context/test-time-adaptation recipe for cells, with a simulator prior instead of a huge real atlas.
- **Main claim**: **(paper)** The pretrained model matches or beats CondOT/STATE on melanoma DEG recovery, with the gain driven by the counterfactual-paired prior and interventional context.

## 2. Problem it solves

**(paper)** Predict unseen gene-knockout effects in a new biological context given a few experiments from that context, in the Virtual Cell Challenge few-shot setup.

## 3. Method

- **(paper)** Cells are tokens; noise, cell states, one-hot treatments in three MMDiT streams; no positional encoding; learned embeddings mark query/context and observational/interventional.
- **(paper)** Priors: linear SCMs (Erdős-Rényi DAGs, d=20, p=0.5) and SERGIO scale-free GRNs with Hill functions and 10x-style noise, hard knockouts. Counterfactual paired prior = fixed SERGIO seed across treatments.
- **(paper)** Test-time augmentation by aggregating over overlapping 50-gene subsets of 100 genes.

## 4. Data

**(paper)** Melanoma (Frangieh, ~218k cells, 248 genes, 3 contexts) and leukemia (Papalexi, ~20k cells, 26 genes); both on 50 genes.

## 5. Evaluation and results

- **(paper)** Baselines: CPA, CondOT, MFM, CellFlow, STATE, identity, oracle. Metrics: Sinkhorn W2, MMD, RMSE, PDS, magnitude ratio, DEG AUPRC.
- **(paper)** Linear SCM: MR 0.99 vs 0.09-0.12 for CondOT/MFM.
- **(paper)** AUPRC melanoma: pretrained 0.34, fine-tuned 0.38, CondOT 0.34, STATE 0.33, random-init 0.12. Leukemia: pretrained 0.16, fine-tuned 0.18, identity 0.18. Ablations (melanoma): no counterfactual prior 0.21, no interventional context 0.13.
- **(my take)** Gains over CondOT on melanoma are within one std; on leukemia the model ties the identity baseline. The authors' text overstates Table 3 (STATE has lower W2 and CondOT/CellFlow lower MMD on melanoma, as I read the extracted table).

## 6. Critical analysis

- Limitations (paper): depends on the synthetic prior; hard knockouts only (no CRISPRi, drugs, combinations); scaling beyond 50 genes; leukemia overshoot (MR 2.56) attributed to only 26 targets.
- Weaknesses I see (my take): 50-gene panels are far from the genome-wide setting; real-data win is modest; no comparison against a mean/linear baseline.
- What would change my mind: a win over a mean-of-perturbations baseline on >=1,000 genes.

## 7. Relevance to my research

- How it relates to the proposal: **(my take)** tests the in-context hypothesis (context set size substitutes for scale).
- Hypotheses worth testing:
  1. On Replogle K562 essential vs Norman: sweep context size K in {0,1,4,16} for MapPFN; falsified if AUPRC is flat in K.
  2. Swap the SERGIO prior for a shuffled-GRN prior: falsified if melanoma AUPRC stays at ~0.34.
  3. Compare with a ridge baseline conditioned on the same K context perturbations: falsified if ridge matches MapPFN within std.

## 8. Related work

CellFlow, STATE ([state-arc](state-arc.md)), scDFM ([scdfm](scdfm.md)), MultiFlow ([multiflow](multiflow.md)), TabPFN-style PFNs.

## Resources

- https://arxiv.org/abs/2601.21092 · https://marvinsxtr.github.io/MapPFN

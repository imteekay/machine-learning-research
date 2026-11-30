# VCBench: benchmarking virtual cell models for in-the-wild perturbation response

> Mao, Zhang, Wen, Wen, Jin, Xu, Wu, Yu, Li, Bai, Liu, Ding, Sun, Gao, Chen (Shanghai AI Lab and collaborators). *VCBench: Benchmarking virtual cell models for in-the-wild perturbation response*. arXiv 2604.27646 (v1 Apr 2026; v2 read). The roadmap label calls it "Benchmarking virtual cell models for in-the-wild perturbation response".

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read abstract + HTML through part of Results; remainder summary-level. (Distinct from the `vcbench-biollm` note, which covers a different VCBench-for-FMs preprint.)

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (results-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: do virtual cell models generalize to unseen cell backgrounds, unseen perturbations and cross-study data? **(paper)**
- **Approach**: embedding-guided holdouts (STACK, scGPT, UCE, ESM2, Morgan/UniMol); cell_eval v0.6.6 metrics (DE direction, top-50 overlap, PDCorr, MSE, rank); nine models (CPA, BioLORD, SAMS-VAE, scLAMBDA, PRnet, GenePert + Linear Additive, Latent Additive, Decoder Only); datasets McFarland2020 (170 cell lines), Kang2018 CD4 T (8 donors), Norman2019, SciPlex3 (188 compounds), K562 Adamson/Dixit/Replogle for cross-study. **(paper)**
- **Results**: McFarland STACK-guided split: top-50 DE overlap 21% lower than random, fold-change rank agreement 25% lower, PDCorr only 3% lower; Kang: all nine models PDCorr >0.9 while top-50 DE overlap ~0.35; gene pairs: direction error ~36/29/23% for zero/one/two seen constituents, top-50 overlap <0.20 even with both seen; compounds: CPA and Latent Additive direction ~81% but amplitude ratio <0.30, Linear Additive amplitude ~1 but direction ~49%; cross-study direction 57.4% pooled rising to 61.4–63.0% with alignment (Anchor, MNN, scVI); Linear Additive has the best mean rank for held-out donors; no model ranks first across all four task families. **(paper)**
- **Implications**: high aggregate correlation coexists with poor recovery of affected genes. **(paper)**

## 1. TL;DR

- **What**: an OOD benchmark with embedding-guided holdouts.
- **Why it matters for the virtual cell**: quantifies generalization as a function of train–test similarity.
- **Main claim**: linear baselines remain competitive; generalization falls with dissimilarity. **(paper)**

## 2–5. Problem, method, data, results

As above.

## 6. Critical analysis

- Limitations (summary): representative model subset; cross-study mostly K562; source selection unsolved; steady state only (no dose/time). **(summary)**
- Weaknesses I see: embedding used to define holdouts (STACK, scGPT...) can bias which cells are "far". **(my take)**
- What would change my mind: the similarity–error curve replicating with a model-independent distance.

## 7. Relevance to my research

- Directly supports a similarity-binned error plot in E0.4 (positivity proxy).
- Hypotheses worth testing: *extra training sources help only when they reduce distance to the target, not by cell count*.

## 8. Related work

[PerturBench](./perturbench.md), [vcbench-biollm](./vcbench-biollm.md), [Systema](./systema.md).

## Resources

- https://arxiv.org/abs/2604.27646

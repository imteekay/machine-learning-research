# DeepFM: shared-embedding FM plus DNN for CTR

> Guo, Tang, Ye, Li, He. *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction*. IJCAI 2017 (venue from my memory, not on fetched page). [PDF](../papers/deepfm-factorization-machine-ctr.pdf) · arXiv: 1703.04247 (v1 PDF fetched; version/date not otherwise confirmed)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-feature-interactions-and-deep-ctr-models)
- **Funnel stage**: ranking
- **Status**: skimmed (read via ar5iv HTML text extraction; local PDF reader unavailable, figures not inspected)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: FM (order 1 and 2) and a DNN share one embedding table; output sigmoid(y_FM + y_DNN), trained end to end, no pre-training or manual crosses. (paper)
- **Why it matters for recsys/search**: Cheap pairwise crosses plus high-order MLP in one model; Wide & Deep without hand-built wide features. (my take)
- **Main claim**: Best AUC and logloss among 9 models on Criteo and a proprietary app-store dataset. (paper)

## 2. Problem it solves

Wide & Deep needs expert feature engineering for the wide part; FNN needs FM pre-training; PNN lacks low-order terms. (paper)

## 3. Method

FM component (per-feature weight plus inner products of latent vectors) and deep component (feed-forward on shared embeddings), jointly trained. (paper)

## 4. Data

- Criteo: ~45M rows, 13 continuous + 26 categorical, random 90/10 split (not temporal). (paper)
- Company* app store: 7 days train, next day test, ~1B records, proprietary. (paper)

## 5. Evaluation and results

- Baselines: LR, FM, FNN, IPNN, OPNN, PNN*, LR&DNN, FM&DNN (authors' own Wide & Deep reimplementation). (paper)
- Tuning: Criteo settings copied from Qu et al. 2016 (dropout 0.5, 400x3, Adam) and DeepFM uses the same; no per-baseline tuning stated. Company* had a "parameter study" per model. Baselines are not shown to be equally tuned. (paper)
- Table 2, Criteo AUC / logloss: DeepFM 0.8007 / 0.45083; PNN* 0.7987 / 0.45214; OPNN 0.7982; LR&DNN 0.7981; FM 0.7892; LR 0.7686. Company* AUC: DeepFM 0.8715 vs FNN 0.8683, FM 0.8678, LR 0.8640. (paper)
- No std, CI, or significance tests; appears single run. Gain over runner-up 0.002 AUC (Criteo), 0.003 (Company*), likely within plausible seed and tuning noise (my take; not measured). Reported "0.25% / 0.37%" improvements are over second best.
- No online A/B by the authors. (paper)

## 6. Critical analysis

- Limitations (paper): future work only (pooling layers, GPU clusters); own simplified Wide & Deep may disadvantage that baseline.
- Weaknesses I see (my take): random split on Criteo leaks time; single run; later work (DCN V2 with tuned baselines) shows DeepFM equals a tuned DNN to 4 decimals (0.8099 vs 0.8098 AUC), so the claimed edge largely vanishes under tuning.
- What would change my mind: multi-seed result with equally tuned DNN showing a gap beyond noise.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supports the claim that a neural ranker needs explicit cross structure to match GBDT on tabular features (my take).
- Transfer to a housing marketplace: FM crosses of high-cardinality IDs (neighborhood x user segment) are cheap, but with unique perishable listings the item-ID embedding is cold, so crosses must use attributes. Prevents wasting capacity on ID crosses that never get trained.
- Hypotheses worth testing:
  1. DeepFM vs tuned DNN of equal params on a temporal split: AUC difference within 2 seed std (replicating the DCN V2 finding). Prevents adopting complexity for noise-level gain.
  2. Random vs temporal split changes the model ranking among FM, DNN, DeepFM. Prevents leakage-driven model selection.

## 8. Related work

Wide & Deep, FNN, PNN, FM (Rendle), DCN V2, xDeepFM.

## Resources

- https://arxiv.org/abs/1703.04247

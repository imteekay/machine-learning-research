# DLRM: Meta's reference embedding + dot-interaction recommender and its parallelism

> Naumov, Mudigere, Shi, Huang, Sundaraman, Park, Wang, Gupta, Wu, Azzolini, Dzhulgakov, et al. (Facebook). *Deep Learning Recommendation Model for Personalization and Recommendation Systems*. arXiv preprint 2019 (no venue on fetched page). [PDF](../papers/dlrm-deep-learning-recommendation-model.pdf) · arXiv: 1906.00091 (v1 PDF fetched; date June 2019 from ID) · Code: PyTorch/Caffe2 (not inspected)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-feature-interactions-and-deep-ctr-models)
- **Funnel stage**: ranking | serving
- **Status**: skimmed (read via ar5iv HTML text extraction; local PDF reader unavailable, Figure 5 curves not inspected)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Embeddings for categoricals, bottom MLP for dense features, pairwise dot products among all vectors, concatenation, top MLP, sigmoid. (paper)
- **Why it matters for recsys/search**: Open reference implementation and benchmark; documents the hybrid model-parallel (embeddings) and data-parallel (MLPs) training pattern. (paper, my take)
- **Main claim**: Competitive with DCN on Criteo Kaggle with higher train/validation accuracy; main contribution is the system design, not accuracy. (paper)

## 2. Problem it solves

Unifies embedding-based recsys and MLP predictive models in a reproducible, parallelizable open model. (paper)

## 3. Method

- Embedding dim equals bottom MLP output dim so dot products are defined. Bottom MLP 512-256-64, top MLP 512-256 in the experiment. (paper)
- Embedding tables sharded across devices, MLPs data-parallel, butterfly all-to-all shuffle, allreduce for MLP grads; not natively supported by Caffe2/PyTorch. (paper)

## 4. Data

Criteo Ad Kaggle (~45M, 7 days; days 1-6 train, day 7 split val/test, temporal), Criteo Terabyte (24 days), synthetic/random generators for hardware testing. Accuracy experiments use Kaggle only. (paper)

## 5. Evaluation and results

- One baseline: DCN with 6 cross layers, deep 512-256, "as-is without extensive tuning"; both about 540M params, embedding dim 16, SGD and Adagrad, 1 epoch, no regularization. Baseline is untuned. (paper)
- Metric: train and validation accuracy curves only (Figure 5); no numbers in text, no AUC or logloss, no seeds, no CI. Claim "slightly higher" is not quantified and cannot be judged against noise. (paper)
- Hardware: Big Basin 8x V100; synthetic model (8 tables x 1M rows, dim 64, batch 2048): ~256 s CPU vs 62 s GPU per 1000 batches; embedding lookups and FC dominate. (paper)
- Independent evidence: DCN V2's tuned comparison puts DLRM last on Criteo (logloss 0.4427 vs DNN 0.4421, AUC 0.8092), i.e. dot interaction gives no gain over a tuned MLP there. (paper: DCN V2, not DLRM; my take on implication)

## 6. Critical analysis

- Limitations (paper): detailed performance study deferred; explicit inter-device copies; no combined-parallelism support in frameworks.
- Weaknesses I see (my take): accuracy claim rests on one dataset, one untuned baseline, accuracy rather than AUC/logloss; accuracy is a poor metric under heavy class imbalance.
- What would change my mind: tuned multi-seed AUC with a strong MLP/GBDT baseline showing a gap.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supports the claim that a neural ranker needs explicit cross structure to match GBDT on tabular features (my take).
- Transfer to a housing marketplace: the system pattern matters more than the architecture; a marketplace has far smaller embedding tables, so sharding is unnecessary and the dot-interaction choice should be judged on accuracy only. Dense features (price, area, distance) go through the bottom MLP, which is where numeric encoding matters.
- Hypotheses worth testing:
  1. At housing scale (small tables), DLRM dot interaction matches an equal-param MLP within 2 seed std on AUC and NDCG. Prevents adopting a system-motivated architecture without accuracy evidence.
  2. Replacing the bottom MLP with quantile/periodic numeric embeddings improves AUC more than swapping interaction type. Locates where the gain really is.

## 8. Related work

DCN, DCN V2, DeepFM, Wide & Deep, later Wukong/DHEN scaling work.

## Resources

- https://arxiv.org/abs/1906.00091

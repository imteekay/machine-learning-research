# DIN: target-aware attention over user behaviors for CTR

> Zhou, Song, Zhu, Fan, Zhu, Ma et al. (Alibaba). *Deep Interest Network for Click-Through Rate Prediction*. KDD 2018 (arXiv v1 2017-06-21, latest revision 2018-09-13). [PDF](../papers/deep-interest-network-ctr.pdf) · arXiv: 1706.06978 · Code: not inspected

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = company post; **(my take)** = my inference.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation)
- **Funnel stage**: ranking
- **Status**: read (full text via ar5iv HTML render; local PDF saved but not rendered here, figures not viewed directly)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A local activation unit weights each historical behavior by relevance to the candidate ad, so the user vector depends on the candidate. (paper)
- **Why it matters for recsys/search**: Introduces target attention in ranking, the basis for SIM and many later ranking models. (my take)
- **Main claim**: Beats Wide&Deep/PNN/DeepFM; online up to +10.0% CTR, +3.8% RPM (author-reported). (paper)

## 2. Problem it solves

Embedding&MLP pools all behaviors into one fixed-length vector, a bottleneck for users with diverse interests. (paper)

## 3. Method

- Attention weight from an MLP over (behavior, candidate, their outer-product-like interaction); NOT softmax-normalized, to keep interest intensity. (paper)
- Mini-batch aware L2 regularization: penalize only embeddings present in the batch. (paper)
- Dice: data-adaptive PReLU whose rectification point follows batch mean/variance. (paper)
- LSTM over behaviors tried, no gain (authors attribute to multiple concurrent interests). (paper)

## 4. Data

Amazon Electronics (192k users, 63k goods, 1.69M samples; last review as test target), MovieLens-20M (138k users, ratings 4-5 positive; users split 100k train / 38k test), Alibaba display ads (60M users, 0.6B goods, 2.14B samples; 2 weeks train, next day test). Only Amazon/MovieLens are public. (paper)

## 5. Evaluation and results

- **Metrics**: user-weighted AUC and RelaImpr vs base model. (paper)
- **Baselines**: LR, BaseModel (Embedding&MLP), Wide&Deep, PNN, DeepFM. Tuning effort not detailed in what I read. (paper)
- **Results (author-reported)**: Amazon AUC 0.8624 base, 0.8818 DIN, 0.8871 DIN+Dice. MovieLens DIN 0.7337, +Dice 0.7348. Alibaba: DIN+MBA+Dice AUC 0.6083, RelaImpr 11.65%, +0.0113 absolute over base; MBA beat frequency filtering, dropout, DiFacto. (paper)
- **Online**: May-June 2017 A/B, up to +10.0% CTR, +3.8% RPM, not independently verified. Serving under 10 ms for hundreds of ads. (paper)

## 6. Critical analysis

- Limitations (paper): sequence order not exploited; one company's data plus two public sets; public gains smaller.
- Weaknesses I see (my take): Absolute AUC on Alibaba is low (0.61), so +0.011 is small in absolute terms; no confidence intervals; unnormalized attention ablation not shown in what I read; public splits differ from the production temporal split.
- What would change my mind: a tuned MLP with candidate-history cross features matching DIN.

## 7. Relevance to my research

- Research proposal: target attention is the ranking-stage counterpart to SASRec retrieval.
- Transfer to a housing marketplace (my take): The user history (viewed listings) is very informative about the candidate only along dimensions like price band, bedrooms and neighborhood, so attention should run on those attributes, not item IDs (IDs are perishable). Mini-batch aware regularization targets exactly the long-tail ID problem, which is acute with unique inventory. Rare delayed labels (visit/offer) limit how much attention can learn; train on view/save/inquiry proxy labels.
- Hypotheses worth testing:
  1. H1: Target attention over attribute embeddings (price, beds, geo cell) beats mean pooling on a temporal split in AUC for new listings; failure prevented: a fixed user vector blurring multiple search intents (two neighborhoods at once). E7.0 saw attention vs mean at toy scale only.
  2. H2: Non-normalized attention outperforms softmax for users with many strong-intent views (intensity matters), else null.

## 8. Related work

Wide&Deep, DeepFM, PNN, DIEN, SIM, SASRec.

## Resources

- arXiv: https://arxiv.org/abs/1706.06978

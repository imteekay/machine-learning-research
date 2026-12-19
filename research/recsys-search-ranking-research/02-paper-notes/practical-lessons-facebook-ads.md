# Practical Lessons (Facebook): GBDT leaves + online LR for ad CTR

> Xinran He, Junfeng Pan, Ou Jin, Tianbing Xu, Bo Liu, Tao Xu, Yanxin Shi, Antoine Atallah, Ralf Herbrich, Stuart Bowers, Joaquin Quinonero Candela (Facebook). *Practical Lessons from Predicting Clicks on Ads at Facebook*. ADKDD 2014 (Aug 24-27, New York). [PDF](../papers/practical-lessons-predicting-clicks-ads-facebook.pdf) · DOI: 10.1145/2648584.2648589 · arXiv: none · Code: none

PDF source: author-hosted copy at quinonero.net (the file's own ACM copyright block and DOI match the ADKDD'14 paper). Not a publisher-hosted link.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-feature-interactions-and-deep-ctr-models), [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems), secondary [Phase 2](../00-plan/roadmap.md#phase-2-learning-to-rank-and-gbdt-rankers)
- **Funnel stage**: ranking (final-stage click prediction; paper notes a cascade of increasing cost upstream)
- **Status**: read (full text, 9 pages)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A hybrid CTR model: boosted decision trees act as a supervised feature transform (each tree's leaf index becomes a one-hot input) feeding an online-trained sparse logistic regression. The paper also reports many practical ablations: freshness, learning rates, trees, features, subsampling. (paper, S3)
- **Why it matters for recsys/search**: It is an early, quantified template for GBDT-to-sparse-linear stacking, data freshness, per-coordinate learning rates, negative downsampling with recalibration, and an online label joiner with a waiting window. (paper)
- **Main claim**: The hybrid beats either LR or trees alone by over 3% relative NE (LR+Trees 96.58% vs trees-only 100%, LR-only 99.43%; Table 1); retraining daily rather than weekly cuts NE by about 1% (Fig. 2). (paper, author-reported)

## 2. Problem it solves

(paper) Click prediction accuracy and calibration drive auction efficiency (S1). The system must be robust, adaptive and learn from massive data. The paper asks which fundamentals matter most: model structure, data freshness, learning rate scheme, feature choice, data volume.

## 3. Method

(paper)
- **Hybrid (S3, S3.1, Fig. 1)**: GBM (L2-TreeBoost) trained in batch; each tree is a categorical feature whose value is the leaf index (1-of-K coding); a sparse LR on top, trained online. Binning continuous features and Cartesian-product tuple features are the hand-made analogues of what trees do.
- **Online learners (S3.3)**: LR with SGD and five step-size schemes (per-coordinate `alpha/(beta+sqrt(sum g^2))`, per-weight sqrt, per-weight, global, constant), compared with BOPR (Bayesian online probit regression, Eq. 3-5). Parameters grid-searched (Table 2).
- **Online joiner (S4, Fig. 4)**: stream-to-stream join of impressions with clicks on request ID using a HashQueue; impressions without a click inside a waiting window become negatives. Tension between recency and click coverage; uncovered clicks bias CTR downwards (a small bias which can be measured and corrected). Anomaly protection: detach the trainer if the data distribution shifts abruptly (for example a stale click stream gives zero CTR).
- **Containment (S5-6)**: number of trees, boosting feature importance, historical vs contextual features, uniform subsampling, negative downsampling and recalibration `q = p / (p + (1-p)/w)` (S6.3).

## 4. Data

(paper) Proprietary Facebook ads impressions from one arbitrary week in Q4 2013, split into train/test with simulated streaming (S2). No public data, and feature details withheld for policy reasons (S5.2). Nothing to add to [datasets](../03-data/datasets.md).

## 5. Evaluation and results

(paper, author-reported; offline only, no online A/B)
- **Metrics**: Normalized Entropy (NE; log loss normalised by background-CTR entropy, Eq. 1) and calibration (predicted/observed CTR). AUC is discussed but not the headline.
- **Table 1**: NE relative to trees-only: LR+Trees 96.58%, LR-only 99.43%, trees-only 100%. Tree transforms give over 3.4% relative NE decrease vs plain LR; typical feature experiments gain "a couple of tens of a percent".
- **Fig. 2**: train on one day, test on days 0-6; NE degrades with delay; about 1% NE between weekly and daily retraining.
- **Fig. 3 / Table 2**: per-coordinate learning rate is best; per-weight is about 5% NE worse; global and per-weight rates stop learning too early (rate decays too fast for rare features).
- **Table 3**: BOPR vs per-coordinate LR: NE 99.82% relative to LR (practically equal). LR model is half the size; BOPR gives a predictive distribution usable for exploration.
- **Figs. 5-7**: most NE gain comes from the first 500 trees (last 1000 trees under 0.1%); one submodel overfits past 1000 trees. Top 10 features carry about half the importance; the last 300 under 1%.
- **Table 4 / Figs. 8-9**: top 10 features are all historical; models with all/historical/contextual features give NE 95.65% / 96.32% / 100% (relative to contextual). Contextual-only loses 4.5% accuracy versus all features. Contextual features are indispensable for cold start, and rely more heavily on data freshness (Fig. 9).
- **Figs. 10-11**: 10% of training data costs only about 1% NE; negative downsampling rate 0.025 is best (Fig. 11).
- **Splits and baselines**: temporal (train week then later day tests), not random; baselines are internal variants (LR, trees-only); the paper does not compare against external models; grid search was applied to learning-rate parameters.

## 6. Critical analysis

- Limitations (paper): feature details and data scale are withheld; the online joiner is described as experimental; cold-start relies on contextual features (S5.3).
- Weaknesses I see (my take):
  - Dated (2013 data, pre deep CTR); the GBDT+LR gain over modern deep models is untested here, and the 3% gain is relative NE and may shrink against a strong DNN.
  - Offline only: no A/B test reported, so the claim that NE improvements translate to revenue rests on stated intent.
  - Single week, no seeds or confidence intervals, so small differences (BOPR 99.82%) cannot be called significant.
  - The "historical features dominate" result also reflects the label-generating process (repeat advertisers/users) and says little about cold items.
  - Negative downsampling optimum of 0.025 is dataset specific.
- What would change my mind: repeating Table 1 with a tuned GBDT-only ranker and a modern deep CTR model on public data; checking whether the leaf-encoding gain persists when features are already well binned.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: matches the proposal's emphasis that a strong GBDT ranker baseline plus feature engineering must be beaten fairly before claiming deep-model gains.
- Transfer to a housing marketplace (location, perishable inventory, interference):
  - Data freshness maps directly to inventory churn. Daily retraining benefit is measured here on ads; for housing, price and status changes may make features stale within hours. (my take)
  - Delayed/rare labels: the joiner's waiting-window trade-off (recency vs click coverage) is the same shape as the lead/visit/rental conversion window problem. Labels arriving after the window are counted as negatives and bias CTR downward; the paper says the bias can be measured and corrected. For housing the window is days to weeks, so bias is much larger. (my take)
  - Negative downsampling plus recalibration is cheap and well documented; needed because positives are rare.
  - Historical features (listing CTR, user history) are the strongest signal here but are unavailable for new listings. Perishable inventory means contextual/content/geo features must carry cold start. (paper S5.3 supports contextual features for cold start)
  - Interference is not addressed by the paper (single-sided ads, independent impressions).
- Hypotheses worth testing:
  1. H1: GBDT-leaf-encoded features plus LR beat a plain GBDT on a rare-label, small-data marketplace simulation by at least 1% NE. Why: tests whether the 2014 gain still holds against a tuned GBDT, preventing an unnecessary extra stage. Null: no gain over tuned GBDT.
  2. H2: with delayed labels (window w days), the NE-optimal waiting window under churn is shorter than the one that maximises click coverage. Why: finds when waiting for labels costs more in staleness than it gains in label correctness.
  3. H3: calibration drifts after negative downsampling unless `q = p/(p+(1-p)/w)` is applied; verify on the toy stack (could already be covered by E7.0 calibration checks; to be checked before running).

## 8. Related work

(paper) Bing BOPR (Graepel 2010); Google "Ad click prediction: a view from the trenches" (McMahan 2013, per-coordinate rate); Photon joiner (Ananthanarayanan 2013); Thompson sampling (Chapelle and Li 2012); Predictive model performance offline/online (Yi 2013). See also [COLD](cold-pre-ranking.md) for the later pre-ranking cascade and [QR trick](qr-trick-compositional-embeddings.md) for sparse-embedding compression (same Facebook group, DLRM).

## Resources

- DOI: https://doi.org/10.1145/2648584.2648589
- PDF (author-hosted): https://quinonero.net/Publications/predicting-clicks-facebook.pdf

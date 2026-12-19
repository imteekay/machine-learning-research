# Monolith: collisionless embedding table plus minute-level online training

> Liu, Zou, Zou, Wang, Zhang, Tang, Zhu, Zhu, Wu, Wang, Cheng (ByteDance; Zhu at Fudan). *Monolith: Real Time Recommendation System With Collisionless Embedding Table*. ORSUM workshop at ACM RecSys 2022 (Sept 2022). [PDF](../papers/monolith-collisionless-embedding-table.pdf) · arXiv: [2209.07663v2](https://arxiv.org/abs/2209.07663) (v2, 27 Sep 2022) · Code: "to be released soon" (paper footnote; not inspected) · Blog: none used

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems)
- **Funnel stage**: serving (training and serving infrastructure for ranking models)
- **Status**: read (full PDF text; figures read as extracted axis data, not visually inspected)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A TensorFlow-based parameter-server system with (a) a Cuckoo-hash embedding table that avoids ID collisions, with occurrence-threshold and expiry filters, and (b) a streaming pipeline (Kafka, Flink joiner) that trains on live data and syncs sparse parameters to serving every minute. (paper)
- **Why it matters for recsys/search**: It turns "freshness" into engineering knobs (sync interval, snapshot interval, ID admission/expiry) and says which can be relaxed. Hash-trick collisions and stale models are silent quality losses.
- **Main claim**: Collisionless tables beat hashed tables, and shorter sync intervals give higher online AUC. Daily PS snapshots are enough because losing a day of updates on a few shards is negligible. (paper, Sec. 3.2)

## 2. Problem it solves

(paper) Recsys features are sparse, categorical, growing (users/items arrive constantly) and the data is non-stationary (concept drift). TF/PyTorch fixed-size dense embedding variables force hashing with collisions, and batch-train/serve separation means the model never sees fresh feedback. Sec. 1.1-1.2.

## 3. Method

- **Hash table (Sec. 2.1)**: Cuckoo hashmap with two tables and two hash functions; worst-case O(1) lookup/delete, expected amortized O(1) insert. Implemented as a native TF resource op. (paper)
- **Memory control (Sec. 2.1)**: admit an ID only after an occurrence threshold (tunable per model) plus a probabilistic filter; expire IDs after inactivity (tunable per table). Justification: long-tail IDs seen a handful of times are under-fit; stale IDs waste PS memory. (paper)
- **Two stages (Sec. 2.2)**: batch stage (one pass over history, used when architecture changes) and online stage (consume live examples, update training PS, periodically sync to serving PS). (paper)
- **Streaming engine (Sec. 2.2.1, Fig. 4)**: one Kafka queue for user actions, one for features; a Flink online joiner produces labeled examples into a third queue consumed by online training directly and by batch training via an HDFS dump. (paper)
- **Online joiner (Sec. 2.2.2)**: unique request key pairs actions with logged features despite out-of-order arrival; delayed actions (days) are handled with an on-disk KV store behind an in-memory cache. Negative sampling is corrected with log-odds correction at serving. (paper)
- **Parameter sync (Sec. 2.2.3)**: keep a set of "touched keys" and push only those sparse rows at minute level; dense params sync about daily (scheduled at low traffic). Authors accept dense/sparse version inconsistency because dense params move slowly and "no conspicuous loss" was seen. (paper)
- **Fault tolerance (Sec. 2.3)**: snapshot training PS daily. (paper)

## 4. Data

- **MovieLens ml-25m**: 25M ratings, ~162K users, ~62K movies; ratings >=3.5 positive else negative (extracted text shows "scores >= 3 ... 5"; threshold glyph is garbled, check PDF). DeepFM, metric AUC. Collision experiment: MD5-hash IDs into a smaller space; Table 1 collision rates 7.73% users, 2.86% movies. Split not described. (paper, Sec. 3.1.1)
- **Internal production dataset**: ~1000 embedding tables, multi-tower model, ID space 2^48 hashed to 2^25 via two 2^24-sized tables (baseline). Measured as online serving AUC on live traffic. Not public. (paper)
- **Criteo Display Ads Challenge** (public, Kaggle): 7 days chronological; 5 days batch-train, 2 days split chronologically into N shards (N=10, 50, 100, about 5 h, 1 h, 30 min intervals); Algorithm 1 simulates online training (evaluate on shard i with synced params, then train on shard i). (paper, Sec. 3.1.2)
- Datasets to add to [datasets](../03-data/datasets.md): none new beyond Criteo and MovieLens-25M.

## 5. Evaluation and results

All numbers author-reported (paper); not independently verified.

- **Collisions (Figs. 7-8)**: collisionless DeepFM on MovieLens has higher test AUC from epoch 1 and converges higher (axis 0.805-0.825); on the production model, higher online AUC across 12 days (axis 0.770-0.790). No numeric table given; only figures. Baseline is a single hashing scheme, tuning of the baseline not described. (paper)
- **Sync interval, Criteo (Table 2, Fig. 9-10)**: avg AUC online/batch: 5 h 79.66/79.42, 1 h 79.78/79.44, 30 min 79.80/79.43. So online beats the frozen batch model by about 0.2-0.4 AUC points, and 5h to 30min adds about 0.14 points. Mean+-std given, number of runs not stated. (paper)
- **Live A/B on an Ads model (Table 3)**: "AUC improvement %" of online over batch: 14.443, 16.871, 17.068, 14.028, 18.081, 16.404, 15.202 over 7 days. (paper) (my take) Magnitudes of 14-18% AUC improvement are implausibly large for AUC itself and are inconsistent with the 0.2-0.4 point Criteo gap; the metric definition is unstated (possibly relative improvement in some other quantity). Treat as unverified.
- **PS reliability (Sec. 3.2.2)**: back-of-envelope, not an experiment: 0.01% daily PS failure rate, 1000 PS, DAU 15M gives about 15,000 users losing one day of feedback every 10 days; claimed negligible. (paper)
- No comparison against other published systems despite the conclusion claiming "best performance compared to existing solutions". (my take)

## 6. Critical analysis

- Limitations (paper): code unreleased; many production results are internal; dense parameters may be stale relative to sparse.
- Weaknesses I see (my take): (1) Criteo "online" uses only 2 days after 5 days of batch training and one model (DeepFM); the gain mixes "fresher parameters" with "more training data seen" unless the batch baseline is also given those shards (in Algorithm 1 the batch model is not trained on them, so the comparison is not fresh-vs-stale at equal data). (2) 2^48 to 2^25 text inconsistent with 2^24 modulus. (3) Table 3 metric unclear. (4) No ablation separating expiry/filtering from collisionlessness. (5) Reliability argument assumes user-sharded state and uniform distribution; heavy-tail items/ads on one shard would lose more.
- What would change my mind: an equal-data comparison (batch retrained on the same shards as the online model) showing the freshness gain disappears, or a public replication of the collision gap on temporal splits.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supports the claim that freshness and skew, not architecture, can dominate production gains; relevant to the Phase 10 serving path.
- Transfer to a housing marketplace (location, perishable inventory, interference): (my take) Listings are unique and perishable, so a new listing has a handful of events before it is gone; the occurrence-threshold admission would exclude exactly the listings that need cold-start treatment, so admission must route low-count IDs to content/geo features, not drop them. Expiry fits well (rented listing = dead ID, memory freed). Rare delayed labels (visit, application, lease: days to weeks) are the joiner's "delayed action" case, but minute-level sync only helps for fast labels (click, save); slow labels arrive after the listing's relevant window. Interference: online training on logged feedback amplifies the model's own exposure bias (see Sculley note), and demand on a unique unit is shared across users.
- Hypotheses worth testing:
  - H1: On a chronological split of an item-churn dataset, an equal-data comparison of "retrain every k hours" vs frozen model shows an AUC/NDCG gain that grows as item lifetime shrinks relative to the sync interval; null: gain equals the Criteo-style gain regardless of lifetime. Why it matters: tells whether freshness spend is justified for perishable inventory.
  - H2: Hash-trick collisions hurt tail (new, low-count) items disproportionately versus head items. Why: a global AUC hides the cohort that matters for new listings.

## 8. Related work

Hash-trick and low-collision hashing (Instagram, Grubhub refs in the paper), XDL, Persia, Kraken, AIBox (paper refs 7, 12, 14, 20, 21); concept drift survey (Gama et al.). See also [Hidden Technical Debt](hidden-technical-debt.md) and [ML Test Score](ml-test-score.md).

## Resources

- arXiv abs: https://arxiv.org/abs/2209.07663
- Local PDF: ../papers/monolith-collisionless-embedding-table.pdf

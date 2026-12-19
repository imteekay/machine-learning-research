# QR trick: compositional embeddings from complementary partitions

> Hao-Jun Michael Shi, Dheevatsa Mudigere, Maxim Naumov, Jiyan Yang. *Compositional Embeddings Using Complementary Partitions for Memory-Efficient Recommendation Systems*. KDD 2020; arXiv v2 28 Jun 2020 (v1 4 Sep 2019). [PDF](../papers/compositional-embeddings-complementary-partitions-qr-trick.pdf) · DOI: 10.1145/3394486.3403059 · arXiv: 1909.02107 · Code: DLRM repo (`facebookresearch/dlrm`, named in the paper; not inspected)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-feature-interactions-and-deep-ctr-models), [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems)
- **Funnel stage**: ranking (embedding tables; also applies to retrieval towers)
- **Status**: read (full text, 11 pages incl. appendix proofs; arXiv v2)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Replace one huge embedding table with k small tables indexed by complementary partitions of the ID set (e.g., `i mod m` and `i div m`), then combine the looked-up vectors (best: element-wise product). Each category still gets a unique vector but memory drops from O(|S|D) to as low as O(k |S|^(1/k) D). (paper, S2-4)
- **Why it matters for recsys/search**: Embedding tables are the memory bottleneck for training and serving (tables up to ~10^7 rows, D ~ 100, multiple GB each). The usual fix, the hashing trick, collides unrelated IDs. (paper, S1)
- **Main claim**: On Criteo Kaggle with DCN and DLRM, QR with multiplication beats the hashing trick at equal parameter count; at 4 collisions it is within 0.3% (DCN) / 0.7% (DLRM) of the full-table loss, and similar quality to 4-collision hashing is reached with up to 60 collisions, about 15x smaller. (paper, S5.3, Fig. 4-5; author-reported)

## 2. Problem it solves

(paper) Hashing `i mod m` with m << |S| maps many categories to one vector and loses information, with rapid quality deterioration (S2). Learned codebooks avoid collisions but need O(|S|D) storage for the codes (S6), so they do not help when |S| >> D.

## 3. Method

(paper)
- **QR trick (Alg. 2, Eq. 5)**: `x_emb = W1[i mod m] (.) W2[i div m]`, tables of size m and |S|/m. Memory O(|S|/m D + mD).
- **Complementary partitions (Def. 1)**: a family of partitions where any two distinct categories differ in at least one partition. Examples: naive (full table), quotient-remainder, generalized QR (mixed radix), Chinese-remainder (pairwise-coprime moduli). Natural attribute partitions (for example year/make/type for cars) are also allowed (S3.1).
- **Composition ops (S4)**: concat, add, element-wise multiply; plus the "feature generation" variant (separate features, more parameters). Theorem 1 (appendix C): with concat and distinct rows, embeddings are unique. Uniqueness proofs for the partition families are in appendix B.
- **Path-based variant (S4.1)**: first table then per-partition transforms (linear or MLP). Preliminary results (Table 1) do not beat operation-based composition; best hidden size 64.

## 4. Data

(paper) Criteo Ad Kaggle (display advertising): ~45M rows, 7 days, 13 dense + 26 categorical features. Training uses the first 6 days; day 7 is split equally into validation and test (a temporal split). Dense features are log-transformed. Categories are pre-mapped to unique indices. Public, 
http://labs.criteo.com/2014/02/kaggle-display-advertising-challenge-dataset/ (link as given in the paper; access not re-verified). Add to [datasets](../03-data/datasets.md) if not present (coordinator).

## 5. Evaluation and results

(paper, author-reported)
- **Models**: modified DCN (deep 512-256-64, 6 cross layers, emb dim 16) and Facebook DLRM (bottom MLP 512-256-64, top MLP 512-256, emb dim 16) (S5.1). Full-table baseline has about 5.4e8 parameters (Fig. 5 caption).
- **Training**: Adagrad or AMSGrad (whichever gives best validation loss, default hyperparameters), one epoch, batch 128, no regularisation, 5 trials with mean and one std shown (S5.2). Metric is binary cross-entropy (test loss); no AUC or calibration reported.
- **Fig. 4**: at 4 collisions (about 4x smaller), QR-mult sits between hashing and full-table validation loss.
- **Fig. 5**: sweep of 2-7 and 60 collisions; multiplication is best overall and close to feature-generation (which costs about 0.5M extra params for DLRM); it "significantly outperforms" other ops on DCN. AMSGrad beat Adagrad for multiplication. 4 collisions: within 0.3% (DCN) and 0.7% (DLRM) of the full-table loss.
- **Figs. 6-7 (threshold)**: applying compression only to tables above a size threshold helps; the best op differs (mult for DCN, concat for DLRM); DLRM gap improves from 0.7% to 0.5% at 4x reduction.
- **Baseline quality**: the hashing trick uses the remainder function; no frequency-aware or learned-hash baselines. Differences are in the third decimal of log loss (about 0.450 to 0.475), so absolute effects are small and need the 5-trial bars to interpret.

## 6. Critical analysis

- Limitations (paper): ignores category frequency; cannot learn structure as in codebook learning; Criteo categories have no known structure, so partitions are arbitrary (S5.5, S7). The quality drop is arbitrary if the partitions do not match real structure.
- Weaknesses I see (my take):
  - One public dataset, one epoch, no online or temporal-drift test, no tail-vs-head breakdown. Whether collisions hurt rare IDs most is not measured.
  - The `mod`/`div` partition on an arbitrary integer index is not semantically meaningful. With sequential IDs assigned by arrival time, `div m` buckets by recency, which can inject accidental structure. Index assignment is therefore a hidden hyperparameter. (my take, not tested)
  - Parameter counts remain around 1.35e8 even after compression because the largest tables stay uncompressed or the threshold keeps them; headline "15x" refers to embedding parameters at 60 collisions.
  - Loss only, no AUC/calibration, and no latency cost of the extra lookup and multiply.
- What would change my mind: a frequency-stratified evaluation showing tail IDs degrade less than with hashing; repeated results on a second dataset with temporal drift.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supports the "do not waste model capacity on ID memorisation" argument for a small-data marketplace; informs the sparse-feature part of the ranking stack in [Phase 4](../00-plan/roadmap.md#phase-4-feature-interactions-and-deep-ctr-models).
- Transfer to a housing marketplace (location, perishable inventory, interference):
  - Listing IDs are perishable: a listing is live for days to weeks, then gone, and ~all are new. A listing-ID embedding is mostly cold; collisions matter less than cold start. The better partition design is on attributes, not on `mod`: complementary partitions like (city, neighbourhood, price-band, bedrooms) give every new listing a non-random embedding from day one. Paper allows this (S3.1 car example); it is not evaluated. (my take)
  - Location ID (neighbourhood, H3 cell, street) is a natural hierarchical partition: coarse cell plus fine cell. This connects to the multi-resolution geo test in E7.0.
  - The memory saving itself is probably unnecessary at housing scale (likely 10^5-10^7 listings), so the value is the inductive bias, not memory.
  - Rare delayed labels: fewer rows per ID makes per-ID embeddings noisy; compositional sharing acts as regularisation. (my take)
- Hypotheses worth testing:
  1. H1: on a synthetic marketplace with new listings arriving daily, attribute-based complementary partitions (geo cell x price band x type) give lower log loss on listings with fewer than 5 interactions than a full ID table and than hashed IDs. Why: it prevents cold-ID embeddings from staying near their random initialisation. Null: no difference in tail log loss.
  2. H2: QR with `mod/div` on arrival-ordered IDs is worse than on random-permuted IDs (accidental structure). Why: checks the hidden index-assignment hyperparameter before anyone deploys it.

## 8. Related work

(paper) Hashing trick (Weinberger 2009); DLRM (Naumov 2019); DCN (Wang 2017); embedding dimension selection (Naumov 2019, Yin 2018); learned discrete codes (Chen 2018, Shu 2017); Tensor-Train embeddings (Khrulkov 2019). Follow-up work not read here.

## Resources

- arXiv: https://arxiv.org/abs/1909.02107 (v2); DOI 10.1145/3394486.3403059
- Code mentioned: https://github.com/facebookresearch/dlrm (not inspected)

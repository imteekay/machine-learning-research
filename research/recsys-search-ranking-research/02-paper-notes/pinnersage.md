# PinnerSage: several medoid embeddings per user for retrieval

> Pal, Eksombatchai, Zhou, Zhao, Rosenberg, Leskovec. *PinnerSage: Multi-Modal User Embedding Framework for Recommendations at Pinterest*. KDD (2020). [PDF](../papers/pinnersage-multi-modal-user-embedding.pdf) · arXiv: 2007.03634 (v1, 2020-07-07; later versions not checked) · Code: not inspected · Blog: none used

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann), [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation)
- **Funnel stage**: retrieval (user-side representation)
- **Status**: skimmed
- **Read on**: 2026-12-19

Access note: PDF saved locally but no PDF text extractor was available. Content was read from the ar5iv HTML rendering of the paper. Figures not viewed. Not verified: exact table captions (one row label was garbled in extraction), figure content, Ward complexity analysis.

## 1. TL;DR

- **What**: cluster a user's last 90 days of engaged pins with Ward clustering, represent each cluster by its medoid pin (a real item), score clusters by time-decayed importance, and retrieve with up to 3 medoids via ANN. (paper)
- **Why it matters**: it is a non-learned, cheap alternative to learned multi-interest models, built on fixed item embeddings. (paper)
- **Main claim**: multi-medoid user representation beats single-embedding baselines (decay average, LSTM/GRU, HierTCN) offline and gave +4% homefeed and +20% shopping engagement volume online. (paper, author-reported)

## 2. Problem it solves

A single user vector averages unrelated interests (e.g. shoes and recipes) into a point that matches neither. Pinterest users have 3-5 clusters (light) to 75-100 clusters (heavy) of interest. (paper)

## 3. Method

- Pin embeddings are PinSage, treated as fixed; only the user representation is inferred. (paper)
- Input: repins and clicks from the last 90 days. (paper)
- Ward hierarchical clustering with a merge-distance stopping rule, so cluster count adapts per user. (paper)
- Medoid per cluster (a real pin; only its ID stored, embedding fetched from a KV store; more outlier-robust than centroid and cache-friendly). (paper)
- Importance = sum of exp(-lambda * age) over cluster actions, lambda = 0.01. (paper)
- Serving: sample up to 3 medoids weighted by importance, one ANN query each (HNSW). Daily batch run plus an online update from the latest 20 actions. (paper)

## 4. Data

- Pinterest logs, 90 days; "tens of millions" of sampled users; chronological daily train/test (activity before day d for training, from d for test). Exact sizes not given. Proprietary. (paper)

## 5. Evaluation and results

- Metrics: retrieval Relevance (cosine at least 0.8 to a recommended pin) and Recall; ranking R-Precision and Reciprocal Rank on actions plus 1:20 sampled impressions; diversity as mean pairwise cosine distance. (paper)
- Baselines: last pin, decay average (4 lambdas), LSTM, GRU, HierTCN; multi-embedding ablations (k-means k=5, complete linkage, centroid, importance lambda 0 / 0.1); oracles (Table 1). Tuning of baselines not described. (paper)
- Retrieval lift vs last pin, relevance / recall (Table 4): decay average 28% / 14%; HierTCN 31% / 16%; PinnerSage Ward+medoid 110% / 88%; centroid 105% / 81%; k-means 91% / 68%. (paper, author-reported)
- Ranking lift (Table 5): HierTCN 21% / 16%; PinnerSage 37% / 28%. Ranking is insensitive to medoid vs centroid but sensitive to importance scoring. (paper)
- Online (Table 3): homefeed +4% volume / +2% propensity; shopping +20% / +8%. No duration, sample size, or CI. (paper, not independently verified)
- Infra: HNSW cut cost 60% vs LSH; index refinement 50%; medoids vs centroids 75%; final cost about 1/10 of prototype. (paper)

## 6. Critical analysis

- Limitations (paper): fixed item embeddings, only 3 medoids per request, batch plus online split; future work on multiple medoids per cluster and reward-based importance.
- Weaknesses I see (my take): relevance uses a cosine threshold in PinSage space, which favors a method built on that same space (circular); all gains are relative lifts with no absolute values or variance; "oracle" rows are not deployable; online test details missing; baselines are sequence models trained as single-vector, so the comparison mixes clustering with the single-vs-multi choice.
- What would change my mind: a comparison against a learned multi-interest model (MIND) with identical item embeddings and a temporal full-ranking protocol.

## 7. Relevance to my research

- Roadmap: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann) (multi-vector query side), [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation) (history as set of interests).
- Housing transfer (my take): a renter often searches two or three distinct areas or price bands at once, so a single mean vector may land in the middle of nowhere (between neighborhoods, a geographic average that matches no listing). Medoids are real listings, so they can be checked against availability, and are cache-friendly. But actions are sparse and delayed (few contacts per search), so clusters from 90 days of history may be too thin; session-level or search-query clusters may substitute.
- Hypotheses:
  - H1: on housing sessions with at least 2 distinct areas, 2-3 medoid retrieval raises recall@K over a single decayed-mean user vector by at least 10% relative; null: under 3%. Why: tests whether geographic multi-modality is real and not an artifact of clustering noise.
  - H2: a geo-aware importance (decay plus same-area recency) beats lambda-only decay on ranking MRR. Why: relevance in housing decays by listing availability and not only by time.

## 8. Related work

PinSage, HierTCN, MIND (next note), YouTube DNN, Pixie.

## Resources

- arXiv: https://arxiv.org/abs/2007.03634
- HTML used for reading: https://ar5iv.labs.arxiv.org/html/2007.03634

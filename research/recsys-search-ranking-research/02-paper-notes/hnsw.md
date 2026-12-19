# HNSW: Hierarchical Navigable Small World graphs for approximate nearest neighbor search

> Malkov, Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*. arXiv v4 (14 Aug 2018; v1 30 Mar 2016); manuscript header says "submitted to IEEE" (final journal venue not verified from the PDF). [PDF](../papers/hnsw-efficient-robust-ann-search.pdf) · arXiv: 1603.09320 · Code: nmslib/hnsw (not inspected)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann), [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems)
- **Funnel stage**: retrieval (serving index)
- **Status**: read (full PDF, all 13 pages)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A multi-layer proximity graph. Each element gets a random max layer l ~ floor(-ln(U) * mL); search greedily descends from the sparse top layer (long links) to layer 0 (all points), then runs a beam search of width ef on layer 0 (paper, Alg. 1, 2, 5).
- **Why it matters for recsys/search**: It is the default in-memory ANN index behind most two-tower serving; it supports incremental inserts (no retrain of a codebook), which suits inventory that changes daily.
- **Main claim**: Logarithmic search scaling and state-of-the-art recall/latency vs open-source rivals on 1M-30M vectors (paper, Sec. 4.2, 5.2, Fig. 12-13); more robust than flat NSW on low-dimensional or clustered data thanks to layering plus a diversity-based neighbor heuristic (paper, Sec. 4.1, Fig. 7).

## 2. Problem it solves

Flat NSW/k-NN-graph search has power-law or polylog scaling and gets stuck on clustered or low-dimensional data (paper, Sec. 1-3). Fix: separate links by length scale into layers (skip-list analogy) and choose neighbors with a heuristic that keeps links to other clusters (paper, Fig. 2, Alg. 4).

## 3. Method

- Insert (Alg. 1): greedy descent with ef=1 down to layer l+1, then on layers min(L,l)..0 run SEARCH-LAYER with efConstruction and connect to M neighbors chosen by Alg. 3 (nearest) or Alg. 4 (heuristic: accept a candidate only if closer to the new point than to any already-selected neighbor). Degree cap Mmax per layer, Mmax0 on layer 0. (paper)
- Search (Alg. 5): descend with ef=1, then ef-wide beam on layer 0; ef is the recall/latency knob. (paper)
- Defaults suggested: mL = 1/ln(M), Mmax0 = 2M, M in 5-48, efConstruction large enough for ~0.95 recall during build (paper, Sec. 4.1).
- Memory: (Mmax0 + mL*Mmax) * bytes_per_link, about 60-450 bytes per object excluding vectors (paper, Sec. 4.2.3).
- Complexity: O(log N) search argued under an exact-Delaunay assumption; authors state higher-dimensional validity needs further evidence (paper, Sec. 4.2.1).
- **Metadata filtering (paper): not addressed.** The index is vector-only; a query returns the K nearest in the whole graph. Deletions/updates are listed as future work (paper, Sec. 6).

## 4. Data

SIFT 1M (d=128), GloVe 1.2M (d=100, cosine), CoPhIR 2M (d=272), random vectors 30M (d=4), DEEP 1M (d=96), MNIST 60k (d=784) (paper, Table 1); non-metric sets Wiki-sparse/8/128, ImageNet SQFD, DNA (Table 2); 200M subset of SIFT1B vs Faiss (Table 3). All public benchmark corpora, no recsys data. Queries: 1000 randomly extracted from the dataset (paper, Sec. 5.2).

## 5. Evaluation and results

- Metric: recall@10 (mostly 10-NN) vs single-thread query time; ann-benchmark testbed (paper, Sec. 5.2). Brute-force time reported per dataset.
- Baselines: NSW, FLANN (auto-tuned), Annoy, VP-tree, FALCONN; authors "carefully chose the best results at every recall range", i.e. tuned (paper, Sec. 5.2). Author-reported: HNSW leads by a large margin on SIFT/GloVe/CoPhIR/DEEP; only slightly faster than Annoy at d=4 high recall (Fig. 13).
- vs NSW on non-metric data: up to ~3 orders of magnitude fewer distance computations on Wiki-8 (paper, Sec. 5.3, Fig. 14).
- vs Faiss IVF-PQ on 200M SIFT (Table 3, Fig. 15): HNSW higher accuracy and faster search, but 64 GB vs 23.5-30 GB peak RAM; build 42 min (efC=40) or 5.6 h (efC=500) vs ~11-12 h for Faiss. Different build (HNSW "special build" outside nmslib). Author-reported, from the HNSW authors' own harness.
- Evaluation is full-corpus ANN recall against exact kNN, not a downstream recsys metric. (paper)

## 6. Critical analysis

- Limitations (paper): no distributed search (top layer congestion, Sec. 6); no deletion/update support yet; high memory; log scaling only argued for low d, inset in Fig. 15 deviates for SIFT 200M.
- Weaknesses I see (my take): (a) benchmarks are embeddings from vision/word models, not learned two-tower item vectors with skewed norms and inner-product scoring; (b) no filtered queries, so a restrictive filter (one city out of hundreds) breaks the graph traversal: neighbors that fail the predicate are dead ends, recall collapses or latency explodes; (c) authors compare against their own configuration of rivals, 2016-era.
- What would change my mind: a benchmark with attribute-correlated filters (selectivity 0.1%-10%) showing plain HNSW post-filtering holds recall at fixed latency.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: serving layer for two-tower retrieval (Phase 3); ANN recall is an upper bound on what the ranker can ever see.
- Transfer to a housing marketplace (my take): listings are filtered by city/price/type in nearly every query, so the effective candidate pool is a tiny, geographically clustered slice. Global graph search then spends its budget on irrelevant cities. Perishable inventory (listings rent out) means constant deletes, which this paper leaves unsolved (tombstones degrade graph quality). Cheap incremental insert is a real advantage for new listings.
- Hypotheses worth testing:
  1. At selectivity under ~5% (single city), post-filtered HNSW (retrieve ef=K*c, then filter) loses >10 points recall@K versus exact filtered search at equal latency; per-city indexes or filter-aware traversal recover it. Why: shows whether the dominant failure is wasted candidates, which decides index partitioning (per-city shards vs one global index).
  2. With 10-30% daily listing churn via tombstone deletes, recall@10 at fixed ef decays measurably within N days without rebuild. Why: sets the rebuild cadence and tells whether graph-based indexes suit perishable inventory.
  3. Geo-clustered vectors reproduce the clustered-data failure of Fig. 7 unless the Alg. 4 heuristic with extendCandidates is on. Why: city clusters mimic isolated clusters.
- Candidate for a small synthetic or public-data experiment in `../04-experiments/` (filtered ANN on synthetic city-clustered vectors); not yet registered.

## 8. Related work

Prior NSW (Malkov 2014), FANNG, kd-tree/LSH/PQ baselines; successors address filtering and updates (see [scann](scann.md), [faiss-gpu](faiss-gpu.md)).

## Resources

- arXiv: https://arxiv.org/abs/1603.09320 (v4)
- Code: https://github.com/nmslib/hnsw (not inspected)

# Faiss GPU: billion-scale similarity search with GPUs

> Johnson, Douze, Jegou. *Billion-scale similarity search with GPUs*. arXiv v1 (28 Feb 2017, only version seen); later journal version not checked. [PDF](../papers/faiss-billion-scale-similarity-search-gpus.pdf) · arXiv: 1702.08734 · Code: facebookresearch/faiss (not inspected)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann), [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems)
- **Funnel stage**: retrieval (serving index and offline kNN-graph/k-means)
- **Status**: read (full PDF, 12 pages)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: GPU implementations of brute-force L2 search and IVFADC (coarse IVF + product-quantized residuals), built around WarpSelect, a register-resident k-selection (paper, Sec. 4-5).
- **Why it matters for recsys/search**: It is the reference library for exact and IVF-PQ search; the IVF structure is the standard way to bound memory at 10^8-10^9 items.
- **Main claim**: k-selection at up to 55% of peak memory bandwidth, 8.5x faster than prior GPU billion-scale PQ search at higher accuracy (SIFT1B), and a 1B-vector kNN graph in under 12 h on 4 GPUs (paper, Abstract, Sec. 6.4-6.5).

## 2. Problem it solves

GPU nearest-neighbor search was bottlenecked by k-min selection and poor use of the memory hierarchy; heaps and sorts expose little parallelism (paper, Sec. 3.3).

## 3. Method

- Exact search: ||x-y||^2 = ||x||^2 + ||y||^2 - 2<x,y>; the cross-term via cuBLAS GEMM, fused with k-selection kernel (2 passes over D' instead of 3+) (paper, Sec. 2, 5.1).
- WarpSelect: per-lane sorted thread queues + warp queue in registers, merged with odd-size bitonic networks; k <= 1024; t=2/3/4/8 for k<=32/128/256/1024 (Sec. 4.2-4.3). Expected N2=O(k log l), N3=O(k log l / t) on random order (appendix).
- IVFADC: |C1| ~ sqrt(l) coarse centroids, PQ with b-byte codes, b a multiple of 4 up to 64 on GPU; lookup tables T_i in shared memory, tau probed lists (Sec. 2, 5.2-5.3). IDs resolved only for final top-k and may live on CPU (Sec. 5.3).
- Multi-GPU: replication (near-linear speedup) and sharding (Sec. 5.4).
- **Metadata filtering (paper): not addressed.** Inverted lists store only PQ codes and IDs; there is no attribute predicate. (my take) The layout makes post-filtering by ID lookup easy and a per-list pre-filter bitmap plausible, since each list is scanned linearly and IDs are separate from codes; a restrictive filter can still starve the tau probed lists. Not tested by the authors.

## 4. Data

SIFT1M, SIFT1B (1B x 128), DEEP1B (1B x 96, OPQ to 80 or 120), YFCC100M (95M images, ResNet features reduced to d=128 by PCA), MNIST8m for k-means (Sec. 6). All public. Ground truth for the graph task: exact 10-NN for 10,000 sampled images (Sec. 6.5).

## 5. Evaluation and results

- k-selection (Fig. 3): vs fgknn 1.62x at k=100 and 2.01x at k=1000 for l=128k; 55% of peak at k=100, 16% at k=1000. Author-reported, baselines extracted from other libraries.
- k-means MNIST8m (Table 1): 140 s vs BIDMach 320 s (256 centroids, 1 GPU); 3.16x on 4 GPUs for 4096 centroids.
- Exact SIFT1M: 85% of peak possible; fusion saves at least 25% (Sec. 6.3).
- Approximate: SIFT1M at 0.02 ms/query, R@1 0.80 vs 0.51 for Wieschollek et al.; SIFT1B m=8, R@10 0.376 at 17.7 us/query vs 0.35 at 150 us; DEEP1B R@1 0.4517 at 0.0133 ms/query on 4 GPUs vs 0.45 at 20 ms CPU single thread (hardware differs) (Sec. 6.4).
- kNN graph: YFCC100M accuracy > 0.8 (10-intersection@10) in 35 min; DEEP1B 6 h lower quality to about half a day higher quality (Fig. 5, Sec. 6.5).
- Metrics: recall@k vs exact, wall time; not a recsys metric. No HNSW comparison (HNSW paper later compares against Faiss CPU, see [hnsw](hnsw.md)).

## 6. Critical analysis

- Limitations (paper): L2 only in the paper (inner product/cosine mentioned as comparators); PQ code size b <= 64 on GPU due to shared memory; sublinear multi-GPU scaling for graph building (1.6-1.7x for 2x GPUs).
- Weaknesses I see (my take): (a) hardware is 2016-era (Titan X/M40); (b) GPU serving is costly for latency-bound, low-QPS online recsys; (c) no updates or deletions beyond rebuilding lists, no filtering; (d) ground-truth accuracy is measured on a 10k sample for graphs.
- What would change my mind: a CPU HNSW vs GPU IVFPQ cost-per-QPS comparison at equal recall on a learned embedding set.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: offline workloads (item-item kNN graph, k-means for semantic IDs/clusters) are the realistic GPU use in a marketplace.
- Transfer to a housing marketplace (my take): a few million listings fit on one machine, so billion-scale machinery is mostly irrelevant for serving; brute-force GEMM on GPU or even CPU over a city-filtered slice is the simple baseline. The k-means and kNN-graph building blocks are useful for geo/behavioral clustering. Perishable inventory favors flat or IVF indexes that rebuild in minutes.
- Hypotheses worth testing:
  1. Filter-then-brute-force over one city's active listings (thousands) meets latency at 100% recall, while IVF-PQ with post-filter drops recall below 90% at the same latency. Why: decides whether ANN is needed at marketplace scale.
  2. IVF lists keyed by (city cell, cluster) instead of cluster alone improve filtered recall at equal tau. Why: aligns the coarse quantizer with the most common predicate.

## 8. Related work

IVFADC / PQ (Jegou 2011), OPQ, inverted multi-index, Wieschollek GPU PQ; [hnsw](hnsw.md) (compares to Faiss CPU), [scann](scann.md) (quantization loss).

## Resources

- arXiv: https://arxiv.org/abs/1702.08734 (v1)
- Code: https://github.com/facebookresearch/faiss (not inspected)

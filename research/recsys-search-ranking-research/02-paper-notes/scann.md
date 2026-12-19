# ScaNN: anisotropic (score-aware) vector quantization for maximum inner product search

> Guo, Sun, Lindgren, Geng, Simcha, Chern, Kumar. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization*. arXiv v5 (4 Dec 2020; v1 27 Aug 2019); published at ICML 2020 (venue from my recollection, not shown in the PDF text). [PDF](../papers/scann-anisotropic-vector-quantization.pdf) · arXiv: 1908.10396 · Code: google-research/scann (named in paper Sec. 5.3, not inspected)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann), [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems)
- **Funnel stage**: retrieval (serving index, inner-product)
- **Status**: read (full PDF incl. appendix, 18 pages)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A quantization loss for MIPS that weights error by the true inner product, so error on high-scoring (relevant) pairs matters more. This yields an anisotropic loss: error parallel to the datapoint is penalized more than orthogonal error (paper, Thm 3.2-3.3).
- **Why it matters for recsys/search**: Two-tower retrieval is scored by inner product; reconstruction-error quantization optimizes the wrong objective for top-k.
- **Main claim**: Higher recall at equal bitrate and better speed/recall on Glove-1.2M than 11 ANN-Benchmarks baselines (paper, Fig. 3-4).

## 2. Problem it solves

Standard PQ/VQ minimizes sum ||x - x~||^2, which equals expected inner-product error only under an isotropic query assumption and weights all (q, x) pairs equally (paper, Sec. 3, Eq. 1). Only pairs with large <q,x> decide the top-k.

## 3. Method

- Score-aware loss l(x, x~, w) = E_q[w(<q,x>) <q, x - x~>^2] (Def. 3.1). With q uniform on the sphere, it decomposes into h_par ||r_par||^2 + h_perp ||r_perp||^2 and h_par >= h_perp for non-decreasing w (Thm 3.2, 3.3).
- Practical choice w(t) = 1[t >= T]; in high dimension eta = h_par/h_perp ~ (d-1) * (T/||x||)^2 / (1-(T/||x||)^2) (Thm 3.4); T=0.2 gives eta=4.125 for their setup (Sec. 5.1).
- Training: Lloyd-style alternation for vector quantization with a closed-form codeword update (Thm 4.2) and for product quantization with a convex least-squares codebook update (Sec. 4.1, App. 7.5). Initialization can use L2-trained codebooks.
- Full system (Sec. 5.3): anisotropic PQ + SIMD ADC lookup + a VQ-based partitioning tree. Only the quantization loss is the paper's novelty; the tree/ADC pieces are prior work.
- **Metadata filtering (paper): not addressed.** The paper is about scoring/quantization only; partitioning reduces evaluations but no predicate pushdown is described. (my take) Partition + score design could in principle take a pre-filter bitmap per leaf, but that is not evaluated here.

## 4. Data

Glove-1.2M (1,183,514 x 100, unit-normalized, cosine), chosen because dimensions are near-uncorrelated with equal variance (App. 7.8, Fig. 5); Amazon-670k extreme classification last layer (670,091 classes, d=1024) (App. 7.6, Table 1); SIFT1M for binary-code SGH (App. 7.7, Table 2). Public. Queries used are not described in detail in the main text (not verified).

## 5. Evaluation and results

- Fixed-quantizer ablation, Glove-1.2M, 200 bits: Recall1@10 rises from ~0.83 (reconstruction loss) to ~0.90 at T=0.2-0.3 and falls below baseline at T>=0.8 (Fig. 3a, read off the plot). Relative error of top-1 inner product also lower at all bitrates (Fig. 3b).
- Equal-bitrate vs QUIPS variants and LSQ: better Recall1@N at 100 and 200 bits (Fig. 4a).
- Speed/recall: single CPU thread Intel Xeon W-2135, ANN-Benchmarks protocol, 11 baselines with pre-tuned parameters (incl. faiss-ivf, hnswlib, annoy, NGT); ScaNN fastest in the high-recall regime on Glove-1.2M, Recall 10@10 (Fig. 4b). Author-reported; only one dataset in the main text.
- Amazon-670k: small gains, e.g. 2048 bits Recall1@1 0.875 vs 0.782 PQ; ~equal at N>=10 (Table 1). SGH on SIFT1M: large gains, e.g. 256 bits 1@1 0.362 vs 0.142 (Table 2), but the SGH baseline is weak.
- Metric is full-database recall of the true top-1/top-10 inner product, not sampled; no recsys outcome metric.

## 6. Critical analysis

- Limitations (paper): assumes q uniform on sphere (query distribution unknown); T is a hyperparameter whose bad values hurt (Fig. 3a); main benchmark is a single word-embedding dataset chosen by the authors for its isotropy (App. 7.8).
- Weaknesses I see (my take): (a) real two-tower query embeddings are not uniform on the sphere, so the eta derivation may be mis-calibrated; empirical query distribution is allowed by Def. 3.1 but not tested; (b) system speed gain mixes quantization loss, SIMD ADC and the tree, so the loss' share of the speedup is not isolated in Fig. 4b; (c) no filtering, no updates, static offline build.
- What would change my mind: a learned two-tower item set where tuning T with held-out queries beats L2-trained PQ by a similar margin.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: recall of the retrieval index is a cap on ranking quality; quantization error bias toward top scores directly protects it.
- Transfer to a housing marketplace (my take): memory matters less at millions of listings than at billions, so the value is mostly CPU latency per query. Filters (city/price) shrink the candidate pool so far that exact scoring of the filtered subset (brute force over a few thousand listings) can beat any ANN index; quantization earns its keep only for unfiltered or very broad queries. Perishable inventory means codebook retraining cadence is a question the paper does not touch.
- Hypotheses worth testing:
  1. On a two-tower item set, score-aware PQ beats L2-PQ at equal bits by more than 2 points Recall1@10 only if T is tuned on held-out query embeddings. Why: checks transfer of the isotropy assumption.
  2. For queries restricted to a single city (<1% of corpus), exact filtered brute force meets the p99 latency target, making ANN unnecessary. Why: prevents building ANN infrastructure the workload does not need.

## 8. Related work

PQ (Jegou 2011), QUIPS (Guo 2016), multiscale quantization (Wu 2017), LSQ++, [faiss-gpu](faiss-gpu.md), [hnsw](hnsw.md); ANN-Benchmarks (Aumuller 2019).

## Resources

- arXiv: https://arxiv.org/abs/1908.10396 (v5)
- Code: https://github.com/google-research/google-research/tree/master/scann (not inspected)
- Benchmark: ann-benchmarks.com

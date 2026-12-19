# PinSage: random-walk graph convolutions for web-scale item embeddings

> Ying, He, Chen, Eksombatchai, Hamilton, Leskovec. *Graph Convolutional Neural Networks for Web-Scale Recommender Systems*. KDD (2018). [PDF](../papers/pinsage-graph-convolutional-web-scale-recsys.pdf) · arXiv: 1806.01973 (v1, 2018-06-06; verified on arXiv API; later versions not checked) · Code: not inspected · Blog: none used

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann), [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation)
- **Funnel stage**: retrieval (item-item embeddings feeding ANN)
- **Status**: skimmed
- **Read on**: 2026-12-19

Access note: the PDF is saved locally, but no PDF text extractor was available in this environment. Content was read from the arXiv-hosted ar5iv HTML rendering of the same paper (text, tables, section numbers), not the PDF pages. Figures were not viewed. Not verified: figure content, exact wording of Eq. 1 and 2, and the inconsistent scale numbers noted below.

## 1. TL;DR

- **What**: a GraphSAGE-style GCN over the Pinterest pin-board bipartite graph that produces 1024-d pin embeddings. It uses random-walk neighborhoods instead of full k-hop neighborhoods. (paper)
- **Why it matters for recsys/search**: it is the canonical example of making graph neural networks work at billions-of-nodes scale. It also introduces hard-negative curriculum for retrieval embeddings. (paper)
- **Main claim**: importance-pooled random-walk neighborhoods, hard negatives with curriculum, and layer-wise MapReduce inference give 67% hit-rate vs 27% for the best content-only baseline offline, and 10-30% repin lift online. (paper, author-reported)

## 2. Problem it solves

Content-only embeddings (visual, text) ignore the graph of curation behavior. Existing GCNs (Kipf and Welling; Monti; Berg) need the full graph Laplacian or full-neighborhood expansion and do not scale to billions of nodes. (paper)

## 3. Method

- **Convolve (Alg. 1)**: transform neighbor embeddings through a dense ReLU layer, aggregate with a symmetric pooling function, concatenate with the node's own embedding, dense layer, L2-normalize. Concatenation beat averaging. (paper)
- **Random-walk neighborhoods**: top-T nodes by L1-normalized visit count from simulated walks, approximating personalized PageRank. Fixed T bounds memory per node and gives importance weights. (paper)
- **Importance pooling**: weighted mean using visit-count weights. Paper claims a 46% offline gain (Sec. 1). (paper)
- **Loss**: max-margin ranking loss between query and positive vs sampled negatives (Eq. 1). (paper)
- **Negatives**: 500 shared random negatives per minibatch; hard negatives are items ranked 2,000-5,000 by PPR for the query, 6 per pin. Curriculum: none in epoch 1, then n-1 hard negatives added in epoch n. Reported 12% gain from curriculum. (paper)
- **Inputs**: 4096-d visual (VGG-16), 256-d word2vec annotation embedding, log degree. K=2 layers, hidden 2048, output 1024. Only pins have features, so layers must be even. (paper)
- **Systems**: producer-consumer CPU/GPU pipeline, multi-GPU sync SGD (batch 512-4096) with warmup, per-batch re-indexing; layer-wise MapReduce inference that computes each intermediate embedding once (Sec. 3.4); ANN serving via LSH with Weak-AND (Sec. 3.5). (paper)

## 4. Data

- Pinterest graph of about 2B pins, 1B boards, 18B edges (Sec. 3.1). Other sections quote different node counts (3B nodes; 22B pins and 11B boards; 33B items at inference), so scale figures are inconsistent in the text. (paper)
- 1.2B positive pairs (q, i) from engagement logs where i was engaged right after q; 7.5B training examples total. (paper)
- Split: random subgraph of 20% boards; 70% train / 10% tune / 20% test of labeled examples. Random, not temporal. (paper)
- Proprietary; no public dataset. Add nothing to datasets.md.

## 5. Evaluation and results

- Offline task: given query pin, rank the true next-engaged pin among a test pool using embedding K-NN; hit-rate at K=500 and MRR. Sampled pool (stated as "55 million" pins, likely a typo). (paper)
- Table 1 (author-reported): Visual 17% / 0.23; Annotation 14% / 0.19; Combined 27% / 0.37; mean-pooling 41% / 0.51; mean-pooling-hard 46% / 0.56; PinSage 67% / 0.59. (paper)
- Baselines are content-only NN variants plus ablations; no collaborative or other graph baseline, excluded for scale. Tuning of baselines not described in what I read. (paper)
- User study (Table 2): PinSage vs Pixie 32.5% win / 19.6% lose / 46.4% draw. (paper)
- Online A/B on homefeed: 10-30% repin-rate improvement over visual/annotation recommenders; exact numbers, duration and CI not reported. (paper, not independently verified)
- Runtime (Tables 3-4): batch 2048 most efficient (48.8 h total); T=50 neighbors gives 67% hit-rate vs 60% at T=10 but about 4x training time. 300M-item subgraph training gave about 6x speedup at similar hit-rate. (paper)
- Hardware: 16 K80 GPUs for training; 378-node Hadoop cluster for inference. (paper)

## 6. Critical analysis

- Limitations (paper): no dedicated limitations section; the paper notes hard negatives double convergence time, and the even-layer constraint.
- Weaknesses I see (my take): (a) positives come partly from a system (Pixie) that is also a baseline, so offline labels are biased toward graph-like neighbors; (b) the headline +40pt compares to the weakest sensible baseline, while the next best ablation is 46%; (c) random split, so no check of temporal leakage or of cold items; (d) no confidence intervals; (e) hit-rate on a sampled pool is not full-ranking.
- What would change my mind: a temporal-split replication with a tuned collaborative item-item baseline (e.g. item co-occurrence or EASE) closing most of the gap.

## 7. Relevance to my research

- Roadmap: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann) (item tower, hard negatives); [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation) only indirectly.
- Housing transfer (my take): listings are unique and perishable, so a graph built on listing-listing co-engagement has most nodes with few or no edges at serving time. PinSage's design includes content features (visual and text), which is the right fix for cold nodes. A location graph (listing-neighborhood-listing) could play the role of the board.
- Why hard-negative curriculum matters (my take): in housing, random negatives are mostly in other cities and trivially easy, so a model can reach low loss by learning the city. PPR-ranked or same-area negatives force it to learn within-market distinctions. This is the failure it prevents.
- Hypotheses:
  - H1: with same-city hard negatives added by curriculum, in-city HitRate@K improves over random-negatives two-tower by at least 5% relative; null: no change. Why: tests whether easy negatives collapse learning to geography.
  - H2: a 2-layer neighborhood aggregation over a listing co-engagement graph improves cold-listing (under 5 interactions) recall over content-only towers; null: no gain. Why: tests whether graph signal helps exactly where inventory is sparse and short-lived.

## 8. Related work

GraphSAGE (Hamilton et al. 2017), Pixie (random-walk recommender, same group), PinnerSage (next note), YouTube DNN sampled softmax.

## Resources

- arXiv: https://arxiv.org/abs/1806.01973
- HTML used for reading: https://ar5iv.labs.arxiv.org/html/1806.01973

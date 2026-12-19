# Huang 2020: Embedding-based Retrieval in Facebook Search (unified embedding, hard mining, hybrid ANN)

> Huang, Sharma, Sun, Xia, Zhang, Pronin, Padmanabhan, Ottaviano, Yang. *Embedding-based Retrieval in Facebook Search*. KDD '20 (2020). [PDF](../papers/embedding-based-retrieval-facebook-search.pdf) · arXiv: 2006.11632 (v1 2020-06-20, v2 2020-07-29; PDF fetched from the v2 URL) · DOI: 10.1145/3394486.3403305 · Code: none · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann) (negatives, ANN) and the hybrid-retrieval part of serving
- **Funnel stage**: retrieval (with later-stage ranking integration)
- **Status**: read (text layer extracted and read in full; figure content such as Fig. 3 curves and the system diagram not visually inspected)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: a two-tower "unified embedding" (query text + searcher + context vs document) trained with triplet loss and cosine distance, served via Faiss-quantised vectors inside the Unicorn inverted index as a nn operator combinable with Boolean term filters. (paper, Sec. 2-4)
- **Why it matters for recsys/search**: the best-documented industrial account of negatives, hard mining, ANN tuning and hybrid term+embedding retrieval. (my take)
- **Main claim**: location and social features in the embedding add recall; hard negative mining adds +5 to +8% recall; mixed easy/hard negatives and ensembles add more; online A/B gains are claimed but no numbers are given. (paper, Sec. 3, 6)

## 2. Problem it solves

Facebook search was Boolean-match based; relevance depends on searcher and context (social graph, location) not only text, so plain text embeddings are insufficient; retrieval must handle billions of documents and combine with term matching. (paper, Sec. 1)

## 3. Method

- Loss: triplet with margin m, cosine distance; margin tuning moves KNN recall by 5-10%. Random negatives approximate optimising recall at K~N/n for pool N and n negatives per positive. (paper, Sec. 2.2)
- Unified embedding: separate query and document encoders (optionally sharing parameters), categorical features embedded, character n-grams for text, location (searcher city/region/country/language; admin-tagged group location), plus a separately trained social-graph embedding as a feature. (paper, Sec. 2.3, 3)
- Training data: click as positive; negatives random vs non-click impressions. Random wins: non-click impression negatives caused an absolute 55% recall regression for people search. Impressions-as-positives equal to clicks; no extra gain from adding them. (paper, Sec. 2.4)
- Hard negative mining: online (hardest other-positive docs in the batch; at most 2 hard negatives per positive, more regresses); offline (rank 101-500 from ANN worked best, hardest not best; mix easy:hard up to 100:1; transfer hard-to-easy helps). Hard positives from failed sessions reach click-level recall with 4% of the data. (paper, Sec. 6.1)
- Ensemble: weighted concatenation (normalised vectors, per-model weight on one side) or cascade; text-embedding pre-select then unified re-rank fixes text-match failures. (paper, Sec. 6.2)
- Serving: Faiss IVF/IMI coarse quantiser + PQ/OPQ; tune recall versus number of scanned documents (clusters are imbalanced), OPQ over PCA, pq_bytes about d/4, nprobe and cluster count tuned online; radius-mode nn queries beat top-K mode; query selection (do not trigger EBR on easy queries) and index selection; embedding cosine as a ranking feature; human-rated feedback loop to filter EBR results. (paper, Sec. 4-5)

## 4. Data

Facebook search logs, proprietary, by vertical (people, groups, events). Offline eval set: 10,000 sampled search sessions, KNN over the whole index, averaged Recall@K; target set from clicks or human ratings. Split protocol (temporal or random) is not stated. (paper, Sec. 2.1)

## 5. Evaluation and results

- Metric: Recall@K, full-index KNN (not sampled negatives). Model gains are reported as absolute or relative recall without stating which in several places and without variance. (paper; my take on ambiguity)
- Unified vs text embedding: +18% recall events, +16% groups. Table 1 (groups): + location +2.20%, + social +1.77% absolute recall. Word n-grams on top of char trigrams +1.5%. (paper, Sec. 3)
- Online HNM: +8.38% people, +7% groups, +5.33% events recall. Offline HNM cascade +3.4%; best parallel second model (non-click-impression negatives) +4.39% before quantisation, but lost much of it after quantisation. (paper, Sec. 6)
- ANN: Table 3 (128-d, 1-Recall@10 vs index scanned): PQ16 67.54%, OPQ16 70.51%, PQ32 74.27%, PQ64 74.81%, flat 74.81% at about 0.58% scanned. (paper)
- Online A/B: "significant metrics gains" asserted; no numbers, no CIs. (paper; author-reported)
- Baselines: text embedding and Boolean retrieval; tuning of baselines not described. (paper)

## 6. Critical analysis

- Limitations (paper): "only the first step"; end-to-end optimisation (quality and system performance) remains open. (paper, Sec. 7)
- Weaknesses I see (my take): no online numbers, no public data, no variance, ambiguous absolute/relative recall, triplet loss with random negatives chosen over softmax-style losses without comparison. The finding that impression negatives are catastrophic (55%) is in-distribution to Facebook search and may reflect that impressions were already selected by the old Boolean retriever.
- What would change my mind: a public-data replication where mixed easy/hard negatives at 100:1 do not beat random-only.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: supplies the location-as-feature evidence (+2.2% recall; Table 2 qualitative), the negatives recipe, and the hybrid filter+ANN design for Phase 3 and serving. (my take)
- Transfer to a housing marketplace (my take): hybrid retrieval is a direct fit because hard constraints (city, price band, bedrooms, available date) should be Boolean filters and the embedding should rank within them, not learn them; radius-constrained NN inside a filter saves compute and raises precision (paper's argument). Hard negatives in housing are same-neighbourhood, similar-price listings; "hardest is not best" and the 100:1 mix warn against training only on confusable listings, which would shift weight to non-text/non-location features. Index selection maps to excluding already-leased listings (perishable inventory) and keeping a cheap freshness path. Interference: recall gains from EBR ignore supply capacity; many users retrieving the same listing is not penalised.
- Hypotheses worth testing:
  1. H: in a listing two-tower, adding up to 2 online in-batch hard negatives per positive (same-city, other positives) beats random-only negatives on Recall@50 by >=3% relative, and 4+ hard negatives regress. Null: <1% or monotone gain. Prevents either leaving gains on the table or over-hardening.
  2. H: hard-filter-then-ANN (filters as Boolean, radius NN inside) matches or beats pure embedding top-K on precision at equal compute when constraints are explicit. Prevents the embedding wasting capacity memorising hard constraints.
  3. H: offline-mined negatives from rank 101-500 beat negatives from rank 1-100 on Recall@100. Matters because false negatives (acceptable homes) concentrate at the top ranks.

## 8. Related work

- Yi 2019 ([yi-2019-sampling-bias-two-tower.md](yi-2019-sampling-bias-two-tower.md)) uses logQ-corrected softmax rather than triplet loss; Covington 2016 ([covington-2016-youtube-dnn.md](covington-2016-youtube-dnn.md)); Faiss (Johnson et al.), PQ/OPQ (Jegou; Ge et al.); Unicorn (Curtiss et al.).

## Resources

- [PDF](../papers/embedding-based-retrieval-facebook-search.pdf) · [arXiv abs](https://arxiv.org/abs/2006.11632) · DOI 10.1145/3394486.3403305

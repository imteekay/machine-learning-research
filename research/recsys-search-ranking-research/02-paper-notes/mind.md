# MIND: multi-interest user vectors via capsule dynamic routing

> Li, Liu, Wu, Xu, Zhao, Huang, Kang, Chen, Li, Lee. *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall*. CIKM (2019). [PDF](../papers/mind-multi-interest-network-dynamic-routing.pdf) · arXiv: 1904.08030 (v1, 2019-04-17; later versions not checked) · Code: not inspected · Blog: none used

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann), [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation)
- **Funnel stage**: retrieval (matching)
- **Status**: skimmed
- **Read on**: 2026-12-19

Access note: PDF saved locally but no PDF text extractor was available. Content read from the ar5iv HTML rendering. Venue as I recall it is CIKM 2019; the ar5iv text I read labelled it KDD '19, and the arXiv API did not return a journal reference, so the venue is unverified. Figures not viewed; CTR values in the online test appear only in Fig. 4 and were not read.

## 1. TL;DR

- **What**: a two-tower style retrieval model whose user tower outputs K interest vectors from the behavior sequence using capsule-style dynamic routing (Behavior-to-Interest, B2I). (paper)
- **Why it matters**: it is the canonical learned multi-interest retriever, deployed on Tmall with under 15 ms retrieval. (paper)
- **Main claim**: MIND-K beats single-vector YouTube DNN, WALS and MaxMF on HitRate@N, and beats item-CF and YouTube DNN in a one-week CTR A/B. (paper, author-reported)

## 2. Problem it solves

One fixed-length user vector cannot represent diverse interests, and attention-based fixes such as DIN need the candidate item and so cannot be used in matching over billions of items. (paper)

## 3. Method

- **B2I routing (Sec. 3.3.2, Alg. 1)**: shared bilinear mapping matrix S for all behavior-capsule pairs (Eq. 8), so variable-length behaviors fit and all interests share one space; routing logits initialized randomly from N(0, sigma^2) because a shared S plus zero init would make all capsules identical. (paper)
- **Dynamic K (Eq. 9)**: K_u = max(1, min(K, log2 of behavior count)); saves compute and memory but gave no CTR gain. (paper)
- **Label-aware attention (Sec. 3.4)**: training only; target item queries the K interests, with sharpness power p; p = 0 averages and is much worse, large p (hard) converges faster. (paper)
- **Training**: sampled softmax with Adam; serving takes max inner product over K vectors via ANN. (paper)

## 4. Data

- Amazon Books (public): 351,356 users, 393,801 items, 6.27M samples; items and users with at least 10 interactions. (paper)
- TmallData (proprietary): 2.01M users, 934,751 items, 6,377 categories, 50.9M samples; 10 days of Mobile Tmall logs; items with fewer than 600 clickers removed. (paper)
- Split: random 19:1 train/test; per test user one random interacted item is the target and earlier items form the sequence (random, not temporal). (paper)

## 5. Evaluation and results

- Metric HitRate@10/50/100 (Eq. 12), full-catalog retrieval as I read it, but the exact candidate pool was not verified. Baselines WALS, YouTube DNN, MaxMF; hyperparameters tuned per dataset over a grid; Amazon K=3 d=36, Tmall K=5 d=64. (paper)
- Amazon Books HR@50: YouTube DNN 0.0746, MaxMF 0.0862, MIND-1 0.0978, MIND-K 0.1101 (+47.6% vs YouTube DNN). (paper, Table 2, author-reported)
- TmallData HR@50: YouTube DNN 0.1256, MaxMF 0.1820, MIND-1 0.1512, MIND-K 0.2080 (+65.6%). At HR@100 MaxMF (0.2567) is close to MIND-K (0.2699). (paper)
- MIND-1 (single interest via routing) already beats YouTube DNN by 17-31%, so part of the gain is routing as pooling, not multi-interest itself. (my take from Table 2)
- Sigma robustness: curves nearly overlap for 0.1, 1, 5 (Fig. 3). (paper)
- Online: one week on Tmall homepage, about 1,000 candidates per method to the same ranker; MIND beats item-CF and YouTube DNN on CTR; CTR rises from 1 to 5 interests and plateaus, 7 adds little (Fig. 4, values not read). (paper, not independently verified)
- Deployment: under 15 ms retrieval, 100 GPUs, about 8 h training, daily retrain. (paper)

## 6. Critical analysis

- Limitations (paper): random routing init (K-means++-like init named as future work), no time signal in behaviors, K must be tuned.
- Weaknesses I see (my take): random split with one held-out item favors popularity-aware models; no simple baselines such as item-CF offline or a tuned multi-vector clustering baseline; no variance or seeds; the gain on Amazon Books (single category) shows multi-interest helps even without category diversity, which weakens the paper's own diversity explanation; the A/B has no numbers in text.
- What would change my mind: a temporal-split replication with a multi-medoid clustering baseline (PinnerSage-style) on the same embeddings showing parity.

## 7. Relevance to my research

- Roadmap: [Phase 3](../00-plan/roadmap.md#phase-3-two-tower-retrieval-contrastive-learning-and-ann) (user tower with K outputs), [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation) (sequence encoder).
- Housing transfer (my take): interests in rental search are geographic and price clusters. Label-aware attention trains each capsule against the item that was actually engaged, which would let capsules specialize by area. Unique, perishable inventory means interest vectors must be compared with a live-availability-filtered index; ANN must filter by city and date. Delayed labels (a lease is rare) imply training on proxy events (saves, contacts), where K may collapse because few clicks exist.
- Hypotheses:
  - H1: on multi-area housing sessions, K=3 interest vectors give at least 10% higher HitRate@50 than K=1 under a temporal split; null: under 3%. Why: tests whether multi-interest gains survive when interests are mostly geographic and sessions are short.
  - H2: MIND-1 vs mean pooling vs attention pooling at K=1 isolates routing from multi-interest; if routing gives most of the gain, the extra K machinery is unnecessary. Why: prevents paying for K vectors when better pooling is the real driver.

## 8. Related work

YouTube DNN, DIN (deep-interest-network note), capsule networks (Sabour 2017), PinnerSage (previous note), SASRec.

## Resources

- arXiv: https://arxiv.org/abs/1904.08030
- HTML used for reading: https://ar5iv.labs.arxiv.org/html/1904.08030

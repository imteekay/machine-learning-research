# DropoutNet: input dropout on preference embeddings to handle cold start

> Volkovs, Yu, Poutanen. *DropoutNet: Addressing Cold Start in Recommender Systems*. NIPS 2017, pp. 4957-4966. [PDF](../papers/dropoutnet-cold-start-recommender-systems.pdf) · DOI/arXiv: none (NIPS proceedings; no arXiv found) · Code: github.com/layer6ai-labs/DropoutNet (listed in PDF metadata, not inspected) · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 11](../00-plan/roadmap.md#phase-11-exploration-bandits-and-reinforcement-learning)
- **Funnel stage**: retrieval
- **Status**: read (text extracted; figures 2-4 plots not viewed, values taken from tables and text)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: a two-tower network whose inputs are [pretrained latent preference vector, content features]; during training the preference vector is zeroed for a random fraction of users/items so the tower learns to rely on content when preference is missing. (paper, Sec 4)
- **Why it matters for recsys/search**: one model serves warm, cold and transitional entities, layered on any existing latent model with a single-term objective. (paper, Sec 1)
- **Main claim**: on CiteULike cold-start recall@100 0.636 vs best baseline 0.601 (DeepMusic), warm-start unchanged (0.593 vs WMF 0.592). (paper, Table 1)

## 2. Problem it solves

Latent factor models have no representation for users/items without interactions; hybrid models (CTR, CDL) add complex multi-term objectives and handle item cold start only. (paper, Sec 3)

## 3. Method

- Towers f_U, f_V take [U_u, Phi_U_u] / [V_v, Phi_V_v] (content branch can be separate pretrained net) and output new latents; score = dot product. Loss: squared error between original score U_u V_v' and new score (Eq 2), no extra terms. (paper, Sec 4.1-4.2)
- Training: each mini-batch fraction (rate nu) gets preference input zeroed (user/item dropout) or replaced by the mean of interacted entities' latents (inference transform, Eq 4), alternating by batch. (paper, Alg 1)
- Inference: cold user gets mean of interacted items' latents pushed through the tower, no retrain until the base MF is refreshed. (paper, Sec 4.3)

## 4. Data

- CiteULike (Wang and Blei fold 1): 5,551 users, 16,980 articles, 204,986 pairs, >99.8% sparse, 8,000-word tf-idf; item cold start = 3,396 held-out articles; random (not temporal) split; ranking over all 16,980 articles (full ranking). (paper, Sec 5.1)
- RecSys Challenge 2017 (XING jobs): 1.5M users, 1.3M jobs, >300M interactions; 831 user and 2,738 item features; forward-in-time split, last two weeks test (warm 426K, user-cold 159K, item-cold 184K interactions; 42,153 cold users, 49,975 cold items) with cold entities created by deleting their training interactions; train 18.7M pairs. Public via the challenge (access terms not verified). (paper, Sec 5.2)

## 5. Evaluation and results

- Metric recall@100 (RecSys: recall at 50-500, Fig 3); baselines WMF, CTR, CDL, DeepMusic (objective modified to Eq 2), authors' code, "extensively tuned" per authors; DNN depth matched between DeepMusic and DropoutNet. Single run, no CIs. (paper, Sec 5)
- CiteULike (Table 1): warm WMF .592, CTR .597, CDL .603, DN-WMF .593, DN-CDL .598; cold CTR .589, DeepMusic .601, CDL .573, DN-WMF .636, DN-CDL .629. Dropout rate 0.5.
- Dropout sweep (Fig 2): warm drops <1% until rate ~0.7; even 0.1 dropout improves cold >60% vs none (text, plot not viewed).
- RecSys (Table 2, recall@100): WMF warm .426; DN 1-layer .421/.211/.234 (warm/user-cold/item-cold), 3-layer .412/.231/.265. Item cold: DropoutNet >50% relative over DeepMusic at most truncations (Fig 3c, per text). Cold-start user trajectory (Fig 4): improves over WMF as 0-5 interactions arrive, no retraining.

## 6. Critical analysis

- Limitations (paper): distillation objective depends on the quality of the input latent model; warm accuracy capped at base model; future work on direct preference objectives.
- Weaknesses I see (my take): CiteULike cold split is random (not temporal) and items are scientific text; cold entities in RecSys are simulated by deleting history, which can differ from truly new entities (different distribution); baselines for cold start are weak (no pure content-popularity or GBDT-on-content baseline); one seed; recall only; DropoutNet's cold item ranking is a ceiling-limited student of WMF.
- What would change my mind: a content-only GBDT or simple popularity-by-category baseline matching it on item cold start.

## 7. Relevance to my research

- Transfer to a housing marketplace (location, perishable inventory, interference): a new listing's only information is content (price, size, neighbourhood, photos), the dropout recipe turns this into a retrieval embedding compatible with the warm space at launch; users with no history get a search-query/location-based embedding; simulated cold start by deleting history is cheap but listings that expire quickly may never get a warm phase, so the warm tower matters less than the cold one; delayed labels mean the "preference" signal is weeks late.
- Roadmap: [Phase 11](../00-plan/roadmap.md#phase-11-exploration-bandits-and-reinforcement-learning); also touches two-tower retrieval phases.
- Hypotheses worth testing:
  1. Input dropout rate around 0.5 keeps warm recall within 1% while improving new-listing recall at k vs content-only tower (prevents the tradeoff between warm-quality and cold coverage).
  2. A cold-start simulation by deleting history overstates cold performance relative to a temporal "truly new listing" split by a measurable margin (checks evaluation validity).
  3. Content-only popularity-by-segment (neighbourhood, price band) baseline closes >50% of DropoutNet's cold gain on listings (tests whether the neural model earns its cost).

## 8. Related work

CTR/CDL (Wang and Blei; Wang et al.), DeepMusic (van den Oord 2013), YouTube DNN (Covington 2016); LinUCB ([note](linucb.md)) solves the same cold item problem with exploration rather than content prediction.

## Resources

[PDF source](https://papers.nips.cc/paper_files/paper/2017/file/dbd22ba3bd0df8f385bdac3e9f8be207-Paper.pdf)

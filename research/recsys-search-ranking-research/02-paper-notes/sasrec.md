# SASRec: self-attention for next-item sequential recommendation

> Kang & McAuley. *Self-Attentive Sequential Recommendation*. ICDM 2018 (arXiv comment: accepted as long paper; arXiv v1, 2018-08-20). [PDF](../papers/self-attentive-sequential-recommendation.pdf) · arXiv: 1808.09781 · Code: not inspected

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = company post; **(my take)** = my inference.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation)
- **Funnel stage**: retrieval (also usable as ranking feature encoder)
- **Status**: read (full text via ar5iv HTML render; local PDF saved but could not be rendered here, so figures were not viewed directly)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Causally masked Transformer encoder over the last n user actions; each position predicts the next item. (paper)
- **Why it matters for recsys/search**: It is the default sequential retrieval/encoder baseline; adaptive attention span covers both sparse and dense users. (paper)
- **Main claim**: Beats Markov-chain, RNN and CNN baselines (avg +6.9% Hit@10, +9.6% NDCG@10 over best baseline) and trains faster (about 1.7 s/epoch vs 19-31 s on ML-1M). (paper, author-reported)

## 2. Problem it solves

Markov chains see only the last item (good on sparse data); RNNs/CNNs see longer context but are sequential or fixed-window. SASRec attends adaptively over the whole (truncated) history. (paper)

## 3. Method

- Item embedding matrix shared with the output layer plus learned positional embedding (fixed sinusoidal was worse). (paper)
- b=2 pre-LN self-attention blocks, causal mask, point-wise FFN, residual, dropout. (paper)
- Score = final hidden state dot item embedding. Loss: binary cross-entropy, 1 random negative per position per epoch, Adam lr 1e-3, batch 128. (paper)
- Max length n=200 (ML-1M) / 50 (others); dropout 0.2 / 0.5. (paper)
- No user embedding (did not help); no context features (time, location). (paper)

## 4. Data

Amazon Beauty (52k users, 57k items, 0.4M actions), Amazon Games (31k, 24k, 0.3M), Steam (335k, 13k, 3.7M), MovieLens-1M (6k, 3.4k, 1.0M). Users/items with <5 actions removed; implicit feedback ordered by timestamp. Leave-one-out temporal split (last = test, second last = validation). (paper, Sec. IV) Public datasets; no new entry needed beyond listing in datasets.md.

## 5. Evaluation and results

- **Protocol**: SAMPLED ranking: ground truth vs 100 random non-interacted items; Hit@10, NDCG@10. Not full ranking. (paper)
- **Baselines**: PopRec, BPR, FMC, FPMC, TransRec, GRU4Rec, GRU4Rec+, Caser; dimension tuned in {10..50}, early stopping. Baseline tuning looks reasonable but limited. (paper; judgment is my take)
- **SASRec (Hit@10 / NDCG@10)**: Beauty 0.4854/0.3219; Games 0.7410/0.5360; Steam 0.8729/0.6306; ML-1M 0.8245/0.5905. (paper, Table II)
- **Ablations**: unshared item embedding, no residual, no dropout hurt a lot on sparse data; positional embedding slightly hurts on Beauty, helps on dense sets; 2 heads slightly worse. (paper)
- **Efficiency**: O(n^2 d + n d^2); NDCG saturates near n=500. (paper)
- **Attention analysis**: sparse data attends to recent items, dense data further back. (paper)

## 6. Critical analysis

- Limitations (paper): not for very long sequences; only interaction order, no context; sampled metrics, one test item per user.
- Weaknesses I see (my take): Sampled metrics with 100 uniform negatives are known to distort model rankings versus full ranking; popularity-biased results possible. Later work (e.g. replicating SASRec with full softmax/CE loss) suggests the BCE+1 negative recipe is under-tuned; I did not verify that here. No online test. Next-item objective on transactional data is not the same as a click/inquiry label.
- What would change my mind: full-ranking, temporal-global split reproduction in which SASRec fails to beat a tuned FPMC/EASE-style baseline.

## 7. Relevance to my research

- Research proposal: supplies the history encoder for user-state hypotheses; baseline to beat in Phase 5.
- Transfer to a housing marketplace (my take): Items are unique and perishable (listings expire), so the shared item-embedding table is cold-start prone; must feed content/geo features into the item encoder instead of ID-only. Searches and views are location-bound: sequences hop between neighborhoods, so a geo-aware positional/context signal matters. Labels (visit/offer) are rare and delayed, so pretrain on dense view/save sequences and fine-tune. Interference: next-item prediction ignores competition among renters for the same listing.
- Hypotheses worth testing:
  1. H1: Replacing ID embeddings with content+geo item encoders in SASRec raises Recall@K on listings newer than 7 days relative to ID-only SASRec, because ID-only embeddings of perishable items are untrained at serving time (prevents cold-start collapse).
  2. H2: Sampled-100 and full-ranking metrics rank SASRec vs a tuned two-tower differently on a temporal split (prevents wrong model selection).
  Existing E7.0 only tested attention vs mean history at toy scale.

## 8. Related work

Caser, GRU4Rec, FPMC, BERT4Rec, TiSASRec; DIN (target-aware attention) and SIM (long sequences) in this set.

## Resources

- arXiv: https://arxiv.org/abs/1808.09781

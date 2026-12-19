# TIGER: generative retrieval with semantic IDs

> Rajput, Mehta, Singh, Keshavan, Vu, Heldt et al. (Google, UW-Madison). *Recommender Systems with Generative Retrieval*. NeurIPS 2023 (arXiv v3, updated 2023-11-03; first posted 2023-05-08). [PDF](../papers/tiger-recommender-systems-with-generative-retrieval.pdf) · arXiv: [2305.05065](https://arxiv.org/abs/2305.05065) · Code: none official found (not checked)
>
> Reading note: PDF could not be rendered locally; content read via arXiv HTML v3 through a text extractor. Figures not viewed.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 12](../00-plan/roadmap.md#phase-12-frontier-generative-and-llm-based-recommendation)
- **Funnel stage**: retrieval
- **Status**: skimmed (full HTML text via extractor; figures not viewed)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Items get 4-token Semantic IDs from RQ-VAE over content embeddings; a seq2seq Transformer autoregressively generates the next item's ID. (paper)
- **Why it matters**: Replaces embedding-table + ANN retrieval with decoding; content-derived IDs share statistical strength with cold/long-tail items. (paper)
- **Main claim**: Beats SASRec/S3-Rec on three Amazon sets and retrieves unseen items. (paper, small scale)

## 2. Problem it solves

Random-ID embedding tables cannot generalize to new items and need a separate ANN index. (paper)

## 3. Method

- Sentence-T5 768-d embedding of title/price/brand/category; RQ-VAE encoder 512-256-128 to 32-d latent; 3 levels x 256 codes; beta 0.25; k-means init; >=80% codebook usage; 4th collision-disambiguation code; IDs frozen after training. (paper)
- Model: T5X encoder-decoder, 4+4 layers, ~13M params; input is hashed user-ID token (2,000 buckets) plus history Semantic IDs; beam-search decoding. (paper)

## 4. Data

Amazon Product Reviews (1996-2014): Beauty 22,363 users / 12,101 items; Sports 35,598 / 18,357; Toys 19,412 / 11,924 (Table 6). Users with <5 reviews dropped, history capped at 20, leave-one-out split by timestamp (last item test, previous validation). Public. (paper)

## 5. Evaluation and results

- Recall/NDCG@5,10. The paper does not state full-ranking vs sampled. (paper)
- Baselines (GRU4Rec, Caser, HGN, SASRec, BERT4Rec, FDSA, S3-Rec) numbers copied from S3-Rec authors' results, not re-run; P5 re-run with modified IDs. (paper, App B)
- Table 1: Beauty R@5 0.0454 vs S3-Rec 0.0387 (+17.3%), NDCG@5 0.0321 vs 0.0244; but R@10 0.0648 vs 0.0647 (+0.15%). Sports R@10 .0400 vs .0385; Toys R@10 .0712 vs .0700. (paper)
- Table 9 (3 seeds): Beauty R@5 0.0441 +/- 0.0007, differing from Table 1's 0.0454. (paper)
- Table 2 ID ablation (Beauty R@5): random ID .0296, LSH .0379, RQ-VAE .0454. (paper)
- Cold start (Sec 4.3, Fig 5): 5% test items held out; TIGER with epsilon=0.1 beats Semantic_KNN; no numbers in text. (paper)
- Diversity (Table 3): category entropy@10 0.76 (T=1.0) to 1.38 (T=2.0). Invalid IDs 0.1-1.6% top-10 (text) vs 0.3-6% top-20 (Fig 6 caption). (paper)

## 6. Critical analysis

- Limitations (paper): beam-search inference costlier than ANN, efficiency not a goal; invalid IDs; only three small Amazon sets (10-20k items).
- Weaknesses I see (my take): copied baselines and unknown protocol; gains at R@10 are within seed noise; items have rich text, which is the real driver (random-ID control confirms IDs matter, but a content-embedding dual-tower baseline is absent); 13M-param model and 20-item histories say nothing about production scale; internal number inconsistencies.
- What would change my mind: a tuned content-aware two-tower baseline under full ranking with seeds.

## 7. Relevance to my research

- Research proposal hypotheses: relevant to cold-start for new listings.
- Transfer to a housing marketplace (my take): every listing is new and perishable, so content-derived IDs are attractive; but location needs to be part of the code (e.g., hierarchical geo prefix) otherwise coarse code levels may mix cities. Rare delayed labels mean sequences are short, so the model may mostly learn content similarity. No interference handling.
- Hypotheses worth testing:
  1. Semantic IDs built from (geo cell + price band + type + text embedding) give higher Recall@K on listings first seen in the test window than a content two-tower. Prevents shipping a retrieval that fails on the very listings that matter most.
  2. Fraction of decoded IDs that are invalid or already-rented listings stays under X% with constrained decoding; matters because stale inventory is a harm unique to perishable goods.

## 8. Related work

SASRec, S3-Rec, P5, RQ-VAE (SoundStream), OneRec, HSTU.

## Resources

- arXiv HTML: https://arxiv.org/html/2305.05065v3

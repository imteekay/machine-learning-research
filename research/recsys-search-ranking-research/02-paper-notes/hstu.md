# HSTU: trillion-parameter sequential transducers for generative recommendation

> Zhai, Liao, Liu, Wang, Li, Cao et al. (Meta). *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations*. ICML 2024 (arXiv v3, updated 2024-05-06; first posted 2024-02-27). [PDF](../papers/hstu-actions-speak-louder-than-words.pdf) · arXiv: [2402.17152](https://arxiv.org/abs/2402.17152) · Code: https://github.com/facebookresearch/generative-recommenders (not inspected)
>
> Reading note: the PDF could not be rendered locally (no PDF renderer). Content was read via the arXiv HTML v3 through a text extractor; the last ~55k characters (appendices D-H) were not read. Table numbers below come from that extraction.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 12](../00-plan/roadmap.md#phase-12-frontier-generative-and-llm-based-recommendation)
- **Funnel stage**: retrieval | ranking (unified)
- **Status**: skimmed (HTML text read, appendices D-H and figures not inspected)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Recasts retrieval and ranking as sequential transduction over one interleaved item/action stream, with a new encoder (HSTU) using pointwise SiLU attention instead of softmax. (paper)
- **Why it matters for recsys/search**: First credible claim of LLM-style power-law scaling in recsys, up to 1.5T params, while replacing hand-built numerical features. (paper)
- **Main claim**: Offline gains up to 65.8% NDCG@10 on public sets; online +12.4% (ranking, E-Task) and +6.2% (retrieval) on a Meta surface. (paper, author-reported, not independently verified)

## 2. Problem it solves

DLRMs depend on heterogeneous handcrafted features, plateau around 200B parameters, and standard Transformers handle long, non-stationary, high-cardinality action streams poorly and expensively. (paper)

## 3. Method

- Layer = pointwise projection (one fused linear + SiLU giving U,V,Q,K), spatial aggregation with SiLU(QK^T + relative attention bias with position and time) and no softmax, then gated pointwise transformation using U. (paper, Eq. 1-3)
- Rationale: softmax normalizes away engagement intensity and copes badly with a shifting vocabulary. (paper) Synthetic Dirichlet-process data: HR@10 0.0617 (softmax, no rab) vs 0.0893 (pointwise) (Table 2). (paper)
- Features: categorical features merged into one time series; numerical/count features dropped. (paper)
- Training: generative, emitting examples per user at ~1/n rate so cost drops from O(N^3 d) to O(N^2 d). (paper)
- Stochastic Length: subsample long histories; 80-84% sparsity at 4k-8k length with NE degradation <=0.002 (Table 3, Sec 4.2). (paper)
- Serving: M-FALCON microbatches candidates to share attention work; claims a 285x more complex model at 1.5x-3x QPS (Sec 3.4, Fig 6). (paper)
- Efficiency: 5.3x-15.2x faster than FlashAttention2 Transformers at length 8192 (Sec 4.2). (paper)

## 4. Data

- Public: MovieLens-1M, MovieLens-20M, Amazon Books; multi-epoch full-shuffle training. Split details not captured in my extraction. Access: public (MovieLens, Amazon reviews).
- Synthetic: Dirichlet-process streaming (Appendix C, not read).
- Industrial: streaming, ~100B examples, 64-256 H100s per job; proprietary.

## 5. Evaluation and results

- Public (Table 4): HR@10/50/200, NDCG@10/200 over the entire corpus (full ranking). (paper) Baseline: best SASRec recipe from prior work; re-tuning not stated.
  - ML-1M NDCG@10: HSTU .1720 (+7.3%), HSTU-large .1893 (+18.1%). ML-20M HSTU-large NDCG@10 .2106 (+30.0%). Books HSTU-large NDCG@10 .0257 (+65.8%), HR@10 .0469 (+60.6%).
- Industrial one-pass (Table 5): ranking NE E-Task .4937 vs Transformer++ .4945; standard Transformers diverged; softmax variants needed ~10x lower LR. (paper)
- Retrieval offline (Table 6): HR@100 DLRM 29.0% vs GR 36.9%; HR@500 55.5% vs 62.4%. Online +6.2% / +5.0% as new source. (paper)
- Ranking (Table 7): NE .4982/.7842 (DLRM) vs .4845/.7645 (GR); online +12.4% / +4.4%. (paper) Text says "2.6%" ablation NE gap where table implies ~3.3% (possible inconsistency).
- Scaling (Sec 4.3.1, Fig 1, 7): metrics follow power law in compute over 3 orders of magnitude; DLRM plateaus ~200B, GR to 1.5T; DLRMs can win at low compute; sequence length must scale with parameters. (paper)

## 6. Critical analysis

- Limitations (paper): multi-pass public training is impractical in streaming; industrial hparam search done at small scale; forward-looking claims (foundation models, privacy) untested.
- Weaknesses I see (my take): industrial baselines and surface are undisclosed ("E-Task/C-Task"); not reproducible; online lifts are single-vendor and unverified; Amazon Books / ML are small, dense-history sets far from marketplaces; public-set SASRec baseline may be under-tuned relative to HSTU-large (4x layers), so the +65.8% compares unequal capacity.
- What would change my mind: independent reproduction of the power law on public streaming data; a compute-matched SASRec/DLRM comparison.

## 7. Relevance to my research

- Research proposal hypotheses: tests whether sequence models can replace feature engineering for ranking.
- Transfer to a housing marketplace (my take): user histories are short (few searches per purchase/rental cycle) and labels (visit, proposal, contract) are rare and delayed, so the long-sequence scaling regime likely does not apply; dropping numeric features is risky because price/area/commute are decisive and inventory is unique and perishable (item-ID vocabulary churns constantly, which is precisely where pointwise attention is argued to help). Interference (two-sided capacity) is not addressed by any HSTU claim.
- Hypotheses worth testing:
  1. On a short-history, small-data regime, HSTU-style pointwise attention does not beat a tuned GBDT/DLRM with numeric features. Matters because it prevents adopting a costly architecture where the scaling regime is absent. (E7.0 harness is toy-scale only.)
  2. With a churning item vocabulary, SiLU-pointwise attention beats softmax attention at equal params. Prevents wrongly attributing gains to scale rather than normalization.
  3. Placing interleaved action tokens (with dwell/intensity) beats item-only sequences for delayed-label ranking.

## 8. Related work

SASRec, BERT4Rec, DLRM, Wukong (scaling), TIGER, OneRec.

## Resources

- Code: https://github.com/facebookresearch/generative-recommenders

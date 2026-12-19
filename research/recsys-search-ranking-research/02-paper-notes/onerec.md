# OneRec: single generative model replacing the retrieve-then-rank cascade

> Deng, Wang, Cai, Ren, Hu, Ding, Luo et al. (Kuaishou). *OneRec: Unifying Retrieve and Rank with Generative Recommender and Iterative Preference Alignment*. arXiv preprint v1 (2025-02-26); no venue found. [PDF](../papers/onerec-unifying-retrieve-and-rank.pdf) · arXiv: [2502.18965](https://arxiv.org/abs/2502.18965) · Code: none inspected
>
> Reading note: PDF not renderable locally; read via arXiv HTML v1 through a text extractor. Figures not viewed. Later versions/technical reports may exist (not checked).

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 12](../00-plan/roadmap.md#phase-12-frontier-generative-and-llm-based-recommendation)
- **Funnel stage**: retrieval + ranking (end-to-end) + policy alignment
- **Status**: skimmed (HTML text via extractor; figures not viewed)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Encoder-decoder MoE generates a whole session (5-10 videos) as semantic IDs, then is aligned with DPO against a reward model (Iterative Preference Alignment, IPA). (paper)
- **Why it matters**: A deployed end-to-end generator that removes the multi-stage cascade and uses RL-style alignment on business rewards. (paper)
- **Main claim**: +1.68% total watch time in a 1% traffic A/B vs the current multi-stage system. (paper, author-reported)

## 2. Problem it solves

Cascaded retrieve/pre-rank/rank stages have fragmented objectives and low compute utilization; pointwise next-item prediction ignores list context. (paper)

## 3. Method

- Tokenizer: multi-level residual K-means with balanced K-means (equal-size clusters) to avoid RQ-VAE's "hourglass" imbalance; L=3 levels, K=8192. (paper, Sec 3.1)
- Model: T5-style encoder over 256 historical behaviors; decoder with sparse MoE (24 experts, top-2, ~13% active params); trained by next-token CE on high-quality sessions (>=5 watched, long dwell, interaction). Sizes 0.05B-1B. (paper)
- Reward model: target-aware self-attention over session, four towers (swt, vtr, wtr, ltr), BCE. (paper)
- IPA: 1% of batches; 128 beam samples per user; best vs worst by RM form a DPO pair; loss NTP + lambda*DPO. lambda, beta not reported. (paper)
- Serving: bf16/float16, KV cache, beam 128. (paper)

## 4. Data

Kuaishou main-feed logs; dataset size, users, sessions not reported. Proprietary. (paper)

## 5. Evaluation and results

- Offline (Table 1): metric is the mean reward from the same pretrained RM that builds DPO pairs, not logged outcomes. OneRec-1B+IPA swt 0.1025 vs TIGER-1B 0.0873, SASRec 0.0375. IPA beats DPO variants (S-DPO .1021). (paper) Prose percentages (e.g. +1.78% vs TIGER) do not match the table (~12%); verify in PDF.
- Online (Table 2, 1% traffic): OneRec-1B +1.21% watch time, +5.01% avg view duration; +IPA +1.68% / +6.56%. Abstract says 1.6%. (paper, author-reported)
- Scaling (Fig 6): 0.05B to 0.1B +14.45% accuracy, then +5.09/5.70/5.69% for 0.2/0.5/1B; metric unnamed. (paper)
- DPO ratio (Fig 4): 1% gets ~95% of gains at ~20% of compute of 5%. (paper)

## 6. Critical analysis

- Limitations (paper): weaker on like-type interaction signals despite watch-time gains; multi-objective extension left to future work.
- Weaknesses I see (my take): offline metric is circular (RM both trains and judges); no variance, no logged-outcome offline metric; training data/compute undisclosed; baselines (SASRec etc.) likely weak relative to the production cascade; only watch time and view duration reported, with no long-term retention or diversity; single vendor, unverified.
- What would change my mind: held-out logged-outcome metrics, RM accuracy, and longer A/B with guardrails.

## 7. Relevance to my research

- Research proposal hypotheses: policy/reward alignment as a stage after ranking.
- Transfer to a housing marketplace (my take): consumption rewards are dense (watch time) in video; housing rewards (visit, contract) are rare and delayed, so an RM trained on them would be sparse and noisy, and DPO pairs built from a weak RM would mostly encode RM bias. Generating a "session" as a list is natural for a results page, though, and list-level generation may help with supply diversity and capacity (interference), which cascades handle only via re-ranking.
- Hypotheses worth testing:
  1. With a proxy RM trained on dense early signals (click, save, contact), RM-selected DPO pairs improve a held-out delayed-outcome metric (visit) over NTP only. Matters because it checks that alignment to proxies does not hurt the true objective.
  2. List-level generation reduces duplicate/overexposed listings per page vs pointwise rank+rerank at equal relevance.

## 8. Related work

TIGER, HSTU, DPO and variants (IPO, cDPO, rDPO, CPO, simPO, S-DPO), Mixture-of-Experts, T5.

## Resources

- arXiv HTML: https://arxiv.org/html/2502.18965v1

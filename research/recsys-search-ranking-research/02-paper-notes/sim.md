# SIM: search-based lifelong user interest modeling for CTR

> Pi, Zhu, Zhou, Zhang, Wang, Ren, Fan et al. (Alibaba). *Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction*. CIKM 2020 (venue from my memory, not confirmed in the page I read; arXiv 2006.05639, v1 2020-06-10, latest revision 2020-06-29). [PDF](../papers/search-based-interest-model-sim.pdf) · arXiv: 2006.05639 · Code: not inspected

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = company post; **(my take)** = my inference.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-sequential-and-session-based-recommendation)
- **Funnel stage**: ranking (with a retrieval-like first stage over history)
- **Status**: read (full text via ar5iv HTML render; local PDF saved but not rendered here, figures not viewed directly)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Two-stage cascade: General Search Unit (GSU) selects top-K behaviors from up to 54,000 relevant to the candidate; Exact Search Unit (ESU) runs multi-head attention on them. (paper)
- **Why it matters for recsys/search**: Makes lifelong histories affordable at serving. (my take)
- **Main claim**: Beats MIMN and DIEN offline; online vs MIMN +7.1% CTR, +4.4% RPM (author-reported). (paper)

## 2. Problem it solves

DIN attention is too costly beyond a few hundred behaviors; MIMN compresses history into fixed memory and loses precision. (paper)

## 3. Method

- GSU hard-search: keep behaviors in the candidate's category (non-parametric). Soft-search: inner-product search on learned embeddings (ALSH), trained with an auxiliary CTR loss. (paper)
- ESU: item embedding concatenated with time-interval embedding, candidate-conditioned multi-head attention, then MLP. GSU/ESU trained jointly. (paper)
- Deployed variant: hard-search + time info, because soft-search needs online nearest-neighbor search. (paper)
- Serving: User Behavior Tree (user -> category -> items), offline built, daily update, reported 22 TB; per-category truncation 200; under 30 ms target, about +5 ms vs MIMN. (paper)

## 4. Data

Amazon Books (75k users, 358k items; max len 100, last 10 short-term; no timestamps), Taobao (7.96M users, 34M items; max len 500), industrial Alibaba display ads (0.29B users, 12.2B instances; 49 days train, next day test; long window 180 days; over 30% of samples have sequences above 10,000). Taobao dataset described as "will be published soon" (access unverified). (paper)

## 5. Evaluation and results

- **Metrics**: AUC, following MIMN setup; temporal split on industrial data. (paper)
- **Baselines**: DIN, avg-pooling long DIN, MIMN, DIEN; tuning not detailed. (paper)
- **Public (Table 2, AUC, Taobao / Amazon)**: DIN 0.9214/0.7276; MIMN 0.9278/0.7396; SIM soft 0.9416/0.7510; +time 0.9501 (Taobao). (paper)
- **Industrial (Table 4)**: DIEN 0.6452, MIMN 0.6541, SIM hard 0.6604, soft 0.6625, hard+time 0.6624. (paper)
- **Online (Table 5)**: Taobao homepage Jan 7-Feb 7 2020, +7.1% CTR, +4.4% RPM vs MIMN, not independently verified. (paper)
- Analysis (Table 6): SIM covers older same-category behavior more than DIEN (avg 13.3 vs 11.2 days). (paper)

## 6. Critical analysis

- Limitations (paper): GSU shared across users; soft-search serving cost; relies on category structure; no timestamps in Amazon.
- Weaknesses I see (my take): Hard-search gain vs soft is small (0.6604 vs 0.6625), which suggests category filtering captures most value; only AUC and comparison to MIMN online, no cost/ablation vs DIN with 200 recent items on the industrial set; no uncertainty estimates; heavy infrastructure (22 TB index).
- What would change my mind: a recency-truncated DIN matching SIM on users whose relevant behavior is older than 14 days.

## 7. Relevance to my research

- Research proposal: tests whether long-term history is worth its serving cost.
- Transfer to a housing marketplace (my take): Housing users have short, bursty, episodic histories (a search lasts weeks, then ends), so lifelong history is mostly irrelevant EXCEPT for returning users (movers, re-renters) and for stable long-term preferences (budget, pets, commute). Hard-search by category maps to geo cell or listing type. Time-interval embedding matters because perishable inventory makes old behaviors stale and recency-sensitive. Probably over-engineered at small scale.
- Hypotheses worth testing:
  1. H1: Retrieving history behaviors by same geo cell/property type (hard-search analog) beats last-N recent history for users in a second search episode; null: recency-only suffices. Prevents discarding useful old preferences while avoiding the cost of full-history attention.
  2. H2: Adding a time-interval embedding improves AUC for stale-listing views by a practical margin (e.g. +0.002), else drop.

## 8. Related work

DIN, DIEN, MIMN, UIC, SDM; SASRec as sequence encoder baseline.

## Resources

- arXiv: https://arxiv.org/abs/2006.05639

# Chapelle et al.: large-scale validation of interleaved search evaluation

> Chapelle, Joachims, Radlinski, Yue. *Large-Scale Validation and Analysis of Interleaved Search Evaluation*. ACM Transactions on Information Systems 30(1), Article 6, Feb 2012, 41 pp. [PDF](../papers/interleaved-search-evaluation-validation.pdf) (author-hosted copy at cs.cornell.edu) · DOI: 10.1145/2094072.2094078 · Code: none · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 9](../00-plan/roadmap.md#phase-9-evaluation-science-and-marketplace-experiments)
- **Funnel stage**: evaluation
- **Status**: skimmed (intro, data tables, conclusions and limitations section read via text extraction; the proofs, Sections 7-10 detail and figures not read in full)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Empirical validation of Balanced and Team-Draft interleaving, which merge two rankings into one list and credit clicks to the source ranking, on Yahoo!, Bing and arXiv.org full-text search. (paper, Sec. 1)
- **Why it matters**: Paired within-user comparison gives much higher sensitivity than between-user A/B metrics for ranking changes.
- **Main claim**: Interleaving agrees with expert judgments, needs roughly 1-2 orders of magnitude less click data than absolute metrics, and ten interleaved queries have about the power of one judged query. (paper, Sec. 12)

## 2. Problem it solves

Judgment-based evaluation is costly, slow and may not reflect user intent; absolute click metrics (CTR, abandonment, etc.) are hard to interpret and noisy. Interleaving is a controlled, fair paired comparison. (paper, Sec. 1-2)

## 3. Method

- Balanced interleaving (Joachims 2002/2003) and Team-Draft (Radlinski et al. 2008): construct a merged list so clicks are unbiased evidence of preference; compare click counts attributed to each ranker. (paper, Sec. 3)
- Variants studied: click-aggregation schemes (including deduped Team-Draft, session-level aggregation) and a learned click-scoring via inverse z-test with a linear combination of click features. (paper, Sec. 8-9, 12)

## 4. Data

Three engines: arXiv.org full-text search (ranking functions with known quality ordering by construction; non-comparative arms of about 3.4-4.0k searches over 30-38 days in 2007-08, plus Balanced/Team-Draft arms), Yahoo! (about orders of magnitude more data) and unpublished Bing data from Radlinski and Craswell 2010. Users uniformly assigned to six conditions per phase; crawlers removed for non-comparative arms only. (paper, Sec. 5, Table I) Proprietary except arXiv logs; nothing to add to [datasets](../03-data/datasets.md).

## 5. Evaluation and results

Author-reported field studies; no random split since it is online.
- Agreement with expert DCG-style judgments: preferences generally agree (Table III correlations across interleaved pairs; exact values not read). (paper, Sec. 5)
- Absolute metrics: many disagree with judgments and interleaving; only Clicks@1 consistently agreed with DCG@5 on Yahoo! (Table VIII). (paper)
- Sensitivity: interleaving was significantly more sensitive, reducing needed queries by over an order of magnitude versus Clicks@1 (Table X); data needs thousands to tens of thousands of queries for small differences. (paper, Sec. 6, 12)
- Deduped Team-Draft aggregation gave the largest gain across schemes; learned scoring improved sensitivity further. (paper)
- Small to moderate number of rankers compared; baselines are untuned absolute metrics.

## 6. Critical analysis

- Limitations (paper): field study only, limited domains, small to moderate number of retrieval functions; clicks measure expected relevance from snippets, not landing-page relevance; expert judgments are not ground truth (Sec. 11).
- Weaknesses I see (my take): measures preference between rankers, not magnitude or business value; click-only, so useless for delayed or rare outcomes; assumes the merged list is not itself affecting inventory.
- What would change my mind: evidence on a marketplace where interleaved preference reverses the sign of a later A/B revenue effect.

## 7. Relevance to my research

- Research proposal: gives a low-variance offline-to-online bridge for ranker selection before costly marketplace A/B tests.
- Transfer to a housing marketplace (my take): clicks on a home are cheap and plentiful while visits or contracts are rare, so interleaving can screen rankers on a click-preference proxy, provided click preference correlates with downstream success, which is untested. Interleaving is within-user, so it avoids customer-side variance but each listing is shown under both rankers, which hides listing-side interference (competition between listings for demand) rather than measuring it. Location: interleave within a geo-query only.
- Hypotheses worth testing:
  - H1: In a synthetic marketplace, interleaving identifies the better of two rankers with at least 10x fewer sessions than a between-user CTR A/B at equal error rate. Prevents wasting traffic on weak signals; null = under 3x.
  - H2: When the better-clicked ranker over-concentrates demand on few listings, interleaved preference and the long-run booking GTE disagree. Matters because it shows where interleaving is a misleading screen under scarce inventory.

## 8. Related work

Joachims 2002/2003; Radlinski, Kurup, Joachims 2008; Radlinski and Craswell 2010; Yue et al. 2010 (learned credit assignment). Not read directly. See [CUPED](cuped.md) and [Johari et al.](johari-two-sided-experiments.md).

## Resources

- https://dl.acm.org/doi/10.1145/2094072.2094078
- https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf

# Industrial Recsys Architecture: Principles of a Multi-Stage Stack

Primer for [Roadmap Phases 3, 4, 5, 7, 8, 9, 10 and 12](../00-plan/roadmap.md). It extends [recsys-funnel-and-metrics.md](./recsys-funnel-and-metrics.md) with the design principles behind each stage.

**Source and confidence.** The structure comes from a third-party study guide, [jyotipmahes/ML-Interview-Prep, System_Design/01_Recommendation_Systems](https://github.com/jyotipmahes/ML-Interview-Prep/tree/main/System_Design/01_Recommendation_Systems) (6 parts), read on 2026-12-19. It is a **secondary source (blog)**: its numbers (recall targets, lambda ranges, PSI thresholds, QPS examples) are the author's claims and were not verified. Only the pages were partly read verbatim. Where a primary paper has been read, the claim links to its note in [02-paper-notes](../02-paper-notes/) and is upgraded to **(paper)**. Company names appear only as *labeled examples* of a principle, never as the principle.

Conventions: **(paper)**, **(blog)** = the study guide above, **(my take)**.

## 1. The principles

Each entry: *what → why you must master it*.

1. **Each stage trades candidate count against per-item cost (blog).** Retrieval touches 10⁶–10⁹ items with a dot product, later stages touch fewer items with richer models. → Every design question ("can this feature go here?") is answered by asking what the stage can afford. Wrong stage = latency blow-up or a model that cannot use its best features.
2. **Earlier stages are judged on recall, later ones on precision (blog).** Anything dropped at retrieval is unrecoverable. → You must measure Recall@K of each stage against the final stage's choices, not only end-to-end NDCG.
3. **Retrieval is multi-channel (blog).** Embedding ANN, item-to-item/graph, trending/fresh and explore channels run in parallel with quotas, then dedupe. → A single two-tower model has blind spots (cold items, short-lived inventory), channels cover them and make failures independent.
4. **A pre-ranker is not a smaller ranker (blog).** It is limited by *feature availability and fetch latency*, not FLOPs, and suffers sample-selection bias because it only trains on shown items. → Distillation from the ranker plus logging unshown candidates prevents a funnel that silently narrows to what the old system liked.
5. **Embeddings come in distinct spaces (blog).** Retrieval, ranking and content embeddings are trained for different tasks and are not interchangeable. → Mixing them without checking is a common silent bug; only retrieval-space vectors can be ANN-indexed.
6. **Training/serving skew is the dominant production failure (blog).** Point-in-time features, log-and-wait, and one source of truth for feature code. → Offline gains that are leakage vanish online; see the leakage section of [recsys-funnel-and-metrics.md](./recsys-funnel-and-metrics.md).
7. **Feature crosses and sequence attention buy what towers cannot (blog).** Towers meet only at a dot product, rankers add crosses (DCN/DLRM-style) and target-aware attention over history. → This is exactly why the ranking stage exists.
8. **Multi-task heads fuse several proxies, but training losses ≠ serving value (blog).** Calibrated probabilities are combined by a hand-tuned or learned value function. → Misusing a training loss as the business objective is the usual source of "metrics up, product worse".
9. **Logged feedback is biased (blog).** Position, selection and delayed-feedback biases need explicit handling (position towers, IPS, offset-corrected negative downsampling, elapsed-time sampling). → Without it the new model inherits the old ranker's choices.
10. **Pointwise top-K is not a good slate (blog).** Near duplicates, repeated creators or one-sided inventory need listwise re-scoring, diversity (MMR, DPP, submodular), calibration, freshness quotas and business rules, behind a cheap fallback. → In a marketplace, relevance alone concentrates demand on a few items.
11. **Exploration has to be paid for explicitly (blog).** A small slice of traffic and cold-start quotas feed bandits. → Without it, logged data never contains the alternatives and the model cannot learn about new items.
12. **Fresh models need streaming infrastructure (blog).** Low-latency sparse-parameter sync, collisionless tables with eviction, drift monitoring and staged rollout. → Preference and inventory change faster than daily retraining.
13. **Experiments must match the system (blog).** SRM checks, always-valid tests, variance reduction (CUPED), interleaving for ranking, cluster or switchback designs under interference, long holdbacks. → Marketplaces share inventory across arms, so naive A/B is biased (see [marketplace-recsys.md](./marketplace-recsys.md)).
14. **Scaling laws apply to sequence models, not to sparse-ID DLRMs (blog, contested).** Generative recommenders unify retrieval and ranking in one action stream. → Watch the claim, not the hype: see [Phase 12](../00-plan/roadmap.md#phase-12-frontier-generative-and-llm-based-recommendation) and the HSTU/TIGER/OneRec notes.

## 2. Stage map

| Stage | Candidates | Main techniques | Primary metric | Where in this repo |
| --- | --- | --- | --- | --- |
| 1 Retrieval | 10⁶–10⁹ → ~10³ | two-tower + ANN, MF, graph, multi-interest, generative IDs, trending, explore | Recall@K, coverage | Phases 1, 3, 5, 12 |
| 2 Pre-ranking (L1) | ~10³ → ~10² | distilled light model, root-leaf serving | Recall vs ranker | Phases 4, 10 |
| 3 Ranking (L2) | ~10² | DCN/DLRM crosses, sequence attention, MMoE/PLE | NDCG, GAUC, calibration | Phases 2, 4, 5, 7 |
| 4 Re-ranking / policy | ~10–50 | listwise re-score, diversity, calibration, quotas, rules, ad blending | slate metrics + retention | Phase 8 |
| Cross-cutting | — | features and skew, streaming MLOps, experimentation, cold start | skew gap, PSI, SRM | Phases 9, 10, 11 |

## 3. Failure-mode checklist (from the source's incident matrix, my condensed take)

- Offline up, online flat → leakage, sampled metrics, or logging bias.
- Popular items dominate → missing logQ correction, popularity in features, no exploration.
- New items never shown → no cold-start channel or quota.
- Stale recommendations → batch-only embeddings, index lag.
- Latency spikes → feature fetch in the early stage, no circuit breaker or fallback ladder.
- Diversity lowers short-term CTR → judge on longer-horizon retention before reverting.

## 4. Topic → papers map

The paper notes written in this pass are listed in the [README index](../README.md#02-paper-notes-paper-deep-dives) and per phase in the [roadmap](../00-plan/roadmap.md). Cross-paper insights are in [insights-and-open-questions.md](./insights-and-open-questions.md).

## 5. Labeled example: how one company wires the stack (blog)

The source's teardown section compares Pinterest, LinkedIn, TikTok, YouTube and a local-delivery marketplace across the same stages. Treat them as examples of principles 3, 4, 12 and 13 above (multi-channel retrieval, root-leaf pre-ranking, 1-minute sparse sync, cluster or switchback experiments), not as templates. Details are unverified and may be stale.

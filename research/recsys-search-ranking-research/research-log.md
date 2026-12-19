# Research Log

A dated record of what I did, what I learned and what comes next, newest first. Keep entries short. Link to the paper note, experiment or roadmap section they concern.

Entry format:

```markdown
## YYYY-MM-DD: <short title>

- **Did**:
- **Learned**:
- **Open questions**:
- **Next**:
```

---

## 2026-12-19: Five learning prototypes (E3.3, E4.1, E8.2, E9.1, E11.1)

- **Did**: built numpy-only prototypes (PyTorch broken locally) of the five ranked POC candidates, each pre-registered, with hand-checked gradients or invariant tests, 5+ seeds or 100–200 replications. Total compute about 12 min. Index: [04-experiments/README.md](./04-experiments/README.md); findings: [LEARNINGS.md](./04-experiments/LEARNINGS.md).
- **Learned**: logQ is a sampling-bias correction, not tail debiasing (E3.3, corrects my earlier reading); a plain MLP matched DCN-V2 and GBDT with gap features is the bar (E4.1); re-rankers depend on similarity quality and satiation (E8.2); user-side A/B is biased under scarce shared inventory and CUPED cannot fix it (E9.1); a cold-start prior mattered more than the bandit rule (E11.1).
- **Open questions**: tempered logQ and Zipf sweep; contextual-greedy control; PRM feature-parity control; better numeric embeddings for DCN; do any of these survive real data?
- **Next**: re-read skimmed notes after `brew install poppler`; pick one prototype to rerun on real data (Expedia for E4.1, or a public popularity-skewed set for E3.3).

## 2026-12-19: Architecture pass: source repo → primer, 39 paper notes, POC gate

- **Did**: read the 6-part [ML-Interview-Prep recsys design guide](https://github.com/jyotipmahes/ML-Interview-Prep/tree/main/System_Design/01_Recommendation_Systems) (partly verbatim, partly summarized by the fetch tool; secondary source) and wrote [industrial-recsys-architecture.md](./01-foundations/industrial-recsys-architecture.md). Ran 13 topic agents, each choosing the top 3 papers, downloading PDFs to `papers/` (37 saved) and writing notes (39). Created [insights-and-open-questions.md](./01-foundations/insights-and-open-questions.md); updated README index, study guide, roadmap pointer and dataset catalogue.
- **Learned**: the repeated weakness across papers is evaluation hygiene: sampled negatives, random splits, untuned baselines, circular offline metrics, and online gains without CIs. Specific: tuned DCN V2 beats a tuned MLP by only ~0.002 AUC; no ANN paper tests metadata filtering; CUPED cuts variance but not bias; PRM's gain is mostly a user vector. Details and confidence in the insights file.
- **Open questions**: see the ten in the insights file. Zhao 2019 position tower, MMoE and PLE are unread (no open full text).
- **Evidence limits**: no PDF renderer (poppler) was installed, so agents read extracted text or ar5iv HTML; figures were not viewed. Statuses are per note: `read`, `skimmed`, `skimmed (abstract only)`. Venues/DOIs written from memory are flagged in the notes. Roadmap checkboxes were not ticked. No experiment was pre-registered or run.
- **Next**: install poppler (`brew install poppler`) and re-read figures for the notes marked skimmed; decide which of the five ranked POC candidates to pre-register (rank 1: the Phase 9 non-replenishing-inventory simulator); add `04-experiments/README.md` and `LEARNINGS.md`.

## 2026-11-23: E7.0 mini-recsys PoC (whole stack on synthetic data)

- **Did**: built [`mini-recsys`](./04-experiments/mini-recsys/), a from-scratch toy of a modern housing discovery stack (multi-res geo-embeddings, a shared house encoder with zero-init gated photos, an attention user tower, InfoNCE with city-grouped batches, a multi-target search head and a demand-balancing policy) on a simulated 3-city marketplace. Ran 5 variants + 3 baselines × 3 seeds. Write-up: [E7.0](./04-experiments/E7.0-mini-recsys-poc.md).
- **Learned**: the search head beats a gap-feature GBDT in-search (NDCG@5 offer 0.575 vs 0.539), while the plain dot product loses (0.432). Photos help in-search (−0.027 without them). γ=0.25 cuts hot-house concentration 30% for −2.9% NDCG. **Surprise**: lat/lng, a mean-of-history user and random batches all matched or beat the "better" components in retrieval. Also, the first eval protocol was 62% cold-start and made popularity win, so the eval design mattered more than the model.
- **Open questions**: are H1–H3 wrong, or just under-powered at about 6 houses per fine cell and a single drift event? Is Information Abundance ≈ 5/32 a sign of collapse, or the true rank of the simulator?
- **Next**: E7.0b, the same stack on a 10× denser world with repeated drift, then an interference-aware capacity simulation for the policy. After that, back to E0.1.

## 2026-11-23: Roadmap and study guide created

- **Did**: set up the folder (mirrors `virtual-cell-research`). Wrote the [proposal](./00-plan/research-proposal.md), [roadmap](./00-plan/roadmap.md) (Phases 0–12), [study guide](./00-plan/study-guide.md), three foundations primers and the [dataset catalogue](./03-data/datasets.md).
- **Learned**: the curriculum is driven by the problems of a housing marketplace: location dominates, inventory is unique and perishable, labels are rare and delayed, and A/B arms compete for the same items. Each phase exists to answer one of these.
- **Open questions**: which public dataset is the closest stand-in for housing search logs (Expedia hotels vs Airbnb listings + reviews)?
- **Next**: Phase 0: build the baseline evaluator ([E0.1](./00-plan/roadmap.md#experiments--hypotheses)) and read Dacrema et al. 2019 and Krichene & Rendle 2020.

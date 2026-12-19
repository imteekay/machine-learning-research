# ML Test Score: a 28-test rubric for ML production readiness

> Breck, Cai, Nielsen, Salib, Sculley (Google). *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction*. IEEE International Conference on Big Data (2017). [PDF](../papers/ml-test-score-rubric.pdf) · Source: https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/ · DOI/arXiv: none verified (venue and year taken from the source page and the PDF's copyright line "2017 IEEE"; DOI not checked) · Code: none (authors "plan to release" a unit-test framework) · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems)
- **Funnel stage**: evaluation / serving (production readiness)
- **Status**: read (full 6-page PDF text; Fig. 4 bar chart values not extractable)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: 28 assertion-style tests across Data (7), Model (7), Infrastructure (7), Monitoring (7), with a scoring scheme. (paper)
- **Why it matters for recsys/search**: It is the most concrete checklist for the silent failures Phase 10 cares about: training/serving skew, model staleness, offline-online metric mismatch.
- **Main claim**: Teams under-test ML systems; in a survey of 36 Google teams none of the tests was implemented by more than 80% of teams, and training/serving skew (Monitor 3) was among the least implemented yet responsible for production issues across many teams. (paper, Sec. I, VII)

## 2. Problem it solves

(paper) Technical debt in ML is hard to quantify (see [Hidden Technical Debt](hidden-technical-debt.md)); the paper gives actionable tests so teams can score and prioritize paydown. Focus: supervised systems trained continuously and doing low-latency server inference (e.g., ad click prediction, Sibyl).

## 3. Method

(paper) Each test is an assertion to be true, with a "how". Highlights relevant to recsys:
- Data: schema of feature expectations (Data 1), every feature beneficial (Data 2), feature cost (Data 3), privacy controls incl. deletion propagating to models (Data 5), feature code tested (Data 7).
- Model: offline proxy metrics correlate with online impact, measured with small A/B tests using an intentionally degraded model (Model 2); impact of staleness known, via A/B of older models to get an age-vs-quality curve (Model 4); simpler baseline not better (Model 5); quality sufficient on data slices (Model 6).
- Infra: reproducible training (Infra 1), pipeline integration tested (Infra 3), quality validated before serving, with tighter thresholds vs the previous model and looser against validation (Infra 4), canary (Infra 6; example: op-version mismatch between model and server, Fig. 2), rollback (Infra 7).
- Monitoring: dependency change notifications (1), input invariants vs schema (2), training and serving features compute the same values (3: log a sample of serving traffic with example identifiers and compare feature values; monitor number of skewed features and examples per feature; alternatively compare distribution statistics), model age at each pipeline stage (4), numerical stability (5), compute regressions (6), prediction quality via prediction bias per slice, near-real-time labels, or human raters (7).
- **Scoring (Sec. VI)**: 0.5 point per test run manually with documented results, 1 point if automated and repeated; sum per section; final score is the minimum of the four section sums. Table V: 0 research project, (0,1] serious holes, (1,2] first-pass productionization, (2,3] reasonably tested, (3,5] strong automation, >5 exceptional. (paper)

## 4. Data

Not applicable (no dataset). Evidence is structured interviews with 36 Google teams (Sec. VII); team identities and per-test numbers appear only in Fig. 4 (not extractable here, not verified). No dataset to add.

## 5. Evaluation and results

Not a benchmark paper. Author-reported qualitative findings (paper, Sec. VII): none of the 28 tests passed by more than 80% of teams; most tests had a nonzero score for at least half the teams; integration testing (Infra 3) low adoption because training is often ad hoc scripts; canarying common because release frameworks make it easy, though it catches problems late; hypothetical TFX-based system scored "reasonably tested" (hypothetical, no real TFX systems measured). Scoring calibration was against internal systems only; no independent validation that higher scores predict fewer incidents. (my take)

## 6. Critical analysis

- Limitations (paper): minimum-of-sections scoring reduces visible credit for individual effort; image/audio teams found many Data tests inapplicable; expensive-label domains struggle with Model 4 and Infra 4; heuristic-labeler testing not covered.
- Weaknesses I see (my take): equal weights for all tests; sample is 36 teams within one company; no outcome validation; designed for fast-label (click) ads settings, so Monitor 7 and Model 4 are harder for delayed-label domains; assertions of "thresholds must be carefully tuned" without guidance.
- What would change my mind: evidence that rubric score correlates with incident rate or time-to-detect.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: gives the evaluation-side checklist for Phase 10 and a vocabulary for the skew experiments.
- Transfer to a housing marketplace (location, perishable inventory, interference): (my take) Model 4 (staleness curve) is the natural experiment for inventory that expires in days; Monitor 3 (skew) is high risk because location features (geohash, neighborhood aggregates, distance to POIs) often have an offline backfill path and a different online path; Model 6 (slices) should include city, price band and new-vs-old listings, since a global metric can hide a market-level failure. Delayed labels: Monitor 7 needs proxy labels (saves, contact attempts) plus prediction-bias on slices. Interference: Model 2's degraded-model A/B approach is confounded when users compete for the same unique unit.
- Hypotheses worth testing:
  - H1: Serving a model trained N days earlier degrades NDCG on newly listed items faster than on old items (null: same slope). Why: sets retrain cadence per cohort and tests Model 4 for perishable inventory.
  - H2: Injecting a controlled feature-computation discrepancy (e.g., different time window in the online path) into a toy two-path pipeline degrades ranking more for cold items than head items; a Monitor-3-style sampled comparison detects it before online metrics move. Why: shows whether skew checks earn their cost. (E7.0-style synthetic stack could host this; no POC proposed beyond this.)

## 8. Related work

[Hidden Technical Debt](hidden-technical-debt.md); Zinkevich, *Rules of Machine Learning* (cited: Rule 8 staleness, Rule 22 feature cost); TFX (Baylor et al., KDD 2017; ACM page not accessible in this session, not read); [Monolith](monolith.md) (serving freshness trade-offs).

## Resources

- Local PDF: ../papers/ml-test-score-rubric.pdf

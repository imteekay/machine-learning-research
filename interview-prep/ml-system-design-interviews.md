# How to Approach ML System Design Interviews

> Goal: a method that works for **any** ML problem, not a library of solved problems. Specific problems (risk scoring, ranking, forecasting, LLM apps…) appear only as _e.g._ illustrations of a principle. If you catch yourself memorizing "the design for X", go back to the questions in this document and re-derive it.

Format used throughout: **principle → why it matters → question to ask in any problem → examples from different domains**.

## Table of Contents

1. [What the interview really tests](#1-what-the-interview-really-tests)
2. [The universal skeleton](#2-the-universal-skeleton)
3. [Understanding any problem](#3-understanding-any-problem)
4. [Data thinking: recurring failure classes](#4-data-thinking-recurring-failure-classes)
5. [Choosing a model: a trade-off method](#5-choosing-a-model-a-trade-off-method)
6. [Metrics and evaluation](#6-metrics-and-evaluation)
7. [Systems and architecture thinking](#7-systems-and-architecture-thinking)
8. [Monitoring and failure diagnosis](#8-monitoring-and-failure-diagnosis)
9. [Surviving curveballs](#9-surviving-curveballs)
10. [How to talk](#10-how-to-talk)
11. [Applying the framework to an unseen problem](#11-applying-the-framework-to-an-unseen-problem)
12. [Prep plan: toolbelt and experiments](#12-prep-plan-toolbelt-and-experiments)
13. [Self-check and red flags](#13-self-check-and-red-flags)
14. [References](#14-references)

---

## 1. What the interview really tests

- **Judgment, not the model.** Interviewers rarely care that you name the "right" algorithm; they watch _how_ you reason, adapt and communicate. There is no single correct answer.
- **Ownership.** Do you ask for what you need, make decisions with incomplete information, and state the cost of each choice?
- **Depth on demand.** You must be able to explain any component you name at two levels: simple (explain to a newcomer) and technical (mechanism, failure modes). Name-dropping without mechanism is the most common failure.
- **Two common shapes, one skeleton:**
  - _Codeless modeling case_ (~45-60 min, often with a shared canvas): end-to-end MVP, data pitfalls, metrics, rollout. Depth on data and evaluation.
  - _Large-scale system design_ (~45 min, whiteboard): multi-stage architecture, latency, capacity, failure modes. Depth on systems.
  - Same stages, different emphasis. Read which one you are in during the first 5 minutes and adjust depth.
- **Rule of thumb:** ~30% of the answer is modeling; ~70% is framing, data, systems, measurement and trade-off justification.

**Why this matters:** if you optimize for "the cleverest model", you spend the time budget on the part that carries the least signal.

## 2. The universal skeleton

```mermaid
flowchart LR
    A["1. Clarify & frame"] --> B["2. Define success"]
    B --> C["3. Data & labels"]
    C --> D["4. Baseline / MVP"]
    D --> E["5. Scale-up & architecture"]
    E --> F["6. Evaluate, launch, monitor"]
    F --> G["7. Extend & trade-offs"]
    F -. "feedback: what we learn changes the framing" .-> A
```

| Stage                 | Time (of 45 min) | Say out loud                                                                                                       | Classic mistake                                                    |
| --------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| 1. Clarify & frame    | 0-5              | The decision the system drives, scope, constraints, one-sentence framing                                           | Choosing a model before knowing the scale, the decision or the cost of errors |
| 2. Define success     | 5-10             | North-star business metric, offline proxy, 2-3 guardrails; where offline and online may diverge                    | Optimizing a convenient metric (accuracy/CTR) disconnected from the goal |
| 3. Data & labels      | 10-20            | What is the label, when is it known, what exists at decision time, biases in how data was collected, split design  | Assuming the training sample represents deployment                 |
| 4. Baseline / MVP     | 20-28            | Simplest defensible model, loss, why it fits, what a challenger would be                                           | Over-engineering the MVP as a proxy for seniority                  |
| 5. Scale & serving    | 28-36            | Data flow, batch vs online, latency/cost budget, cold start, fallbacks                                             | Drawing boxes with no numbers forcing the choices                  |
| 6. Evaluate & monitor | 36-43            | Offline gate → shadow → canary → experiment; drift, segments, rollback                                             | "We'll A/B test for two weeks" when labels arrive in months        |
| 7. Extend             | 43-45            | Next 2-3 improvements, ranked by value/cost; known risks                                                           | Ending without naming what you would not trust yet                 |

**Use the skeleton as a map, not a script.** Spend more time where the interviewer pulls you; cover every stage at least briefly so the whole system is visible.

**Why a fixed skeleton:** under pressure, structure frees working memory for content, and it lets the interviewer follow (and help) you.

## 3. Understanding any problem

> "Focus on the problem space before the solution space. Understanding what people want is important; understanding what they _need_ is critical."

### 3.1 The question bank (ask before designing)

| Group           | Questions to ask                                                                                                                                    | Why it changes the design                                      |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| **Decision**    | What action does the prediction drive? Who/what consumes it? Is it a score, a rank, a yes/no, a generated artifact? What happens if we do nothing?  | Determines task type, metric and whether calibration matters   |
| **Target**      | What exactly is `y`? When is it observed? Is it a proxy for what we really want? How noisy / delayed / sparse is it?                                | Drives label design, split, experiment length                  |
| **Data**        | What exists _at decision time_? What history, volume, freshness? Who generated it (a human, a previous model, a rule)?                              | Leakage, selection bias, feedback loops                        |
| **Constraints** | Scale (users, items, QPS), latency SLA, cost budget, explainability / regulation, privacy, on-device vs server                                      | Decides model class and architecture                           |
| **Costs**       | Cost of a false positive vs false negative? Of a wrong rank at the top? Of a slow answer? Is a mistake reversible?                                  | Thresholds, metrics, conservatism, human-in-the-loop           |
| **Feedback**    | Does our output change the data we will see next (who is approved, what is shown)? Is the environment non-stationary?                               | Bias, exploration, monitoring, retraining cadence              |
| **Stakeholders**| Who else is affected (the other side of a marketplace, regulators, ops teams)? What do they need from the system?                                    | Guardrails, fairness, multi-objective trade-offs               |

Technique: **interrogate every word** of the prompt. "Fraudsters attack legit users" → who, how, how do we know, what report showed it, what does it cost? Each answer removes a branch of the design space.

### 3.2 Map the problem to a task type

Most problems reduce to a few families; naming the family gives you defaults for loss, metric, split and serving.

| Task type                    | Typical loss / objective                       | Typical offline metrics                          | Split that mirrors deployment        | Serving shape                              |
| ---------------------------- | ---------------------------------------------- | ------------------------------------------------ | ------------------------------------ | ------------------------------------------ |
| Binary / multiclass decision | Log-loss, weighted loss                        | PR-AUC, KS, calibration (ECE/Brier), cost-based  | Out-of-time (+ group if entities repeat) | Often online, one score per request        |
| Ranking / recommendation     | Pairwise / listwise surrogates                 | NDCG@K, Recall@K, MRR, per-segment               | Time-based on logged sessions        | Multi-stage: retrieve → score → re-rank    |
| Retrieval / similarity       | Contrastive                                    | Recall@K, hit rate                               | Time-based, held-out entities        | ANN index + freshness path                 |
| Regression / forecasting     | MSE / MAE / quantile                           | MAE/MAPE, coverage of intervals, per-horizon     | Rolling-origin backtest              | Batch, scheduled                           |
| Anomaly / rare event         | Reconstruction, one-class, supervised if labels | Precision@alert-budget, recall at fixed FPR     | Time-based                           | Streaming or batch + alert routing         |
| Generation (LLM)             | Supervised fine-tune, preference, or prompt+retrieval | Task-specific evals, human/LLM-judge, groundedness | Held-out prompts, time-based docs | Latency/cost per token, caching, guardrails |
| Sequential decision          | Bandit / RL objective                          | Off-policy estimates, regret                     | Logged policy replay                 | Online exploration with safety constraints |

### 3.3 The one-sentence framing

> "This is a **[task type]** that optimizes **[north-star]** to drive **[decision]**, subject to **[latency / cost / fairness / regulatory constraints]**, with **[key data risk]**."

_e.g._ risk scoring: "calibrated classification feeding an approve/decline decision, labels mature after 6 months." _e.g._ ranking: "multi-stage ranking optimizing successful sessions, labels logged by the previous ranker." _e.g._ forecasting: "multi-horizon forecast feeding inventory purchases, asymmetric cost of stock-outs."

### 3.4 Use the interviewer as a product partner

- When you ask a business question, they may answer as the PM. Use that answer; do not re-ask or defer again ("we'd ask the business").
- If they give a hint, take it visibly. How you use a hint is itself signal.

## 4. Data thinking: recurring failure classes

Most ML system failures are data failures. Learn these as **classes**; each appears in every domain.

| Failure class                        | Symptom                                          | Check you can run on any problem                                                        | Mitigation family                                                                 |
| ------------------------------------ | ------------------------------------------------ | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| **Label is a proxy**                 | Model optimizes the wrong thing                  | "If this label went up, would the business goal go up?"                                 | Signal hierarchy (cheap/dense → rare/true), multi-objective labels, validate proxy→goal |
| **Label delay / censoring**          | Recent rows look "good" because outcomes unseen  | Plot label rate by cohort age                                                           | Maturity window, exclude immature, survival / partial-label methods, early proxies |
| **Attribution window**               | Outcomes happen long after the event             | "How long after the action can the outcome occur?"                                      | Bounded window; filter by later events                                            |
| **Leakage / point-in-time**          | Offline metric is too good                       | For each feature: "is this known at decision time?"; as-of joins                        | Time-travel joins, feature availability audit, split by time                      |
| **Selection bias**                   | Labels exist only where a past policy acted      | "Who never got a label and why?"                                                        | Reject inference / proxy labels, reweighting, exploration slice, randomization    |
| **Logging-policy / feedback loop**   | Model learns the old system's choices            | "Were non-events chosen by the previous model?" (e.g. un-shown ≠ disliked)             | Propensity (IPS) weighting, randomized traffic, de-biased holdout, position models |
| **Train-serving skew**               | Great offline, bad online                        | Compare feature distributions and null rates offline vs online                          | One feature definition, feature store, logging served features, parity tests      |
| **Granularity mismatch**             | Duplicated or leaked rows after joins            | "What is one row? What is the unit of prediction and of the label?"                     | Entity-level assembly layer, aggregate before joining, label at the right level   |
| **Imbalance**                        | Accuracy high, model useless                     | Positive rate; PR curve                                                                 | Class/loss weights, right metric, sampling with calibration correction; never resample eval |
| **Split doesn't mirror deployment**  | Metric collapses in production                   | "Will production data look like the test fold?"                                         | Out-of-time, group/entity split, rolling-origin; random k-fold only for i.i.d.    |
| **High-cardinality / entity / geo**  | Overfitting, unseen levels at serve time         | Count levels, rare-level share, new-level rate over time                                | Frequency/target encoding fit inside folds, grouping, hierarchy/shrinkage, embeddings, fallback for unseen |
| **Too many features**                | Overfit, latency, fragile pipelines              | Feature availability, cost, stability over time                                         | Filter + model-based selection, stability and cost as criteria, segment-level checks |
| **Cold start**                       | New entities never get ranked/scored             | Share of traffic with no history                                                        | Content/prior features, popularity or exploration prior, minimum exposure         |

**Heuristic:** for every dataset ask four things: _Who generated this? When was each field known? What did we not observe? Does our output change tomorrow's data?_

**Examples across domains**

- _Risk scoring:_ labels only for previously approved applicants (selection bias) + 6-month outcome window (label maturity).
- _Search ranking:_ clicks are shaped by position and by the previous ranker (logging policy); later conversions need an attribution window.
- _Demand forecasting:_ stock-outs censor demand (observed sales ≠ demand); promotions leak future info if joined naively.
- _LLM app:_ eval prompts contaminated by training data; retrieval corpus changes over time (temporal leakage).

## 5. Choosing a model: a trade-off method

Do not recite model names. Run this procedure aloud:

1. **State the axes that matter here:** data volume, interpretability/regulation, latency, calibration need, label type, maintenance cost, team velocity.
2. **Pick the simplest thing that could work** as the MVP, and say why it is a good _baseline_ (it also validates the pipeline and gives a fallback).
3. **Name a justified challenger** and the trigger to adopt it ("if lift > X on slice Y and latency fits").
4. **Explain the mechanism** in 2-3 sentences: input → score → loss → gradient/update → output. If you cannot, pick something you can.
5. **State what it costs** and when you would revisit.

> Template: "I choose **X** over **Y** because **[binding constraint]**. It costs **[Z]**. I'd revisit if **[trigger]**."

### 5.1 Recurring trade-offs (apply to any model family)

| Trade-off                           | Lean toward the left when…                                  | Lean toward the right when…                                        |
| ----------------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------ |
| Interpretable ↔ raw performance     | Regulation, need to explain a decision, small data          | Lift is large and a post-hoc explanation suffices                  |
| Simple baseline ↔ complex model     | Unknown value, no pipeline yet, need a fallback             | Baseline measured, headroom proven, serving budget available       |
| Single model ↔ multi-stage          | Small candidate set, cheap scoring                          | `candidates × cost per candidate > latency/cost budget`            |
| Batch ↔ online inference            | Predictions change slowly, tolerance for staleness          | Context-dependent, fresh signals decide quality                    |
| Pointwise ↔ pairwise/listwise loss  | Calibrated probabilities are the product                    | Only the ordering matters (ranking quality)                        |
| One global model ↔ segmented models | Segments share structure, little data per segment           | Segments differ materially and each has enough data                |
| Build ↔ buy (external score/API)    | Need speed to MVP, non-core signal                          | Core differentiator, cost or data-control concerns                 |
| Freshness ↔ stability               | Environment drifts fast (hours)                             | Retraining adds noise or risk; drift is slow                       |

### 5.2 Loss ↔ metric ↔ goal alignment

- The training loss is a _surrogate_. Ask: "can I improve the loss while the metric I care about gets worse?" (_e.g._ classification loss vs list-level ranking quality; MSE vs asymmetric business cost.)
- Do not reuse a loss because it worked last time. A loss must suit the objective and be optimizable.
- Consider consistency metrics when tiny input changes should not flip outputs for the product.

### 5.3 Keep the MVP honest

- Baselines reduce maximum risk at minimum cost: constant/majority/heuristic baselines, then a simple model, then complexity. Each step must earn its place with a measured gain.
- Deep learning on small tabular data, two-tower from day one, or a custom transformer for a 10k-row problem signals over-engineering.

## 6. Metrics and evaluation

### 6.1 Metric hierarchy

```mermaid
flowchart TD
    N["North-star business metric (slow, true)"] --> P["Online proxy metrics (faster)"]
    P --> O["Offline evaluation metrics (before launch)"]
    O --> L["Training loss (optimizable surrogate)"]
    G["Guardrails: latency, fairness/segments, supply-side health, cost"] -.-> N
```

- Build the hierarchy first; choose proxies that are fast, sensitive, and _validated_ against the north star.
- Name where proxies lie (_e.g._ CTR → clickbait; approval rate → bad risk; watch-time → regret).

### 6.2 Questions that pick the metric

| Question                                          | If yes →                                                                          |
| ------------------------------------------------- | --------------------------------------------------------------------------------- |
| Does a downstream decision use the _probability_? | Calibration matters (reliability curve, Brier/ECE), plus threshold from costs     |
| Is only the _order_ used?                         | Ranking metrics; calibration is optional (unless blending several objectives)     |
| Are classes rare / costs asymmetric?              | PR-AUC, recall at fixed precision/alert budget, expected cost, not accuracy       |
| Do averages hide segments?                        | Slice by segment (geo, cohort, new vs old, device); monitor per segment           |
| Are labels delayed?                               | Early proxies for iteration; final metric only on matured cohorts                 |

### 6.3 Offline ↔ online gap

Offline wins can vanish online because of: train-serving skew, logging-policy bias, position/exposure bias, population shift, proxy mismatch, latency/timeouts, interference between users. When asked "offline improved, online dropped", walk this list in order and say how you would detect each.

### 6.4 Experiment design principles (apply to any A/B)

- **Randomization unit:** the unit whose experience must stay consistent (user/applicant), not the impression, unless that is truly independent.
- **Primary metric + guardrails, pre-registered.** One primary; the rest are guardrails or exploratory.
- **Many metrics → false positives.** Control the family-wise error or FDR (Bonferroni / Benjamini-Hochberg); do not average metrics into one score.
- **Power, MDE, duration:** compute sample size from the effect you care about; duration must exceed label delay or use a validated early proxy.
- **Interference:** if units share a finite resource (inventory, drivers, auction budget) or influence each other (social graph), user-level randomization is biased → cluster, geo, or switchback designs.
- **Integrity checks:** sample-ratio mismatch (SRM), A/A tests, novelty vs primacy effects, no peeking without sequential methods.
- **Changed population:** a new model changes _who_ gets treated/approved, so raw outcome rates are not comparable without care (compare on policy-level outcomes).
- **Heterogeneous effects:** read results by segment; decide how to resolve "primary up, guardrail down" before looking at the data.
- **Reporting:** point estimate + confidence interval; give pessimistic / expected / optimistic readings.

### 6.4.1 Offline → online ladder

`offline gate → counterfactual / backtest replay → shadow traffic → canary (1-5%) → randomized experiment → long-term holdback`

## 7. Systems and architecture thinking

### 7.1 Draw the loop, not just the model

```mermaid
flowchart LR
    S["Data sources"] --> E["ETL + validation"]
    E --> F["Feature store<br/>(batch / nearline / online)"]
    F --> T["Training + eval + registry"]
    T --> M["Model artifact"]
    M --> V["Serving<br/>(batch or online)"]
    F --> V
    V --> D["Decision / product"]
    D --> L["Logging: inputs, scores, decisions, outcomes"]
    L --> E
    L --> Mo["Monitoring: data, model, business"]
```

Always show the **feedback arrow**: what you log today becomes tomorrow's training data. Log served features and the decision policy, or you cannot debias or debug later.

### 7.2 Decisions to make explicit

| Decision               | Options                                                | How to choose                                                                  |
| ---------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------ |
| Inference mode         | Batch / nearline / online                              | Required freshness vs cost; how fast does the signal decay?                    |
| Feature computation    | Precomputed / on-request / hybrid                      | Latency budget, availability at request time, skew risk                        |
| Stage count            | 1 stage vs funnel                                      | `N × cost_per_item` vs budget; recall at early stage, precision at late        |
| Retraining cadence     | Static / scheduled / continuous                        | Drift half-life, label delay, cost of retrain, risk of instability             |
| Fallbacks              | Cached results, simpler model, rules, global prior     | Never return nothing; define degradation tiers up front                        |
| Reproducibility        | Data/versioned code/model registry                     | You must be able to recreate what was scored and why                           |

### 7.3 Back-of-the-envelope (90 seconds, forces the design)

- **QPS:** `DAU × requests/user/day ÷ 86,400 × peak factor (2-5×)`.
- **Memory:** `#entities × dim × bytes` (embeddings, indexes, caches). 1B × 128 × 4 B ≈ 512 GB, which immediately rules out a single node.
- **Latency budget:** split the SLA across stages (_e.g._ retrieve 15 + pre-rank 15 + rank 45 + re-rank 10 < 100 ms) and check each stage fits; tail latency of fan-out is `1 - (1 - p)^N`.
- **Storage / bandwidth:** `rows/day × bytes × retention`; features per request × payload size.
- **Cost:** GPU/CPU hours for training and serving vs the value of the lift.

Say the numbers aloud; they justify the architecture. Skip heavy infrastructure if the numbers do not demand it (a 10k-item catalog needs no ANN index).

### 7.4 Resilience patterns

- **Graceful degradation ladder:** full path → skip heavy stage → cached last-known result → global/prior fallback. Never empty.
- **Soft vs hard TTL** on features: serve stale-with-flag, then fall back when staleness becomes harmful.
- **Cold start:** content/prior features, popularity or exploration prior, minimum exposure for new items; do not treat "no history" as "negative".
- **Rollback path:** keep the previous model/index/version compatible and callable.

## 8. Monitoring and failure diagnosis

### 8.1 What to monitor (layers)

| Layer             | Signals                                                                              |
| ----------------- | ------------------------------------------------------------------------------------ |
| Service           | Latency percentiles, errors, timeouts, throughput                                    |
| Data              | Null/default-value rate, schema changes, freshness, feature drift (PSI/KL)           |
| Model             | Score distribution drift, calibration per segment, prediction vs outcome when labels arrive |
| Business          | North-star and guardrails by segment; supply/other-side health                       |
| Feedback loops    | Concentration/coverage metrics, entropy of exposure, policy-induced distribution shift |

### 8.2 Drift types → action

| Drift                         | Meaning                                  | Typical response                                   |
| ----------------------------- | ---------------------------------------- | -------------------------------------------------- |
| Covariate (input) drift       | Inputs changed, relationship may hold    | Check data pipeline first; maybe recalibrate       |
| Concept drift                 | `P(y\|x)` changed                        | Retrain / re-fit; revisit features                 |
| Label drift / prior shift     | Base rate moved                          | Recalibrate threshold/prior                        |
| Mix shift                     | Population composition changed           | Segment-level analysis; separate mix from quality  |
| Label delay                   | True performance unknown yet             | Early-risk proxies, cohort-matured evaluation      |

Distinguish **data drift** from **true quality degradation**; one does not imply the other. Have a **drift → action playbook** (recalibrate vs retrain vs rollback) decided _before_ the alert fires.

### 8.3 Diagnostic flow for "metric dropped"

```mermaid
flowchart TD
    A["Alert: online metric drop"] --> B["0. Blast radius: global vs segment, region, platform"]
    B --> C{"1. Experiment / logging integrity? (SRM, logging drop)"}
    C -->|"broken"| C1["Fix bucketing/logging; do not trust the delta"]
    C -->|"clean"| D{"2. Latency / timeouts?"}
    D -->|"yes"| D1["Degrade gracefully, fix tail latency"]
    D -->|"no"| E{"3. Calibration vs ranking quality?"}
    E -->|"calibration only"| E1["Check downsampling correction, delayed labels, staleness"]
    E -->|"both"| F{"4. Feature parity / version alignment?"}
    F -->|"skew or version mismatch"| F1["Fix skew, roll back"]
    F -->|"clean"| G["Audit feedback loops, biases, real-world shift"]
```

### 8.4 Generic failure-mode table

| Failure mode                       | Symptom                                          | Root cause family                              | Detection                                  | Fix family                                    |
| ---------------------------------- | ------------------------------------------------ | ---------------------------------------------- | ------------------------------------------ | --------------------------------------------- |
| Train-serving skew                 | Offline great, online bad                        | Different feature logic/nulls/time handling    | Offline vs online feature diff             | Single definition, parity tests               |
| Version desync                     | Sudden quality drop after deploy                 | Model/index/feature versions mismatched        | Version stamps, canary                     | Atomic swaps, compatibility checks            |
| Feedback loop (rich-get-richer)    | Short-term metric up, coverage/long-term down    | Model shapes the data it later trains on       | Concentration/coverage trends              | Exploration, caps, de-biased holdout          |
| Delayed-label under-prediction     | Systematic under-estimation of positives         | Immature labels treated as negatives           | Cohort calibration by age                  | Maturity windows, delay-aware models          |
| Cold-start starvation              | New entities get nothing                         | Reliance on ID/history features                | Time-to-first-exposure for new entities    | Priors, exploration, content features         |
| Calibration blow-up                | Probabilities off by constant factor             | Sampling/downsampling not corrected            | E/O ratio                                  | Prior-shift correction / recalibration        |
| Tail-latency storms                | P50 fine, P99 explodes                           | Fan-out, retries, slow shards                  | Percentile dashboards                      | Hedging, timeouts, degradation ladder         |
| Experiment contamination           | Lift vanishes at full rollout                    | Interference / SRM                             | SRM test, A/A                              | Cluster/switchback designs                    |
| Silent data break                  | Slow metric decay                                | Upstream ETL change, default-value creep       | Default-value coverage rate, PSI           | Data contracts, alerts, TTLs                  |
| Instability from online updates    | Sudden quality collapse                          | Non-stationary bursts, outliers                | Rolling online metrics                     | Clipping, lower LR, anchoring, rollback       |

## 9. Surviving curveballs

Interviewers will flip a constraint mid-design to test adaptability. Do not memorize scenarios; run the loop:

1. **Name the switch:** "We moved from [old constraint] to [new constraint]."
2. **Identify the broken invariant:** "My design assumed [X]; that no longer holds."
3. **Swap the component:** the minimal architectural change that restores the invariant.
4. **Restate the trade-off:** quality, latency, cost, complexity; how I'd verify.

### 9.1 Organized by the assumption that breaks

| Assumption that breaks            | What fails                                 | Families of response                                                                    |
| --------------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------- |
| **Scale ×100**                    | Memory, single-node indexes, full scans    | Sharding, compression/quantization, approximate search, hashing, add a cheaper early stage |
| **Latency ÷5**                    | Serial heavy stages, network hops          | Precompute/cache, collapse stages, distill to smaller model, async updates               |
| **Little or no history (cold start / new market / anonymous users)** | ID-based and long-history features | Content/context features, priors, transfer from mature domains, exploration, session-only signals |
| **Labels unavailable or delayed** | Supervised training and quick iteration    | Proxy labels, weak supervision, early indicators, survival models, exploration to collect labels |
| **Privacy / on-device**           | Centralized features and serving           | Coarse server stage + private local stage, federated/DP techniques, data minimization    |
| **Entity structure changes** (_e.g._ one user → several co-applicants; one item → bundle) | Row granularity, label attachment | Redefine the unit, assemble at entity level, aggregate with domain logic (liability, substitution) |
| **Shared / finite resource** (inventory, capacity, attention) | Independence assumption; naive A/B | Add a balance/demand term to the objective, cluster/switchback tests, exposure floors, recovery mechanisms |
| **Regulation / explainability**   | Black-box scores                           | Interpretable model or surrogate, reason codes, monotonic constraints, audit trails      |
| **Objective shifts** (more revenue, no loss in retention) | Single-metric optimization | Constrained optimization, multi-objective blending with guardrails, calibrated components |
| **Freshness requirement tightens**| Daily retrain, batch features              | Streaming features, incremental updates, hot-delta indexes, freshness vs stability anchoring |

Example of a **blended objective** (generic): `score = relevance − λ · pressure_term`, where λ is chosen from a Pareto frontier of the primary metric vs the side-effect metric, the penalty decays (so nothing is demoted permanently), and a recovery rule restores exposure when the signal fades.

## 10. How to talk

| Habit                         | What it looks like                                                                                          | Why it matters                                          |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| **Signpost**                  | "I'll cover framing, data, model, evaluation, then serving. Tell me if you want a different order."        | Lets the interviewer steer; shows structure             |
| **State assumptions**         | "I'll assume labels mature in 6 months; correct me if not."                                                 | Avoids silent wrong turns                               |
| **Ask, then commit**          | Ask 3-5 sharp questions; then decide. Never end on "it depends" without choosing.                           | Shows ownership                                         |
| **Trade-off sentence**        | "X over Y because [constraint]; costs [Z]; revisit if [trigger]."                                           | Makes reasoning auditable                               |
| **Think aloud**               | Narrate what you are considering and rejecting, briefly                                                     | Interviewers grade the reasoning, not just the output   |
| **Two explanation levels**    | One-sentence intuition first, mechanism second                                                              | Demonstrates real understanding                         |
| **Quantify**                  | Use back-of-envelope numbers for scale, latency, cost, sample size                                          | Turns opinions into forced choices                      |
| **Engage with pushback**      | "Good point; that changes X. I'd adjust by…" Treat hints and objections as collaboration, not attack        | Signals how you work on a team                          |
| **Go deep on cue**            | Give the top-level answer, then drill where the interviewer pulls                                           | Respects time; avoids rabbit holes on optional depth    |
| **Leave a written artifact**  | Diagram, bullets, assumptions, decisions on the canvas/board                                                | Reviewers read it later; also anchors your own memory   |
| **Manage the clock**          | Check time at stage boundaries; cut optional detail to finish the loop                                      | A complete shallow design beats a deep half-design      |
| **Name your risks**           | "What I'd least trust: …; how I'd test it: …"                                                               | Honest uncertainty reads as seniority                   |

Anti-patterns: monologuing for 10 minutes without checking in, diving into layers at minute 3, defending a choice instead of reasoning about it, listing techniques with no link to the constraints, and saying "we'd A/B test it" with no unit, metric or duration.

## 11. Applying the framework to an unseen problem

### 11.1 Procedure (works for any prompt)

1. Restate the decision and write the one-sentence framing (§3.3).
2. Ask the question bank (§3.1); commit to assumptions.
3. Define the metric hierarchy and guardrails (§6.1).
4. Walk the data failure classes (§4): label, delay, leakage, bias, skew, granularity, imbalance, split.
5. Pick the MVP with the trade-off sentence (§5); name the challenger and its trigger.
6. Draw the loop with numbers (§7); add fallbacks and cold start.
7. Specify offline → online ladder, experiment design, monitoring (§6.4, §8).
8. Invite or expect a curveball; run the invariant loop (§9).

### 11.2 Same questions, different answers (illustrations, not templates)

| Question                         | A risk-scoring model (e.g.)                                    | A ranker for a marketplace (e.g.)                                   | A forecasting / LLM-assistant use case (e.g.)                          |
| -------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Decision                         | Approve / decline, set price                                   | Order items the user sees                                           | Plan inventory / answer a user question                                |
| Task type                        | Calibrated classification                                      | Ranking (maybe multi-stage)                                         | Multi-horizon forecast / retrieval + generation                        |
| Hardest data issue               | Selection bias, label maturity                                 | Logging-policy + position bias, attribution window                  | Censored demand / corpus freshness and eval contamination              |
| Split                            | Out-of-time, matured cohorts                                   | Time-based on logged sessions                                       | Rolling-origin backtest / time-split held-out prompts                  |
| MVP                              | Calibrated interpretable model + GBDT challenger               | Boosted trees with a ranking loss; retrieve → rank only if needed   | Seasonal baseline + GBDT / RAG on a small model before fine-tuning     |
| Key metrics                      | PR-AUC/KS, calibration, expected loss at target approval rate  | NDCG@K, Recall@K per segment, successful-session rate              | Quantile loss, coverage / groundedness, task success, cost per query   |
| Experiment trap                  | Outcomes arrive in months; approval mix changes                | Shared inventory interference; multiple metrics                     | Long horizon; judge-model bias; non-stationarity                       |
| Monitoring emphasis              | Score/feature drift, per-segment calibration, label lag        | Coverage, concentration, cold start, feature staleness              | Error by horizon, stock-outs / hallucination and retrieval quality     |
| Typical curveball                | Multiple applicants / new market                               | Cold-start items / scarce supply                                    | Tighter latency or cost / new language or region                       |

The point of the table: the **questions stay fixed; the answers change**. If a new problem fits none of the columns, the procedure still applies.

## 12. Prep plan: toolbelt and experiments

### 12.1 What to master and why

| Area                                   | What it is → why you must master it                                                                                              |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Statistics & experimentation           | Power, CIs, multiple testing, CUPED, SRM, interference → every launch decision rests on it                                        |
| Supervised tabular ML                  | Linear/logistic, trees, boosting mechanics, regularization → default MVP and baseline for most problems                            |
| Evaluation & calibration               | ROC/PR, ranking metrics, calibration, thresholds, cost → choosing the wrong metric invalidates the whole design                    |
| Ranking & retrieval                    | Pointwise/pairwise/listwise, two-tower, ANN, multi-stage funnels → the largest family of large-scale system design prompts        |
| Bias & causality                       | Selection bias, position bias, IPS, exploration, counterfactual eval → logged data is almost never unbiased                        |
| Time & data engineering                | Point-in-time joins, label maturity, feature stores, skew → the most common source of offline/online gaps                          |
| Serving & MLOps                        | Batch vs online, latency budgets, registries, monitoring, drift playbooks → proves you can ship, not just model                    |
| Capacity math                          | QPS, memory, bandwidth, cost → turns architecture choices from opinion into necessity                                              |
| Deep learning & sequence models        | Embeddings, transformers, multi-task, distillation → needed when problem structure or scale justifies it                           |
| LLM systems                            | RAG vs fine-tuning, evals, guardrails, cost/latency → increasingly common prompts; "finetuning is for form, RAG is for facts"      |
| Communication                          | Structure, trade-off sentences, pacing, artifact → the part of the interview you control the most                                 |

### 12.2 Four-week schedule (adapt to your calendar)

| Week | Focus                                          | Output                                                                                           |
| ---- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 1    | Framing + data failure classes (§3-§4)         | Apply the question bank and the failure table to 5 unfamiliar prompts; write one-sentence framings |
| 2    | Models, metrics, experiments (§5-§6)           | Explain 6 algorithms at two levels; design 3 A/B tests including one with interference           |
| 3    | Systems, monitoring, curveballs (§7-§9)        | Draw the loop for 3 domains with capacity math; run the invariant loop on 6 flips                |
| 4    | Mock interviews + gaps                         | 4 timed mocks, recorded; score with §13; patch the weakest section                               |

### 12.3 Experiments and hypotheses (test the principles, not the domains)

Order: untested domains first, real public data, larger sets when possible. Each experiment is falsifiable.

**Phase A: Data and splits**

- **E1. Split mirrors deployment.**
  - _Hypothesis:_ a random k-fold overstates performance versus an out-of-time split by more than the cross-validation noise on a temporal dataset.
  - _Why:_ validates the habit of designing the split from the deployment, which every case rewards.
  - _Domain:_ tabular risk or churn (public credit/loan data).
  - _Design:_ same model, random vs rolling out-of-time; compare PR-AUC and calibration.
  - _Success:_ the gap is reproducibly larger than the fold-to-fold std. _Progress signal:_ you can predict the gap's direction before running.
- **E2. Resampling vs calibration.**
  - _Hypothesis:_ SMOTE/undersampling degrades calibration (ECE) while class weights keep it, at similar PR-AUC.
  - _Design:_ imbalanced public dataset; three treatments; reliability curves + ECE; then recalibrate and re-measure.
- **E3. Train-serving skew injection.**
  - _Hypothesis:_ changing one feature's null default or timezone offline-vs-online drops the online metric by more than monitoring on aggregate AUC would catch, but a per-feature default-rate monitor catches it.
  - _Design:_ simulate a serving pipeline with a deliberate bug; compare detectors.

**Phase B: Ranking, bias, feedback (untested domain: do this first)**

- **E4. Objective ↔ metric alignment.**
  - _Hypothesis:_ pairwise/listwise boosted trees beat pointwise log-loss on NDCG@10 while AUC is similar.
  - _Design:_ public learning-to-rank dataset (e.g. MSLR-WEB10K or Yahoo LTR); compare objectives; report NDCG@K, AUC.
- **E5. Logging bias and IPS.**
  - _Hypothesis:_ training on clicks logged under a position-biased policy underperforms IPS-weighted training when evaluated on randomized exposure.
  - _Design:_ simulate position bias on a public recommendation dataset (e.g. MovieLens); compare naive vs propensity-weighted.
- **E6. Feedback loop.**
  - _Hypothesis:_ retraining a recommender on its own exposure reduces catalog coverage over N rounds; adding an exploration slice stops the decline.
  - _Design:_ closed-loop simulation; track coverage/Gini and engagement.

**Phase C: Experimentation and systems**

- **E7. Multiple comparisons.**
  - _Hypothesis:_ testing 10 metrics at α=0.05 in A/A simulations yields ≈40% false-positive experiments; Bonferroni/BH brings it to ≈5%.
  - _Design:_ simulate A/A tests; compare corrections and their power loss on a real effect.
- **E8. Interference.**
  - _Hypothesis:_ in a shared-inventory simulation, user-level A/B overstates lift versus cluster/switchback.
  - _Design:_ simulate two-sided competition for limited items; compare estimators to the global-rollout truth.
- **E9. Capacity drills.**
  - _Hypothesis:_ you can size QPS, memory and latency for a given prompt within 2× of a reference solution in <3 minutes.
  - _Design:_ 10 prompts, timed; compare to a worked answer; track error ratio.

**Phase D: Communication**

- **E10. Mock interviews.**
  - _Hypothesis:_ practicing the signpost + trade-off-sentence habit raises your self-scored rubric (§13) by ≥1 point per category after 4 mocks.
  - _Design:_ timed, recorded, scored against the checklist; review one weakness per mock.
  - _Progress signal:_ you finish all skeleton stages inside the time box and name risks unprompted.

## 13. Self-check and red flags

### 13.1 Score yourself (0-2 per row) after each mock

| Area            | Did I…                                                                                                  |
| --------------- | ------------------------------------------------------------------------------------------------------- |
| Framing         | State the decision, task type, constraints and the one-sentence framing before modeling?                |
| Data            | Check label definition/delay, leakage, selection and logging bias, granularity, split design?           |
| Mechanism       | Explain every named component's mechanism when probed (not just its name)?                              |
| Trade-offs      | Use the trade-off sentence and name what each choice costs and when I'd revisit?                        |
| Evaluation      | Separate offline/online, discrimination/calibration, primary/guardrails; handle delay and interference? |
| Systems         | Show data flow with numbers, cold start, fallbacks, rollout and rollback?                               |
| Monitoring      | Segment-level drift, label lag, drift → action?                                                         |
| Adaptation      | Handle a curveball with the invariant loop and take a hint gracefully?                                  |
| Communication   | Signpost, think aloud, leave an artifact, manage time?                                                  |

### 13.2 Cross-domain red flags

- Jumping to a model before the decision, constraints or label are clear.
- Accuracy/F1/CTR as the only metric; blind threshold of 0.5.
- Random split on temporal or grouped data; unmatured labels used as final.
- Reflexive resampling with no calibration thought; evaluating on resampled data.
- Treating logged data as an unbiased sample of the world.
- "Run a 2-week A/B" when labels take months, or when units share resources.
- Many metrics with no primary, no correction, no power estimate.
- Black-box answer ("I'd use <algorithm>") with no mechanism or reason.
- Over-engineering the MVP; or no baseline at all.
- No cold start, fallback, monitoring, rollback or retraining plan.
- Solving the stated target without questioning whether it serves the decision.
- Treating importance plots or attributions as causal proof.

## 14. References

- [ML-Interview-Prep: System Design](https://github.com/jyotipmahes/ML-Interview-Prep/tree/main/System_Design): deep recommender/search tracks; Part 6 has a 45-minute execution blueprint, constraint-shift playbook and failure-mode matrix.
- [Machine Learning System Design (notes)](../books/machine-learning-system-design/README.md): design doc, metrics, baselines, error analysis, experiment design.
- [System design framing exercises](./system-design/exercises.md): six-question problem framing drills and scenarios.
- [Interview prep: general ML questions](./README.md).

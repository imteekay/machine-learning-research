# ML Engineering Roadmap

A resource-driven path to learn **how ML systems are built, shipped and kept alive in production**. Unlike the research tracks in this repo, the unit of work here is a *resource note* (blog, docs, talk, book chapter, course module) plus a small *hands-on lab* per phase.

Format used throughout: **concept: what it is → why you must master it**. Tools appear only as _e.g._ examples of a principle; learn the principle, then pick the tool your stack uses.

## Table of Contents

- [How to use this roadmap](#how-to-use-this-roadmap)
- [North star](#north-star)
- [Phase 0: Lifecycle, tech debt and reproducibility](#phase-0-lifecycle-tech-debt-and-reproducibility)
- [Phase 1: Data and feature pipelines](#phase-1-data-and-feature-pipelines)
- [Phase 2: Dependency and environment management](#phase-2-dependency-and-environment-management)
- [Phase 3: Packaging and Docker](#phase-3-packaging-and-docker)
- [Phase 4: Serving and inference](#phase-4-serving-and-inference)
- [Phase 5: Performance and scale](#phase-5-performance-and-scale)
- [Phase 6: Tracking, registry and platforms](#phase-6-tracking-registry-and-platforms)
- [Phase 7: Orchestration and automation](#phase-7-orchestration-and-automation)
- [Phase 8: Monitoring and reliability](#phase-8-monitoring-and-reliability)
- [Phase 9: Compound AI and LLM serving](#phase-9-compound-ai-and-llm-serving)
- [Capstone](#capstone)
- [Mastery rubric](#mastery-rubric)

## How to use this roadmap

| Phase | Theme | Timeline (~8 h/week) | Core deliverable |
| --- | --- | --- | --- |
| 0 | Lifecycle, tech debt, reproducibility | week 1 | One-page lifecycle diagram of a system I know |
| 1 | Data and feature pipelines | weeks 2-3 | Deterministic feature pipeline with PIT correctness |
| 2 | Dependencies and environments | week 4 | Locked, rebuildable env with golden-set parity |
| 3 | Packaging and Docker | weeks 5-6 | Slim container with a versioned, signed model artifact |
| 4 | Serving and inference | weeks 7-9 | Sync API + batch path with latency numbers |
| 5 | Performance and scale | weeks 10-12 | Load-test report, cost per 1k predictions |
| 6 | Tracking, registry, platforms | weeks 13-14 | Reproduce any registered model from its run |
| 7 | Orchestration and automation | weeks 15-17 | Retrain → gate → promote → rollback pipeline |
| 8 | Monitoring and reliability | weeks 18-20 | Alerting and evaluation spec with thresholds |
| 9 | Compound AI and LLM serving | weeks 21-23 | Eval harness with cost/latency budgets |
| Cap | End-to-end system + write-up | weeks 24-26 | System doc + one published ablation |

Per phase: read the listed resources (create a note from [`resources/_template.md`](./resources/_template.md)), write or update the matching [topic note](./topics/), do the lab, pass the exit check, add an entry to [`log.md`](./log.md). Course crosswalk: [`courses.md`](./courses.md).

## North star

```
 data ─► features ─► train ─► package ─► serve ─► monitor ─┐
   ▲                                                       │
   └──────── retrain / rollback decision ◄─────────────────┘
```

Mastery means you can answer, for any ML system: *what is the artifact, how is it rebuilt, how does it get traffic, what is the latency/cost budget, how do I know it is wrong, and how do I undo it?*

- **The trap to avoid**: a model that is good offline and unobservable, unreproducible or too slow in production. Most outages come from the system around the model.

---

## Phase 0: Lifecycle, tech debt and reproducibility

**Why**: every later phase is a piece of this loop; knowing where each failure class lives lets you debug by location instead of by guess.

**Concepts**
- ML system lifecycle: the loop above, with owners and handoffs → most incidents happen at handoffs (notebook → artifact, offline → online).
- ML-specific technical debt: entanglement, hidden feedback loops, undeclared consumers, glue code → explains why "just ship the model" is the small part of the work.
- Reproducibility = code + data + environment + seed + config → if one is missing you cannot audit or roll back.
- Readiness checklists (tests for data, model, infra, monitoring) → give a concrete definition of "production-ready".

**Resources (queued)**: "Hidden Technical Debt in ML Systems"; "ML Test Score" rubric; one end-to-end MLOps maturity-level write-up from a cloud provider's docs.

**Lab 0**: draw the lifecycle of one system you know; mark every handoff and what could silently break there.

**Exit check**: name the five reproducibility inputs, and for each one, how you would detect it changed.

## Phase 1: Data and feature pipelines

**Why**: training/serving skew and label leakage originate here, and no later monitoring fixes a pipeline that trained on the future.

**Concepts**
- Leakage-free splits (time-based, group-based) → random splits on temporal data inflate offline metrics.
- Point-in-time (PIT) joins → historical aggregates must use only information available at prediction time.
- Schema contracts and data validation → catch nulls, ranges and type drift before jobs write tables.
- Feature stores (offline vs online, one definition for both) → remove duplicated transform code, the main source of skew.
- Batch vs streaming features → choose by freshness need and cost, not by fashion.
- Distributed-systems lenses: replication/staleness, consistency (online vs offline stores), CAP trade-offs, queues and delivery semantics (at-least-once → duplicates → idempotent writes). See [topics/distributed-systems-for-ml.md](./topics/distributed-systems-for-ml.md).

**Resources (queued)**: posts on replication, consistency models, CAP theorem, message queues, delivery semantics; a feature-store docs page (e.g. Feast); a data-validation library guide (e.g. Great Expectations / pandera).

**Lab 1**: build one deterministic feature pipeline on a public timestamped dataset. Compare a naive join against a PIT join and report the offline-metric gap. Unit-test edge partitions; write a short postmortem on what breaks with late-arriving data.

**Exit check**: given any feature, state its event time, availability time and freshness SLA.

## Phase 2: Dependency and environment management

**Why**: "works on my machine" is the cheapest failure to prevent and the most common reason a model behaves differently in production.

**Concepts**
- Lockfiles and pinned transitive deps (e.g. uv, pip-tools, conda-lock, poetry) → make rebuilds deterministic.
- Separate training vs inference dependency sets → smaller images, smaller attack surface, fewer conflicts.
- Hardware coupling (CUDA, driver, BLAS, CPU instruction sets) → the same wheels can give different numerics or fail.
- Golden-set parity → a fixed input/output set that proves the rebuilt env predicts the same.
- Supply-chain hygiene (hashes, private mirrors, vulnerability scans) → deps are code you did not review.

**Resources (queued)**: docs of one lockfile tool; a reproducible-builds primer; framework compatibility matrices.

**Lab 2**: rebuild the same model env from a lockfile and from an unpinned file (simulate drift by relaxing pins); measure prediction differences on a golden set.

**Exit check**: rebuild from scratch on a clean machine and pass golden-set parity within a stated tolerance.

## Phase 3: Packaging and Docker

**Why**: the container plus model artifact is the contract between training and everything downstream; sloppy artifacts cause slow deploys and unclear rollbacks.

**Concepts**
- Serialization formats and signatures (e.g. ONNX, TorchScript, SavedModel, MLflow flavors) → explicit input/output schemas prevent silent shape or dtype bugs.
- Artifact vs image: bake the model into the image, or load from a registry at start-up → trades start-up time and immutability against flexibility.
- Multi-stage, slim, non-root images, layer caching → smaller images pull faster, scale faster, and attack less.
- Health, readiness and start-up probes → orchestrators route traffic only to replicas that can answer.
- Config and secrets via env/secret manager, never in images → portability and security.

**Resources (queued)**: container best-practices docs; an artifact-format comparison; probe semantics in an orchestrator's docs.

**Lab 3**: package one model twice (naive vs multi-stage slim). Compare image size, build time, pull time and cold start; verify signature validation rejects a malformed request.

**Exit check**: from an image digest alone, identify the exact model, code and deps inside.

## Phase 4: Serving and inference

**Why**: online vs batch is the first architecture decision of any ML product and sets latency, cost and failure modes.

**Concepts**
- Batch scoring vs online API vs streaming → pick by freshness need, fan-out and cost per prediction.
- Serving stack options (custom API, model server, managed endpoint; e.g. FastAPI, BentoML, KServe, Triton) → know what you get for free (batching, versions, metrics) vs build.
- Dynamic/micro-batching → trades a few ms of wait for a large throughput gain on vectorized hardware.
- Cold starts, warm pools, model loading → dominate p99 in autoscaled setups.
- Async inference with queues → decouples slow models from callers; needs idempotency and retries.
- Load balancing with variable service time (round-robin vs least-loaded vs power-of-two-choices) → naive policies create hot replicas.
- Versioned endpoints and request/response contracts → enable rollout and rollback.

**Resources (queued)**: post on load balancing; model-server docs; a dynamic-batching explainer.

**Lab 4**: implement the sync API and a batch path for the same model. Benchmark p50/p95/p99, cold start and memory ceiling; sweep the batching window to find the throughput knee.

**Exit check**: given an SLO and traffic shape, justify batch vs online and the replica count with numbers.

## Phase 5: Performance and scale

**Why**: latency is the user experience and cost per prediction is the budget; both are engineering outputs, not model constants.

**Concepts**
- Percentiles, tail latency, Little's law, queueing → average latency hides the experience of unlucky users; utilization near 100% explodes the tail.
- Throughput vs latency curve and the "knee" → capacity planning needs the curve, not a single number.
- Model-level optimization (quantization, pruning, distillation, compilation, ONNX runtime) → cheapest 2-4x, with an accuracy cost you must measure.
- Caching layers (prediction, feature, embedding, KV/prefix cache) and invalidation on model version → biggest wins when traffic repeats; wrong when staleness matters.
- Autoscaling (signals, lag, min replicas) → scaling on CPU is often the wrong signal for GPU/queue-bound inference.
- Distributed inference: replication for throughput, sharding/tensor/pipeline parallelism for models that do not fit, continuous batching for LLMs → know which axis you are scaling.
- Edge/CDN distribution of static assets and on-device models → latency and bandwidth for far-away users.

**Resources (queued)**: posts on caching, sharding, CDN, replication; a queueing-theory primer; a runtime-optimization guide; a continuous-batching explainer.

**Lab 5**: load-test the Phase 4 service. Produce the latency-throughput curve, then apply one optimization (e.g. quantization or caching) and plot the accuracy/latency/cost frontier. Report cost per 1k predictions.

**Exit check**: predict the p99 impact of a 2x traffic spike before running it, then verify.

## Phase 6: Tracking, registry and platforms

**Why**: you cannot roll back, audit or compare what you did not record; platforms are only convenience layers on top of this discipline.

**Concepts**
- Experiment tracking (params, metrics, artifacts, code SHA) → every number is traceable to a run.
- Model registry with stages/aliases and lineage → promotion and rollback become pointer changes, not rebuilds.
- Data versioning (snapshots, table versions, content hashes) → the often-missing fourth axis of reproducibility.
- Platform landscape: managed (e.g. Databricks, SageMaker, Vertex) vs self-assembled (e.g. MLflow + Kubeflow/Argo, Metaflow, ZenML) → choose by team size, governance and lock-in tolerance.
- Governance: access control, model cards, audit trail → requirement in regulated domains.

**Resources (queued)**: MLflow docs (tracking, registry, models); a data-versioning tool guide; a platform comparison from each vendor's docs, read critically.

**Lab 6**: train, register and reproduce a model from its run ID. Ablate which of code, data, env, seed is versioned to see which one breaks reproducibility.

**Exit check**: given a prod model version, produce the data snapshot, code commit and env that built it.

## Phase 7: Orchestration and automation

**Why**: automation lets you retrain often; without gates, it ships regressions at the same speed.

**Concepts**
- Workflow orchestration (DAGs, retries, backfills; e.g. Airflow, Argo, Kubeflow Pipelines) → failures are normal; design for re-runs.
- Idempotent jobs and exactly-once *effects* → makes retries and at-least-once delivery safe.
- Leader election and singleton schedulers → avoids two trainers or schedulers acting at once.
- CI/CD for ML: tests for data, code and model; build once, promote the same artifact → what you tested is what you ship.
- Retraining triggers (schedule, drift, performance, data volume) → pick by label delay and cost of staleness.
- Promotion gates on slice metrics and regression thresholds, not only aggregate AUC/RMSE → aggregates hide harm to segments.
- Rollout: shadow, canary, blue/green, instant rollback criteria → limits blast radius.

**Resources (queued)**: posts on idempotency, leader election, message queues, delivery semantics; orchestrator docs; a progressive-delivery guide.

**Lab 7**: build retrain → evaluate → gate → register → canary → rollback. Inject a slice regression that passes an aggregate gate but fails the slice gate, and show the pipeline blocks it.

**Exit check**: write the runbook: who/what triggers rollback, in how many minutes, and how it is verified.

## Phase 8: Monitoring and reliability

**Why**: models fail silently; the API can be green while predictions are wrong.

**Concepts**
- Service signals (rate, errors, duration; saturation) → the baseline for any endpoint.
- Data and prediction drift (e.g. PSI, KS, embedding distance) and their false-positive cost → drift is a *hint*, not proof of harm.
- Delayed and partial labels, proxy metrics → real performance may lag by weeks; you need leading indicators.
- Alert design: thresholds, windows, severity, ownership, escalation → alerts nobody acts on are noise.
- Fault tolerance: timeouts, retries with backoff and jitter, circuit breakers, fallbacks, degraded mode → a slow dependency should not take down the endpoint.
- Rate limiting and load shedding → protect expensive (GPU) capacity and tenants from each other.
- Incident practice: postmortems, SLOs, error budgets → turns outages into improvements.

**Resources (queued)**: posts on fault tolerance and rate limiting; SRE book chapters on SLOs and alerting; a model-monitoring tool guide.

**Lab 8**: instrument the service (service + prediction metrics), inject drift and a dependency failure, and compare detectors on detection delay vs false alarms. Write the alerting and evaluation spec: exact thresholds, false-positive cost, human-in-the-loop escalation.

**Exit check**: for three failure modes (data drift, slow dependency, label-delayed degradation), name the signal, threshold and first responder.

## Phase 9: Compound AI and LLM serving

**Why**: LLM and agent paths add new failure modes (nondeterminism, cost per token, tool errors) that classical monitoring misses.

**Concepts**
- LLM serving mechanics (KV cache, continuous batching, token streaming, prefix caching) → throughput and latency are governed by memory, not FLOPs alone.
- Evaluation harnesses (golden sets, LLM-as-judge with calibration, trajectory checks) → regression tests for non-deterministic systems.
- Deterministic guardrails (schemas, validators, allow-lists) → bound what a probabilistic component can do.
- Cost/latency budgets per request and per tenant, token-based rate limits → cost is a first-class SLO.
- Observability for chains/agents (traces per step) → find which step failed or regressed.

**Resources (queued)**: an LLM-serving engine's docs/paper write-ups; an evals guide; a tracing-for-LLM guide.

**Lab 9**: build an eval harness for a small LLM pipeline with a cost/latency budget and guardrails; show it catches a prompt/model change regression.

**Exit check**: state the budget, the regression tests and the rollback path for an LLM feature.

## Capstone

Combine Phases 1-8 (and 9 if relevant) into one system on public data: pipeline → locked env → container → served → tracked → automatically retrained and gated → monitored.

- **Deliverable**: end-to-end system doc (architecture, SLOs, runbooks, cost) and **one ablation write-up** (e.g. dynamic batching vs none, slice gate vs aggregate gate) published as a blog post or repo.
- **Done when**: someone else can rebuild, deploy, break and roll it back using only your docs.

## Mastery rubric

| Level | Signal |
| --- | --- |
| 1 Aware | Can name the stages and the usual failure at each |
| 2 Practitioner | Completed the lab; can reproduce numbers |
| 3 Owner | Can set SLOs, justify design with numbers, write runbooks |
| 4 Teacher | Can explain each concept at two levels and debug an unseen system by location |

# Course Crosswalk

Three course tracks can scaffold the [roadmap](./roadmap.md). They are optional: the roadmap is organized by principle, and this table only says which course to lean on per phase. Contents are taken from the course names only; verify syllabi before relying on them.

## How the three tracks divide the work

| Track phase | Primary | Secondary / backup | Core deliverable | Roadmap phases |
| --- | --- | --- | --- | --- |
| 1. Data and feature pipelines | Alura (_Engenharia de Machine Learning_) | FIAP Pós Tech | Reproducible batch/streaming feature set with point-in-time correctness | [1](./roadmap.md#phase-1-data-and-feature-pipelines), [2](./roadmap.md#phase-2-dependency-and-environment-management) |
| 2. Training, packaging and serving | Udacity (_Machine Learning and Deployment_) | Alura | Versioned artifact, container/API inference service, latency and load test | [3](./roadmap.md#phase-3-packaging-and-docker), [4](./roadmap.md#phase-4-serving-and-inference), [5](./roadmap.md#phase-5-performance-and-scale), [6](./roadmap.md#phase-6-tracking-registry-and-platforms) |
| 3. MLOps, monitoring and agents | FIAP Pós Tech (_Machine Learning Engineering_) | Udacity | Drift alerts, automated retraining triggers, eval harness for LLM/agent paths | [7](./roadmap.md#phase-7-orchestration-and-automation), [8](./roadmap.md#phase-8-monitoring-and-reliability), [9](./roadmap.md#phase-9-compound-ai-and-llm-serving) |
| 4. Capstone and research bridge | Self-directed + FIAP / Udacity rubrics | none | End-to-end system doc + one publishable ablation | [Capstone](./roadmap.md#capstone) |

## Step-by-step checkpoints from the original curriculum

### Track phase 1: data foundations and feature engineering

- **1.1 Leakage-free splits and feature stores**: separate training/validation/serving transforms so historical aggregations never leak future labels.
- **1.2 Schema contracts and ingestion**: enforce input schemas, null bounds and partitioning before jobs hit Spark/warehouse tables.
- **Checkpoint**: one deterministic feature pipeline with unit tests on edge-case partitions, plus a short postmortem on what breaks under late-arriving data. → roadmap Lab 1.

### Track phase 2: reproducible training and deployment mechanics

- **2.1 Artifact and environment parity**: pin training/inference dependencies, serialize models with explicit signatures, verify single-batch/golden-set parity. → Labs 2, 3.
- **2.2 Serving patterns**: synchronous API and batch scoring; benchmark p95/p99 latency, cold starts, memory ceilings. → Labs 4, 5.
- **2.3 Rollout mechanics**: shadow deployments, canary routing, instant rollback criteria. → Lab 7.
- **Checkpoint**: containerized inference service with a load-test report and a documented rollback runbook.

### Track phase 3: production reliability, drift and agent evals

- **3.1 Telemetry and drift**: prediction distributions, feature-drift checks, delayed-label joins (mirroring real label lag). → Lab 8.
- **3.2 Retraining and CI/CD gates**: gate promotions on slice metrics and regression thresholds, not just aggregate AUC/RMSE. → Lab 7.
- **3.3 Compound AI / agent reliability**: deterministic guardrails, trajectory/eval suites, cost/latency budgets alongside classical monitors. → Lab 9.
- **Checkpoint**: alerting and evaluation spec with exact trigger thresholds, false-positive costs and human-in-the-loop escalation paths.

## Gaps the courses do not cover (filled by the roadmap)

- Distributed-systems building blocks (load balancing, caching, queues, replication, fault tolerance) → [topics/distributed-systems-for-ml.md](./topics/distributed-systems-for-ml.md).
- Dependency management and supply chain → Phase 2.
- Performance engineering and distributed inference → Phase 5.

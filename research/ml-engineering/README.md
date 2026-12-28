# ML Engineering Notes

**North star**: be able to build, ship and operate ML systems in production: reproducible pipelines, packaged artifacts, served models with known latency and cost, automated retraining behind gates, and monitoring that catches silent failure.

ML engineering is practiced in industry, so this track is built from **resource notes** (blogs, docs, talks, book chapters, courses) plus one **hands-on lab per phase**, not from papers and hypotheses.

## Folder layout

| Path | What goes here |
| --- | --- |
| [`roadmap.md`](./roadmap.md) | Phases 0-9 and capstone: why, concepts (what → why), resources, lab, exit check |
| [`topics/`](./topics/) | Principle-first synthesis notes across resources |
| [`resources/`](./resources/) | One note per resource. Start from [`_template.md`](./resources/_template.md). Status is `queued`, `skimmed` or `read` |
| [`courses.md`](./courses.md) | Crosswalk of three course tracks to the roadmap phases |
| [`log.md`](./log.md) | Dated learning log, newest first |

## Topics

| Note | Purpose |
| --- | --- |
| [distributed-systems-for-ml.md](./topics/distributed-systems-for-ml.md) | 13 distributed-systems posts mapped to ML serving and MLOps |
| [serving-latency-throughput.md](./topics/serving-latency-throughput.md) | Percentiles, queueing, batching, load-test hygiene |

Planned topic notes (added as each phase is studied): feature pipelines and PIT correctness, environments and lockfiles, packaging and containers, model registries and platforms, orchestration and rollout, monitoring and alerting, LLM serving and evals.

## Resources (all `queued`)

[load balancing](./resources/load-balancing.md) · [CDN](./resources/cdn.md) · [rate limiting](./resources/rate-limiting.md) · [caching](./resources/caching.md) · [replication](./resources/replication.md) · [sharding](./resources/sharding.md) · [message queues](./resources/message-queues.md) · [delivery semantics](./resources/delivery-semantics.md) · [fault tolerance](./resources/fault-tolerance.md) · [idempotency and data locality](./resources/idempotency-data-locality.md) · [CAP theorem](./resources/cap-theorem.md) · [consistency models](./resources/consistency-models.md) · [leader election](./resources/leader-election.md)

Next resources to queue: MLOps/ML-system docs (MLflow, Kubeflow, Databricks and alternatives, model servers), SRE chapters on SLOs and alerting, LLM-serving engine docs.

## Conventions

- English only; principles first, tools only as _e.g._ examples.
- Mark a resource `read` only after reading the source itself.
- Labs use public data and models; no company data or secrets.

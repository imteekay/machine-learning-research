# Distributed Systems Building Blocks for ML Systems

> Status: v1 written from the post titles and general knowledge. Each row links to a **queued** resource note; refine after reading the source. Principle first, tools only as _e.g._

Format: **principle → why it matters → question to ask in any ML system → ML examples**.

## Map: 13 posts → ML engineering

| Block | Principle | Question to ask | ML examples | Phase | Verdict |
| --- | --- | --- | --- | --- | --- |
| [Load balancing](../resources/load-balancing.md) | Spread requests so no replica is the bottleneck | Is service time uniform? | Inference time varies with input size/model; least-loaded or power-of-two-choices beats round-robin; GPU-aware routing | 4 | keep |
| [CDN](../resources/cdn.md) | Move static bytes close to the user | What is static and large? | Model files and embeddings distributed to edge/on-device; not for per-request predictions | 5 | brief |
| [Rate limiting](../resources/rate-limiting.md) | Bound demand to protect capacity | What is the scarce resource and who consumes it? | Token buckets per tenant on GPU endpoints; token-based limits for LLMs; shed load before queues explode | 8 | keep |
| [Caching](../resources/caching.md) | Trade staleness for latency and cost | What repeats, and how stale may it be? | Prediction, feature, embedding, KV/prefix caches; key must include model version | 5 | keep |
| [Replication](../resources/replication.md) | Copies give availability and read scale at the cost of lag | How stale may a read be? | Online feature-store replicas, model replicas, registry mirrors | 1, 5 | keep |
| [Sharding](../resources/sharding.md) | Split data/state when one node cannot hold or serve it | What is the shard key, and is it skewed? | Embedding tables, large models (tensor/pipeline parallel), partitioned feature tables | 5 | keep |
| [Message queues](../resources/message-queues.md) | Decouple producers from consumers in time | Can the caller wait? | Async inference, streaming features, retraining triggers | 1, 7 | keep |
| [Delivery semantics](../resources/delivery-semantics.md) | At-most/at-least/exactly-once define duplicates and loss | What happens on a duplicate or a loss? | Event ingestion duplicates inflate features; duplicate predictions billed twice | 1, 7 | keep |
| [Fault tolerance](../resources/fault-tolerance.md) | Assume components fail; degrade, do not collapse | What is the fallback? | Timeouts, retries with jitter, circuit breakers, rule-based/last-good-model fallback | 8 | keep |
| [Idempotency, data locality, finale](../resources/idempotency-data-locality.md) | Safe retries; move compute to data when data is heavy | Is re-running harmless? Where does the data live? | Idempotent training/scoring jobs; run jobs next to the lake instead of copying | 7, 5 | keep |
| [CAP theorem](../resources/cap-theorem.md) | Under partition, choose consistency or availability | Which would I rather lose? | Feature store: serve stale features (A) or fail (C) | 1 | brief |
| [Consistency models](../resources/consistency-models.md) | Define what readers may observe | Does a reader need its own writes? | Online/offline feature consistency; registry alias updates seen by all replicas | 1, 6 | keep |
| [Leader election](../resources/leader-election.md) | One actor at a time without a human | What breaks if two run? | Singleton scheduler, distributed-training coordinator | 7 | brief |

## Cross-cutting principles

- **Failure is normal.** Design each ML component for retry, fallback and re-run. _Why_: models add dependencies (feature store, registry, GPU pool), each with its own outage.
- **State is the hard part.** Features, caches, registries and queues hold state; stateless model code is the easy part. _Question_: where does state live, who writes it, how stale can it be?
- **Every optimization moves the bottleneck.** Caching shifts load to invalidation; sharding shifts it to the network; batching shifts it to wait time. _Question_: what is the next bottleneck after this change?

## ML-specific differences from classic web services

| Property | Classic service | ML inference service |
| --- | --- | --- |
| Service time | Narrow, predictable | Input-dependent, heavy tail (e.g. sequence length) |
| Cold start | Seconds | Model load, weights to GPU: seconds to minutes |
| Correctness | Deterministic | Statistical: can be wrong while healthy |
| Scaling signal | CPU/requests | Queue depth, GPU utilization, tokens/s |
| Cache key | URL + params | Input + model version + feature version |

## Open questions

- Which delivery semantic does my feature ingestion actually give, and where is dedup done?
- At what scale does sharding a model beat replicating a smaller quantized one?

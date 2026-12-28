# Serving: Latency, Throughput and Batching

> Status: v1 from prior knowledge; verify numbers with your own load tests (roadmap Labs 4-5).

## Principles

- **Report percentiles, not averages.** _Why_: users experience the tail; p99 is what breaks SLOs. _Question_: what are p50/p95/p99 and under what load?
- **Latency = service time + queue wait.** Near saturation, queue wait dominates and grows non-linearly. _Why_: running replicas at 90%+ utilization looks efficient and produces tail spikes. _Question_: what utilization keeps p99 inside the SLO?
- **Little's law**: `in-flight requests = arrival rate × average latency`. _Why_: gives concurrency and replica sizing from two numbers. _Example_: 200 req/s × 0.05 s = 10 concurrent requests across replicas.
- **Batching trades wait for throughput.** Vectorized hardware is far more efficient per item at batch > 1; a small max-wait (a few ms) bounds the added latency. _Question_: what max batch size and max wait keep p99 ≤ SLO?
- **Throughput-latency curve has a knee.** Below it, latency is flat; above it, latency rises sharply. Operate below the knee with headroom. _Why_: capacity planning needs the curve.
- **Cold start is part of latency.** Model load and warm-up dominate p99 after scale-up or deploy. _Mitigate_: min replicas, warm pools, readiness probes that wait for warm-up, smaller artifacts.
- **Optimize in order of cost**: measure → fix pipeline overhead (serialization, pre/post-processing) → batching/caching → model optimization (quantization, compile) → more hardware.

## What to measure

| Metric | Why |
| --- | --- |
| p50/p95/p99 latency, by endpoint and model version | SLO and regressions on rollout |
| Throughput (req/s, items/s, tokens/s) | Capacity |
| Utilization (CPU/GPU, memory) and queue depth | Scaling signal and saturation |
| Error and timeout rate | Overload shows up here first |
| Cold-start time | Autoscaling quality |
| Cost per 1k predictions | The budget |

## Load-test hygiene

- Use realistic input-size distributions; uniform toy inputs hide the heavy tail.
- Test open-loop (fixed arrival rate), not just closed-loop, or you will hide queueing.
- Warm up first; report steady state separately from cold start.
- Record hardware, batch settings and model version with every result.

## Related

- Roadmap: [Phase 4](../roadmap.md#phase-4-serving-and-inference), [Phase 5](../roadmap.md#phase-5-performance-and-scale)
- [Distributed-systems building blocks](./distributed-systems-for-ml.md)

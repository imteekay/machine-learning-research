# 04-experiments

One folder per pre-registered experiment (`EX.Y-short-slug/`), holding its pre-registered write-up (`README.md`, copied from [`_template.md`](./_template.md)), code notes (`CODE.md`), and reproducible scripts/tests.

No experiments have been executed yet — this hub was initialized on `2026-12-24`. The planned queue below mirrors [`../00-plan/roadmap.md`](../00-plan/roadmap.md) and [`../01-foundations/insights-and-open-questions.md`](../01-foundations/insights-and-open-questions.md).

## Experiment Index

| ID | Phase | Question | Charter Hyp. | Status |
| --- | --- | --- | --- | --- |
| `E0.1` | Phase 0 | How much does random vs. patient-grouped splitting inflate CXR AUROC and corrupt calibration/PPV? | H1 | planned |
| `E1.1` | Phase 1 | How severely does site/temporal shift degrade discrimination and calibration, and how much does local recalibration recover? | H1 | planned |
| `E2.1` | Phase 2 | Does a 2D slice-aggregated pretrained backbone with proper HU windowing capture prognostic signal without leakage? | H3 | planned |
| `E3.1` | Phase 3 | On structured longitudinal tabular clinical prediction with strict time cutoffs, does a locally tuned GBDT match or beat zero-shot LLM prompting? | H2 | planned |
| `E4.1` | Phase 4 | How strongly do response-length penalties and refusal scoring flip model rankings on open clinical Q&A rubrics? | H4 | planned |
| `E5.1` | Phase 5 | Does an independent Critic + deterministic check catch planted clinical/Rx errors *without* inflating false positives on clean control orders? | H4 | planned |
| `E6.1` | Phase 6 | Does a simple drift + subgroup-equity monitor detect synthetic hospital shift before calibration collapses? | H5 | planned |

Cross-experiment learnings: [`LEARNINGS.md`](./LEARNINGS.md) · Experiment template: [`_template.md`](./_template.md)

# CZI Virtual Cells Workshop: benchmarking and evaluation of AI models in biology

> Fahsbender E., Andersson A., Ash J., Binder P., Burkhardt D., ... Zou J., Kalantar K. (Chan Zuckerberg Initiative and 40+ co-authors). *Benchmarking and Evaluation of AI Models in Biology: Outcomes and Recommendations from the CZI Virtual Cells Workshop*. arXiv 2507.10502 (2025). [arXiv](https://arxiv.org/abs/2507.10502) · Code: none (position paper)

Conventions: **(paper)** = stated in the paper; **(code)** = n/a; **(my take)** = my own inference. I read the text of the PDF (about 35k characters); I did not verify the exact submission date beyond the arXiv id.

- **Roadmap phase(s)**: Cross-cutting (evaluation science); [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (position paper; qualitative)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: Workshop report on why AI-for-biology benchmarks are fragmented and a set of recommendations for virtual-cell benchmarking. (paper)
- **Why it matters for the virtual cell**: It is the community-governance backdrop (CASP analogy, held-out test hosting, metric co-design with clinicians and regulators) for the benchmark designs I rely on. (my take)
- **Main claim**: Lack of standardized, cross-domain benchmarks undermines trustworthy models; build benchmarks via curated data, standardized tooling, multi-faceted metrics, and open platforms. (paper)

## 2. Problem it solves

Challenges named: small, heterogeneous, noisy datasets with batch effects; inconsistent metadata/ontologies; privacy (PII/personal genomic information) limiting sharing; train/test leakage that inflates performance and is hard to trace; reproducibility (code complexity, weak incentives); metrics that miss biological relevance (Goodhart's law). (paper)

## 3. Method

Workshop synthesis, not an experiment. Recommendations (paper): invest in benchmark-specific curated data aligned to ontologies, released with guidelines or test-only hosting to prevent leakage; standardized tooling covering technical replicability (containerization, e.g. OpenProblems), statistical replicability (splitting/resampling, e.g. Polaris), conceptual replicability (documentation); multi-metric evaluation chosen with domain experts and stakeholders (companies, FDA); a centralized or federated hub; interdisciplinary community and recurring CASP-style assessments; mechanisms to deprecate stale benchmarks.

## 4. Data

None.

## 5. Evaluation and results

No quantitative results (paper). Baselines are not discussed (no mean/linear baseline recommendation as far as I read; my take: a notable omission given [deep-learning-vs-linear-baselines](deep-learning-vs-linear-baselines.md)).

## 6. Critical analysis

- Limitations (paper): not framed as a limitations section; scope is imaging, transcriptomics, proteomics, genomics broadly.
- Weaknesses I see (my take): no concrete metric, split or power guidance for perturbation prediction; does not address statistical power or dilution-like label-quality issues (see [escape-fraction-crispr-screens](escape-fraction-crispr-screens.md)); authors include model/platform vendors, so held-out hosting and platform centralization recommendations carry interest.
- What would change my mind: evidence that a CASP-style held-out challenge (Virtual Cell Challenge) actually reduced overfitting to benchmarks relative to open benchmarks.

## 7. Relevance to my research

- Relation (my take): a checklist for my own experiment protocols in `../04-experiments/` (versioned containers, resampling, documented splits, held-out test).
- Hypotheses worth testing:
  1. Audit 5 public perturbation benchmarks (PerturBench, Systema, VCC, scPerturBench, one more) against the paper's recommendations; falsifiable: fewer than half release a leakage-safe held-out set.
  2. Test the Goodhart claim: rank models on one metric vs the average rank of 7 metrics on VCC-style data; falsifiable: rank correlation above 0.9 (no Goodhart effect).
  3. Statistical replicability: bootstrap-resample perturbation splits (Norman 2019) 20 times; falsifiable: model ranking is stable (Kendall tau above 0.8) across resamples.

## 8. Related work

[perturbench](perturbench.md); [principled-evaluation-perturbation](principled-evaluation-perturbation.md); [virtual-cell-challenge-turing-test](virtual-cell-challenge-turing-test.md); [harnessing-ai-to-build-virtual-cells](harnessing-ai-to-build-virtual-cells.md).

## Resources

- https://arxiv.org/abs/2507.10502

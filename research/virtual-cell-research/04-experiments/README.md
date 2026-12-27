# 04-experiments

Experiments are grouped by **domain** (what they study). Each experiment folder keeps its roadmap ID (`E<phase>.<n>`, or `D0` for the diagnostic line) and holds the pre-registered write-up (`README.md`), code notes (`CODE.md`) and the runnable package (`src/`, `scripts/`, `tests/`, `results/`, `pyproject.toml`). To see the evidence behind a given research proposal, start from the `proposal-*.md` files in this folder.

## Domains

| Domain | Experiments | Question |
|---|---|---|
| [Measurement and batch effects](./measurement-and-batch-effects/) | E0.1, E1.1, E1.2, E1.3, E2.5 | What does the assay measure, how much of the signal is technical (batch, depth, chemistry, donor identity), and do our corrections erase biology? |
| [Foundation models and representations](./foundation-models/) | E2.1, E2.2, E2.4, E2.6 | What do pretrained single-cell models (and tiny ones trained from scratch) add over simple baselines such as HVG + PCA, and when do they transfer across species and label budgets? |
| [Interpretability](./interpretability/) | E2.3, E2.3a | Does a sparse-autoencoder (or similar) pipeline recover real structure, with controls that tell known truth from expression patterns? |
| [Multiomics and chromatin](./multiomics-chromatin/) | E3.1, E3.2, E3.3, E3.4 | Is ATAC information regulatory, can paired cells be matched across modalities, and does chromatin predict response? |
| [Perturbation and causality](./perturbation-and-causality/) | E0.2, E0.4, E0.5, E4.1, E4.3, E4.4, E4.5, E4.6, E4.7, E4.8, E4.9 | Can models predict responses to unseen knockouts, drugs and contexts better than a mean-shift baseline, and are they learning the target or a shortcut? |
| [Spatial and tissue](./spatial-and-tissue/) | E5.1, E5.2, E5.3, E5.4, E5.5 | Does tissue context (niches, neighbours, marker panels) add information beyond the cell, and does it generalize to unseen tissue? |
| [Closed loop and translation](./closed-loop-and-translation/) | E6.1, E6.2, E6.3, E6.4, E6.5, E6.7 | Can virtual-cell outputs guide experiments (active learning, screens) and add clinical value at the patient level? |
| [cfDNA diagnostics](./cfdna-diagnostics/) | D0 | Do the evaluation protocol and interpretability tools recover a planted signal and expose a batch shortcut in blood-based cancer detection? |

## Proposals

| Proposal | Experiments |
|---|---|
| [Multimodal blood-based models for early cancer detection](./proposal-multimodal-diagnostic.md) | D0, E2.5, E1.1, E4.4, E4.6, E4.7, E2.3, E2.3a, E1.3, E6.1 |
| [Learning cellular perturbation responses across contexts](./proposal-causal.md) | E4.7, E4.4, E4.6, E4.8, E4.3, E4.5, E4.1, E4.9, E0.4, E0.5, E0.2, E1.3 |
| [What must a cell model encode to understand biology, and does it transfer?](./proposal-unified.md) | E0.4, E4.7, E4.1, E4.6, E4.4, E2.1, E2.2, E2.4, E2.6, E2.3, E2.3a, E4.9, E1.1, E1.3 |
| [Multiomics virtual cell](./proposal-multiomics.md) | E3.1, E3.2, E3.3, E3.4, E4.1, E2.1, E2.2, E1.1 |

### Proposal × domain (number of linked experiments)

| Domain | multimodal-diagnostic | causal | unified | multiomics |
|---|---|---|---|---|
| [cfdna-diagnostics](./cfdna-diagnostics/) | 1 |  |  |  |
| [closed-loop-and-translation](./closed-loop-and-translation/) | 1 |  |  |  |
| [foundation-models](./foundation-models/) |  |  | 4 | 2 |
| [interpretability](./interpretability/) | 2 |  | 2 |  |
| [measurement-and-batch-effects](./measurement-and-batch-effects/) | 3 | 1 | 2 | 1 |
| [multiomics-chromatin](./multiomics-chromatin/) |  |  |  | 4 |
| [perturbation-and-causality](./perturbation-and-causality/) | 3 | 11 | 6 | 1 |

Not yet linked to a proposal: [E5.1](./spatial-and-tissue/E5.1-niche-context/), [E6.2](./closed-loop-and-translation/E6.2-histology-to-expression/), [E0.1](./measurement-and-batch-effects/E0.1-count-likelihoods/), [E5.3](./spatial-and-tissue/E5.3-cross-tissue-niches/), [E5.5](./spatial-and-tissue/E5.5-vm2-marker-panel-robustness/), [E5.4](./spatial-and-tissue/E5.4-masked-spot-gcn-vs-smoothing/), [E6.3](./closed-loop-and-translation/E6.3-active-learning-loop/), [E1.2](./measurement-and-batch-effects/E1.2-curation-vs-size/), [E5.2](./spatial-and-tissue/E5.2-bystander-effects/), [E6.4](./closed-loop-and-translation/E6.4-multistep-rollouts/), [E6.5](./closed-loop-and-translation/E6.5-active-perturbation-selection/), [E6.7](./closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/).

## Also here

- [`LEARNINGS.md`](./LEARNINGS.md): cross-experiment findings, grouped by topic.
- [`_template.md`](./_template.md): template for a new experiment write-up.
- [`_paper-selection/`](./_paper-selection/): paper ranking used to choose experiments.

## Adding an experiment

1. Pick the domain whose question it answers (create a new domain folder only if none fits) and copy `_template.md` into `<domain>/<ID>-<slug>/README.md`.
2. Add a row to the domain's `README.md` and, if a proposal uses it, to the matching `proposal-*.md` file (with its role).
3. If the experiment reads another experiment's `data/`, locate it with `root.parents[1] / "<domain>" / "<ID>-<slug>" / "data"`.

Packaged experiments start with `uv sync && uv run pytest -q`; see each `CODE.md` for exact commands.

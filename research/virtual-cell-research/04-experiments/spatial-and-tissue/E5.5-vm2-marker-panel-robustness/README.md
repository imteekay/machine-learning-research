# E5.5: Does VirTues-M2 degrade more gracefully than a mean-intensity baseline when markers are removed?

- **Roadmap phase**: [Phase 5](../../../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling) · driving note: [virtues-m2](../../../02-paper-notes/virtues-m2.md) · foundations: [spatial proteomics and multimodal tissue models](../../../01-foundations/spatial-proteomics-and-multimodal-tissue-models.md)
- **Status**: done
- **Started / finished**: 2026-12-02 / 2026-12-02

## Hypothesis

- **H**: with a frozen VirTues-M2 encoder, the accuracy of marker completion (predicting a held-out marker's patch-level intensity from the other markers) falls less, when a random 75/50/25% of the remaining markers is kept, than the accuracy of a ridge probe on the kept markers' raw patch-mean intensities.
- **Null**: the drop in Pearson r from the full remaining panel to a reduced panel is equal to or larger for VirTues-M2 than for the baseline.

## Why it moves the research forward

The paper's central claim (paper) is that encoding marker identity (ESM-2) and training on random 75-90% marker subsets makes the encoder usable on varying panels, but I found no controlled panel-removal curve against a non-learned baseline. If H holds, frozen VirTues-M2 embeddings are a reasonable input for Phase 5 work on heterogeneous cohorts and for panel-reduction ideas (the MAVIS direction); if it fails, I should treat the encoder as no more robust than simple marker averages on small panels and prefer panel-specific features.

## Knowledge tested

- *Domain*: multiplex panels (CyCIF/Orion, CODEX), marker co-expression structure (lineage markers such as CD45/CD45RO), what "marker completion" means for virtual staining.
- *Technical*: marker-attention tokenisation, frozen-encoder probing, spatial cross-validation with buffers against autocorrelation, paired bootstrap over targets, matching a baseline's information to the encoder's.

## Design

- **Data**: the three real crops shipped in the repo's `example_data/` (224-256 px): crop 1 = lin2023high CyCIF (17 usable markers), crop 2 = lin2023high (19 channels, 17 after dropping excluded), crop 3 = hickey2023organization CODEX (56 markers in the dictionary, but see the deviation below). 3 images × 256 patches each. **This is far smaller than I wanted**: the disk had ~3 GB free, which ruled out downloading a labelled spora cohort. Each crop is normalised per crop (channel q99 clip to [0,1]); crop 2 is centre-cropped to 224.
- **Task**: for each target marker, the target is its mean intensity per 14×14 patch (16×16 grid). Input: the other markers, reduced to a random fraction f ∈ {1.0, 0.75, 0.5, 0.25} (f=1.0 keeps all others), with 3 random panels per f (seeds 0-2).
- **Targets (fixed rule, set before running)**: the 8 non-nuclear markers per crop with highest across-patch variance of patch means (model-independent).
- **Splits**: spatial 4-fold CV on the patch grid (column stripes of 4 patches), with training patches within 1 patch of any test patch dropped. Out-of-fold Pearson r pooled over folds. Crops are never mixed (3 images only; no cross-crop claim).
- **Models and baselines**: (a) VirTues-M2 multiplex patch tokens (1024-d) computed from the kept panel only, multiplex-only forward, float32 on CPU, then ridge (RidgeCV, alpha chosen inside training folds). (b) Baseline: ridge on the kept markers' patch-mean intensities. Both are standardised in-fold.
- **Code**: [CODE.md](./CODE.md); upstream repo `bunnelab/virtues-m2` pinned at commit `1621688`; weights HF `bunnelab/virtues-m2` revision `v2` (CC BY-NC 4.0). Because xformers has no macOS build, a pure-torch stand-in (`xformers_shim`) is used; its block-diagonal attention is unit-tested against dense masked attention, and the tokenizer's hard-coded fp16 cast is patched (see `model.py`). I could not compare outputs with a CUDA run, so absolute numbers carry that caveat.

## Metric and success criterion (fixed after the `--quick` pilot, before the full run)

- Per crop, target and f: r(f) = mean over seeds. Degradation Δ(f) = r(f) − r(1.0). Primary quantity: D(f) = Δ_VM2(f) − Δ_base(f); D > 0 means VirTues-M2 loses less.
- **H is supported** if, at f = 0.25, the mean D over targets has a 95% percentile bootstrap CI (5,000 resamples of targets within a crop) that excludes 0 on the positive side **in at least 2 of the 3 crops**. f = 0.5 and 0.75 are secondary and are reported only.
- **H is rejected** if the mean D at f = 0.25 is ≤ 0 or its CI is below 0 in at least 2 crops; otherwise inconclusive.
- Absolute r is reported too. The hypothesis is about degradation, not about VirTues-M2 beating the baseline outright.
- Pilot (`--quick`: crop 1, 2 targets, f ∈ {1, 0.25}, 1 seed) only checked that the pipeline runs; its numbers are not used.

## Results

All numbers: Pearson r of out-of-fold predictions (spatial CV), mean over 8 targets per crop and 3 random panels. Full table: `results/confirmatory/per_run.csv`, `summary.json`; figure `results/e55_marker_completion.png`. CPU, float32, about 2 minutes in total.

**Deviation from the design (found while running).** The repo ships ESM-2 embeddings for only 19 proteins, so crop 3 was restricted to the 13 of its 56 markers that have one (the other 43 would need ESM-2 embeddings generated, which did not fit on the disk). Crops 1 and 2 are unaffected. The criterion, targets rule and splits were not changed.

| Crop | r at full remaining panel (VM2 / baseline) | r at f=0.25 (VM2 / baseline) | D(0.25) mean [95% CI] | D(0.5) mean [95% CI] | D(0.75) mean [95% CI] |
|---|---|---|---|---|---|
| 1 (CyCIF, 17 markers) | 0.653 / 0.682 | 0.530 / 0.380 | +0.178 [+0.108, +0.240] | +0.087 [+0.035, +0.139] | +0.021 [-0.000, +0.042] |
| 2 (CyCIF, 17 markers) | 0.856 / 0.884 | 0.827 / 0.617 | +0.238 [+0.173, +0.308] | +0.037 [+0.004, +0.067] | +0.042 [+0.018, +0.070] |
| 3 (CODEX, 13 markers) | 0.762 / 0.543 | 0.647 / 0.478 | -0.050 [-0.227, +0.120] | -0.003 [-0.170, +0.128] | -0.046 [-0.150, +0.048] |

D > 0 means VirTues-M2 lost less accuracy than the baseline.

## Conclusion

- **Verdict**: H supported under the pre-registered rule (CI above 0 at f = 0.25 in 2 of 3 crops), weakly. Not supported in crop 3.
- **What I learned**:
  - In the two CyCIF crops the baseline degrades steeply (r falls by 0.27-0.30 at 25% of markers kept) while VirTues-M2 tokens barely move in crop 2 (-0.03) and lose 0.12 in crop 1. At the full panel the baseline is slightly better (0.68 vs 0.65, 0.88 vs 0.86), so the encoder's advantage is robustness, not accuracy.
  - In crop 3 (13 markers, many of them close relatives such as CD3/CD4/CD8/CD45/CD45RO) the baseline is already weak at the full panel (r = 0.54), VirTues-M2 is better in absolute terms at every fraction, but the degradation difference is not distinguishable from 0.
  - Caveats that limit the claim: 3 images, spatial CV inside each image only; 8 targets per crop that are not independent (for example CD45 and CD45RO, CD3e and CD4 co-vary), so the bootstrap CIs over targets are probably too narrow; the probe on 1024-d tokens vs a probe on at most 16 raw intensities is not a matched-capacity comparison; and I could not verify the shim and fp32 path against a CUDA run.
- **Progress signal met?**: partly. A panel-removal curve against a non-learned baseline now exists for two panels, and it agrees with the paper's robustness claim. It is too small to rely on for decisions.
- **Next step**: repeat on a labelled spora cohort once there is disk space for it (many tissues, patient-level splits), add a matched-capacity baseline (PCA of the kept markers to the same dimension, and a learned marker-ID embedding without ESM-2), and test panels never seen in pretraining. Logged in the [research-log](../../../research-log.md).

## Learnings ledger

- *Biology*: with correlated lineage markers (CD45/CD45RO, CD3/CD4/CD8), a held-out marker is largely predictable from its relatives, so panel reduction hurts less than the marker count suggests. (new)
- *ML*: a frozen encoder with marker-identity tokens degrades more gracefully than raw mean intensities when the panel shrinks to a quarter, but a raw-intensity ridge is as good or better when the full panel is available. (new)
- *ML*: the repo's inference path needs CUDA-only xformers; a small pure-torch stand-in (unit-tested against dense masked attention) is enough to run the 0.3B model on a CPU in about 1-5 s per crop. (new)
- *ML/ops*: HF's xet downloader can need about twice the file size on disk; `HF_HUB_DISABLE_XET=1` avoids that. (new)

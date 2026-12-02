# panelrobust-mini

Marker completion under panel removal with frozen VirTues-M2 embeddings. Write-up: [E5.5](./README.md).

- `core.py`: q99 normalisation, patch means, target rule, `panel_subset`, spatial-block CV with buffer, `ridge_oof_pearson`, `bootstrap_ci`.
- `model.py`: loads `bunnelab/virtues-m2` (rev `v2`) on CPU in float32; fp16-cast patch; example-crop loader.
- `xformers_shim/`: pure-torch stand-in for the xformers calls used at inference (block-diagonal attention, `unbind`; SwiGLU falls back to the repo's own).
- `scripts/run_e55.py`: the experiment; `--quick` is a pilot. `scripts/spike_load.py`: load-and-forward check.

```bash
uv sync && uv run pytest
git clone https://github.com/bunnelab/virtues-m2 data/virtues-m2 && git -C data/virtues-m2 checkout 162168896433ca2d7217749bf5ae51bf8989a93c
# ~1.2 GB weights; HF_HUB_DISABLE_XET=1 avoids the chunk cache doubling disk use
HF_HUB_DISABLE_XET=1 uv run python -I scripts/run_e55.py --quick
HF_HUB_DISABLE_XET=1 uv run python -I scripts/run_e55.py
```

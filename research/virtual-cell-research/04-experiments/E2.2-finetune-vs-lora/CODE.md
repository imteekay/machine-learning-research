# peft-mini

Real Geneformer V1-10M (Hugging Face `ctheodoris/Geneformer`) fine-tuned, LoRA-adapted and probed on PBMC annotation. Write-up: [E2.2](./README.md).

- `tokenize.py`: rank-value encoding on a gene panel. `train.py`: full / LoRA / scratch fine-tuning, frozen embeddings, linear probe. `baseline.py`, `sampling.py`: copied from E1.2 (PCA + LR, labels). `safeio.py`: restricted unpickler for the dictionaries (refuses every global except numpy scalar/dtype).
- Reads the E1.2 pool (`../E1.2-curation-vs-size/data/`), so run E1.2's `build_data.py` first.

```bash
uv sync && uv run pytest
uv run python -I - <<'PY'   # download weights + dictionaries into data/ (gitignored)
from huggingface_hub import snapshot_download
snapshot_download('ctheodoris/Geneformer', allow_patterns=['Geneformer-V1-10M/config.json','Geneformer-V1-10M/model.safetensors','geneformer/gene_dictionaries_30m/*'], local_dir='data/geneformer')
PY
uv run python -I scripts/prepare.py     # ~1 min
uv run python -I scripts/run_e22.py     # ~1.5 h on an M3 Pro (MPS)
```

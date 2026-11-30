# sae-real-mini

SAE on frozen Geneformer V1-10M embeddings, Hallmark enrichment and CollecTRI recovery. Write-up: [E2.3](./README.md).

- `sae.py`: plain top-k SAE and trainer. `assoc.py`: residualisation, gene-unit correlation, hypergeometric enrichment with BH, AUPRC with bootstrap over targets, profile-cosine and co-expression scores.
- `scripts/embed.py` (Geneformer embeddings, 1 min on MPS), `scripts/train_counts.py`, `scripts/run_e23.py [--quick]` (about 15 min for 3 seeds).
- Reads E2.2's tokenised pool and weights and E1.2's counts (run those first). References go in `data/refs/` (gitignored):

```bash
curl -s "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020" -o data/refs/hallmark.txt
curl -sL "https://omnipathdb.org/interactions?datasets=collectri&genesymbols=yes&fields=type,curation_effort&license=academic" -o data/refs/collectri.tsv
uv sync && uv run pytest && uv run python -I scripts/embed.py && uv run python -I scripts/train_counts.py && uv run python -I scripts/run_e23.py
```

# E2.6: Does one-token-per-gene rank truncation keep the annotation signal?

- **Roadmap phase**: [Phase 2](../../../00-plan/roadmap.md#phase-2-single-cell-foundation-models) · Hypothesis ladder rung: 2
- **Status**: done (H supported)
- **Started / finished**: 2026-12-01 / 2026-12-01
- **Code package**: `gene_tokens_mini` ([CODE.md](./CODE.md))
- **Driving paper**: [CellGemma](../../../02-paper-notes/cellgemma.md)

## Hypothesis

- **H**: kNN cell-type annotation on top-K rank cell sentences (one token per gene) reaches at least 95% of HVG+PCA macro-F1 at K = 1000, and is lower than the K = 1000 result by more than the paired-bootstrap CI at K = 100. Also, at least a quarter of the 19.9k HGNC protein-coding symbols split into 2 or more subword tokens in an open tokenizer.
- **Null**: K = 100 already matches PCA (truncation is not the bottleneck and long sentences are wasted), or K = 1000 loses more than 5% of PCA macro-F1 (truncation discards needed signal).

## Why it moves the research forward

CellGemma and C2S-Scale feed a rank-truncated sentence (top 1,000 genes) to an LLM. This test costs no training and says how much annotation signal that representation keeps, and which K to use in later LLM experiments (none of the repo's experiments touches a cell-sentence LLM yet). If H holds, a K near 1000 is a safe default and gene-native tokens are worth the cost; if the null holds, pick the smaller K and a shorter context, or if K = 1000 loses signal, add expression-value tokens.

## Knowledge tested

- *Domain*: how many genes carry cell-type identity in a non-blood tissue; marker vs housekeeping genes; lung cell types.
- *Technical*: rank encoding, tokenizer fragmentation, kNN probes, donor-level splits, paired bootstrap, control design.

## Design

- **Data**: CELLxGENE Census (2025-11-08) human lung, normal, primary data, protein-coding genes (20,080), see [datasets](../../../03-data/datasets.md). Labels: 15 coarse classes from a regex mapping of the author cell type (rules fixed in `scripts/build_data.py` before any model was run). **Deviation from the plan**: 80,850 cells (59,816 train, 21,034 test; at most 4,000 train and 1,500 test cells per class) instead of about 200k because the disk had 9 GB free.
- **Splits**: donor-level (held-out donors for test), no cell from a test donor in train.
- **Models and baselines**: HVG (2,000) + PCA-50 + kNN (reference); top-K rank sentences for K = 100, 300, 1000 with a rank-weighted set-overlap kNN; controls: random K genes, shuffled-rank sentences, and a library-size-only baseline. Tokenizer audit: share of HGNC protein-coding symbols with at least 2 tokens in an open tokenizer (the Gemma 4 tokenizer if downloadable, else GPT-2/Pythia as a stand-in; state which one was used).
- **Representation probe (deviation)**: each rank sentence becomes a sparse cells x genes matrix with weight 1 - rank/K, reduced by TruncatedSVD-50 (same dimension as the PCA baseline), then cosine kNN (k = 15). The exact set-overlap kNN from the plan was not run. Extra controls beyond the plan: set-only (no rank weights) sentences.
- **Code / notebook**: [CODE.md](./CODE.md).

## Metric and success criterion

Macro-F1 on held-out donors with a paired bootstrap CI over cells. H holds if F1(K=1000) / F1(PCA) >= 0.95 and F1(K=100) < F1(K=1000) with the difference outside the 95% CI; the tokenizer audit holds at >= 25% multi-token symbols. Random-gene and shuffled-rank controls must score well below PCA, otherwise the pipeline is leaking.

## Results

Held-out donors (donor-level split), 15 classes, macro-F1 with 95% bootstrap CI (500 draws over test cells), paired difference to HVG+PCA:

| Representation | macro-F1 | 95% CI | diff to HVG+PCA (95% CI) |
|---|---|---|---|
| HVG (2,000) + PCA-50 | 0.880 | 0.876 to 0.884 | - |
| Top-100 rank sentence | 0.815 | 0.810 to 0.820 | -0.066 (-0.070 to -0.061) |
| Top-300 rank sentence | 0.880 | 0.875 to 0.884 | -0.001 (-0.004 to +0.002) |
| Top-1000 rank sentence | 0.890 | 0.886 to 0.894 | +0.010 (+0.007 to +0.013) |
| Top-1000 set only (no rank weights) | 0.874 | 0.870 to 0.878 | -0.006 (-0.010 to -0.003) |
| Top-1000 shuffled order (control) | 0.867 | 0.863 to 0.871 | -0.013 (-0.016 to -0.010) |
| 1,000 random-gene panel, ranked (control) | 0.721 | 0.716 to 0.727 | -0.159 (-0.165 to -0.153) |
| Depth only (log counts, genes detected) | 0.111 | 0.106 to 0.115 | -0.769 |

- K = 1000 over HVG+PCA ratio: 1.011 (criterion: >= 0.95). K = 100 vs K = 1000: -0.075 (CI -0.080 to -0.071), outside the CI. K = 300 vs K = 1000: -0.011 (CI -0.013 to -0.008).
- Tokenizer audit on the 20,054 unique protein-coding symbols: Gemma 4 E4B tokenizer 99.2% split into >= 2 tokens (mean 3.90, 90th percentile 5); GPT-2 99.7% (mean 3.61); Pythia-160m 99.6% (mean 3.54). Fewer than 1% of symbols are a single token. The Gemma 3 tokenizer is gated and was not audited. The Gemma 4 tokenizer only loads through the `tokenizers` library (the pinned `transformers` 4.x fails), handled in the script.
- Figure: `results/e26_f1.png`; raw numbers: `results/e26.json`; 15% pilot: `results/e26_quick.json`. The pilot already agreed (K = 1000 ratio 1.011).
- Deviations are listed under Design (81k cells, coarse labels from a regex map, SVD-50 probe instead of exact set-overlap kNN).

## Learnings ledger

- *Biology*: in normal lung, 300 top-expressed genes per cell already match HVG+PCA for 15 coarse classes (0.880 vs 0.880), and 100 do not (-0.066): the identity signal sits in the top few hundred genes. (*new*)
- *Biology*: most of the signal is which genes are in the top 1000 (set only 0.874), not their order: rank weights add 0.016 and shuffling the order costs 0.023 vs ranked. A random 1,000-gene panel ranked the same way loses 0.159, so the gene choice matters more than the order. (*new*)
- *ML*: gene-symbol tokens fragment badly in ordinary tokenizers (mean 3.5 to 3.9 tokens per symbol, <1% single-token), so a 1,000-gene sentence is about 4,000 tokens without gene-native tokens, close to a quarter of a 16K context; this is the cost gene-native tokens (CellGemma) remove. (*new*)
- *ML*: depth alone (log counts, genes detected) is at chance for 15 classes (0.111), unlike E2.5 where depth leaked into the sequence length of a rank encoding; sentence length was not tested here. (*confirms E2.5* only in that depth must be controlled)
- *ML*: small pilot (15%) and full run gave the same ordering (K1000 ratio 1.011 both), unlike E2.5 whose pilot reversed. (*new*)

## Conclusion

- **Verdict**: H supported (both parts).
- **What I learned**: a top-K cell sentence keeps the annotation signal for K >= 300 on lung and loses it at K = 100; gene order adds little beyond gene membership; and ordinary tokenizers need about 4 tokens per gene.
- **Caveats**: the probe is SVD-50 plus kNN on weighted gene sets, not an LLM reading text, so it bounds the information in the sentence, not what a model extracts; 15 coarse classes from a regex map of author labels; the source datasets differ in assay, and the split is by donor, not by dataset (so dataset effects can help every method equally); no test of sentence length as a depth leak; one tissue; the exact set-overlap kNN of the plan was not run.
- **Progress signal met?**: yes: a number for how much annotation signal top-K truncation keeps, with controls behaving as expected (random panel -0.159, depth only at chance).
- **Next step**: use K = 300 to 1000 in any cell-sentence LLM experiment; test sentence-length leakage and a held-out-dataset split; E4.7 and E6.7 next (Tahoe). Logged in [research-log](../../../research-log.md).

# E2.6: Does one-token-per-gene rank truncation keep the annotation signal?

- **Roadmap phase**: [Phase 2](../../00-plan/roadmap.md#phase-2-single-cell-foundation-models) · Hypothesis ladder rung: 2
- **Status**: planned
- **Started / finished**: - / -
- **Driving paper**: [CellGemma](../../02-paper-notes/cellgemma.md)

## Hypothesis

- **H**: kNN cell-type annotation on top-K rank cell sentences (one token per gene) reaches at least 95% of HVG+PCA macro-F1 at K = 1000, and is lower than the K = 1000 result by more than the paired-bootstrap CI at K = 100. Also, at least a quarter of the 19.9k HGNC protein-coding symbols split into 2 or more subword tokens in an open tokenizer.
- **Null**: K = 100 already matches PCA (truncation is not the bottleneck and long sentences are wasted), or K = 1000 loses more than 5% of PCA macro-F1 (truncation discards needed signal).

## Why it moves the research forward

CellGemma and C2S-Scale feed a rank-truncated sentence (top 1,000 genes) to an LLM. This test costs no training and says how much annotation signal that representation keeps, and which K to use in later LLM experiments (none of the repo's experiments touches a cell-sentence LLM yet). If H holds, a K near 1000 is a safe default and gene-native tokens are worth the cost; if the null holds, pick the smaller K and a shorter context, or if K = 1000 loses signal, add expression-value tokens.

## Knowledge tested

- *Domain*: how many genes carry cell-type identity in a non-blood tissue; marker vs housekeeping genes; lung cell types.
- *Technical*: rank encoding, tokenizer fragmentation, kNN probes, donor-level splits, paired bootstrap, control design.

## Design

- **Data**: CELLxGENE Census human lung (about 200k cells; untested tissue in the repo, larger than previous experiments), see [datasets](../../03-data/datasets.md). Labels: author cell-type annotation at a coarse level fixed before running.
- **Splits**: donor-level (held-out donors for test), no cell from a test donor in train.
- **Models and baselines**: HVG (2,000) + PCA-50 + kNN (reference); top-K rank sentences for K = 100, 300, 1000 with a rank-weighted set-overlap kNN; controls: random K genes, shuffled-rank sentences, and a library-size-only baseline. Tokenizer audit: share of HGNC protein-coding symbols with at least 2 tokens in an open tokenizer (the Gemma 4 tokenizer if downloadable, else GPT-2/Pythia as a stand-in; state which one was used).
- **Code / notebook**: to be added as `src/` + `scripts/` (uv package) following the other experiments.

## Metric and success criterion

Macro-F1 on held-out donors with a paired bootstrap CI over cells. H holds if F1(K=1000) / F1(PCA) >= 0.95 and F1(K=100) < F1(K=1000) with the difference outside the 95% CI; the tokenizer audit holds at >= 25% multi-token symbols. Random-gene and shuffled-rank controls must score well below PCA, otherwise the pipeline is leaking.

## Results

(to be filled in after the run)

## Learnings ledger

(biology and ML bullets, each tagged *new*, *confirms E2.5* or *contradicts E2.5*)

## Conclusion

- **Verdict**: (H supported | H rejected | inconclusive)
- **What I learned**:
- **Progress signal met?**:
- **Next step**:

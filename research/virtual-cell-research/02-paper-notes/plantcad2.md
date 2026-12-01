# PlantCAD2: long-context plant DNA language model and its zero-shot benchmark

> PlantCAD2 authors (Cornell). bioRxiv 10.1101/2025.08.27.672609 (v4), also Cell Genomics 2026. [Preprint](https://www.biorxiv.org/content/10.1101/2025.08.27.672609) · [Zero-shot leaderboard](https://huggingface.co/spaces/plantcad/plantcad2-zeroshot-leaderboard)

Conventions: **(paper)** = stated in the verbatim text read; **(code)** = read from the repo; **(my take)** = my own inference. Only about 20% of the full text (39,922 of 198,084 characters) was read verbatim; the leaderboard Space did not render. Anything from the unread 80% is excluded or flagged.

- **Roadmap phase(s)**: [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: skimmed (about 20%)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: a family of plant gLMs (88M, 311M, 694M) pretrained on 65 angiosperm genomes, 8,192 bp context, single-nucleotide tokens; also the source of a 20-task zero-shot leaderboard reused by Botanic-1.
- **Why it matters**: its leaderboard is one of the third-party benchmarks in the [post](./genomic-language-benchmarking-livingmodels.md).
- **Main claim (paper, abstract)**: zero-shot beats Evo2 on 10 of 12 tasks; fine-tuned beats AgroNT (1B) on seven cross-species tasks; maize accessibility AUPRC 0.587 to 0.711 with longer context.

## 2. Problem it solves

Plant genomes are large, repetitive and long-range; existing gLMs were trained mostly on animal or microbial DNA or use short context.

## 3. Method

(paper) Single-nucleotide tokenisation, 8,192 bp context, three sizes (the abstract says 676M; the full text gives 694M for PlantCAD2-L).

## 4. Data

65 angiosperm genomes for pretraining. Zero-shot sets: Andropogoneae (sorghum, 34 genomes), Poaceae phyloP (325 genomes, coding regions), Solanaceae (potato SNPs; family excluded from pretraining).

## 5. Evaluation and results

- Andropogoneae AUROC: PlantCAD2-M 0.708 vs Evo2 0.691; PlantCAD2-L 0.73.
- Poaceae phyloP: Evo2 better on non-TIS sites; on TIS sites Evo2 drops to AUROC 0.534 while PlantCAD2 gets 0.632-0.670.
- Solanaceae: PlantCAD2 beats Evo2 and GPN.
- Baselines: PlantCAD, GPN, Evo2-7B. AgroNT excluded from zero-shot because of k-mer tokenisation.
- The leaderboard (20 tasks, mean percentile rank) is described in the [post note](./genomic-language-benchmarking-livingmodels.md); I could not view it.

## 6. Critical analysis

- Limitations (paper): Evo2 is unidirectional and scored by likelihood, so the comparison is not fully like-for-like.
- Weaknesses I see (my take): zero-shot baselines are unmatched (GPN and PlantCAD at 512 bp, Evo2 much larger); I could not verify the species-overlap and homology-deduplication handling between pretraining and test sets (unread portion), so leakage across close species is an open question to check, e.g. maize appears in pretraining for the junction task.
- What would change my mind: methods text showing orthology-aware deduplication and held-out-species splits for every headline task.

## 7. Relevance to my research

- Hypothesis worth testing: a trivial baseline (most-frequent stop codon; k-mer) vs gLM LLR on the masked start/stop/splice tasks. The post reports a majority-stop baseline at 0.466 that beats every model on maize stop codon.

## 8. Related work

[causal-variants-botanic1-benchmark](./causal-variants-botanic1-benchmark.md), [dnallmmark](./dnallmmark.md), [survey-transformers-genome-language-models](./survey-transformers-genome-language-models.md).

## Resources

- [Preprint](https://www.biorxiv.org/content/10.1101/2025.08.27.672609) · [Cell Genomics](https://www.cell.com/cell-genomics/fulltext/S2666-979X%2826%2900191-6) (not read) · [Leaderboard](https://huggingface.co/spaces/plantcad/plantcad2-zeroshot-leaderboard) (not read)

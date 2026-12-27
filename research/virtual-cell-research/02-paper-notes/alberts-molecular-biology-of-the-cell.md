# Alberts, Molecular Biology of the Cell: the biology reference for gene regulation, chromatin, signaling and cancer

> Alberts B., Heald R., Johnson A., Morgan D., Raff M., Roberts K., Walter P. *Molecular Biology of the Cell* (7th ed., W. W. Norton, 2022). Textbook, no PDF kept. Roadmap resource: [Phase 0 readings](../00-plan/roadmap.md#readings).

Conventions: **(paper)** = stated in the source; **(code)** = read from the repo; **(my take)** = my own inference. This is a textbook, so **(paper)** means "standard textbook content, written from my background knowledge of the chapter structure, not re-checked against the book". Nothing here is a numerical claim.

- **Roadmap phase(s)**: [Phase 0](../00-plan/roadmap.md#phase-0-foundations)
- **Status**: skimmed (chapter map and reading plan; not a chapter-by-chapter read)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Cell function is set by regulated gene expression, chromatin state, signaling and the cell cycle. **(paper)**
- **Gap (not known)**: For an ML reader, which chapters give the minimum vocabulary to read the virtual-cell papers. **(my take)**
- **Approach**: pick chapters by the roadmap's Phase 0 biology concepts. **(my take)**
- **Results**: a reading map (below). **(my take)**
- **Implications**: read ~5 chapters closely, skim the rest. **(my take)**

## 1. TL;DR

- **What**: the standard cell-biology textbook.
- **Why it matters for the virtual cell**: every modeling assumption (RNA as proxy for state, GRN edges as causal, ATAC as "can respond") is a biology claim. The book is where to check whether the claim is true.
- **Main claim**: none; it is a reference.

## 2. Problem it solves

ML readers of scRNA-seq papers lack a shared vocabulary for chromatin, signaling and cell cycle, and misread what a model predicts.

## 3. Chapter map for this roadmap

| Roadmap concept | Chapters (7th ed. numbering approximate) | What to extract |
| --- | --- | --- |
| Central dogma, RNA processing | 6 (DNA to protein), 7 (control of gene expression) | mRNA is not protein: translation rate and decay add a layer RNA-seq cannot see |
| Transcriptional regulation, TFs, enhancers | 7 | combinatorial TF control, enhancer-promoter looping, cooperativity: why GRN edges are context-dependent |
| Chromatin | 4 (chromosomal DNA and chromatin), 7 | nucleosomes, histone marks, pioneer factors: accessibility is permissive, not instructive |
| Cell cycle | 17 | cell-cycle state is a large confounder of expression |
| Signaling | 15 | receptors, kinase cascades, cytokines: how a drug becomes a transcriptional change |
| Cancer | 20 | hallmarks, clonal evolution, resistance: heterogeneity inside a tumor |
| Immunity | 24 | innate vs adaptive, T/B/NK/myeloid: the immune compartment in the TME |
| Methods | 8 (analyzing cells, molecules and systems) | what each assay measures and misses |

## 4. Data

None.

## 5. Evaluation and results

Not applicable. As a check, the Phase 0 exit items ("explain what an ATAC peak is", "why a knockout's effect can depend on chromatin") should be answerable from chapters 4 and 7 alone.

## 6. Critical analysis

- Limitations (paper): written for general cell biology, almost no single-cell or computational content. **(paper)**
- Weaknesses I see: it does not tell you what scRNA-seq artifacts (dropout, ambient RNA) do to these concepts; use [Single-cell best practices](https://www.sc-best-practices.org) for that. **(my take)**
- What would change my mind: if a concept in a paper note still cannot be explained after the chapters above, the gap is in a specialized source, not in this book.

## 7. Relevance to my research

- Supports the Master's H1 reasoning: chromatin (ch. 4, 7) is the "context" that constrains which TF knockouts can matter.
- Hypotheses worth testing: *knockouts of pioneer factors move more ATAC peaks than knockouts of non-pioneer TFs of equal expression* (needs Perturb-multiome, see Phase 3, [E3.1](../04-experiments/multiomics-chromatin/E3.1-atac-regulatory-info/README.md)).

## 8. Related work

[biology-of-the-cell.md](../01-foundations/biology-of-the-cell.md) is the ML-oriented digest that sits on top of this textbook.

## Resources

- Book site: https://www.wwnorton.com/books/9780393884821

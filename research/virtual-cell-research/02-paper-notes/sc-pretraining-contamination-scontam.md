# scContam: auditing pretraining contamination in single-cell foundation model benchmarks

> Sarwan Ali. *Auditing pretraining contamination in single-cell foundation model benchmarks*. arXiv 2607.20572v1 [q-bio.GN] (2026-07-21; CC BY-NC-SA 4.0; preprint). [arXiv](https://arxiv.org/abs/2607.20572) · Code: none stated on the arXiv page

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. **Read from the arXiv abstract page summary only (no full text/PDF opened); numbers are those on that page. Which three scFMs and which four scIB benchmarks were not fully named there.**

- **Roadmap phase(s)**: Cross-cutting (evaluation science and trust); touches [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: scContam, a per-cell audit combining a MinHash gene-set fingerprint against the pretraining corpus with a loss-based membership inference attack (MIA-scFM). (paper)
- **Why it matters for the virtual cell**: Zero-shot scFM benchmarks reuse the public repositories the models were pretrained on, so "generalization" may be exposure. Leakage and split design are core evaluation-science issues. (paper; my take on relevance)
- **Main claim**: Benchmarks like PBMC 3k and the CELLxGENE pancreatic islet atlas show large overlap with Genecorpus-30M; post-cutoff AIDA v2 and Tahoe-100M show none; production scFMs resist instance-level memorization but distributional contamination needs separate detection. (paper)

## 2. Problem it solves

Pretraining corpora (tens of millions of cells from public repositories) overlap with widely used integration benchmarks (scIB), making zero-shot results possibly reflect exposure. No per-cell audit existed. (paper)

## 3. Method

1. Fingerprint signal: MinHash gene-set fingerprint per cell vs the explicit pretraining corpus (Genecorpus-30M), with per-cell p-values. (paper)
2. MIA-scFM: loss-based membership inference. (paper)
3. Controlled re-pretraining under three regimes (regularized, mildly overfit, aggressively overfit). (paper)
4. Donor-matched, within-cell-type comparison of embeddings of contaminated vs clean cells, permutation tests, three architectures. (paper)

## 4. Data

Benchmarks: PBMC 3k, CELLxGENE human pancreatic islet atlas, AIDA v2, Tahoe-100M (four scIB benchmarks and three scFMs per the abstract; not all named in what I read). Corpus: Genecorpus-30M. AIDA is the post-cutoff negative control. (paper)

## 5. Evaluation and results

- Fingerprint p < 0.05: 80.4% of PBMC 3k cells, 77.0% of islet-atlas cells; 0% for AIDA v2 and Tahoe-100M. (paper)
- MIA-scFM AUROC: 0.494 (regularized), 0.690 (mildly overfit), 0.881 (aggressively overfit); rises with capacity-to-data ratio. (paper)
- Contaminated cells embed more tightly than donor-matched clean cells; permutation p = 0.030, 0.014, < 0.002 across three architectures. (paper)
- No scFM baseline-accuracy comparison reported on this page; the paper is an audit, not a performance benchmark.

## 6. Critical analysis

- Limitations (paper): not stated on the page I read.
- Weaknesses I see (my take): single author, preprint; MinHash overlap shows data-level overlap, not that results are inflated (that link rests on the embedding-tightness test). The "Blind baselines beat MIA for foundation models" critique (arXiv 2406.16201) warns that MIA results can reflect distribution shift between member and non-member sets, which is a concern here since post-cutoff sets differ in time and protocol (I only saw that paper's abstract-level summary). The 0.494 AUROC at regularized training supports "no instance memorization" only for the settings tried.
- What would change my mind: a full-text check showing the null control (AIDA) matched on tissue/protocol, and a benchmark-score drop when contaminated cells are removed.

## 7. Relevance to my research

- Relation (my take): any zero-shot scFM claim in my roadmap (Phase 2) and any Tahoe/VCC-based perturbation claim should be audited; Tahoe-100M being post-cutoff for Genecorpus-based models is useful.
- Hypotheses worth testing:
  1. Fingerprint-audit CELLxGENE Census subsets vs scGPT/Geneformer corpora lists; falsifiable: embedding-quality (scIB bio-conservation) is no different on high-overlap vs low-overlap cells after donor/cell-type matching.
  2. Compare zero-shot cell-type annotation accuracy of a public scFM on a pre-cutoff vs a post-cutoff dataset of the same tissue; falsifiable: no gap beyond what a PCA baseline shows.
  3. Run a blind baseline (a classifier on metadata/sparsity only) against the MIA-scFM scores; falsifiable: if the blind baseline reaches comparable AUROC, the MIA is not measuring memorization.

## 8. Related work

[sc-count-matrix-privacy-leakage](sc-count-matrix-privacy-leakage.md); [zero-shot-scfm-limitations](zero-shot-scfm-limitations.md); [batch-effects-scfm-barrier](batch-effects-scfm-barrier.md); [tahoe-100m](tahoe-100m.md); Blind Baselines Beat Membership Inference Attacks for Foundation Models (arXiv 2406.16201).

## Resources

- https://arxiv.org/abs/2607.20572

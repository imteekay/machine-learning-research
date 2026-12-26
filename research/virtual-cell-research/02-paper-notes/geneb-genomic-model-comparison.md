# GENEB: why genomic foundation models are hard to compare (40 models, 100 tasks)

> Ledneva D, Nuridinov M, Kuznetsov D. *GENEB: Why Genomic Models Are Hard to Compare*. arXiv 2606.04525 (v1 3 Jun 2026, v4 5 Aug 2026; accepted to ICML 2026 per arXiv comments). DOI [10.48550/arXiv.2606.04525](https://doi.org/10.48550/arXiv.2606.04525) · [abs](https://arxiv.org/abs/2606.04525) · Code/data: none linked on the arXiv page (paper says it plans a Hugging Face release)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models) (evaluation of foundation models)
- **Status**: skimmed (abstract plus the first ~100k of ~289k characters of the v4 HTML; appendices C, D, F and parts of B were not read)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: a probing benchmark of frozen embeddings from 40 genomic foundation models on 100 tasks in 13 categories. **(paper)**
- **Why it matters**: it tells us which DNA encoder to pick for FW2 and warns against trusting one aggregate leaderboard. **(my take)**
- **Main claim**: aggregate rankings are unstable across categories; scale gives modest, inconsistent gains; architecture and pretraining-data alignment often matter more. **(paper)**

## 2. Problem it solves

Benchmarks are fragmented with incompatible protocols, so superiority claims are not comparable. GENEB uses one probing protocol including few-shot regimes. **(paper)**

## 3. Method

Frozen embeddings, mean pooling, logistic regression (max_iter 1000; MLP probe checked in an appendix), 1-shot / 10-shot / full-data, five seeds (13, 17, 42, 123, 997); tasks over 10^5 sequences subsampled. Primary metric MCC, macro-averaged over categories (micro is biased to histone and promoter tasks). **(paper)**

## 4. Data

- 13 categories: histone modifications (30 tasks), promoters (22), enhancers, mouse enhancers, regulatory, TF binding, chromatin accessibility, DNA methylation, splice sites, lncRNA, coding/non-coding, species classification, virus/phage. **(paper)**
- Task sources are existing benchmarks (Nucleotide Transformer tasks, GUE/GUE+, Genomic Benchmarks, BEND, DNALongBench cited); the per-task mapping is in Appendix B (not read). **(paper)**
- Models named include Evo-1-131k, Enformer, NT variants, DNABERT-2, HyenaDNA, Caduceus, GENA-LM, GenomeOcean, MutBERT, eccDNAMamba, GENERator, LucaOne and others. I saw about 33 of the 40 names; the full list (Appendix C) was not read.
- Availability: no repository on the arXiv page; the paper says it "plans to release" on Hugging Face. **(paper)**
- No cancer, clinical or cfDNA tasks in the text I read. Disease-relevant tasks (distal eQTL, enhancer-promoter, 3D contacts, locus expression) were considered and excluded. **(paper)**

## 5. Evaluation and results

- Scale: Spearman 0.573 (log params vs macro-MCC), 0.694 without Evo-1-131k; 25 cases where a model at least 5x smaller wins (MutBERT 86M beats eccDNAMamba 537M by +0.110). **(paper)**
- Encoders beat decoders in all six matched pairs; multi- vs human-only pretraining +0.018 overall and +0.076 on chromatin accessibility. **(paper)**
- Few-shot: macro-MCC 0.488 (full), 0.253 (10-shot), 0.106 (1-shot); the full-data winner changes under 10-shot in 8 of 13 categories. 28 of 100 tasks have mean MCC below 0.35 (4mC methylation, plant lncRNA). **(paper)**

## 6. Critical analysis

- Limitations (paper): few long-range (over 10 kb) tasks; noisy tasks; incomplete model coverage; almost no prokaryote/virus tasks; linear probing may underestimate fine-tuning; pooling and tokenization not disentangled.
- Weaknesses I see (my take): the text I read has inconsistencies (a "66 of 88 tasks" figure against 100 total; a garbled "1212 of 1313 categories"; a conclusion about "the state-space alternative" while several SSMs are evaluated), so check the final version before citing numbers. Mean-pooled linear probes may not reflect how a sequence embedding is used in a fusion model.
- What would change my mind: the released code reproducing the rankings.

## 7. Relevance to the multimodal diagnostic proposal

See [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **FW2 (sequence encoder)**: main use. Pick the encoder per task category rather than by size; include a small encoder baseline; report few-shot curves; MCC macro-averaged.
- **E3**: nothing on interpretability. **E1, E2, E4**: no cohort or cancer data, so only the protocol lessons (category-aware reporting, rank instability) transfer.
- **E0, FW3**: not informed.
- Hypothesis: H: in the proposal's cfDNA/sequence task, an 86M encoder is within 0.03 MCC of a 500M+ model under linear probing. Null: the larger model wins by more than 0.05.

## 8. Related work

BEND, GUE, Nucleotide Transformer benchmark, Genomic Benchmarks, DNALongBench (cited by the paper). Not read: follow-up critiques (not searched).

## Resources

- arXiv HTML: https://arxiv.org/html/2606.04525v4 · PDF: https://arxiv.org/pdf/2606.04525

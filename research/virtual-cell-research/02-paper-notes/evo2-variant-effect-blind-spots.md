# Evo 2 blind spots: codon bias, tRNA context sensitivity and mitochondrial variants

> Mathur V., Sachidanandam R. *Benchmarking DNA Foundation Models: Biological Blind Spots in Evo2 Variant-Effect Predictions* (the bioRxiv version is titled "...Prediction"). bioRxiv DOI [10.64898/2026.03.10.710786](https://doi.org/10.64898/2026.03.10.710786) (version posted 3 Nov 2026, CC-BY 4.0, not peer reviewed) · NeurIPS 2026 workshop poster (ICBINB: Failure Modes of AI in Biology): https://neurips.cc/virtual/2026/169439 · OpenReview forum https://openreview.net/forum?id=OfXzf1Qcpo (blocked by browser verification) · Code: none seen

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: read (bioRxiv PDF text through Results and Discussion 5.5; supplementary tables and the last Discussion sections not read). There is no arXiv version that I could find, despite the request; the full text is the bioRxiv PDF.
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: (paper) Controlled tests of Evo 2 on the human mitochondrial genome and nuclear NUMTs: variant scoring, codon usage, transitions versus transversions, tRNA context permutation, gene completion, conservation correlation.
- **Why it matters for the virtual cell**: (my take) It is a warning that DNA-LM likelihood scores can track sequence regularity and flanking context rather than function, which affects any downstream use of Evo 2 embeddings.
- **Main claim**: (paper) Despite aggregate mitochondrial AUROC 0.927, Evo 2 has blind spots; cyclically permuting tRNA positions (a biologically null change) dropped sensitivity on pathogenic tRNA variants from 66.7% to 19.4%.

## 2. Problem it solves

(paper) Aggregate VEP metrics (AUROC) hide failure modes; no controlled benchmarks test whether models respect known biological constraints.

## 3. Method

(paper) Evo 2 queried through NVIDIA's hosted `evo2-40b` endpoint (NVCF; greedy decoding for completion, `/forward` logits for scoring). Variant score is the difference in mean log-likelihood between alt and ref windows (512 bp flanks by default); Youden threshold calibrated on a 70% split and tested on the remaining 30%. So the 40B model was used; other sizes were not tested in what I read. The paper also cites DNABERT-2 in its abstract but I saw no DNABERT-2 benchmark.

## 4. Data

(paper) Mitochondrial variants: 135 pathogenic (MITOMAP, ClinVar pathogenic/likely pathogenic) and 652 benign (ClinGen frequency data, ClinVar high-confidence benign); 236 in the test split. Reference: rCRS NC_012920.1, GRCh38. Codon bias on 3 human, 2 yeast, 2 E. coli genes. NUMT: a single 5.8 kb chr1 NUMT. Conservation: a 250 bp region of 12S rRNA. Gene completion: mitochondrial genes of 10 species (371 genes).

## 5. Evaluation and results

All (paper):

- Pathogenicity: TPR 90.2%, TNR 84.6%, balanced accuracy 87.4%, AUROC 0.927 at 512 bp flanks. Missense: all 19 pathogenic found, but 10 of 28 benign missense (35.7%) called pathogenic; D-loop benign specificity worst (34.9% called pathogenic); RNA variants sensitivity 80%.
- Context length: balanced accuracy 0.808 at 64 bp, 0.874 at 512 bp, 0.722 at 4096 bp and 0.727 at 8192 bp; AUROC 0.797 at 8192 bp. Performance drops with longer flanks, despite the model's 1 Mb training.
- tRNA permutation: sensitivity 66.7% (48/72) to 19.4% (14/72); specificity 76.6% to 93.8%; McNemar p = 8.6e-8.
- Start/stop codons: all 26 start-codon-preserving mitochondrial swaps called pathogenic; 4 of 7 stop-preserving.
- Transitions: most probable non-reference base at 57.6% of D-loop positions versus 93.2% of observed variants (41/44) being transitions.
- Codon usage: total-variation distance to gene-local usage 0.113 for HSPA1A; generated codons absent from the real gene appear at non-zero frequency.
- NUMT: at every prefix length Evo 2's continuation matched mtDNA marginally better than the NUMT itself.
- Conservation: Spearman rho 0.77 with PhyloP over 250 bp, but local conservation peaks not tracked.
- Gene completion: mean base accuracy 86.2%; human 95.5% versus other species 69.2-90.1%, which the authors read as training-data bias.

## 6. Critical analysis

- **Limitations (paper)**: the authors themselves flag that start/stop results are confounded by conservation and overlapping reading frames, so some pathogenic calls may be correct.
- **Weaknesses I see (my take)**:
  - First author's affiliation is a high school and the work is a workshop-poster preprint, not peer reviewed; the effect sizes may be real but the evidence is thin.
  - Tiny datasets: 135 pathogenic variants overall, 72 tRNA pathogenic variants, one NUMT, three human genes. No confidence intervals on AUROC. The threshold was selected on a split of the same small set.
  - The tRNA permutation changes flanks of *all* tRNAs at once; the mitochondrial genome is atypical (compact, tRNA-punctuated, special code), so generalisation to nuclear cfDNA is not shown. The permuted flanks are also not natural sequences, so the drop may mean out-of-distribution context, not "spurious sensitivity".
  - Only the 40B model through a hosted API; no comparison with other DNA models, so "blind spots in Evo 2" is not shown to differ from other models. Evo 2's own paper reported its evaluations on nuclear human variants, not mtDNA.
  - Mitochondrial variants are rare in the Evo 2 training distribution (reference-based, multi-species); this is an out-of-distribution test.
- **What would change my mind**: replication with confidence intervals, on 7B, on nuclear tRNA/ncRNA variants, and with a flank-matched control.

## 7. Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **FW2 (sequence encoder on cfDNA fragments)**: it supports adding a context-invariance control: embed the same fragment with different (including shuffled or permuted) flanking context and check that the embedding or prediction barely moves. If cfDNA fragments are embedded with a window of reference flank, results could depend on that choice. Also shows that likelihood-based scoring is a weak proxy for function; FW2 uses embeddings, not likelihoods, so the paper does not directly refute the plan. (my take)
- **E3 (interpretability)**: a template for causal "null manipulation" tests (a change that biology says should not matter) that belong in the proposal's confounder and intervention stages.
- **Compute**: the authors used the NVIDIA-hosted 40B API, which avoids local hardware but sends sequences to a third party; for patient-derived cfDNA this is a governance issue (see [evo2.md](evo2.md)). No code released that I saw.

## 8. Related work

[Evo 2](evo2.md), [genomic LM benchmarking](genomic-language-benchmarking-livingmodels.md), [DNALLM-Mark](dnallmmark.md), [Enformer across individuals](sasse-2023-enformer-per-individual.md).

## Resources

- bioRxiv PDF (not stored): https://www.biorxiv.org/content/10.64898/2026.03.10.710786.full.pdf
- NeurIPS page: https://neurips.cc/virtual/2026/169439 ; ScienceCast listing: https://sciencecast.org/casts/x6zgupnkabyh
- Not accessed: OpenReview page and reviews, supplementary tables S1-S5, code.

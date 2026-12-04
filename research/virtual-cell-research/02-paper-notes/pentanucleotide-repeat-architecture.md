# Pentanucleotide repeats: population variability marks the loci that cause disease

> *The genetic architecture of pentanucleotide repeat variation* (full title truncated in the PDF file name; the extracted text does not repeat it, so the exact title and author list were not recorded). The American Journal of Human Genetics 113, 2385–2397 (2026). [PDF](../papers/The-genetic-architecture-of-pentanucleotide-repeat.pdf) · DOI: not captured · Code: none seen

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md) (non-coding variation and sequence-resolved genomics), [Phase 6](../00-plan/roadmap.md) (prioritising candidate loci). Peripheral.
- **Status**: read (summary, results through Figure 2 and the start of Figure 3, the full discussion and limitations; figures and supplement not seen)
- **Read on**: 2026-12-04

## 1. TL;DR

- **What**: 47,952 pentanucleotide tandem repeat (PNTR) loci genotyped in 543 PacBio HiFi genomes (All of Us, five ancestry superpopulations) with TRGT, and validated in 500 Oxford Nanopore genomes (1000 Genomes long-read consortium) with Medaka-Tandem. Base-pair-resolved decomposition gives length and motif for 83.1 million alleles. **(paper)**
- **Why it matters for the virtual cell**: a model of the non-coding genome, or of a patient cell, sees a repeat as a length. Here the pathogenic signal sits in the **sequence** (non-reference motif and interruptions) and in **haplotype background**, and sequence-resolved calls expose 37.5% (HiFi) to 132.8% (ONT) more allele states than length alone. Any representation that collapses a repeat to a count discards what separates pathogenic from benign.
- **Main claim**: the 11 known disease PNTR loci are extreme outliers in repeat-length variability (all above the 98th percentile), in their largest alleles (all above the 99.35th percentile of the 99.9th-percentile length) and in motif diversity, in a general-population cohort not ascertained for disease. **(paper)**

## 2. Problem it solves

Eleven neurological disorders (FAME types, SCA10/31/37, RFC1/CANVAS) arise from PNTR expansions with non-reference motifs, yet no population-scale sequence-resolved reference existed to interpret repeat alleles seen in long-read clinical data or to prioritise new candidate loci.

## 3. Method

Genotype the TRExplorer v1 catalog with TRGT (HiFi) and Medaka-Tandem (ONT); decompose each allele into motifs; compute per-locus length SD, 99.9th-percentile length, number of distinct motifs; test known disease loci against genome-wide rank; resolve haplotypes with physically phased ONT chromosomes (748) and a 50.6 kb LD block at *SAMD12*. **(paper)**

## 4. Data

All of Us CDR v8 HiFi genomes (median 32×) and 1000 Genomes ONT genomes (median 35×); 41,150 callable loci (HiFi) and 41,102 (ONT); 97.6% (HiFi) and 96.1% (ONT) of expected diploid calls recovered, median depth 15 reads per allele. Controlled-access (All of Us), not accessed by me. **(paper)**

## 5. Evaluation and results

- Catalog features do **not** distinguish disease loci: motif classes (AAAAC, AAAAT, AAAAG make up 76% of loci), genic location (66.7%) and Alu overlap (~57% overlap transposable elements) look the same for the 11 disease loci as for the rest. **(paper)**
- Within 28,910 genic loci: length SD above the 98th percentile for all 11 (chance probability stated as 2 × 10⁻¹⁹); 99.9th-percentile length above the 99.35th percentile for all 11 (9 × 10⁻²⁵). **(paper)**
- Motif diversity is rare: only 404 of 28,910 genic loci (1.4%) show any, but 9 of the 11 disease loci are among them (58-fold enrichment, hypergeometric p = 1.0 × 10⁻¹⁵). *RFC1* has the most. **(paper)**
- Length and sequence are coupled: discrete length classes map to specific motif or interruption configurations at 55.7% of the most length-variable loci (e.g., *YEATS2*, *SAMD12*). **(paper)**
- At *SAMD12*, one common haplotype (H1) carries nearly all length and sequence variability; the same concentration appears at *RFC1*, *BEAN1* and *DAB1*. **(paper)**

## 6. Critical analysis

- Limitations (paper): variation is a lower bound; HiFi and ONT cohorts are different people and genotyping tools, so cross-platform replication is not same-sample; haplotype blocks are multi-ancestral consensus; the prioritisation is anchored on known loci, all of which carry a reference pentanucleotide motif, so it may miss other architectures.
- Weaknesses I see (my take): (1) the chance probabilities (10⁻¹⁹ to 10⁻²⁵) assume independent loci and a uniform null over ranks, and the 11 loci were identified because they are variable and long-read-tractable, so ascertainment of *known* loci may itself favour variable loci; (2) 11 positives cannot give a calibrated classifier, and the paper stops at enrichment, with no held-out locus prediction; (3) the "haplotypes with variability seed future expansions" idea is hypothesis, not tested here; (4) the SAMD12 EAS/SAS expansion pattern is called preliminary by the authors.
- What would change my mind: a prospective test, where loci ranked by population variability alone are checked against newly reported repeat-expansion disorders.

## 7. Relevance to my research

- Proposal hypotheses: it supports the Master's idea that context beyond a local sequence view carries signal (here, haplotype background and motif composition), and argues for sequence-resolved, not length-only, inputs to any model of the non-coding genome.
- Hypotheses worth testing:
  1. **(untested domain first)** Rank the 28,910 genic PNTR loci by length SD, top-length and motif diversity (the paper's published metrics) and test whether a *sequence-based* model's predicted regulatory-effect magnitude at the repeat (an AlphaGenome-class model, see [alphagenome.md](./alphagenome.md)) adds anything over those population metrics for separating the 11 known loci. Falsified if the population metrics alone already give near-perfect ranking.
  2. For a repeat-aware tokenizer, test whether a model given motif-resolved alleles beats one given repeat count only at predicting expression of the host gene across individuals with long-read data. Falsified if counts alone match it.

## 8. Related work

HTT and FMR1 interruption effects on instability; a coalescent analysis of TR mutation rates in long-read pangenome assemblies (cited by the authors); the TRExplorer catalog.

## Resources

- Primer: [human-genetics-and-variant-effects.md](../01-foundations/human-genetics-and-variant-effects.md)

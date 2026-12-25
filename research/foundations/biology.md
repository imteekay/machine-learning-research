# Biology foundations for the multimodal cfDNA thesis

Starting level: high-school biology, more than ten years ago. Goal: read a cfDNA, methylation, cfRNA or proteomics paper and know what was measured, what could go wrong, and what the claim does and does not show. How the graph was derived and how to study a node: [README](./README.md).

Answers are from general knowledge unless a repo note is linked. Approximate numbers are marked "about". Textbook wins over this file.

## Contents

- [The graph](#the-graph)
- [B0 Molecular and cell biology refresher](#b0-molecular-and-cell-biology-refresher)
- [B1 Genetics and variation](#b1-genetics-and-variation)
- [B2 Genomes, sequencing and genomic data](#b2-genomes-sequencing-and-genomic-data)
- [B3 Regulation, chromatin and DNA methylation](#b3-regulation-chromatin-and-dna-methylation)
- [B4 Cell-free DNA and liquid-biopsy biology](#b4-cell-free-dna-and-liquid-biopsy-biology)
- [B5 Cancer biology and early detection](#b5-cancer-biology-and-early-detection)
- [B6 Transcriptomics and cell-free RNA](#b6-transcriptomics-and-cell-free-rna)
- [B7 Proteins and proteomics](#b7-proteins-and-proteomics)
- [B8 Blood, cell types and deconvolution](#b8-blood-cell-types-and-deconvolution)
- [After the thesis path](#after-the-thesis-path)
- [Progress](#progress)

## The graph

```
B0 cell & molecular basics
 ├─ B1 genetics & variation ──────────────┐
 ├─ B2 genomes, sequencing, data ─┐       │
 │                                ├─ B3 regulation, chromatin, methylation
 │                                │        │
 │                                └────────┴─ B4 cfDNA & liquid-biopsy biology  (core of the thesis)
 ├─ B5 cancer biology (needs B1) ──────────┘
 ├─ B6 transcriptomics & cfRNA (needs B3)
 ├─ B7 proteins & proteomics (needs B0; B6 helps)
 └─ B8 blood, cell types, deconvolution (needs B3, B4)
```

Critical path for E0/E1: **B0 → B2 → B3 → B4**, with B1 and B5 in parallel. B6 to B8 come before E3 and E6.

Hour estimates (my guesses; recalibrate after node 2): B0 12, B1 10, B2 15, B3 15, B4 12, B5 10, B6 8, B7 15, B8 8. About 105 hours; at 3h a week that is about 35 weeks, and the critical path B0 to B4 is about 55 hours, or 18 weeks. This fits inside the proposal's first year.

Each node below: why it matters, prerequisites, where to learn, what you can do at the end ("You can"), recall questions, a build task, a transfer task (a real item from the repo), a bridge task, and card seeds.

---

## B0 Molecular and cell biology refresher

**Why.** Everything uses this vocabulary. In particular, cfDNA comes from dying cells, so how DNA is packaged and how cells die decides what the sequencer sees.

**Prerequisites.** None.

**Learn from.**
- *Essential Cell Biology* (Alberts et al.): chemistry of the cell, DNA and chromosomes, DNA replication and repair, gene expression, control of gene expression, cell cycle and death. This is the right level for a first pass.
- For speed, a video course: Khan Academy biology, or MIT 7.01SC (OCW). Both are unchecked here.
- *Molecular Biology of the Cell* (Alberts) as a deeper reference only.

**You can.**
- Draw from memory the path from DNA to protein with every step labeled (replication aside): transcription, pre-mRNA processing (5' cap, splicing, poly-A), export, translation.
- Explain the genetic code and what synonymous, missense, nonsense and frameshift changes do.
- Describe chromosomes, centromeres, telomeres and the cell cycle with its checkpoints.
- Describe apoptosis and necrosis and what each does to DNA.
- Separate *genome*, *exome*, *transcriptome*, *epigenome* and *proteome* and say how each is measured.

### Recall

<details><summary>1. DNA strands are "antiparallel". What does that mean and why does it matter for replication?</summary>

The two strands run in opposite 5'→3' directions. Polymerases only add nucleotides to a 3' end, so one strand (leading) is copied continuously and the other (lagging) in short Okazaki fragments. Each strand serves as the template for a new one (semiconservative replication).
</details>

<details><summary>2. How many codons are there, how many code for amino acids, and why does this give "synonymous" mutations?</summary>

64 codons: 61 code for the 20 amino acids and 3 are stop codons (AUG is both methionine and the usual start). Several codons give the same amino acid (the code is degenerate), mostly differing in the third base, so many single-base changes leave the protein unchanged (synonymous).
</details>

<details><summary>3. Describe how a gene becomes a mature mRNA in a human cell.</summary>

RNA polymerase II transcribes the gene from a promoter into pre-mRNA. The transcript gets a 5' cap, introns are removed and exons joined by the spliceosome (alternative splicing can pick different exons), and a poly-A tail is added. The mature mRNA leaves the nucleus and is translated by ribosomes.
</details>

<details><summary>4. Missense, nonsense and frameshift: what changes, and which is usually the most damaging?</summary>

Missense swaps one amino acid; nonsense creates an early stop codon (truncated protein); a frameshift (insertion or deletion not a multiple of three) rewrites every codon downstream, usually ending in an early stop. Nonsense and frameshift are usually most damaging; missense effects range from none to severe.
</details>

<details><summary>5. What happens to DNA in apoptosis, and why does that matter for cell-free DNA?</summary>

A caspase-activated nuclease cuts the DNA in the linker regions between nucleosomes, so the DNA breaks into pieces protected by nucleosomes. These fragments are released into blood. That is why cfDNA fragment lengths cluster around the nucleosome size.
</details>

<details><summary>6. Why do mature red blood cells contribute essentially no cfDNA?</summary>

They have no nucleus and so no genomic DNA (platelets also lack a nucleus). Their nucleated precursors (erythroid progenitors, megakaryocytes) and the white-blood-cell lineages do contribute.
</details>

<details><summary>7. Same DNA in every cell, different cell types: what explains it?</summary>

Different sets of genes are active, controlled by transcription factors, chromatin state and DNA methylation (B3). The genome is the same; the regulation differs.
</details>

<details><summary>8. Which cell-cycle checkpoint failures are typical of cancer, and why?</summary>

Loss of the G1/S control (for example through TP53 or RB1 loss) lets cells divide with damaged DNA or without growth signals. Cells with damaged DNA keep dividing and accumulate mutations. (More in B5.)
</details>

**Build.** Write a function that translates a DNA string with the codon table. Then, for a random coding sequence of 300 codons, enumerate every possible single-base substitution and classify it as synonymous, missense or nonsense. *Predict first* the fraction of each class, then compute. Tweak: change the sequence's GC content and see whether the fractions move.

**Transfer.** Open the [DELFI note](../virtual-cell-research/02-paper-notes/delfi-cfdna-fragmentation.md). List every biological term you cannot define. Turn them into cards, and re-read the note once B4 is done.

**Bridge.** Read the first section of [biology-of-the-cell.md](../virtual-cell-research/01-foundations/biology-of-the-cell.md) and mark any sentence you now consider imprecise.

**Card seeds.** *Definition:* "What is the difference between an exon and an intron?" *Motivation:* "Why does apoptosis make nucleosome-sized DNA fragments?" *Comparison:* "Missense vs nonsense vs frameshift."

---

## B1 Genetics and variation

**Why.** Variant types, germline versus somatic, population structure (the Brazil ancestry check in E5), clonal hematopoiesis (a cfDNA confounder), and how variant-effect predictors are judged.

**Prerequisites.** B0.

**Learn from.**
- *Introduction to Genetic Analysis* (Griffiths et al.): inheritance, linkage, mutation, population genetics chapters.
- *A Primer of Population Genetics and Genomics* (Hartl): Hardy-Weinberg, drift, selection, structure.
- Visscher et al. 2017, "10 Years of GWAS Discovery", AJHG, for the GWAS logic.
- *Human Molecular Genetics* (Strachan and Read) as a reference.

**You can.**
- Define allele, genotype, dominance, penetrance, linkage disequilibrium.
- Name variant classes (SNV, indel, copy-number variant, structural variant) and their typical sizes.
- Separate germline from somatic variants and say where each shows up in a tumor, in blood and in cfDNA.
- Compute Hardy-Weinberg genotype frequencies and state when the assumptions fail.
- Explain how a GWAS works, why a hit is not necessarily causal, and how ancestry creates false associations.
- Define variant allele fraction (VAF) and say what it implies in a germline, tumor and CHIP context.

### Recall

<details><summary>1. An allele has frequency p = 0.3. What genotype frequencies does Hardy-Weinberg predict?</summary>

With q = 0.7: p² = 0.09 (homozygous for the 0.3 allele), 2pq = 0.42 (heterozygous), q² = 0.49. Assumes random mating, no selection, no migration, no mutation and a large population.
</details>

<details><summary>2. What is VAF, and what is expected for a heterozygous germline variant in a normal cell sample?</summary>

VAF is the fraction of reads at a position carrying the variant allele. A heterozygous germline variant is about 50%. A somatic variant is lower and depends on the fraction of cells carrying it (tumor purity, clonality, copy number).
</details>

<details><summary>3. Why is a GWAS hit not necessarily a causal variant?</summary>

Nearby variants are inherited together (linkage disequilibrium), so the tested variant may only be correlated with the real causal one.
</details>

<details><summary>4. How can differences in ancestry create false associations, and how is that controlled?</summary>

If a trait and allele frequencies both differ between ancestry groups, any allele that differs by group will look associated (population stratification). Fixes: ancestry principal components as covariates, mixed models, matched or restricted samples. Relevant for admixed populations such as Brazil's.
</details>

<details><summary>5. Which variants are in every nucleated cell and which only in a clone?</summary>

Germline variants are in every cell (inherited); somatic variants occur after conception and are only in the clone descended from the cell where they arose (a tumor, or a blood clone).
</details>

<details><summary>6. What is clonal hematopoiesis (CHIP), and why does it confuse cfDNA mutation calling?</summary>

Aging blood stem cells acquire mutations (commonly in genes like DNMT3A, TET2, ASXL1) and expand. Because most cfDNA comes from blood cells, these mutations appear in plasma at low VAF and can be mistaken for tumor mutations. It becomes more common with age.
</details>

<details><summary>7. Name three structural classes of variant and one method that sees each well.</summary>

SNV or small indel: short-read sequencing and variant callers. Copy-number change: read-depth analysis (including low-coverage WGS). Structural rearrangement: paired-end or split-read signals, or long reads.
</details>

<details><summary>8. Why might a model trained mostly on European-ancestry data behave differently on a Brazilian cohort?</summary>

Allele frequencies, linkage structure, and sometimes the baseline of the measured biomarker differ across ancestries. A model may learn ancestry-linked features, so performance can drop or be miscalibrated. This is a dataset-shift question, not proof of bias on its own.
</details>

**Build.** Simulate two ancestry groups with different allele frequencies at 5,000 variants and a trait whose mean differs by group but is not caused by any variant. Run a per-variant regression. *Predict* how inflated the test statistics will be (for example the genomic inflation factor), then add the ancestry covariate and check the fix.

**Transfer.** From the proposal's E5 text, explain in your own words why the ABraOM and Brazilian GWAS resources are only a "dataset-shift check", not cfDNA data.

**Bridge.** In the proposal's risk list, find where confounding by age and cohort is discussed and add one sentence about ancestry stratification if it is missing.

**Card seeds.** *Condition reversal:* "A GWAS hit is likely causal only if ... (what must hold about linkage?)" *Comparison:* "Germline vs somatic variant: where does each appear?" *Definition:* "VAF."

---

## B2 Genomes, sequencing and genomic data

**Why.** cfDNA data are sequencing reads. Fragment length, coverage and mappability come from here, and a pipeline detail can quietly become a batch effect.

**Prerequisites.** B0, B1.

**Learn from.**
- *Genomes* (T. A. Brown): genome organization chapters.
- Repo: [`courses/genomic-data-science/introduction-genomics`](../../courses/genomic-data-science/introduction-genomics/README.md) and [`algorithms-for-dna-sequencing`](../../courses/genomic-data-science/algorithms-for-dna-sequencing/README.md).
- *Bioinformatics Algorithms* (Compeau and Pevzner) for alignment ideas.
- Hands-on: the `samtools` and `pysam` documentation.

**You can.**
- State genome size (about 3.1 billion base pairs), gene count (about 20,000 protein-coding), and that coding exons are only about 1.5% of the sequence.
- Explain the reference genome (GRCh38/hg38), coordinates and annotation.
- Describe Illumina sequencing, reads, paired-end sequencing, fragment length, base quality (Phred) and mapping quality.
- Follow data through FASTQ → alignment (BAM) → duplicates → coverage or variants (VCF), and know what BED, BAM and VCF hold.
- Explain coverage, depth, shallow whole-genome sequencing and when it is enough (copy number, fragmentomics) versus not (rare variants).
- Name biases that affect coverage: GC content, mappability, library preparation.

### Recall

<details><summary>1. BED is 0-based half-open, VCF is 1-based. What is the interval chr1:100-200 in BED, and how many bases?</summary>

It covers bases 101 to 200 in 1-based coordinates: 100 bases (end minus start). Mixing the two conventions causes off-by-one errors.
</details>

<details><summary>2. What error probability does Phred Q30 mean?</summary>

Q = −10·log10(P(error)), so Q30 means a 1 in 1,000 error probability (0.1%); Q20 is 1%.
</details>

<details><summary>3. How do you get a fragment's length from paired-end reads, and what can distort it?</summary>

From the mapped positions of the two mates (the template length in the BAM). Distortions: fragments shorter than the read length produce adapter read-through unless trimmed; soft-clipping; misalignment; and filtering choices that remove short fragments.
</details>

<details><summary>4. What does 0.5x whole-genome coverage mean, and what can and cannot be done with it?</summary>

On average each base is covered 0.5 times, so most positions have 0 or 1 read. That is far too little to call single variants, but enough for copy-number profiles and for fragment-length and coverage patterns aggregated over many positions.
</details>

<details><summary>5. Why do GC content and mappability affect coverage, and how is that handled?</summary>

Library preparation and sequencing amplify GC-rich and GC-poor fragments unevenly, and repetitive regions are hard to map uniquely. Coverage is typically corrected by modeling it as a function of GC (for example with LOESS) and by masking poorly mappable regions.
</details>

<details><summary>6. What is MAPQ and why filter on it?</summary>

A phred-scaled confidence that a read is placed correctly. Low MAPQ reads (multi-mapping) can contribute false signal, so many analyses drop them.
</details>

<details><summary>7. Why remove PCR duplicates, and what makes this harder for cfDNA?</summary>

Duplicates from amplification are not independent molecules and inflate counts. In cfDNA, fragments from different molecules can share the same start and end by chance, and input is low, so unique molecular identifiers (UMIs) help distinguish real duplicates.
</details>

<details><summary>8. The same blood sample is sequenced in two labs. Name three reasons the coverage profiles may differ.</summary>

Different library preparation kits, PCR cycles or polymerases (GC bias); sequencer or flow cell; different tube or plasma handling before extraction; different alignment or filtering pipelines.
</details>

**Build.** Take a small public paired-end BAM region (any open dataset). With `pysam`, compute the fragment-length histogram and a coverage track in 1 kb bins. *Predict* the shape. Then subsample to 10% of the reads and predict how the histogram's noise and the coverage track change.

**Transfer.** Open a FinaleDB fragment table description (cited in the proposal). Say which columns you would need to compute the fragment-length distribution, and what the table cannot tell you (the bases, per the proposal).

**Bridge.** In the [CRC confounders note](../virtual-cell-research/02-paper-notes/cfdna-crc-confounder-aware-validation.md), list every place a pipeline difference could produce a center effect.

**Card seeds.** *Definition:* "Phred score." *Comparison:* "BED vs VCF coordinates." *Condition reversal:* "Shallow WGS is enough for ... but not for ..."

---

## B3 Regulation, chromatin and DNA methylation

**Why.** Methylation is the main modality in E0 to E6; nucleosome packaging explains fragment lengths; transcription-factor motifs are what E4's probes look for.

**Prerequisites.** B0, B2.

**Learn from.**
- *Molecular Biology of the Cell* or *Essential Cell Biology*: control of gene expression, chromatin.
- Schübeler 2015, "Function and information content of DNA methylation", Nature.
- Laird 2010, "Principles and challenges of genome-wide DNA methylation analysis", Nature Reviews Genetics (assays).
- Lo et al. 2021, "Epigenetics, fragmentomics, and topology of cell-free DNA in liquid biopsies", Science (ties it to cfDNA).
- *Epigenetics* (Allis et al.) as a reference.

**You can.**
- Describe promoters, enhancers, transcription factors and motifs (position weight matrices).
- Describe the nucleosome (about 147 base pairs wrapped around a histone octamer, with linker DNA) and common histone marks at a high level.
- Explain DNA methylation: 5-methylcytosine at CpG, CpG islands, writers (DNMTs) and erasers (TETs, giving 5hmC), tissue specificity, and the cancer pattern (global loss, focal gain at some promoters).
- Describe methylation assays (bisulfite sequencing, arrays, enrichment methods such as cfMeDIP-seq) and what each can and cannot resolve.
- Compute and interpret beta values and M-values, and run a differential methylation test on counts.

### Recall

<details><summary>1. What is a nucleosome and how long is the DNA wrapped on it?</summary>

About 147 base pairs of DNA wrapped around a core of eight histones (two each of H2A, H2B, H3, H4). Linker DNA connects nucleosomes; with the linker histone H1 the protected stretch is about 167 base pairs.
</details>

<details><summary>2. What is DNA methylation and where does it mostly occur?</summary>

A methyl group added to the 5th carbon of cytosine (5mC), mostly in CpG dinucleotides. In somatic cells most CpGs are methylated, except in CpG islands, which are often unmethylated at active promoters. The human genome has about 28 million CpGs.
</details>

<details><summary>3. Which enzymes add and remove methylation?</summary>

DNMT1 maintains methylation through replication; DNMT3A and DNMT3B add it de novo. TET enzymes oxidize 5mC to 5hmC and onward, leading to demethylation.
</details>

<details><summary>4. How does bisulfite sequencing read methylation?</summary>

Bisulfite converts unmethylated cytosine to uracil (read as thymine after PCR) while methylated cytosine is protected. Comparing the read to the reference shows which Cs stayed Cs (methylated). Limits: it also protects 5hmC, so it cannot tell 5mC from 5hmC, and it damages DNA, which matters with low input.
</details>

<details><summary>5. What is the difference between a beta value and an M-value?</summary>

Beta = methylated / (methylated + unmethylated), a fraction from 0 to 1 and easy to interpret. M-value = log2(methylated / unmethylated), which behaves better statistically (more constant variance).
</details>

<details><summary>6. What is the typical methylation change in cancer?</summary>

Widespread loss of methylation across the genome (hypomethylation), plus focal gain at the CpG islands of some promoters, including some tumor-suppressor genes. Different tumors have different patterns, so it is useful for classification.
</details>

<details><summary>7. How does cfMeDIP-seq differ from bisulfite sequencing?</summary>

It enriches methylated DNA with an antibody against 5mC instead of chemically converting it. It works with low input and does not damage DNA, but resolution is regional rather than single-base, and enrichment depends on CpG density. (See the [Shen 2018 note](../virtual-cell-research/02-paper-notes/cfmedip-seq-shen-2018.md).)
</details>

<details><summary>8. What does a transcription-factor motif look like as data, and how would you scan for it?</summary>

A short pattern (often 6 to 12 bases) summarized as a position weight matrix of per-position base probabilities. Scan by sliding the matrix along a sequence, scoring each window as a log-odds against background, and thresholding.
</details>

**Build.** (1) Simulate methylation read counts at 200 CpGs for a "healthy" and a "tumor-like" profile with a known mean shift, and test for a difference with a beta-binomial or a simple count model. (2) Write a position-weight-matrix scan and *predict* the number of random hits you will see on a random sequence of length L for a motif with 8 informative positions. Compute it. This gives the *motif-scan baseline* the proposal asks for in E4.

**Transfer.** Read the Shen 2018 note: explain why cfMeDIP enrichment is affected by CpG density, and what that implies for comparing it to bisulfite data.

**Bridge.** Rewrite the proposal's E4 probes list ("TF motifs, tumor-hypomethylated regions") in your own words and add what the motif-scan baseline must show.

**Card seeds.** *Definition:* "CpG island." *Comparison:* "Bisulfite sequencing vs cfMeDIP-seq." *Motivation:* "Why is methylation useful for tissue-of-origin?"

---

## B4 Cell-free DNA and liquid-biopsy biology

**Why.** This is the thesis's subject. Every design choice in E0 to E5 depends on where cfDNA comes from, what shapes it, and what confounds it.

**Prerequisites.** B0, B2, B3 (B5 helps).

**Learn from.**
- Lo et al. 2021 (Science) and Heitzer et al. 2019, "Current and future perspectives of liquid biopsies in genomics-driven oncology", Nature Reviews Genetics.
- Snyder et al. 2016, Cell (nucleosome footprints; repo notes on the Snyder dataset).
- Cristiano et al. 2019, Nature (DELFI; [note](../virtual-cell-research/02-paper-notes/delfi-cfdna-fragmentation.md)).
- Mouliere et al. 2018, Science Translational Medicine (fragment-size selection).
- Repo: [Jamshidi 2022 note](../virtual-cell-research/02-paper-notes/mced-cfdna-approaches-comparison-jamshidi-2022.md), [AI/ML in cfDNA review](../virtual-cell-research/02-paper-notes/ai-ml-cfdna-diagnostics-review.md).

**You can.**
- Explain where cfDNA comes from and why most of it is not from the tumor.
- Explain the fragment-length distribution (the peak near 167 bp, the roughly 10 bp periodicity) and why tumor-derived fragments tend to be shorter.
- Define tumor fraction and say how small it is in early disease.
- Describe the ways cfDNA carries information: mutations, copy number, methylation, fragment length and end motifs, nucleosome positioning and coverage near gene starts.
- List pre-analytical and biological confounders: tube type, delay before plasma separation, age, inflammation, CHIP, other diseases.
- Say what a "tumor-fraction baseline" is and why a multimodal model must beat it.

### Recall

<details><summary>1. In a healthy person, where does most cfDNA come from?</summary>

Mostly from hematopoietic cells: neutrophils, monocytes and lymphocytes, plus a large share from erythroid progenitors and megakaryocytes (nucleated precursors, not mature red cells or platelets; the Moss 2018 atlas gives the proportions, which you should read yourself). Smaller contributions come from other tissues such as liver and vascular endothelium. That is why tissue-of-origin analysis uses methylation atlases of blood and tissue cell types.
</details>

<details><summary>2. Why does the cfDNA fragment length peak near 167 base pairs?</summary>

Nucleosome-protected DNA (about 147 bp) plus linker (about 20 bp bound by histone H1) survives nuclease cleavage during apoptosis, so most fragments are about one chromatosome long. There is also a roughly 10 bp periodicity in the shorter fragments, from the DNA helix period.
</details>

<details><summary>3. Why are tumor-derived fragments reported to be shorter?</summary>

Reports show an enrichment of fragments somewhat below the nucleosome peak, for example 90 to 150 bp, in tumor-derived DNA. Proposed reasons include altered chromatin packaging and nuclease activity. It is a population shift, not a rule that separates single fragments, which is why fragment-size selection improves detection but is not decisive alone.
</details>

<details><summary>4. What is tumor fraction, and how small can it be in early-stage disease?</summary>

The share of cfDNA that comes from the tumor. In early-stage disease it is often well below 1%, sometimes far below. That is the central difficulty: the signal is a few molecules in a sea of background.
</details>

<details><summary>5. Name the information layers carried by cfDNA beyond mutations.</summary>

Methylation, fragment length, end motifs (the sequence at fragment ends, shaped by which nucleases cut), nucleosome footprints and coverage patterns near transcription start sites (which reflect gene activity), and copy-number changes. Fragment length, end motifs, nucleosome footprints and coverage come from the same whole-genome reads; methylation joins them only when the assay is whole-genome bisulfite or EM-seq. With cfMeDIP, arrays or panels it is a separate assay.
</details>

<details><summary>6. How does a nucleosome footprint at a gene start relate to gene expression?</summary>

Active promoters are depleted of nucleosomes, which changes the coverage pattern of cfDNA fragments there. So cfDNA coverage near transcription start sites carries information about which genes are active in the cells of origin.
</details>

<details><summary>7. Which pre-analytical choices change a cfDNA measurement?</summary>

Collection tube (EDTA vs preservative tubes), time to plasma separation (white-cell lysis adds blood-cell DNA), hemolysis, centrifugation, extraction method and storage. These can differ by center and become batch effects.
</details>

<details><summary>8. Why must a multimodal model beat a tumor-fraction estimate?</summary>

Per the proposal's notes, tumor fraction explained much of the variance in a methylation score. If a complex model only recovers tumor fraction, it has not learned anything beyond what a simpler, interpretable estimate gives.
</details>

<details><summary>9. Give two non-cancer reasons a cfDNA signal can look tumor-like.</summary>

Age (older people differ systematically), inflammation or other disease changing the mix of cell types, clonal hematopoiesis mutations, and pre-analytical differences. These are why the proposal uses age-only, batch-only and center-only classifiers as negative controls.
</details>

**Build.** Simulate a fragment-length distribution for healthy cfDNA (mode near 167 bp, tail to the left) and a tumor-shifted component (more fragments at 90 to 150 bp). Mix at tumor fractions from 0.1% to 10%. *Predict* the smallest fraction at which a simple statistic (such as the share of fragments under 150 bp) separates mixtures from healthy samples given a chosen number of fragments per sample. Then compute it and check how the answer changes with 10× fewer fragments.

**Transfer.** From the proposal's literature table, pick one number (for example the sensitivity by stage in CCGA) and write a three-sentence explanation of why early-stage sensitivity is low in terms of tumor fraction.

**Bridge.** Rewrite the proposal's "Why a blood sample" paragraph (lines 9 to 12) in plain language using what you now know, and flag any statement you would now qualify.

**Card seeds.** *Motivation:* "Why is most cfDNA not from the tumor?" *Comparison:* "Methylation, fragmentomics and end motifs: what each reflects." *Condition reversal:* "Fragment length separates tumor from healthy only if ..."

---

## B5 Cancer biology and early detection

**Why.** Tells you what differs between cancers (E5), why early stage has a weak signal, and the clinical frame (stage, screening, PPV) in E7/E8.

**Prerequisites.** B0, B1.

**Learn from.**
- *The Biology of Cancer* (Weinberg).
- Hanahan and Weinberg, "Hallmarks of Cancer" (2011), and Hanahan 2022, "Hallmarks of Cancer: New Dimensions", Cancer Discovery.
- For screening concepts: the clinical-epidemiology material under M2.

**You can.**
- Explain oncogenes versus tumor suppressors and the multi-hit idea; give examples (KRAS, MYC; TP53, RB1, APC).
- Distinguish driver from passenger mutations and explain clonal evolution and tumor heterogeneity.
- Explain staging (I to IV, TNM) and why stage at diagnosis matters for survival and for detection.
- Describe the hallmarks at a high level and what the tumor microenvironment is.
- Say why different cancers shed different amounts of DNA and why this affects shared-versus-specific signal (E5).

### Recall

<details><summary>1. Oncogene vs tumor suppressor: which loses function, which gains?</summary>

Oncogenes drive cancer through gain of function or overactivity (for example KRAS, MYC). Tumor suppressors drive cancer when lost or inactivated (TP53, RB1, APC), often needing both copies to be hit (Knudson's two-hit idea).
</details>

<details><summary>2. What is the difference between a driver and a passenger mutation?</summary>

Drivers give the cell a selective growth advantage; passengers are neutral by-products of a mutated, dividing genome. Most mutations in a tumor are passengers.
</details>

<details><summary>3. Why do tumors differ so much in how much DNA they shed?</summary>

Tumor size, vascularity, proliferation and cell death, tissue location, and clearance all differ. So the same stage can give very different tumor fractions, which means detection limits depend on cancer type.
</details>

<details><summary>4. What does stage mean, and why is early detection valuable?</summary>

Stage summarizes extent of disease (primary tumor size, lymph nodes, metastases; I to IV). Treatment at early stages is generally more effective and survival is better, which is why tests are judged on sensitivity at stage I to II.
</details>

<details><summary>5. Which common hallmark of cancer relates to uncontrolled division, and which to avoiding cell death?</summary>

Sustaining proliferative signaling (and evading growth suppressors) relates to uncontrolled division; resisting cell death (apoptosis) relates to survival. Enough death in a tumor still happens, which is one reason it releases DNA.
</details>

<details><summary>6. Why can one tumor contain several mutation profiles?</summary>

Clonal evolution: subpopulations acquire different mutations and are selected under pressures like therapy. That makes a single biopsy a partial view and makes some variants appear at low VAF in plasma.
</details>

<details><summary>7. What is the tumor microenvironment?</summary>

The non-malignant cells around and inside the tumor: immune cells, fibroblasts, blood vessels, and signaling molecules. It affects growth, spread and treatment, and it contributes to what is measured in tissue and, indirectly, in blood.
</details>

**Build.** Make a one-page table of five cancer types the proposal's data cover (for example colorectal, liver, lung, breast, stomach): typical early detection route, usual stage at diagnosis (from a trusted source you cite), and one reason the cfDNA signal might be weaker or stronger. Mark every cell you could not source.

**Transfer.** In the [CCGA note](../virtual-cell-research/02-paper-notes/ccga-methylation-mced.md), explain why sensitivity rises from stage I to IV in terms of tumor fraction.

**Bridge.** Tie E5's hypothesis ("shared-signal features transfer to unseen types") to specific shared biology (global hypomethylation, fragment shortening) and to type-specific biology.

**Card seeds.** *Comparison:* "Driver vs passenger." *Motivation:* "Why is early-stage sensitivity the hard part?" *Definition:* "Tumor suppressor."

---

## B6 Transcriptomics and cell-free RNA

**Why.** E3 uses cfRNA where a paired set exists; E6 uses single-cell expression references; expression is the layer a virtual cell models.

**Prerequisites.** B0, B3.

**Learn from.**
- Conesa et al. 2016, "A survey of best practices for RNA-seq data analysis", Genome Biology.
- Luecken and Theis 2019, "Current best practices in single-cell RNA-seq analysis: a tutorial", Molecular Systems Biology (and the community "single-cell best practices" book).
- Repo: [`books/deep-learning-for-biology`](../../books/deep-learning-for-biology/README.md) for the ML angle.

**You can.**
- List RNA classes (mRNA, lncRNA, miRNA) and explain splicing.
- Describe bulk RNA-seq: library prep, counts, normalization (CPM, TPM), and why raw counts are compared with care.
- Explain differential expression with count models (negative binomial) and multiple-testing correction.
- Say what is special about cfRNA: it is fragmented, low in quantity, and mostly from blood cells and a few tissues, so batch and degradation effects are large.
- Explain what single-cell RNA-seq measures and how it differs from bulk.

### Recall

<details><summary>1. Why is raw read count not directly comparable across samples?</summary>

Samples differ in sequencing depth, and genes differ in length (for full-length protocols). Normalization (such as CPM or TPM, or size factors) accounts for these differences.
</details>

<details><summary>2. Why is a negative binomial used for RNA-seq counts rather than a Poisson?</summary>

Biological replicates vary more than Poisson allows (overdispersion: variance exceeds the mean). The negative binomial adds a dispersion parameter for this.
</details>

<details><summary>3. With 20,000 genes tested at p < 0.05, how many false positives do you expect under the null?</summary>

About 1,000. Multiple-testing correction, for example Benjamini-Hochberg, controls the expected fraction of false discoveries among the calls.
</details>

<details><summary>4. Why is cfRNA harder to work with than cellular RNA?</summary>

RNases degrade it, so it is fragmented and low in quantity; much of it comes from blood cells; pre-analytical handling matters a lot; and batch effects at low input are large.
</details>

<details><summary>5. mRNA level vs protein level: what is the relationship?</summary>

They correlate only moderately. Translation rate, mRNA decay and protein half-life all intervene, so RNA is a noisy, lagged proxy for protein.
</details>

<details><summary>6. What does single-cell RNA-seq give that bulk does not?</summary>

A per-cell expression profile, so cell types and states can be resolved and a mixture's composition measured. Costs: sparse counts, technical noise, and cell loss during dissociation.
</details>

**Build.** Simulate NB counts for 2,000 genes in two groups with a few true differences. Run a Wilcoxon and an NB test with FDR control; *predict* which recovers more true effects at low counts.

**Transfer.** Read the [cfRNA foundation model note](../virtual-cell-research/02-paper-notes/cfrna-raw-reads-foundation-model-mced.md) and write what batch effects you would test for.

**Bridge.** Specify what E3's cfRNA module needs from the Tao et al. data (paired cfDNA + cfRNA, 161 people) and what is missing.

**Card seeds.** *Definition:* "TPM." *Motivation:* "Why is RNA a noisy proxy for protein?" *Comparison:* "Bulk vs single-cell RNA-seq."

---

## B7 Proteins and proteomics

**Why.** Plasma protein is one of the proposal's three modalities (E3), and the least straightforward: the measurement technologies differ in kind from sequencing.

**Prerequisites.** B0 (B6 helps).

**Learn from.**
- *Lehninger Principles of Biochemistry* (amino acids, protein structure, enzymes), or the equivalent chapters of Alberts.
- Aebersold and Mann 2003, "Mass-spectrometry-based proteomics", Nature.
- Anderson and Anderson 2002, "The human plasma proteome", Molecular and Cellular Proteomics (dynamic range).
- Geyer et al. 2016, "Plasma proteome profiling to assess human health and disease", Cell Systems.
- Assarsson et al. 2014, PLoS ONE (the proximity extension assay behind Olink).
- Repo: [`books/deep-learning-for-biology/learning-the-language-of-proteins.md`](../../books/deep-learning-for-biology/learning-the-language-of-proteins.md), [Olink pan-cancer note](../virtual-cell-research/02-paper-notes/plasma-proteomics-pancancer-olink-natcomm-2023.md).

**You can.**
- Describe amino acids, the four levels of protein structure, and common post-translational modifications (phosphorylation, glycosylation).
- Describe bottom-up mass-spectrometry proteomics: digestion, liquid chromatography, MS1 and MS2, database search, false-discovery control with target-decoy.
- Compare data-dependent and data-independent acquisition, and label-free versus isobaric labeling (TMT).
- Describe affinity-based platforms (Olink's proximity extension assay, SomaScan aptamers) and what NPX values are.
- Explain the plasma proteome's challenge (dynamic range about ten orders of magnitude, a few proteins such as albumin dominating).
- Explain why protein platforms are not interchangeable and why healthy controls from another cohort are a confound.

### Recall

<details><summary>1. What are the four levels of protein structure?</summary>

Primary: amino-acid sequence. Secondary: local folds (α-helix, β-sheet). Tertiary: the full 3D fold of one chain. Quaternary: assembly of several chains.
</details>

<details><summary>2. Outline bottom-up proteomics.</summary>

Proteins are digested with an enzyme (usually trypsin, which cuts after lysine and arginine unless the next residue is proline), the peptides are separated by liquid chromatography, measured by mass spectrometry (MS1 for peptide masses, MS2 for fragment spectra), and matched to a protein sequence database. Peptide identifications are controlled with a target-decoy false-discovery rate; peptides are then grouped into proteins.
</details>

<details><summary>3. Data-dependent vs data-independent acquisition?</summary>

DDA picks the most intense peptides for fragmentation, so some are missed in each run. DIA fragments all peptides in windows, which gives more consistent coverage across samples but more complex data to interpret.
</details>

<details><summary>4. How does Olink's proximity extension assay work?</summary>

Pairs of antibodies, each with a DNA oligonucleotide, bind the same protein. When both bind, the oligos come close, hybridize and are extended; the resulting DNA barcode is quantified (by qPCR or sequencing). Values are in NPX, a relative log2-scale unit, not an absolute concentration.
</details>

<details><summary>5. Why is the plasma proteome hard to measure?</summary>

The dynamic range spans about ten orders of magnitude; a handful of abundant proteins (albumin, immunoglobulins) dominate and hide the rare ones. Methods either deplete or fractionate the sample, or use targeted affinity assays.
</details>

<details><summary>6. Why can you not compare NPX values across platforms like counts?</summary>

NPX is relative and platform-specific, with its own normalization and detection limits. Another platform (for example SomaScan or MS) has different units and different cross-reactivity, so cross-study comparisons need explicit bridging.
</details>

<details><summary>7. Why is a protein biomarker not the same thing as the cell that released it?</summary>

Plasma proteins come from secretion, leakage from damaged tissue and abundant liver and blood sources; many are acute-phase proteins that rise with inflammation. A signal may reflect general inflammation more than tumor biology, which is why non-cancer controls matter (see the UK Biobank result in the proposal).
</details>

<details><summary>8. What does target-decoy estimate?</summary>

Searching spectra against real (target) and fake (decoy, for example reversed) sequences. Hits to decoys estimate how many hits to targets are false at a given score threshold, giving an FDR.
</details>

**Build.** Write a function that digests a protein sequence with trypsin rules (cut after K or R, not before P) and returns peptide masses. *Predict* the number of peptides from a 500-residue protein, then compute. Add one missed cleavage and see the change.

**Transfer.** In the Olink note, list which design choices (control cohorts, cutoff selection) limit its claims, and say which M-nodes address each.

**Bridge.** Specify what a protein module in E3 would need from a partner cohort (paired sampling, platform, batch handling).

**Card seeds.** *Definition:* "NPX." *Comparison:* "DDA vs DIA." *Motivation:* "Why does protein dynamic range limit plasma proteomics?"

---

## B8 Blood, cell types and deconvolution

**Why.** cfDNA is a mixture of DNA from many cell types, and tissue-of-origin (E4, E6) is an inverse problem over that mixture.

**Prerequisites.** B3, B4.

**Learn from.**
- A hematopoiesis chapter in Alberts or a review; the immune-cell overview in any immunology primer (full immunology is deferred).
- Loyfer et al. 2023, methylation atlas of human cell types, Nature; Moss et al. 2018, Nature Communications (cfDNA tissue-of-origin).
- Luecken and Theis 2019 (single-cell reference ideas).

**You can.**
- Draw the hematopoietic tree at a high level (stem cell, myeloid and lymphoid branches) and name the main blood cell types.
- Explain what a cell-type methylation atlas is and why methylation markers are cell-type specific.
- State the deconvolution problem: observed profile = weighted sum of reference profiles; weights are the fractions.
- Say when deconvolution fails: collinear references, missing cell types, batch mismatch, limited resolution.

### Recall

<details><summary>1. Name the two main branches from a hematopoietic stem cell and a cell type from each.</summary>

Myeloid (for example neutrophils, monocytes, and erythrocytes and platelets) and lymphoid (T cells, B cells, NK cells).
</details>

<details><summary>2. Why are methylation markers good for tissue of origin?</summary>

Cell-type-specific methylation is stable and set during differentiation, so a cell type has regions that are unmethylated or methylated compared with others, and those marks are carried on its DNA into blood.
</details>

<details><summary>3. State the deconvolution model and a basic way to solve it.</summary>

y ≈ X·w with y the observed profile, X the reference matrix (features by cell types), w the non-negative fractions summing to about 1. Solve by non-negative least squares (as in the Moss et al. tool) or constrained regression.
</details>

<details><summary>4. When does deconvolution fail?</summary>

When a contributing cell type is missing from the reference, when references are nearly collinear, when the reference and the sample come from different platforms, or when fractions are very small compared with noise.
</details>

<details><summary>5. Why does a missing cell type in the reference give a wrong answer rather than an error?</summary>

The solver must explain the signal with the available references, so the missing type's contribution is spread across similar ones. Check residuals and add a catch-all or an unknown component.
</details>

<details><summary>6. How do single-cell expression references relate to methylation deconvolution (E6)?</summary>

They describe cell types by expression, not methylation, so a mapping between the two is needed. The proposal flags this as the bottleneck and a reason E6 is "further research".
</details>

**Build.** Build a reference matrix of 5 cell types over 100 markers (simulated), mix with known weights plus noise, and recover weights with non-negative least squares. *Predict* how accuracy changes as two references become more similar, then test it. Remove a cell type from the reference and see where its weight goes.

**Transfer.** In the proposal's E6, say which parts need B8 and which need M5.

**Bridge.** Add to the proposal's E4 probe list which cell types' markers you would probe, using a methylation atlas.

**Card seeds.** *Definition:* "Deconvolution." *Condition reversal:* "NNLS recovers fractions only if ... " *Comparison:* "Methylation atlas vs single-cell expression reference."

---

## After the thesis path

Not needed for the cfDNA thesis; revisit when the virtual-cell work needs them. Each is a future node.

- **Immunology**, the tumor microenvironment in depth, and immunotherapy.
- **Perturbation tools**: CRISPR knockout, CRISPRi and CRISPRa, Perturb-seq, and how perturbation data are generated.
- **Pharmacology**: mechanism of action, dose-response, resistance.
- **Spatial biology** and imaging-based transcriptomics and proteomics.
- **Protein structure and function** at depth (beyond B7), for protein-level virtual cells.

The existing reading aids in [`01-foundations/`](../virtual-cell-research/01-foundations/biology-of-the-cell.md) already cover several of these.

## Progress

| Node | Started | Exit test (day 0) | Retake (day 30) | Bridge done |
| --- | --- | --- | --- | --- |
| B0 Cell and molecular basics | | | | |
| B1 Genetics and variation | | | | |
| B2 Genomes and sequencing | | | | |
| B3 Regulation and methylation | | | | |
| B4 cfDNA and liquid biopsy | | | | |
| B5 Cancer biology | | | | |
| B6 Transcriptomics and cfRNA | | | | |
| B7 Proteins and proteomics | | | | |
| B8 Blood and deconvolution | | | | |

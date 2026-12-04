# Human Genetics and Variant Effects: Foundations

Primer on what rare-disease and population genetics papers teach a virtual-cell project: variants are not knockouts, one gene can fail in several ways, and human cohorts are a source of natural perturbation ground truth. It complements [perturbation-and-causality.md](./perturbation-and-causality.md) (engineered perturbations) and [biology-of-the-cell.md](./biology-of-the-cell.md) (gene regulation).

How to read this file: each concept is *what it is → why it matters for the virtual cell*. Tags: **[solid]** = textbook, **[paper]** = from a paper I read, **[mine]** = my inference, untested. Built paper by paper; sections are added as each note is written.

## Table of Contents

- [1. Allele classes: LoF, missense, truncation, dominant-negative](#1-allele-classes-lof-missense-truncation-dominant-negative)
- [2. Nonsense-mediated decay and transcriptional compensation](#2-nonsense-mediated-decay-and-transcriptional-compensation)
- [3. Constraint scores and de novo evidence](#3-constraint-scores-and-de-novo-evidence)
- [4. Splicing factors and the SR-protein cycle](#4-splicing-factors-and-the-sr-protein-cycle)
- [5. Saturation mutagenesis and functional scores as clinical evidence](#5-saturation-mutagenesis-and-functional-scores-as-clinical-evidence)
- [6. Paralogs are not exchangeable, and variant class is not a label that transfers](#6-paralogs-are-not-exchangeable-and-variant-class-is-not-a-label-that-transfers)
- [7. Position effects, CTCF sites and non-coding structural variants](#7-position-effects-ctcf-sites-and-non-coding-structural-variants)
- [8. Recurrent hotspots, de novo evidence and allele-specific phenotypes](#8-recurrent-hotspots-de-novo-evidence-and-allele-specific-phenotypes)
- [9. Tandem repeats: sequence and haplotype, not length, carry the signal](#9-tandem-repeats-sequence-and-haplotype-not-length-carry-the-signal)

## 1. Allele classes: LoF, missense, truncation, dominant-negative

**What**: a gene can be damaged by deleting it (loss of function), by changing one residue (missense), by cutting the protein short (truncation) or by making a protein that interferes with the normal copy (dominant-negative). **[solid]**

**Why it matters**: CRISPR knockout and CRISPRi screens, the training data for most perturbation models, only sample the first class. In SRSF3, five variants gave five different molecular defect profiles (phosphorylation, stability, shuttling, export-factor binding, RNA binding), and no single readout ordered them. **[paper: SRSF3]** A model labelled "gene X perturbation" is therefore predicting the loss-of-expression allele, not a patient variant. **[mine]**

## 2. Nonsense-mediated decay and transcriptional compensation

**What**: mRNAs with a premature stop codon are usually degraded (NMD). Predictors such as `aenmd` flag which truncations should be degraded; the last-exon and near-last-exon rules mean many truncations escape. NMD fragments can also trigger *transcriptional adaptation*, upregulating the wild-type allele or paralogs. **[solid; paper: SRSF3]**

**Why it matters**: in SRSF3 patient fibroblasts, only ~12.5% of reads carried the NMD-targeted allele, but total RNA and protein matched controls. A heterozygous "50% dose" is not guaranteed, and it depends on the cell type. Perturbation models trained in one cell line inherit that line's compensation behaviour. This is a concrete example of the context dependence the proposal relies on. **[paper: SRSF3; mine]**

## 3. Constraint scores and de novo evidence

**What**: pLI/LOEUF (tolerance to LoF) and missense Z (tolerance to missense) are computed from observed vs. expected variant counts in gnomAD. A de novo variant in a constrained gene, absent from gnomAD, with predicted damage and matched cases is the standard route to a new gene–disease link. **[solid]**

**Why it matters**: constraint is a free per-gene prior that is independent of expression data. It is a candidate covariate for "which perturbations will matter" in a screen, and a check on whether a model's predicted effect size tracks essentiality. **[mine]**

## 4. Splicing factors and the SR-protein cycle

**What**: SR proteins (SRSF1–12) bind exonic enhancers via one or two RNA recognition motifs (RRM) and carry a C-terminal RS domain whose phosphorylation (SRPK kinases) controls nuclear localisation, binding to nascent RNA and export (YTHDC1, NXF1). **[solid; paper: SRSF3]**

**Why it matters**: splicing is a layer that gene-level expression models and most single-cell foundation models do not see; a splicing-factor perturbation may change isoforms with little change in gene-level counts. SRSF3 fibroblasts showed no clear global splicing change at the event-count level, which also warns that an RNA-seq readout may be insensitive to the defect. **[paper: SRSF3; mine]**

## 5. Saturation mutagenesis and functional scores as clinical evidence

**What**: deep (saturation) mutagenesis introduces thousands of variants into one gene in a cell line and reads out a fitness or function score per variant by sequencing (for *TP53*, 9,225 variants, selection under TP53 activators). Variant classes separate on the score: nonsense and frameshift are mostly pathogenic, synonymous mostly benign, missense broad. **[paper: TP53 letter]**

**Why it matters**: this is a ground-truth, per-variant perturbation readout that is not an expression profile. A virtual cell that predicts variant effects can be scored against it, and it ranks the *hypomorphic* middle that binary pathogenic/benign labels hide. **[mine]**

**Clinical validation is possible, with caveats**: the score split 437 carriers by time to first cancer (HR 0.41; 0.43 without NULL variants) and LFS vs. attenuated LFS (RR 5.0). Two cautions to carry into any similar analysis: a cut-point tuned on the evaluation cohort inflates the effect, and relatives share a variant and background, so family clustering matters. **[paper; mine]**

**Context limit**: the score came from a colorectal line and covers only the DNA-binding domain. Whether it transfers to other tissues is exactly the cell-type context question. **[paper]**

## 6. Paralogs are not exchangeable, and variant class is not a label that transfers

**What**: paralogous genes (here *COL4A3* and *COL4A4*, chains of one heterotrimeric collagen IV) can share a syndrome and still differ in how much a given variant class hurts. In UK Biobank, truncating and NC1-domain missense variants were strongly associated with proteinuria in *COL4A4* carriers (case rate 52.7% and 37.2%) and weakly in *COL4A3* (17.1% and 12.1%), while glycine substitutions behaved alike. Frequency and CADD did not explain the gap. **[paper: collagen IV]**

**Why it matters**: a perturbation model that encodes "LoF in a complex subunit" with a shared label, or embeds paralogs close together by sequence similarity, will average over a real difference. Gene identity (and dosage sensitivity) has to be a feature, not only variant class. **[mine]**

**Population cohorts as an unselected perturbation readout**: biobank WGS gives penetrance for thousands of rare variants without clinical ascertainment, but phenotypes are coarse (ICD-10, uACR), ancestry is mostly European, and healthy-volunteer selection can lower penetrance. Burden scores built and tested in one cohort can make a GWAS locus "disappear" partly by construction. **[paper; mine]**

## 7. Position effects, CTCF sites and non-coding structural variants

**What**: a gene's expression depends on distal enhancers and on CTCF-bound boundaries that organise chromatin contacts. A structural change (here an interchromosomal insertion near *SOX3*) can move or add enhancers and CTCF sites without touching the coding sequence, which is a *position effect*. **[solid; paper: SOX3 correction, title and Figure 4 title]**

**Why it matters**: this is the strongest argument in the batch for sequence-plus-chromatin inputs. A model whose input is only the gene's own expression or sequence cannot represent such edits. The paper's nested deletions and inversions are a built-in dose-response and orientation test for any regulatory model. **[mine]**

**What I could check, and what I could not**: the file is a correction. From the figure panels, deleting more of the insertion raised *SOX3* mRNA in a graded way (to ~6× for the largest deletion) while neighbours *RBMX* and *ZIC3* barely moved, and inversions lowered it. I did not read the mechanism or the contact-map data, so the direction of the CTCF effect is unconfirmed here. **[figure reading; unverified]**

## 8. Recurrent hotspots, de novo evidence and allele-specific phenotypes

**What**: when the same missense change arises independently de novo in several unrelated people (here p.Tyr491Cys in seven), recurrence at a single residue is strong evidence of causality and often marks a functionally critical site, such as a protein-interaction (SH3) domain. In this case the recurrent allele had a consistent MRI signature and the two other variants did not. **[paper: ABI2]**

**Why it matters**: allele-specific phenotypes within one gene are the case a gene-level perturbation label cannot represent. A virtual cell that takes a variant, not a gene, as input has to explain why one residue in an interaction domain behaves differently from two others elsewhere in the protein. **[mine]**

**Evidence caveats to carry forward**: gene-disease claims from small case series rely on de novo status and recurrence, and need a burden test against the expected de novo missense rate; loss-of-function vs. gain-of-function stays open without truncating-variant data or functional assays. Numbering also differs between transcripts (Tyr491 in the 542-residue MANE isoform is Tyr462 in the 513-residue UniProt entry), which breaks joins between variant tables and structure models if not mapped. **[paper; mine]**

## 9. Tandem repeats: sequence and haplotype, not length, carry the signal

**What**: tandem repeats (~8% of the genome) mutate far faster than the genome average. Standard genotypes reduce a repeat to one motif and a count. Pentanucleotide repeats (PNTRs) cause at least 11 neurological disorders, where pathogenic alleles combine kilobase expansions with a *non-reference motif* (the pathogenic motif can be 1% to over 90% of the tract). Long-read genotyping (TRGT on PacBio HiFi, Medaka-Tandem on ONT) recovers the full sequence. **[solid; paper: PNTR]**

**What the population data show** (543 HiFi and 500 ONT genomes): all 11 disease loci sit in the extreme tail for length variability (above the 98th percentile) and for top allele length, and 9 of 11 are among the 1.4% of genic loci with any motif diversity. Catalog features (reference motif, genic location, Alu overlap) do not separate them. Sequence-resolved calls reveal 37.5% (HiFi) to 132.8% (ONT) more allele states than length alone, and variability concentrates on specific haplotypes (e.g., *SAMD12* H1). **[paper]**

**Why it matters**: (1) a model that tokenises a repeat as a count cannot see the pathogenic feature; (2) variability across healthy people is a free, ascertainment-light prior for "where could a damaging allele arise", the same logic as the constraint scores in section 3, but for non-coding structural variation; (3) haplotype background modulates which alleles exist, so a person-specific virtual cell needs phased context, not a single reference. **[mine]**

**Caveats**: the enrichment is tested only on the 11 known loci (no held-out discovery), the null model assumes loci are independent, the two cohorts are different people and tools, and the haplotype-seeding model is a hypothesis. **[paper; mine]**

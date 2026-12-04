# SRSF3 de novo variants: variable developmental phenotypes from a core splicing factor

> Lisfeld et al. *De novo variants in the essential splicing factor gene SRSF3 cause variable developmental phenotypes*. The American Journal of Human Genetics 113, 2434–2452 (2026). [PDF](../papers/De-novo-variants-in-the-essential-splicing-factor-.pdf) · DOI: 10.1016/j.ajhg.2026.09.018 · Code: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md) (perturbation ground truth), [Phase 6](../00-plan/roadmap.md) (clinical translation). Peripheral to the core path.
- **Status**: read (text extracted with pypdf; supplementary figures and tables not available)
- **Read on**: 2026-12-04

## 1. TL;DR

- **What**: nine unrelated people with de novo heterozygous variants in *SRSF3* (2 missense, 3 frameshift, 1 recurrent nonsense, p.Arg149\* in four people) and developmental delay / mild-to-moderate intellectual disability. Functional follow-up in fibroblasts, HEK293T and HeLa. **(paper)**
- **Why it matters for the virtual cell**: it is a worked example of "same gene, different variant, different molecular defect, variable phenotype". A model that predicts a knockout response does not predict a missense or truncation response. It also shows a cell type compensating for a heterozygous loss (fibroblasts).
- **Main claim**: no single mechanism. The C-terminal truncations lose RS-domain phosphorylation and become unstable, shuttle less and bind export factors less. The RRM missenses disrupt RNA binding or the surface patch. The NMD-triggering frameshift (c.330_331del) was fully compensated in fibroblasts, which argues against simple haploinsufficiency there. **(paper)**

## 2. Problem it solves

*SRSF3* is an essential, highly constrained splicing factor (pLI = 1, LOEUF 0.29, missense Z = 3.07) with no prior human disease association. The paper establishes the gene–disease link through case matching (GeneMatcher) and asks what the variants do at the molecular level.

## 3. Method

- Case series: exome/genome sequencing, de novo status by Sanger in parents for two variants, absent from gnomAD v4.1.1. **(paper)**
- In silico: CADD, REVEL, AlphaMissense for missenses; MetaDome tolerance; structural modelling on the SRSF3 RRM–RNA structure (PDB 2I2Y); `aenmd` for NMD prediction. **(paper)**
- Wet lab: RT-PCR/Sanger and RNA-seq in patient fibroblasts (subject 3), actinomycin D half-life, immunoblot; ectopic expression of five variants in HEK293T (phosphorylation, stability, co-IP with SRPK2, YTHDC1, NXF1, poly(A) RNA complexes) and shuttling assays in HeLa. **(paper)**

## 4. Data

Nine subjects, one fibroblast line with RNA-seq against a 42-line control cohort. No new public dataset. Supplementary tables (S2, S4) hold the per-variant summary and were not available to me.

## 5. Evaluation and results

- `aenmd` predicted NMD only for c.330_331del. In fibroblasts only ~12.5% of reads carried the deletion (259/2,080), yet total *SRSF3* RNA and protein matched controls and mRNA half-life was similar. **(paper)**
- RNA-seq in that line showed no clear global change in alternative splicing events (counts above the 75th percentile for several event types but within the control outlier range). **(paper)**
- C-terminal truncations: reduced phosphorylation and protein stability, still bound SRPK2, speckle localisation largely kept, shuttling reduced, YTHDC1/NXF1 complexes reduced for two of them. Ser81Trp increased export-factor binding. All five variants reduced complex formation with poly(A) RNA. **(paper)**
- Genotype–phenotype: no clear correlation; phenotypes were variable even for the same nonsense variant. **(paper)**

## 6. Critical analysis

- Limitations (paper): the NMD/compensation result comes from one individual and one cell type, and the authors say the c.330_331del variant may even be benign. Disease-relevant cell types were not studied.
- Weaknesses I see (my take): overexpression in HEK293T measures variant protein biochemistry, not the effect at physiological dosage. "Global splicing unchanged" is tested in a single fibroblast line, so absence of a signal there says little about neurons. Nine subjects with variable phenotypes cannot separate variant effect from genetic background.
- What would change my mind: a second NMD-variant carrier with a normal phenotype (benign) or a neuronal model showing the same compensation.

## 7. Relevance to my research

- Proposal hypotheses: the Master's hypothesis (epigenetic context lowers OOD error for knockout prediction) rests on knockout/CRISPRi perturbations. This paper shows that knockout is one allele class among several, and that compensation is cell-type dependent, which is a form of the "context" the proposal already argues for.
- Hypotheses worth testing:
  1. **(untested domain first)** In a CRISPRi Perturb-seq set, knockdown of a splicing factor should show a smaller own-gene RNA effect than the guide efficiency predicts in cell types with transcriptional adaptation. Test: compare own-gene knockdown vs. a context-conditioned model's prediction across cell types. Falsified if own-gene knockdown tracks guide efficiency equally in all cell types.
  2. A model trained on knockdowns should rank missense and truncation effects on a splicing-factor reporter no better than a mean baseline. Falsified if it beats the baseline on held-out variants.

## 8. Related work

SF3B4 and PHF5A compensation in craniofacial spliceosomopathies (cited by the authors); transcriptional adaptation in zebrafish, human and mouse cells (El-Brolosy et al., cited).

## Resources

- Primer: [human-genetics-and-variant-effects.md](../01-foundations/human-genetics-and-variant-effects.md)

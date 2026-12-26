# cfMeDIP-seq (Shen 2018): immunoprecipitation-based plasma cfDNA methylome profiling for detection and classification

> Shen SY, Singhania R, Fehringer G, Chakravarthy A, Roehrl MHA, Chadwick D, Zuzarte PC, Borgida A, Wang TT, Li T, Kis O, Zhao Z, Spreafico A, Medina TDS, Wang Y, Roulois D, Ettayebi I, Chen Z, Chow S, Murphy T, Arruda A, O'Kane GM, Liu J, Mansour M, McPherson JD, O'Brien C, Leighl N, Bedard PL, Fleshner N, Liu G, Minden MD, Gallinger S, Goldenberg A, Pugh TJ, Hoffman MM, Bratman SV, Hung RJ, De Carvalho DD (author list from Europe PMC record; the Nature page lists Shen, Singhania, Fehringer and Chakravarthy as equal first authors, Hung and De Carvalho as corresponding). *Sensitive tumour detection and classification using plasma cell-free DNA methylomes*. Nature 563, 579-583 (2018). DOI [10.1038/s41586-018-0703-0](https://doi.org/10.1038/s41586-018-0703-0) · PMID 30429608 · Not open access (Europe PMC `isOpenAccess: N`) · Code: R markdowns/scripts on Zenodo (DOIs in Supplementary Table 13, not read)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (abstract plus the publisher preview page and figure legends; full text and Methods were paywalled and not read)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: cfMeDIP-seq, an antibody (methylated-DNA immunoprecipitation) protocol that maps methylation genome-wide from small amounts of plasma cfDNA without bisulfite conversion. Applied to PDAC, AML and a multi-cancer panel. **(paper)**
- **Why it matters for the virtual cell**: it is the assay behind the cfMeDIP resource in [the 2026 pan-cancer compendium](pancancer-cfmedip-resource-2026.md), so it defines what the "methylation view" of plasma looks like (enrichment counts per genomic bin, not per-CpG beta values). **(my take)**
- **Main claim**: large-scale methylation changes in plasma, enriched for tumour-specific patterns, allow sensitive detection and classification of several tumour types, framed as groundwork for early-stage detection. **(paper, abstract)**

## 2. Problem it solves

Bisulfite sequencing damages scarce cfDNA and is costly at genome scale. A capture-based assay needing low input could make plasma methylomes practical. **(my take, consistent with the abstract)**

## 3. Method

- cfMeDIP-seq: immunoprecipitation of methylated cfDNA, sequencing, then counting reads in genomic windows. A dilution series (HCT116 DNA into MM.1S) was used to test sensitivity and saturation. **(paper, Extended Data legends)**
- Tools cited: MEDIPS, Bismark, Bowtie 2, DESeq2. Reference data for comparison: RRBS of PDAC tissue, TCGA, IHEC WGBS of blood cells, GTEx. **(paper, references and legends)**
- Classifier details (model family, features, regularization) **not read**. I did not access the Methods.

## 4. Data

- Plasma donors from Extended Data Fig. 8a: healthy n=24, bladder 20, renal 20, lung 25, breast 25, pancreatic 24, colorectal 23, AML 28. PDAC analysis: 24 PDAC vs 24 healthy. **(paper, legends)**
- Cohorts/centres: Toronto institutions (Princess Margaret, Lunenfeld-Tanenbaum, OICR, U of Toronto) per the author affiliations. **(paper)**
- **Availability**: cell-line data in GEO **GSE79838** (open). Patient cfMeDIP-seq data **on request** to the corresponding author under institutional ethics rules (controlled, no public accession that I could find). Analysis scripts on Zenodo (DOIs in Supp. Table 13, not read). **(paper, data availability)**
- Later releases of related data went to EGA under UHN access control (see the 2026 compendium note). **(my take)**

## 5. Evaluation and results

- Training and validation sets exist for the multi-cancer classifier (Extended Data Fig. 9, stage breakdowns shown), but **I could not read the split design, the validation-cohort sizes, or any AUC/sensitivity/specificity numbers**. I will not quote numbers from memory.
- Validation design: unknown to me. It is unclear whether the validation set was a different cohort or a random split of the same collection. **Not verified.**

## 6. Critical analysis

- Limitations (paper): not read.
- Weaknesses I see (my take): (a) small per-cancer n (about 20-28 donors per type) limits any learned-model claim and makes random CV optimistic; (b) cancer and healthy plasma likely came from different collection settings, so batch and pre-analytic confounding must be checked; (c) several authors are inventors on related patents, which is a conflict to keep in mind (the page states this). **(paper for patents, my take for the rest)**
- What would change my mind: a pre-specified cross-cohort replication, which the 2026 compendium partly provides.

## 7. Relevance to my research

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E0 (mixtures)**: the HCT116-into-MM.1S dilution series is a precedent for planted-signal tests; the spike-in design can be reused. **(my take)**
- **E1 (single-modality benchmark, cohort holdout)**: this is the origin assay for the public cfMeDIP data; its patient data are controlled, so E1 depends on the EGA-deposited later datasets.
- **FW2 (sequence encoder)**: cfMeDIP gives enrichment counts, not per-CpG states, which constrains what a sequence encoder can see.
- **E2, E3, E4, FW3**: not directly informed.

## 8. Related work

[Pan-cancer cfMeDIP compendium 2026](pancancer-cfmedip-resource-2026.md), [CCGA targeted methylation](ccga-methylation-mced.md), [Jamshidi 2022 comparison](mced-cfdna-approaches-comparison-jamshidi-2022.md).

## Resources

- Nature: https://www.nature.com/articles/s41586-018-0703-0
- Europe PMC / PubMed: PMID 30429608
- GEO: GSE79838 (cell lines)

What I could not access: full text, Methods, results numbers (AUCs, sensitivities), supplementary tables, the Zenodo record.

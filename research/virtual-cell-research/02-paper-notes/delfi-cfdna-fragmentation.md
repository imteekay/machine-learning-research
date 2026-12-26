# DELFI: genome-wide cfDNA fragmentation profiles detect cancer (low-coverage WGS)

> Cristiano S, Leal A, Phallen J, Fiksel J, Adleff V, Bruhm DC, Jensen SO, Medina JE, Hruban C, White JR, Palsgrove DN, Niknafs N, Anagnostou V, Forde P, Naidoo J, Marrone K, Brahmer J, Woodward BD, Husain H, van Rooijen KL, Orntoft MW, Madsen AH, van de Velde CJH, Verheij M, Cats A, Punt CJA, Vink GR, van Grieken NCT, Koopman M, Fijneman RJA, Johansen JS, Nielsen HJ, Meijer GA, Andersen CL, Scharpf RB, Velculescu VE. *Genome-wide cell-free DNA fragmentation in patients with cancer*. Nature 570(7761):385-389 (2019). DOI [10.1038/s41586-019-1272-6](https://doi.org/10.1038/s41586-019-1272-6) · PMID 31142840 · PMC6774252 · Code: https://github.com/cancer-genomics/delfi_scripts (PDF not stored in repo)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical translation; diagnostic side-track, anchor chosen by me)
- **Status**: skimmed
- **Read on**: 2026-12-17

**Access limits (honest)**: Nature page redirected to a cookie/login wall; PMC full text returned a bot-verification page; the Europe PMC full-text XML returned 503. I read only the Europe PMC metadata record (title, authors, abstract numbers, grants, no accession cross-references), the GitHub repo listing, and how a 2025 review (Tsui et al., see [review note](ai-ml-cfdna-diagnostics-review.md)) cites the paper. I did NOT read Methods, Results tables, per-cancer numbers, or the Data Availability statement.

## 1. TL;DR

- **What**: DELFI (DNA evaluation of fragments for early interpretation): fragment-length and coverage profiles in genomic bins from low-coverage whole-genome cfDNA sequencing, fed to a machine-learning classifier. **(paper, abstract)** The review describes the classifier as gradient boosting. **(paper via review)**
- **Why it matters for the multimodal diagnostic**: it is the canonical single-modality fragmentomics baseline; later multimodal work compares against it. **(my take)**
- **Main claim**: across 236 patients with cancer (seven cancer types) and 245 healthy individuals, sensitivity ranged from 57% to more than 99% at 98% specificity, overall AUC 0.94; tissue of origin was localized to a limited number of sites in 75% of cases; combined with mutation-based analysis, 91% of patients were detected. **(paper, abstract via Europe PMC)**

## Research summary

- **Context**: cfDNA mutation assays need deep sequencing and have limited sensitivity for early disease; healthy cfDNA reflects nucleosome patterns of white blood cells. **(paper, abstract)**
- **Gap**: whether genome-wide fragmentation patterns separate cancer from healthy. **(paper)**
- **Approach**: low-coverage WGS, fragmentation profiles, ML classifier. **(paper)**
- **Results**: see main claim. The 2025 review reports, from this paper, AUC 0.94, 79% of stage I-III detected at 95% specificity, and tissue of origin in 61%. **(paper via review)** That 61% differs from the 75% in the abstract; I could not check the definition (different site-count thresholds?). **(my take)**
- **Implications**: fragmentomics is a viable low-depth modality; combining with mutations raised detection. **(paper)**

## 2. Problem it solves

Sensitive early detection from low-depth, cheap sequencing, without requiring tumor-specific mutations. **(paper)**

## 3. Method

Not read in detail. Repo scripts (R) are numbered 00-06 (read GALP, 5 Mb bins, GBM full model) with `highcov`, `mitochondria`, `z-scores` folders and hg19 filter/gap files plus `sample_reference.csv`. **(code, listing only; I did not open the scripts)**

## 4. Data

- 236 cancer patients, 245 healthy; seven cancer types. **(paper)** Cohort origin: author list spans US (Johns Hopkins) and Danish/Dutch institutions; the exact cohort-to-site mapping, stage distribution and any validation cohort were not read.
- Data availability: the Europe PMC record lists no accession cross-references. **I could not read the Data Availability statement.** The record's funders include NCI/NIH, Novo Nordisk Foundation and Lundbeck Foundation. Access conditions (open vs controlled, EGA/dbGaP) are UNVERIFIED. Check the paper's statement before planning to reuse data.

## 5. Evaluation and results

Headline numbers above. Validation design (cross-validation scheme, held-out cohort?) NOT read. **(my take)** The review (Tsui et al.) discusses confounding and leakage generally, but I did not verify that it criticizes this paper specifically.

## 6. Critical analysis

- Limitations (paper): not read.
- Weaknesses I see (my take): 481 samples total for a multi-class problem with a 57% to over 99% sensitivity range means some cancer types have small n; small cohorts from different institutions risk site/batch confounding (see [CRC confounder note](cfdna-crc-confounder-aware-validation.md), where institution alone gave AUC 0.87 under random CV). Whether DELFI controlled for this is unverified.
- What would change my mind: a held-out, differently processed cohort giving similar sensitivity at 98% specificity.

## 7. Relevance to my research

See the section below.

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).
- **E1 (single-modality benchmark / cohort holdout)**: DELFI-style fragment-length bin features with a GBM are the natural fragmentomics baseline to reproduce; use the scripts as reference. Check whether to hold out by site.
- **E2 (fusion)**: the abstract's 91% when combined with mutation analysis is a prior that fusion adds sensitivity. **(paper)**
- **E4 (transfer across cancer types/centers)**: the per-cancer sensitivity spread (57% to >99%) shows cancer-type heterogeneity.
- Little for E0, FW2, E3, FW3 from what I read.

## 8. Related work

[Multidimensional fragmentomics, Nat Med 2025](multidimensional-cfdna-fragmentomics-natmed-2025.md); [CRC confounder-aware ML](cfdna-crc-confounder-aware-validation.md); [Genome Research review](ai-ml-cfdna-diagnostics-review.md).

## Resources

- DOI: https://doi.org/10.1038/s41586-019-1272-6
- PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC6774252/
- Code: https://github.com/cancer-genomics/delfi_scripts

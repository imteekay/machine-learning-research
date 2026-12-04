# COL4A3 vs. COL4A4: paralogs, same syndrome, different pathogenicity per variant class

> Tzoumkas, Doctor, Sadeghi-Alavijeh, Gale. *Population-scale genomics reveals divergent pathogenicity of variant classes across paralogous collagen IV genes*. The American Journal of Human Genetics 113, 2420–2433 (2026). [PDF](../papers/Population-scale-genomics-reveals-divergent-pathog.pdf) · DOI: 10.1016/j.ajhg.2026.10.002 · Code: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md) (what a perturbation means), [Phase 6](../00-plan/roadmap.md) (evaluation against human outcomes). Peripheral.
- **Status**: read (main text; supplementary notes and tables not available)
- **Read on**: 2026-12-04

## 1. TL;DR

- **What**: per-variant association tests, gene-based collapsing, PheWAS and GWAS in UK Biobank WGS (~500k), replicated in All of Us (~414k), for rare coding variants in *COL4A3* and *COL4A4* (Alport-spectrum genes) against hematuria, proteinuria and severe CKD. **(paper)**
- **Why it matters for the virtual cell**: it is population-scale evidence that **"variant class" is not a transferable label**. The same class (truncating, NC1 missense) is strongly pathogenic in one paralog and weak in the other, at similar allele frequency and CADD. A model that treats "loss of a collagen IV chain" as one perturbation type will be wrong for one of the two genes.
- **Main claim**: glycine substitutions in the collagenous domain give similar risk in both genes. Truncating and NC1 missense variants are strongly associated in *COL4A4* heterozygotes but attenuated or absent in *COL4A3*. **(paper)**

## 2. Problem it solves

Clinical interpretation (ACMG-style) treats paralogous genes and variant classes as interchangeable. Heterozygous carriers (~1 in 106 people) are largely unascertained in clinic cohorts, so penetrance estimates are biased. A biobank gives unselected estimates.

## 3. Method

- Per-variant association (ORs with CIs) for hematuria, proteinuria, severe CKD; European-ancestry cases and controls (e.g., 9,161 vs. 335,746 for hematuria). **(paper)**
- Gene-based collapsing of rare (MAF < 1%) variants by class, then PheWAS over 1,363 ICD-10 phenotypes (Bonferroni p < 3.67 × 10⁻⁵). **(paper)**
- GWAS for hematuria with and without a weighted burden score (WBS) covariate; colocalisation for HLA-B. **(paper)**
- Sensitivity: exclusion of the British founder variant COL4A4 p.Ser969Ter. **(paper)**

## 4. Data

UK Biobank WGS and All of Us (replication); phenotypes from ICD-10 codes and lab values (uACR). Both are controlled-access individual-level cohorts. I did not access either.

## 5. Evaluation and results

- Significant per-variant associations: 105 nonsynonymous variants for hematuria (33 Gly substitutions, 24 NC1 missense, 10 truncating), 68 for proteinuria, 50 for severe CKD. **(paper)**
- Case rates among heterozygotes, truncating / NC1 missense, proteinuria: *COL4A4* 52.7% / 37.2% vs. *COL4A3* 17.1% / 12.1%. Gly substitutions: proteinuria 48.6% vs. 22.7%, hematuria more comparable. **(paper)**
- Collapsing PheWAS, truncating: *COL4A4* proteinuria β = 0.111 (p = 1.4 × 10⁻¹¹⁹); *COL4A3* none significant after correction (best p = 9.5 × 10⁻⁵). Gly substitutions: similar in both genes (β 0.057 vs. 0.063). **(paper)**
- GWAS: the *COL4A3/COL4A4* locus dominates hematuria, and the signal vanishes after adjusting for the WBS; HLA-B and THSD4 are independent loci. **(paper)**

## 6. Critical analysis

- Limitations (paper): European ancestry only; phenotypes from ICD-10 codes undercount asymptomatic microscopic hematuria; severe CKD is underpowered, so the authors do not extend the tolerance claim to it; the WBS uses per-variant ORs unconditioned on haplotype, so the founder-variant effect may partly reflect linked common variants.
- Weaknesses I see (my take): the mechanism ("trimer formation less dependent on α3(IV) than α4(IV)") is a hypothesis, not tested here. Healthy-volunteer selection in UK Biobank can bias penetrance downward. The WBS is built from the same cohort whose GWAS it then explains, so "no residual signal" is partly circular.
- What would change my mind: a biochemical or cell model showing equal trimer assembly for truncations in both genes, or a case-control clinic cohort where *COL4A3* truncations are as penetrant as *COL4A4*.

## 7. Relevance to my research

- Proposal hypotheses: argues against a model that represents perturbations as "gene knockout" alone, and for gene-identity-aware conditioning. It also hands us a negative-control style test: two paralogs in one complex should not be exchangeable.
- Hypotheses worth testing:
  1. **(untested domain first)** In a Perturb-seq set, do paralog pairs in one complex (e.g., two subunits of a heteromer) produce different responses that a model using shared embeddings (e.g., a sequence-similarity gene embedding) fails to separate? Falsified if the model's predicted effect for each paralog already tracks the measured difference.
  2. Gene-embedding choice: does a model with paralog-aware embeddings beat one with a variant-class label on held-out paralogs? Falsified if no improvement over a mean baseline.

## 8. Related work

ACMG variant classification; gnomAD constraint metrics; earlier clinical-cohort Alport heterozygote penetrance estimates (cited by the authors).

## Resources

- Primer: [human-genetics-and-variant-effects.md](../01-foundations/human-genetics-and-variant-effects.md)

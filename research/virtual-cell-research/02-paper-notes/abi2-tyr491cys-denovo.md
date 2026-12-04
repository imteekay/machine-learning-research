# ABI2 p.Tyr491Cys: a recurrent missense hotspot defines a neurodevelopmental syndrome

> Argilli et al. *Recurrent de novo ABI2 p.Tyr491Cys variants define a neurodevelopmental syndrome with corpus callosum hypoplasia and white matter abnormalities* (Research Letter). The American Journal of Human Genetics 113, 2453–2455 (2026). [PDF](../papers/Recurrent-de-novo-ABI2-p.Tyr491Cys-variants-define.pdf) · DOI: 10.1016/j.ajhg.2026.10.003 · Code: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md) (clinical translation); peripheral to the core path.
- **Status**: read (three-page letter; no functional experiments in it)
- **Read on**: 2026-12-04

## 1. TL;DR

- **What**: nine unrelated people with rare heterozygous *ABI2* missense variants: seven with the recurrent c.1472A>G (p.Tyr491Cys) in the SH3 domain, one p.Val463Ala, one p.Val204Met. All absent from gnomAD v4.1; de novo confirmed by parental testing in seven. **(paper)**
- **Why it matters for the virtual cell**: it is a clean example of **allele-specific phenotype within one gene**. The recurrent SH3 variant carries a consistent MRI pattern (corpus callosum hypoplasia, periventricular T2-FLAIR hyperintensities); the two non-recurrent variants outside the SH3 domain did not. The mechanism is unknown, so there is nothing yet to model, only a target for a variant-effect model.
- **Main claim**: *ABI2* is a neurodevelopmental disorder gene (Rac–WAVE actin signalling), and p.Tyr491Cys is a hotspot defining a recognisable syndrome with developmental delay, epilepsy (6/9), macrocephaly (7/8, +2.5 to +4.2 SD) and autism features. **(paper)**

## 2. Problem it solves

Before this, only two de novo missense variants in autism were known, with no clinical detail, so no gene–disease link could be established. International data sharing (GeneMatcher) assembled the cohort.

## 3. Method

Exome or genome sequencing, centrally reviewed brain MRIs, clinician questionnaires, gnomAD v4.1 frequency check, CADD (32) and MPC (1.88) for p.Tyr491Cys, AlphaFold model of ABI2 and a WAVE regulatory complex structure (PDB 7USC) to place the residues. Structural modelling predicts local disruption of SH3 tertiary structure and of contacts with Tyr533 and Glu498 (MANE numbering). **(paper)**

## 4. Data

Nine individuals; individual-level data on request under data-use agreements. No functional assays and no new public dataset.

## 5. Evaluation and results

- Recurrent group (n = 7): all had marked corpus callosum hypoplasia and periventricular hyperintensities, usually with a small anterior commissure and mildly reduced white-matter volume; myelination normal. **(paper)**
- Non-recurrent (n = 2): no corpus callosum abnormality; one mild periventricular hyperintensity, one normal MRI. **(paper)**
- Shared across the nine: moderate-to-severe developmental delay and/or intellectual disability; epilepsy in six (onset mostly before age two); regression in three. **(paper)**
- Support is the consistency of the phenotype and de novo recurrence, not a statistical test; no case–control burden analysis is reported. **(paper)**

## 6. Critical analysis

- Limitations (paper): the authors state that functional studies are needed to establish the mechanism. The sample is small and the non-recurrent comparison has only two people.
- Weaknesses I see (my take): (1) recurrence at one residue plus de novo status is strong evidence, but with no burden test against expected missense de novo rates in *ABI2* the gene-level claim rests on that alone; (2) "distinct syndrome" for the SH3 variant rests on n = 7 and a two-person comparison; (3) loss of function vs. gain of function vs. dominant-negative is open. The report does not say whether *ABI2* is LoF-constrained or whether truncating variants cause disease, which would separate those.
- What would change my mind: additional carriers of outside-SH3 variants with corpus callosum hypoplasia (the SH3 specificity would fail), or truncating variants with the same phenotype (a LoF mechanism).

## 7. Relevance to my research

- Proposal hypotheses: tangential. It supports the point that a gene-level knockout label cannot stand in for allele-level effects, and it names a complex (the WAVE regulatory complex) where the effect plausibly propagates through interaction partners.
- Hypotheses worth testing:
  1. **(untested domain first)** Do public sequence or structure variant-effect scores (AlphaMissense) separate p.Tyr491Cys from the two non-recurrent *ABI2* variants, and from background missense variants in the SH3 domain? Falsified if the scores rank the hotspot no higher than random SH3 missense variants.
  2. In a neuronal Perturb-seq dataset, does knockdown of *ABI2* shift the same pathway genes as *CYFIP2*, *NCKAP1* and *WASF1* knockdown (other WAVE-complex members)? Falsified if the responses are uncorrelated, which would weaken the "shared complex" reading.

## 8. Related work

Rac–WAVE disorders (*RAC1*, *CYFIP2*, *NCKAP1*, *WASF1*); *Abi2*-deficient mice with corpus callosum defects (Grove et al. 2004).

## Resources

- Primer: [human-genetics-and-variant-effects.md](../01-foundations/human-genetics-and-variant-effects.md)

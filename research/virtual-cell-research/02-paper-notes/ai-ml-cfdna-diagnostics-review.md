# Review: AI and ML in cfDNA-based diagnostics (Tsui, Ding, Jiang, Lo)

> Tsui WHA, Ding SC, Jiang P, Lo YMD. *Artificial intelligence and machine learning in cell-free-DNA-based diagnostics*. Genome Research 35(1):1-19 (Jan 2025). DOI [10.1101/gr.278413.123](https://doi.org/10.1101/gr.278413.123) · PMID 39843210 · PMC11789496 · open access (CC BY-NC per search result) · Code: n/a (review)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical translation; diagnostic side-track, anchor chosen by me)
- **Status**: skimmed (first ~100k of ~274k characters of the PMC text: abstract, structure, summary tables of cited studies, pitfalls statements; the Fragmentomics body text and Future directions were NOT read in detail; the genome.cshlp.org URL returned 403)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: review of ML/AI for cfDNA: biology, ML primer (deep learning, dimensionality, regularization, model evaluation), NIPT, mutation, methylation and fragmentomics cancer liquid biopsies, pitfalls, future directions. **(paper)**
- **Why it matters**: concise map of model choices and validation pitfalls. **(my take)**
- **Main claim**: classical ML often suits small cohorts; deep learning and transformers need large samples; multicenter, large trials and biological validation are still required. **(paper)**

## 2-3. Problem and content

Section list as read: Biology of cfDNA; Intro to AI/ML (Deep learning; Too many dimensions spoil the model; Dimensionality reduction and regularization; Model evaluation); NIPT; Genetic mutation-based; Methylation-based (tissue-of-origin decoding; detection/localization/staging); Fragmentomics (size profiles, end motifs, repeat elements, inference of methylomic/transcriptomic signals); Common pitfalls (Confounding effects, Leakage); Future directions. **(paper)** Rule of thumb cited: about 10 training samples per weight, more conservatively 50. **(paper)**

## 4. Data

None (review). Studies it tabulates (as I read them, performance as reported by the review): CCGA methylation panel (Liu 2020): sensitivity 67.3% for stage I-III, specificity 99.3%, tissue-of-origin accuracy 93%, 15,254 samples; DELFI: AUC 0.94, 79% of stage I-III at 95% specificity, tissue of origin 61%; A-PLUS (Alu profiles, SVM): 40.5% sensitivity at 98.5% specificity across 11 cancer types, 51% combined; several HCC end-motif/FRAGMA models with AUC 0.89-0.98; DISMIR AUC 0.99 (0.91 at 0.01-0.1x depth). Not independently checked by me.

## 5. Evaluation and results (what the review says about validation)

k-fold CV is standard but blocked CV should be considered for dependent samples; leakage arises when features (e.g. methylation panel) are selected on the whole dataset before CV; CCGA is cited as rigorous since validation data was locked and double-blinded; batch/center effects (samples from different processing centers cluster separately; BMI and ambient temperature linked to cfDNA parameters); a significant gap exists in direct head-to-head comparison between approaches. **(paper)**

## 6. Critical analysis

- Limitations (paper): authors disclose equity holdings/patents related to liquid biopsy; some cited models "in prep". **(paper)**
- Weaknesses I see (my take): a narrative review, not a benchmark; performance numbers are from heterogeneous studies with different validation designs and are not comparable; authors have commercial conflicts. I did not verify the cited numbers against primary papers.
- What would change my mind: n/a.

## 7. Relevance to my research

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).
- **E1**: checklist for leakage-free pipelines (feature selection inside folds; locked validation set; blocked CV).
- **FW2 (sequence encoder)**: cites a cfDNA read language model (ACID, per a search snippet, not read) and notes transformers need huge sample sizes: supports testing against small-cohort classical baselines.
- **E2**: notes the lack of head-to-head comparisons; fusion experiments should include them.
- **E4**: multicenter trials and batch effects frame the transfer experiment.
- **E3**: stresses biological validation of ML conclusions.
- E0, FW3: nothing verified.

## 8. Related work

[DELFI](delfi-cfdna-fragmentation.md), [CRC confounders](cfdna-crc-confounder-aware-validation.md), [Nat Med 2025](multidimensional-cfdna-fragmentomics-natmed-2025.md). A 2025 Cancer Cell fragmentomics review and PubMed 41043439 appeared in search; not read.

## Resources

- https://pmc.ncbi.nlm.nih.gov/articles/PMC11789496/
- https://genome.cshlp.org/content/35/1/1.full (403 for my fetch)

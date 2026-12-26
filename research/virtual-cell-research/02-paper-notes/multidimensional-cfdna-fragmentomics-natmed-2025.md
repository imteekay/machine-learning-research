# Multidimensional cfDNA fragmentomics MCED test (Nature Medicine 2025)

> Bao H, Yang S, Chen X, Dong G, Mao Y, Wu S, Cheng X, Wu X, Tang W, Wu M, Tang S, Liang W, Wang Z, Yang L, Liu J, Wang T, Zhang B, Jiang K, Xu Q, Chen J, Huang H, Peng J, Xia X, Wu Y, Xu S, Tao J, Chong L, Zhu D, Yang R, Chang S, He P, Xu X, Zhang J, Shen Y, Jiang Y, Liu S, Zhang X, Wu X, Wang X, Shao Y. *Early detection of multiple cancer types using multidimensional cell-free DNA fragmentomics*. Nat Med 31(8):2737-2745 (2025; online 27 May 2025). DOI [10.1038/s41591-025-03735-2](https://doi.org/10.1038/s41591-025-03735-2) · PMID 40425843 · Code: not found

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical translation; diagnostic side-track, anchor chosen by me)
- **Status**: skimmed (abstract level only)
- **Read on**: 2026-12-17

**Access limits (honest)**: Nature page redirected to a login/cookie wall; PubMed page returned a bot-verification page. I only got the abstract summary via the Europe PMC record (which states the article is not open access and has no linked data or supplement) and a search snippet. The full text, Methods, stage breakdown, cancer-type list, and Data Availability statement were NOT read. The abstract was paraphrased by my fetch tool, so numbers below are as relayed, not verbatim.

## 1. TL;DR

- **What**: a multicancer early detection (MCED) test on plasma cfDNA whole-genome sequencing using genetic and multiple fragmentomic feature types. **(paper, abstract)**
- **Why it matters**: a recent, large, multi-feature fragmentomics study with an independent cohort and a preliminary prospective asymptomatic cohort, the closest published analogue to a fusion design. **(my take)**
- **Main claim**: internal validation cohort 3,021 cancer / 3,370 controls; independent cohort 677 cancer / 687 controls with 87.4% sensitivity, 97.8% specificity, 82.4% tissue-of-origin accuracy; preliminary results in 3,724 asymptomatic participants: 53.5% sensitivity (mostly early-stage cancers) and 98.1% specificity. **(paper, abstract)**

## Research summary

- **Context/Gap/Approach**: MCED from fragmentomics; features are "multidimensional" (genetic plus fragmentomic). Which exact features (e.g. fragment size, end motifs, CNV, nucleosome) and which model: NOT READ.
- **Results**: as above. **(paper, abstract)**
- **Implications**: the sensitivity drop from 87.4% (symptomatic/diagnostic-type cohort, my inference, unverified) to 53.5% (asymptomatic screening-type) at ~98% specificity illustrates spectrum bias. **(my take)** I did not read the cohort definitions to confirm.

## 2-4. Problem, method, data

Not read beyond the abstract. Data availability: Europe PMC flags no associated data; Data Availability statement UNVERIFIED (access conditions, accession numbers unknown). Authors' affiliations/institution not verified by me. Code: none found.

## 5. Evaluation and results

Metrics above; per-stage sensitivity, per-cancer-type sensitivity, and the validation design for the internal cohort (random split vs center holdout) NOT read. The independent cohort is the stronger design, but whether it came from different centers/time is unverified. **(my take)**

## 6. Critical analysis

- Limitations (paper): not read. The abstract calls the asymptomatic results preliminary. **(paper)**
- Weaknesses I see (my take): cannot assess without full text; headline 87.4% is not comparable to the asymptomatic 53.5% and should not be quoted as a screening sensitivity. Specificity ~98% implies ~2% false positives, which matters for screening PPV.
- What would change my mind: published per-stage sensitivities and the prospective cohort's follow-up outcome.

## 7. Relevance to my research

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md).
- **E1**: the internal-vs-independent cohort structure is the design to copy (cohort holdout); the stage and cohort breakdown must be pulled from the full text before using as a benchmark.
- **E2 (fusion)**: "multidimensional" features are a fusion-style baseline to beat or match; which fusion scheme was used is unknown.
- **E4**: independent cohort and tissue-of-origin accuracy (82.4%) inform cross-center and cancer-type transfer targets.
- Nothing verified for E0, FW2, E3, FW3.

## 8. Related work

[DELFI](delfi-cfdna-fragmentation.md); [review](ai-ml-cfdna-diagnostics-review.md); [CRC confounders](cfdna-crc-confounder-aware-validation.md). A search also surfaced a 2025 PMC paper on multidimensional fragmentomics for breast cancer (PMC12801790) that I did not read.

## Resources

- DOI: https://doi.org/10.1038/s41591-025-03735-2
- PubMed: https://pubmed.ncbi.nlm.nih.gov/40425843/

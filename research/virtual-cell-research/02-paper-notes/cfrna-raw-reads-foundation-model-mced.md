# Raw-read cfRNA foundation model (Eigen Bio): 2.5B transformer on 150bp reads for MCED

> Lee S, Kim R, Kim B (Eigen Bio). *Beyond Annotation: Leveraging Raw RNA-seq Reads via Foundation Models for Multi-Cancer Early Detection*. medRxiv preprint, v1 posted 2025-12-18. DOI [10.64898/2025.12.17.25342371](https://doi.org/10.64898/2025.12.17.25342371) · Code: none (weights and code "available upon request")

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: see the [multimodal diagnostic proposal](../00-plan/proposals/multimodal-diagnostic-proposal.md) (no virtual-cell roadmap phase fits directly)
- **Status**: skimmed (read via an HTML text extraction of the full text; the PDF streams were not decodable and the Tables 1-4 and figure contents were not available to me)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: An annotation-free transformer encoder (about 2.5B parameters) pretrained on 10 billion raw 150 bp RNA-seq reads, then fine-tuned with an attention-pooled MLP head to classify cancer vs healthy from cfRNA / platelet RNA. **(paper)**
- **Why it matters**: It is the most extreme version of "skip alignment and annotation, feed raw reads to a sequence FM", which is exactly the FW2 question. It also shows how thin the public cfRNA labels are. **(my take)**
- **Main claim**: Early-stage plasma AUROC of 89.7% (CRC), 88.6% (LUAD), 88.2% (ESCA), 90.7% (STAD); platelet AUROC up to 99.45% (pancreatic) and 99.04% (glioblastoma); 30% of top features from unannotated regions. **(paper)**

## Research summary

- **Context (already known)**: Conventional screening covers single sites; cfRNA pipelines depend on alignment and gene annotation. **(paper)**
- **Gap (not known)**: Whether raw reads carry usable cancer signal without annotation. **(paper)**
- **Hypothesis**: A read-level FM with masked-nucleotide and contrastive pretraining captures signal that annotation discards. **(paper)**
- **Approach**: Pretrain on 10B public reads, embed reads, pool with attention, classify; 5-fold patient-level CV plus 20% held-out test. **(paper)**
- **Results**: See TL;DR; no CI values appear in the text I read. **(paper)**
- **Implications**: Headline numbers come from two public GEO cohorts with a few hundred samples each, without external validation; I would treat them as a feasibility signal only. **(my take)**

## 2. Problem it solves

Annotation-dependent cfRNA pipelines lose reads from unannotated regions (introns, repeats, unannotated transcripts). The authors argue a sequence model can use those directly. **(paper)**

## 3. Method

- Transformer encoder: 32 layers, 20 heads, hidden 2048, vocabulary A/T/G/C + mask + pad; read embedding 2048-d, attention-weighted pooling over reads per sample. **(paper)**
- Pretraining: BERT-style masking of 15% nucleotides plus contrastive loss (reads with >=70% overlap are positives); 8 H100, 500k steps, AdamW lr 1e-4, about 2 weeks. **(paper)**
- Head: 3-layer MLP, dropout 0.1, class-balanced cross-entropy, temperature scaling. **(paper)**
- Reported inconsistency: results say learned positional embeddings, Methods mention both learned embeddings and RoPE. **(paper)**
- Ablation: removing contrastive learning lowers overall AUROC by 8.3% (relative vs absolute not specified). **(paper)**
- Inference under 30 s per sample on a standard GPU. **(paper)**

## 4. Data

- Pretraining: 10B 150 bp reads (quality >=30) from "publicly available RNA-seq experiments". The sources are not named; the pretraining data is cited to BERT and GPT-3 papers (refs 42, 43), which are not data sources. **(paper)**
- Labeled cohorts (**paper**):

| Dataset | Sample | Healthy | Cancer | Notes |
|---|---|---|---|---|
| GSE174302 | plasma cfRNA | 98 | 275 | stage I-II; Methods list CRC, liver, stomach, lung |
| GSE183635 | platelets (TEP) | 390 | 138 | ovarian, mostly stage I-II |

- The text also reports platelet results for pancreatic, glioblastoma and lung (a lung cohort of 462 cancer samples), whose source dataset is not identified in what I read. ESCA appears in results but not in the Methods dataset description. Hepatobiliary is mentioned in stratification but no such cohort is reported. **(paper)**
- No new dataset to register in [datasets](../03-data/datasets.md); GEO accessions GSE174302 and GSE183635 are the ones to verify. **(my take)**

## 5. Evaluation and results

- Validation: patient-level stratified 5-fold CV with 20% held out for final testing. No external, held-out-cohort or prospective validation described. **(paper)**
- Early-stage plasma AUC: CRC 89.69, LUAD 88.56, ESCA 88.23 (accuracy 86.88, specificity 94.00), STAD 90.71. Specificity range 83.53-94.00%, "up to 95%" at chosen operating points. Sensitivity is described only qualitatively. **(paper)**
- Platelet: pancreatic AUROC 99.45, glioblastoma 99.04, lung 96.57. **(paper)**
- Intervals: Methods and the Figure 3 caption say bootstrapped 95% CIs (n=1000); I saw no CI values in the text. **(paper)**
- Baselines: none reported numerically. The Discussion claims superiority over annotation-dependent approaches, but no such comparison appeared in what I read (no gene-count + logistic regression, no PCA baseline). **(paper)**
- The "30% of top features from unannotated regions" comes from the top 10 features in one ovarian cohort (Fig. 5). **(paper)**

## 6. Critical analysis

- Limitations (paper): few cancer types and cfRNA datasets; larger cohorts needed; transformer representations hard to interpret.
- Weaknesses I see (my take):
  - Preprint, not peer reviewed; code and weights on request only; no competing-interests, funding or ethics statement found on the page although the authors are company-affiliated.
  - Platelet AUROCs of 96-99% on cohorts of a few hundred samples, with CV inside a single dataset, strongly suggest batch/cohort confounding (collection site, platform) rather than biology. Cancer and healthy samples in public GEO series often differ in batch. Random CV cannot detect that.
  - The 2.5B model is pretrained on public RNA-seq whose overlap with the GEO evaluation cohorts is not ruled out (not stated).
  - Pretraining-data provenance is unreported; the references for it are wrong.
  - No baseline on gene counts, which in my experience is a hard-to-beat baseline for small cfRNA cohorts.
  - Internal inconsistencies (RoPE vs learned positions, cohort lists) lower my confidence in the reporting quality.
- What would change my mind: leave-one-cohort-out or external-site results with CIs against a gene-count logistic regression, with released weights.

## Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E1 (single-modality benchmark / cohort holdout)**: directly informs; it is the cautionary example that random CV on one GEO series is not enough. Require leave-one-cohort-out.
- **FW2 (sequence encoder)**: informs the read-level raw-sequence option and the contrastive-overlap pretraining; test it against a counts baseline.
- **E4 (transfer across cancer types/centers)**: the paper claims but does not show cross-cohort generalization.
- **E3 (interpretability)**: the "unannotated features" claim is a falsifiable target.
- E0, E2, FW3: little. **(my take)**

## 7. Relevance to my research

- Hypotheses worth testing: (a) H: a raw-read encoder beats gene-count logistic regression under leave-one-cohort-out; null: equal within bootstrap CI. (b) H: batch-ID is predictable from the embeddings as well as cancer status (confounding check).

## 8. Related work

[Exai-1](exai-1-cfrna-language-model.md) (different company, abundance-based, small model), cfDNA fragment models ([cfDNA MIL](cfdna-mil-dna-foundation-embeddings.md)). GeneLLM (bioRxiv 2024.06.29.601341) appeared in search; not read.

## Resources

- medRxiv PDF: https://www.medrxiv.org/content/10.64898/2025.12.17.25342371.full.pdf (full text read via https://www.medrxiv.org/content/10.64898/2025.12.17.25342371v1.full)
- Could not verify: table contents, figure values, any independent critique or follow-up.

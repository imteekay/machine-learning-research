# CLIFTI-GPT: privacy-preserving federated fine-tuning of foundation models on clinical single-cell data

> Bakhtiari M., et al. *Clifti-GPT: Privacy-preserving federated fine-tuning and transferable inference of foundation models on clinical single-cell data*. Research Square preprint (2025). DOI: 10.21203/rs.3.rs-7917089/v1

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Preprint not opened; summary from search excerpts.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (excerpts)
- **Read on**: 2026-11-30

## Research summary

- **Context**: clinical single-cell data is sensitive and siloed. **(paper)**
- **Gap**: federated fine-tuning of scFMs with strong privacy tech; the only prior federated scRNA-seq FM (Tabula) lacks SMPC or other PETs. **(paper)**
- **Approach**: secure multiparty computation on top of scGPT so sites can fine-tune and run zero-shot inference without sharing patient data, statistics or models; GDPR-compatible by design. **(paper)**
- **Results**: within ~4% of centralized baselines on accuracy, precision, recall and macro-F1 for cell-type classification and reference mapping across six datasets (a second excerpt cites <2% accuracy loss in a large-scale setting). **(paper)**
- **Implications**: a template for training scFMs across hospitals. **(my take)**

## 1. TL;DR

- **What**: federated scGPT fine-tuning with SMPC.
- **Why it matters for the virtual cell**: a clinical virtual cell will be fine-tuned on data that cannot leave sites.
- **Main claim**: near-centralized accuracy with privacy guarantees. **(paper)**

## 2. Problem it solves

Fine-tuning scFMs on distributed clinical data.

## 3. Method

scGPT backbone + SMPC aggregation. Not read in detail.

## 4. Data

Six datasets (not named in excerpts).

## 5. Evaluation and results

Classification and reference mapping; no perturbation task.

## 6. Critical analysis

- Limitations: preprint, tasks are annotation not response prediction. **(my take)**
- Weaknesses I see: the baseline bar is centralized scGPT, which itself may not beat PCA ([zero-shot limitations](./zero-shot-scfm-limitations.md)); compute and communication costs not read. **(my take)**
- What would change my mind: parity shown against a simple centralized baseline, not only scGPT.

## 7. Relevance to my research

- Phase 6: federated fine-tuning is the realistic path for clinical cohorts.
- Hypotheses worth testing: *federated LoRA adapters on a frozen backbone retain accuracy at lower communication than full federated fine-tuning* (links E2.2).

## 8. Related work

[FedscGen](./fedscgen.md), [scPEFT](./scpeft.md), [scGPT](./scgpt.md).

## Resources

- https://www.researchsquare.com/article/rs-7917089/v1

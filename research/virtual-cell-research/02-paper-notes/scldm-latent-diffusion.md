# scLDM: a transformer VAE with a latent diffusion prior for exchangeable single-cell counts

> Palla G, Babu S, Dibaeinia P, Pearce JD, Li D, Khan AA, Karaletsos T, Tomczak JM. *Scalable Single-Cell Gene Expression Generation with Latent Diffusion Models*. Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), PMLR 306:95607-95648 (published 2026-09-29; 42 pages). [PMLR](https://proceedings.mlr.press/v306/palla26a.html) · [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/palla26a/palla26a.pdf) (9.9 MB, **not saved locally**; license not verified) · [OpenReview](https://openreview.net/forum?id=IRwg87oeJo) · Code: [czi-ai/scldm](https://github.com/czi-ai/scldm) (link from the PMLR page; **not inspected, not run**).

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) (distributional generative models); touches Phase 2 (embeddings)
- **Status**: read, partial. Text extracted from the PDF. Read: abstract, the introduction's contribution list, the experiment sections (4.1 to 4.3) with Tables 1 to 4, the limitations and conclusion, and appendices on compute (Table on GPU hours), data setup and K.6 to K.7. **Not read**: the method derivations (Section 3), the other appendices, and the contents of Figure 16 (its text extracts without clean labels).
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a VAE whose encoder and decoder use a Multi-head Cross-Attention Block (permutation-invariant pooling to fixed-size latent tokens, permutation-equivariant unpooling to counts), with the Gaussian prior replaced by a latent diffusion model (Diffusion Transformer, linear interpolants, flow-matching loss) that supports multi-attribute classifier-free guidance. **(paper)**
- **Why it matters for the virtual cell**: it is the generative model used in the context-coverage experiment of [virtual-cells-need-context](virtual-cells-need-context.md) (that paper has scLDM authors on it), so what this paper does and does not show about unseen contexts bounds that result. **(my take)**
- **Main claim**: state-of-the-art generation on observational and perturbational single-cell data and useful embeddings for classification. **(paper)** The tables are mixed on the perturbational datasets (Section 5).

## Research summary

- **Context**: single-cell counts are exchangeable across genes, but many generative models impose a gene ordering or use shallow networks. **(paper)**
- **Approach**: two-stage training (VAE, then latent diffusion), with Gaussian or negative-binomial likelihoods; evaluated on reconstruction, unconditional and conditional generation, perturbational generation, and embedding classification. **(paper)**
- **Results**: see Section 5.
- **Implications**: strong distribution matching on in-distribution tissue atlases; on perturbation data it is competitive, not uniformly best. **(my take)**

## 2. Problem it solves

Generate realistic count profiles without imposing an artificial gene order, and condition on several attributes at once (cell context and perturbation). **(paper)**

## 3. Method

Fully transformer-based VAE with fixed-size latent tokens; flow-matching latent prior with DiT; standard classifier-free guidance for multi-attribute conditioning (the paper reports it beat the additive guidance of CFGen in multi-attribute perturbation settings, Table 22). The Gaussian-vs-negative-binomial likelihood is task-dependent and chosen per task (a stated limitation). **(paper)** I did not read the derivations.

## 4. Data

- **Observational**: Dentate Gyrus, Tabula Muris, HLCA (human lung). **(paper)** The text never says "mouse"; I take Tabula Muris and Dentate Gyrus as mouse sets from their names, not from the paper. **(my take)**
- **Perturbational**: Parse 1M (a curated subset of the 10M human PBMC cytokine set; single donor, 18 cell types, 90 cytokines plus control; held out: CD4 Naive cells with 27 cytokines) and Replogle-Nadig (2,024 gene knockouts in four lines after the efficacy filter; held out: 372 knockouts in HepG2), both on the top 2,000 HVGs to match the STATE protocol. **(paper)**
- **Embedding evaluation**: scLDM-VAE at 20M, 70M and 270M parameters trained on Human CELLxGENE Census data; tested on COVID-19 lung donors and Tabula Sapiens 2.0. **(paper)**

## 5. Evaluation and results

Baselines: scVI, scDiffusion, CFGen (a single released checkpoint, so no standard errors) for observational tasks; CPA, scVI, scGPT, STATE-Tx and CellFlow for perturbational generation; TranscriptFormer, AIDO.Cell, Geneformer, scGPT, UCE for embeddings. Metrics: Wasserstein-2, MMD² (RBF), Fréchet distance, 1-NN accuracy, precision and recall. All numbers are the authors' own. **(paper)**

- **Reconstruction (Table 1)**: lowest error on all three datasets, for example Tabula Muris 4993.6 vs CFGen 5547.6, and Pearson 0.376 vs 0.136. **(paper)**
- **Observational generation (Table 2)**: lowest W2 and MMD² among scDiffusion, CFGen and scLDM (NB); the Gaussian-likelihood variant is much worse (for example Dentate Gyrus W2 17.678 vs 10.710). **(paper)**
- **Perturbational generation (Table 3)**: **not uniformly best.** On Parse 1M, CellFlow has lower W2 (11.836 vs 12.346) and MMD² (0.015 vs 0.020) than scLDM (NB); on Replogle, CellFlow has lower W2 (10.684 vs 11.554) and CPA is level (11.510 vs 11.554) while scLDM has lower Fréchet distance and better 1-NN and recall than most. The text says scLDM is "competitive... lowest or near-lowest". **(paper)**
- **Perturbation-prediction metrics**: the main text says scLDM is top on Parse 1M and best or second-best on Replogle (cell-eval metrics, Appendix K.6); the appendix text itself says "competitive". I did not read the figure values. **(paper)**
- **Compute**: for example Tabula Muris about 14.5 hours on 8 x A100 (Table in Appendix H); this is the only "14.5" in the paper. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: Gaussian vs NB likelihood is chosen per task; transcriptome only (no ATAC or protein).
- **Weaknesses I see (my take)**:
  - Held-out generalization is one cell type (CD4 Naive, 27 cytokines) in one donor and one cell line (HepG2, 372 knockouts); the claim of "generalization across unseen contexts" rests on those two holdouts.
  - Generation metrics (W2, MMD, FD) do not test whether a perturbation's target-specific effect is right; no linear, additive or mean baseline is shown in the tables I read, which the roadmap treats as required ([deep-learning-vs-linear-baselines](deep-learning-vs-linear-baselines.md)).
  - The comparison with STATE and CPA uses the top 2,000 HVGs, following STATE's protocol; whether results hold on full gene space is not shown.
  - The baselines trained on one dataset at a time are tuned by the authors; no seeds are described for CFGen.
- **What would change my mind**: scLDM beating a training-mean and a ridge baseline on perturbation-referenced metrics (for example Systema-style) for a held-out context.

## 7. Relevance to my research

- It is a reference for exchangeable, set-based generators and for multi-attribute guidance. It does not by itself say anything about causal effects. **(my take)**
- **Table discrepancies, not carried into other notes**: (a) the table's "`scLDM.CD4` tuned on about 14.5M CD4+ T cells" is **not in this paper**; "14.5" here is GPU hours, and "CD4" appears only in the CD4 Naive holdout. The related [virtual-cells-need-context](virtual-cells-need-context.md) paper uses scLDM on a CD4+ T-cell Perturb-seq corpus, which may be the source; unverified. (b) The table lists the venue as "ICML / Bioinformatics"; the only "Bioinformatics" in the paper is the scDiffusion reference. (c) "Single-species" cannot be confirmed: the text does not say, and the datasets by name include a mouse atlas.
- Hypothesis worth testing **(my take, untested)**: **H-a**, scLDM's perturbational advantage on distribution metrics disappears against a training-mean plus per-gene scale baseline on an unseen-context split. Null: it holds. Would need the released model; not run.

## 8. Related work

[virtual-cells-need-context](virtual-cells-need-context.md), [state-arc](state-arc.md), [perturbdiff](perturbdiff.md), [norman-2019-genetic-interactions](norman-2019-genetic-interactions.md).

## Resources

- [PMLR](https://proceedings.mlr.press/v306/palla26a.html) · [OpenReview](https://openreview.net/forum?id=IRwg87oeJo) · [code](https://github.com/czi-ai/scldm)

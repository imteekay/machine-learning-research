# MIT Multimodal AI course: alignment, fusion and cross-modal generation

> MIT MI group. *Multimodal AI* (Spring 2026), lectures and playlist. https://mit-mi.github.io/mmai-course/spring2026

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. Written from background knowledge of the course's public syllabus structure (modalities, alignment, fusion, generation); individual lecture contents not re-watched.

- **Roadmap phase(s)**: [Phase 0](../00-plan/roadmap.md#phase-0-foundations), [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: multimodal learning has a shared taxonomy: representation, alignment, fusion, translation, co-learning. **(paper)**
- **Gap**: a unified view for RNA, ATAC, protein, images and text in one cell state.
- **Approach**: lectures map each task to model families (contrastive, fusion transformers, diffusion).
- **Results**: a vocabulary and reading list for cross-modal work.
- **Implications**: the course gives the ML language of Phase 3 and 5. **(my take)**

## 1. TL;DR

- **What**: a graduate course on multimodal machine learning.
- **Why it matters for the virtual cell**: RNA, ATAC, spatial and histology are modalities of one cell state; the same questions recur: what is shared vs modality-specific, how to align, what happens when a modality is missing.
- **Main claim**: choose alignment, fusion or translation by what you need at inference time. **(paper)**

## 2. Problem it solves

Shows which multimodal tool fits which question.

## 3. Method (taxonomy to carry over)

- **Alignment**: contrastive (CLIP/InfoNCE), CCA, OT. RNA↔ATAC (scCLIP) and H&E↔expression (OmiCLIP) are CLIP-style. **(my take)**
- **Fusion**: early (concatenate), late (average heads), intermediate (cross-attention, product of experts as in MultiVI). **(paper)**
- **Translation / generation**: predict one modality from another (scTranslator, BABEL); diffusion for conditional generation. **(paper)**
- **Missing modality**: robustness when ATAC is absent at test time; clinically the usual case. **(my take)**
- **Shared vs private information**: partial information decomposition; some RNA variance is not explained by ATAC and vice versa. **(paper)**

## 4. Data

None; examples span vision, language, audio, health.

## 5. Evaluation and results

Not applicable.

## 6. Critical analysis

- Limitations: general modalities, few omics examples. **(paper)**
- Weaknesses I see: contrastive alignment can match batch-specific structure rather than biology; omics-specific controls are needed. **(my take)**
- What would change my mind: a cross-modal alignment benchmark where batch-shuffled pairs score as well as true pairs.

## 7. Relevance to my research

- Hypotheses worth testing: *RNA↔ATAC contrastive alignment retrieves the true paired cell above a within-batch shuffled null, and the margin shrinks on held-out donors*; see [E3.2](../04-experiments/multiomics-chromatin/E3.2-rna-atac-alignment/README.md).

## 8. Related work

[scCLIP](./scclip.md), [OmiCLIP](./omiclip-loki.md), [Towards multimodal foundation models](./multimodal-foundation-models-cell-biology.md).

## Resources

- Course: https://mit-mi.github.io/mmai-course/spring2026

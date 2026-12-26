# SAEs on a small gene language model (HyenaDNA): TF-motif features at layer 3

> Guan H., He J., Zhang J. *Sparse Autoencoders Reveal Interpretable Structure in Small Gene Language Models*. arXiv:2507.07486 (v1, 10 Jul 2025). [arXiv](https://arxiv.org/abs/2507.07486) · DOI [10.48550/arXiv.2507.07486](https://doi.org/10.48550/arXiv.2507.07486) · Code: none linked on the arXiv page

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (arXiv HTML read through a summarising fetch, not line by line; the figures, including Figure 3 where the numeric precision/recall values live, were not seen)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: (paper) A short paper training an SAE on layer-3 activations of HyenaDNA-small-32k and annotating features against JASPAR TF binding sites on chromosome 14.
- **Why it matters for the virtual cell**: (my take) It is the cheapest existing demonstration of a DNA-SAE pipeline: a model small enough to run on a laptop-class GPU.
- **Main claim**: (paper) Even this small model encodes biologically meaningful genomic features, such as TF binding motifs, that SAEs recover.

## 2. Problem it solves

(paper) Prior SAE work targeted large models; it was unclear whether SAEs work on models with few parameters.

## 3. Method

- **Model** (paper): HyenaDNA-small-32k, pretrained at single-nucleotide resolution on the human reference genome (GRCh38). The paper (in what I read) does not state parameter count, number of layers or d_model; the HyenaDNA HF card lists about 4.07M parameters (see [evo2.md](evo2.md), Alternatives), which I take as the model identity, not as a statement of this paper. **(my take)**
- **SAE** (paper): 8,192 latent features (32x expansion), L1 penalty 0.1, batch size 2,048, learning rate warmed up over the first 5% of steps then fixed at 1e-6; activations globally shuffled; trained on layer 3 only. SAE type beyond "sparse autoencoder" is not specified; achieved sparsity not reported. Interpretation: expansion 32x implies layer width 256, consistent with a small HyenaDNA (my arithmetic, not stated).
- **Training data** (paper): 32 kb sequences from the human reference genome.

## 4. Data

(paper) JASPAR TFBS annotations for chromosome 14 via the UCSC Table Browser, filtered by motif frequency and p-value, converted to nucleotide-level labels; feature active above an activation threshold of 0.15. No new dataset.

## 5. Evaluation and results

- Metrics: precision, recall, F1 per feature. The text gives no numbers; they are only in Figure 3, which I could not see. Qualitatively: nucleotide features high precision with varying recall; TF features MA1596.1, MA2121.1 and MA0052.5 showed "relatively high precision" with variable recall. **(paper)**
- Only layer 3 was analysed; there is no layer comparison, no comparison with raw neurons or a PWM-scanning baseline. **(paper)**
- Hardware: not stated. Code: not found; no Hugging Face artefacts found on the arXiv page.

## 6. Critical analysis

- **Limitations (paper)**: no dedicated limitations section. Recall varies, attributed to regulatory-element complexity and redundancy; evaluation is chromosome 14 and one model; generalisation to non-coding regions, species variation and other modalities is left to future work.
- **Weaknesses I see (my take)**: a JASPAR motif is a short sequence pattern, so a feature with high precision on it may just be a k-mer detector, which a PWM scan finds trivially. Without a scan baseline "TF-motif recovery" is weak evidence of regulatory knowledge. A 32x SAE on one layer of a tiny model, no seeds, no thresholds sensitivity, no peer review that I could verify (arXiv v1 only).
- **What would change my mind**: features that beat a PWM scan when the motif is embedded in shuffled context, or that predict ChIP-seq signal.

## 7. Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E3 (interpretability)**: a low-compute pilot. HyenaDNA-small-32k (BSD-3-Clause per HF card; T4 suggested for inference) plus a layer-wise SAE lets the student debug the full probe/SAE/annotation pipeline before paying for Evo 2. The motif-plus-PWM-scan control above is a cheap addition.
- **FW2 (sequence encoder)**: it shows a small model suffices for motif-level features, which suggests including a small model as the cheap arm of FW2. It says nothing about cfDNA fragments.
- Hardware stated in the paper: none; my estimate for the SAE is a single consumer GPU or even CPU, not verified.

## 8. Related work

[Evo 2](evo2.md), [Nair et al. 2026](genomic-lm-sparse-autoencoders-nair-2026.md) (larger scale, more layers, more concepts), [SAEs on scFMs](scfm-sparse-autoencoders.md).

## Resources

- arXiv HTML: https://arxiv.org/html/2507.07486
- Not accessed: PDF figures, any code. The first author's affiliation and a venue (if any) were not captured.

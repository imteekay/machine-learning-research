# Evo 2: a 40B-parameter, 1 Mb-context DNA language model trained on all domains of life

> Brixi G., Durrant M. G., Ku J., et al. (Arc Institute and collaborators; senior authors include Brian Hie and Patrick Hsu). *Genome modelling and design across all domains of life with Evo 2*. Nature 652(8112):1349-1361 (Apr 2026); bioRxiv preprint DOI: [10.1101/2025.02.18.638918](https://doi.org/10.1101/2025.02.18.638918) · Code: [ArcInstitute/evo2](https://github.com/ArcInstitute/evo2) · Weights: [Hugging Face `arcinstitute`](https://huggingface.co/arcinstitute/evo2_7b) (no PDF stored in the repo)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (I read the Arc Institute PDF text version, 65 pages: abstract, Sections 2.1-2.4 on architecture, variant effect prediction and SAEs, Discussion, the architecture table, parts of Methods. I did not read generation, safety, or most supplementary tables; the Nature version was not opened. The paper cites the bioRxiv-era text, so numbers may differ from the Nature version.)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: (paper) An autoregressive DNA language model (StripedHyena 2 convolution/attention hybrid) at single-nucleotide resolution, released at 1B (base, 8 kb), 7B and 40B parameters, with a context of up to 1 million tokens, trained on OpenGenome2 (over 8.8 trillion nucleotides from bacteria, archaea, eukarya and bacteriophage).
- **Why it matters for the virtual cell**: (my take) It is the main open-weight, general-purpose DNA encoder. It is the default candidate for a frozen "sequence encoder" whose embeddings could be fed to downstream models, and it is the model on which the DNA-SAE literature is built.
- **Main claim**: (paper) Zero-shot variant effect prediction without human variant training: state of the art for noncoding, non-SNV and splice variants in ClinVar/SpliceVarDB, strong BRCA1/BRCA2 results; a supervised head on Evo 2 40B embeddings reaches AUROC 0.94 / AUPRC 0.84 on BRCA1 coding SNVs. SAE features recover exons, introns, TF-motif-like patterns, prophages.

## 2. Problem it solves

(paper) Earlier DNA models were short-context, trained on narrow taxa, or both. Evo 2 aims at one generalist model for prediction (variant effects) and design (genome-scale generation) across all domains of life.

## 3. Method

- **Architecture** (paper): StripedHyena 2, a multi-hybrid with three input-dependent convolution operator types (Hyena-SE with filter length 7, Hyena-MR length 128, Hyena-LI long implicit) plus attention. Table 2 of the paper:

| | 40B | 7B | 1B base |
|---|---|---|---|
| Parameters | 40.3B | 6.5B | 1.1B |
| Layers | 50 | 32 | 25 |
| Hidden size | 8,192 | 4,096 | 1,920 |
| Tokens seen | 9.3T | 2.4T | 1T |

- **Training** (paper): two phases. Pretraining at 8,192-token context with data weighted toward genic windows, then multi-stage midtraining extending to 1 Mb. Reweighted cross-entropy that down-weights repeats. Eukaryotic-host virus genomes were excluded on purpose.
- **Checkpoints** (code, README + HF model cards): `evo2_40b` (1M ctx), `evo2_20b` (1M), `evo2_7b` (1M), `evo2_7b_262k`, `evo2_40b_base` (8K), `evo2_7b_base` (8K), `evo2_1b_base` (8K), `evo2_7b_microviridae` (fine-tune). I did not find the 20B size described in the paper text I read; it appears in the README only.
- **Embedding extraction** (code): call the model with `return_embeddings=True` and `layer_names=[...]` (README example `blocks.28.mlp.l3`); the README says intermediate-layer embeddings tend to work better than final ones. Forward pass returns logits of shape (batch, length, vocab). For long sequences the README points to Savanna or NVIDIA BioNeMo instead of Vortex.
- **Layer choice in the paper**: for the BRCA1 classifier, embeddings from every block of the 40B model were tested and block 20 was best (AUROC 0.92 in the layer scan, Methods); final heads used blocks 26 and 3 in two configurations. For SAEs, layer 26 was chosen after a preliminary analysis (paper). (paper)

## 4. Data

(paper) OpenGenome2 (over 8.8T nucleotides; non-redundant curated sequences; the only human genome in it is the reference genome). Hosted as `arcinstitute/opengenome2` on Hugging Face (model card). Not a new dataset for this repo, but relevant for the FW2 contamination check: pretraining saw the human reference genome and no human variants or cfDNA. **(my take)**

## 5. Evaluation and results

- **ClinVar zero-shot** (paper): for coding SNVs the 40B and 7B ranked 4th and 5th behind AlphaMissense, ESM-1b and GPN-MSA; for coding non-SNVs and noncoding SNV/non-SNV, Evo 2 was best in the comparison. Splice variants (SpliceVarDB): best zero-shot.
- **BRCA1/BRCA2** (paper): state of the art for noncoding SNVs, and for coding+noncoding combined. Supervised NN on 40B embeddings: AUROC 0.94 / AUPRC 0.84 on coding SNVs; 0.95 / 0.86 on all SNVs (20% of SNVs held out as test; the same BRCA1 data used to choose the layer).
- **SAE interpretability** (paper): BatchTopK SAE on layer 26, trained on 1 billion tokens split evenly between complete eukaryotic and prokaryotic genomes. Features found by contrastive feature search: prophage/CRISPR spacer (f/19746), ORFs, intergenic, tRNA, rRNA, alpha-helix/beta-sheet, frameshift/premature stop (f/24278), exon (f/15680), intron (f/28339), exon-intron boundaries (f/1050, f/25666), TF-motif-like activations in human promoters; exon/intron features transferred to the woolly mammoth genome. These are shown as qualitative examples and figures, not as a systematic benchmark with precision/recall over hundreds of concepts (that is what [Nair et al. 2026](genomic-lm-sparse-autoencoders-nair-2026.md) adds). An interactive tool across 104 genomes is released. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: the Discussion states that naive long-context training on raw eukaryotic genomes (mostly noncoding) hurt downstream performance, which motivated the data weighting. I did not find a dedicated limitations section in the text I read. Biosafety: eukaryotic viruses excluded; the paper notes dual-use considerations.
- **Weaknesses I see (my take)**:
  - Evaluation is on the human reference genome context of germline variants. There is no cfDNA, fragment, or short-read evaluation. Fragments of 100-200 bp are far shorter than the 8 kb/1 Mb contexts used in training; embeddings of such short inputs are out of the regime studied. I found no paper applying Evo 2 embeddings to cfDNA (one search, nothing relevant).
  - The BRCA1 supervised result uses the same dataset to choose the layer and train the head; the held-out split is within one gene.
  - Independent critique: [Mathur and Sachidanandam](evo2-variant-effect-blind-spots.md) report context sensitivity and weak short-range signals in a mitochondrial benchmark (preprint, small datasets).
  - SAE features are qualitative; the paper does not report that interventions on features change variant predictions.
- **What would change my mind**: a frozen Evo 2 embedding beating fragment length/end-motif features on cfDNA under leave-one-cohort-out.

## 7. Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **FW2 (sequence encoder on cfDNA fragments)**: Evo 2 is the primary open-weight candidate but not a cheap one. Practical points for a Master's student with limited compute:
  - **License**: code Apache-2.0 (repo LICENSE read: Apache-2.0 with some bundled third-party notices); HF model card for `evo2_7b` states Apache-2.0. I did not check the licence on each of the other checkpoints individually.
  - **7B hardware** (code): runs in bfloat16 on any supported GPU without Transformer Engine ("light install"); Linux with CUDA 12.1+ (WSL2 limited), Python 3.11/3.12. The README gives no VRAM figure. Rough estimate (my take): 6.5B parameters in bf16 is about 13 GB of weights, so a 24 GB card is plausible for short sequences but I have not tested it.
  - **1B base, 40B, 20B**: the README says these require FP8 via Transformer Engine on an NVIDIA Hopper GPU; the 40B needs multiple H100s. So the "small" model is not easier to run on an Ampere/consumer card than the 7B according to the README. (code)
  - **Hosted alternative**: NVIDIA NIM / build.nvidia.com hosted API for the 40B (needs an API key). Sending cfDNA-derived sequences to a third-party endpoint is a data-governance question to settle first; public cohort data would be less sensitive than patient data. **(my take)**
  - Nair et al. ran Evo 2 7B on one H100 for embeddings.
  - Decision: use `evo2_7b` with intermediate layers (around block 20-28 per the layer scans above, to be re-tuned on cfDNA), compare against a smaller open model from "Alternatives" below, and run both under identical MIL heads.
- **E3 (interpretability)**: the layer-26 BatchTopK SAE recipe (1B tokens, 50/50 eukaryote/prokaryote) is the starting point; see Nair et al. for the quantitative recipe and a released human SAE. Features must still pass the proposal's claim rule (annotation + intervention + confounder test), which Evo 2's paper does not test.
- **Pretraining overlap**: only the human reference genome is in OpenGenome2; cfDNA reads from healthy individuals are not, but reference-genome overlap is complete for any aligned fragment. **(my take)**

## Alternatives (open-weight DNA models for fragment embeddings)

Only items whose licence I saw on a model card or repo page this session:

| Model | Size / context | Licence (as read) | Notes |
|---|---|---|---|
| HyenaDNA small-32k (LongSafari) | about 4.07M params; 32k nt; human reference genome | BSD-3-Clause (HF card) | Card suggests T4 for inference and fine-tuning; hidden-state dimension not read |
| Caduceus-PS 131k (kuleshov-group) | 7.73M params; 131,072 nt; human reference genome | Apache-2.0 (HF card) | Reverse-complement equivariant (from the model name "ps"; I did not read the description) |
| Nucleotide Transformer v2 500M multi-species (InstaDeepAI) | 0.5B; 2,048 tokens (6-mers); 850 genomes | **CC-BY-NC-SA 4.0** (HF card) | Non-commercial; trained on 8 A100 80GB |
| Nucleotide Transformer v3 (NTv3) | 700M backbone; up to 1 Mb; pretrained on OpenGenome2 then 16,262 tracks post-training | Code CC BY-NC-SA 4.0; weights under the "InstaDeep Open Model Licence", non-commercial (repo README, gated on HF) | Used by Nair et al. as a second gLM |
| DNABERT-2 117M | 117M by name; 768-d hidden states; BPE tokens | Code Apache-2.0 (GitHub). **Weights licence not stated** on the HF card I read | Verify before use |

I did not verify other models (GENA-LM, Borzoi/AlphaGenome embeddings are in [borzoi.md](borzoi.md) and [alphagenome.md](alphagenome.md)). **(my take)** For a short 100-200 bp fragment task the small models above are cheap controls and also test whether the large model is needed at all.

## 8. Related work

[AlphaGenome](alphagenome.md), [Borzoi](borzoi.md), [genomic LM benchmarking](genomic-language-benchmarking-livingmodels.md), [SAEs on scFMs](scfm-sparse-autoencoders.md), [Nair et al. 2026](genomic-lm-sparse-autoencoders-nair-2026.md), [small gene LM SAEs](sae-small-gene-language-models.md), [Evo 2 blind spots](evo2-variant-effect-blind-spots.md).

## Resources

- Technical report PDF: https://arcinstitute.org/manuscripts/Evo2.pdf
- bioRxiv: https://doi.org/10.1101/2025.02.18.638918 ; PubMed: https://pubmed.ncbi.nlm.nih.gov/41781614/
- Code: https://github.com/ArcInstitute/evo2 ; weights: https://huggingface.co/arcinstitute/evo2_7b
- SAE feature viewer: https://arcinstitute.org/tools/evo/evo-mech-interp
- Not accessed: Nature article text, supplementary tables beyond what the PDF contains, hardware benchmarks (none published that I found).

# Nair et al. 2026: SAEs on Evo 2 features, benchmarked against genomic annotations

> Nair A. A., Joo J., Lee J., Takemaru L., Huang Y., Shivakumar M., Lee M. E., Kim J., Apostolidis S. A., Kim D. *Interpreting Genomic Language Models using Sparse Autoencoders*. Proceedings of the 43rd ICML, PMLR 306:91683-91710 (2026). [Proceedings page](https://proceedings.mlr.press/v306/nair26a.html) · [OpenReview](https://openreview.net/forum?id=boBP35BB2U) · Code: [akira-nair/glm-sae-interpretability](https://github.com/akira-nair/glm-sae-interpretability) · No arXiv listing found

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: read (full PDF text of the 28 pages including appendices D and O; I did not read appendix tables E-M line by line, and I only read the repo's README, not its code)
- **Read on**: 2026-12-17

## 1. TL;DR

- **What**: (paper) A systematic SAE study on Evo 2 (7B, embeddings from six layers) with a benchmark of 55 human genomic concepts, genome-tailored metrics, a feature-atlas method (Tanimoto + node2vec), and a small variant case study on lupus.
- **Why it matters for the virtual cell**: (my take) It is the closest existing protocol to the E3 plan: SAE features evaluated by concept-annotation F1/AUPRC against raw-embedding probes.
- **Main claim**: (paper) SAE features beat single raw-embedding dimensions in 42 of 55 concepts (76%), 26 of them with modified F1 above 0.7; interpretability peaks in intermediate layers and depends on SAE training data (evolutionary proximity, context length).

## Research summary

- **Context**: SAEs resolve superposition in LLMs and in protein LMs (InterPLM); Evo 2's own paper showed a few SAE features qualitatively. **(paper)**
- **Gap**: no systematic, quantitative SAE evaluation for genomic LMs. **(paper)**
- **Approach**: BatchTopK SAEs on Evo 2 embeddings, evaluated on chr22 held-out sequences against 55 annotation concepts. **(paper)**
- **Results**: see TL;DR and Section 5. **(paper)**
- **Implications**: SAEs are a usable lens, but results are single-feature, annotation-limited. **(my take)**

## 2. Problem it solves

(paper) Evo 2 and other gLMs are opaque; annotations are incomplete and sequences long, which breaks NLP SAE metrics.

## 3. Method

- **Model**: Evo 2 7B for embeddings (Appendix O); hidden size 4,096 matches the SAE "activation size 4096". NT v3 used as an additional comparison on three layers. **(paper)**
- **SAE**: BatchTopK (Bussmann et al. implementation), decoder initialised as encoder transpose, AdamW. Defaults: dictionary 16,384 (4x expansion), top-K 64, batch 4,096, 5 epochs, lr 1e-4, weight decay 1e-3. Results averaged over 5 seeds. Layer 19 for most experiments; the layer comparison used Evo 2 layers 1, 5, 12, 19, 26, 30. **(paper)**
- **Metrics**: (i) modified F1 (nucleotide precision, domain recall, threshold 0); (ii) sparse probing, one feature or one embedding neuron per univariate logistic probe, AUPRC; (iii) sparse event activation for point events. Best single feature per concept. **(paper)**
- **Atlas**: Tanimoto affinity on smoothed activation signals over a 500 kb sequence, then node2vec; compared with decoder-weight UMAP by kNN precision. **(paper)**

## 4. Data

(paper) Annotations: GENCODE v49, MANE v1.4, ENCODE cCRE registry V4, SEdb, VISTA, JASPAR, repeat classes, conserved elements. Test set: chromosome 22, balanced 10 kb sequences per concept. SAE training data for the ablations: 5 million bp from E. coli, C. elegans, mouse, human or a mixture. Lupus case: 15 SLE-associated variants (Khunsriraksakul et al. 2023), 10 kb windows. One trained SAE plus sequences and annotations are on Zenodo (repo README). No new dataset is registered in [datasets](../03-data/datasets.md).

## 5. Evaluation and results

- Embeddings slightly beat SAE features at early and late layers; SAEs win in intermediate layers. Evo 2: 42/55 concepts best by SAE; NT: 30/55 (55%). Median losses where embeddings win: 0.031 (Evo 2) and 0.060 (NT); median gains where SAE wins: 0.084 and 0.128. **(paper)**
- Examples (AUPRC, winner, layer; paper Table 1): mane introns 0.776 (SAE, L26); repeats SINE 0.770 (SAE, L12); repeats Retroposon 0.925 (SAE, L26); rRNA 0.896 (SAE, L19); tRNA 0.582 (SAE, L19); typical enhancers 0.536 (SAE, L30); CpG islands 0.700 (embeddings, L1); CRISPR targets 0.678 (embeddings, L5); miRNA 0.089 (SAE, L19); TSS, start/stop codons and miRNA had low AUPRC (sparse events). **(paper)**
- Training data: the mixed-species SAE matched or slightly beat the human-only one on exons; the E. coli SAE was worse; longer context improved exon F1 (figures only, no numbers read). Dictionary size and sparsity effects were mixed and concept-dependent. **(paper)**
- Atlas: kNN precision for exons 0.420 (k=10) vs 0.130 for decoder weights; introns 0.626 vs 0.563. **(paper)**
- Lupus: reported that variants mainly perturb regulatory-element features; the 15-variant analysis is illustrative, with no statistics. **(paper)**
- Baselines: the comparison is against single embedding neurons, not against a linear probe on the full embedding or a motif-based tool. **(my take)**

## 6. Critical analysis

- **Limitations (paper)**: annotations incomplete and cell-type dependent; SAE training and the atlas algorithm are costly in memory and compute.
- **Weaknesses I see (my take)**: single best feature selected on the same data it is evaluated on per concept (selection on the test chromosome is not described in the text I read; check the code); no intervention or steering test, so "interpretable" means "aligned", not "used"; one Evo 2 size; 15 variants in the lupus case; no comparison with a dense multi-feature probe. These are exactly the gaps the proposal's claim rule targets.
- **What would change my mind**: aligned features that also change variant scores when ablated.

## 7. Relevance to the multimodal diagnostic proposal

Proposal: [multimodal-diagnostic-proposal.md](../00-plan/proposals/multimodal-diagnostic-proposal.md).

- **E3 (interpretability)**: direct template for step (2) of the interpretability protocol: concept-annotation F1 per feature, layer sweep, SAE-versus-embedding probe comparison, and the annotation suite (GENCODE, ENCODE cCREs, JASPAR) that can be reused for cfDNA fragment features. Add what it lacks: ablation/steering and confounder tests.
- **FW2 (sequence encoder)**: informs layer choice (intermediate; layers 12-26 held most concepts) and shows that raw embeddings are nearly as good for several concepts, so a frozen embedding plus linear head is a fair baseline.
- **Compute for a Master's student** (paper + code): Evo 2 7B embedding extraction on one H100 (the README recommends H100 or H200); SAEs trained on one GPU with jobs spread over 2 H100s. The SAE itself is small (4,096 x 16,384 weights, about 67M parameters per matrix, my arithmetic), so the cost is embedding extraction, not SAE training; training on 5 M bp of embeddings was feasible for the authors. An Apptainer image for Evo 2 is on Zenodo (https://zenodo.org/records/15194473). I could not verify the runtime or whether this fits a 24 GB GPU.
- **Licence**: repo licence is CC BY-NC 4.0 (README), non-commercial; Evo 2 itself is Apache-2.0 (see [evo2.md](evo2.md)); the benchmark datasets keep their own licences, which I did not check.
- **Caveat**: the repo is described as anonymised code for the ICML poster; I did not run it.

## 8. Related work

[Evo 2](evo2.md), [small gene LM SAEs](sae-small-gene-language-models.md), [SAEs on scFMs](scfm-sparse-autoencoders.md), InterPLM (Simon and Zou 2025, cited by the paper), [Evo 2 blind spots](evo2-variant-effect-blind-spots.md).

## Resources

- PDF (not stored): https://raw.githubusercontent.com/mlresearch/v306/main/assets/nair26a/nair26a.pdf
- Feature visualiser (per the paper): https://sae-genomic-viz.onrender.com/
- Zenodo SAE checkpoint: linked from the repo README (record id not read). Not accessed: OpenReview reviews (page blocked by browser verification), repo code.

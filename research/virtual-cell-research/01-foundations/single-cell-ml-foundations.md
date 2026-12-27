# Single-Cell ML Foundations: what the scFM literature teaches

How to read this file: it distills the ML intuition behind the single-cell foundation model (scFM) notes in `../02-paper-notes/`. Biology and the "what is a virtual cell" framing live in [virtual-cell-foundation.md](virtual-cell-foundation.md); multi-omics data handling lives in [multi-omics-integration.md](multi-omics-integration.md); latent representations of images are in [protein-localization-latent-representation.md](protein-localization-latent-representation.md). Not repeated here.

Evidence caveat: most notes were written from abstracts or secondary summaries. Claims are tagged **[solid]** (full text or method-level read in the note), **[abstract]** (author claim from the abstract, not independently checked) or **[mine]** (my inference). No numbers below are new; the few quoted ones come from the linked notes. See the caveat table at the end.

---

## 1. The scFM recipe in one paragraph

A cell is a bag of measurements (about 20,000 genes, mostly zero). Turn it into a token set, pretrain a transformer on tens of millions of cells with a self-supervised objective, then either (a) use the frozen embedding, or (b) fine-tune for a task. Everything below is a choice inside that recipe: how to tokenize (section 2), what to predict (section 3), how to judge the embedding (sections 4 to 6), whether more data helps (section 7), what the model "knows" (sections 9, 10) and how to adapt it cheaply (section 12).

Orientation reads: [transformers-single-cell-review](../02-paper-notes/transformers-single-cell-review.md), [scfm-review-ma-2024](../02-paper-notes/scfm-review-ma-2024.md) (dated; before the negative-baseline wave).

---

## 2. Tokenization: how a cell becomes a sequence

The key difficulty: a cell has no natural order, and expression is a continuous, noisy, depth-dependent count. Tokenization decides what information survives.

| Scheme | What the token is | Examples (notes) | What it throws away |
|---|---|---|---|
| Rank / "cell sentence" | Gene ids ordered by within-cell normalized expression rank; value is implicit in position | [Geneformer](../02-paper-notes/geneformer.md), [GeneformerV2](../02-paper-notes/geneformer-v2.md), [MaxToki](../02-paper-notes/maxtoki.md) | Absolute magnitudes; ties; long-tail genes below the context window |
| Gene id + binned value | `gene_embedding + value_embedding(bin)`, no positional encoding (a cell is a set) | [scGPT](../02-paper-notes/scgpt.md), [scBERT](../02-paper-notes/scbert.md) | Resolution inside a bin; bin edges are per-cell choices |
| Gene id + continuous value, depth-aware | All ~20k genes, read-depth as an explicit input | [scFoundation](../02-paper-notes/scfoundation.md), [CellFM](../02-paper-notes/cellfm.md) | Little, at a compute cost |
| Gene identity from a protein LM | Gene token = embedding of its protein sequence, so vocabulary is not fixed | [UCE](../02-paper-notes/uce.md) (PLM tokens per earlier preprint), [TranscriptFormer](../02-paper-notes/transcriptformer.md) (cross-species, generative) | Species-specific regulation; paralog subtleties |
| Gene identity + text/prior knowledge | Gene token enriched with text embeddings or GRN-ordered structure | [scGenePT](../02-paper-notes/scgenept.md), [RegFormer](../02-paper-notes/regformer.md), [LangPert](../02-paper-notes/langpert.md) | Depends on quality of the prior |
| Peak/region tokens (ATAC) | Fixed region vocabulary, or coordinate-built tokens with no vocabulary | [Atacformer](../02-paper-notes/atacformer.md) (890k-region vocabulary), [ChromFound](../02-paper-notes/chromfound.md) (coordinates), [EpiAgent](../02-paper-notes/epiagent.md) (cCRE sentences) | Fixed vocabulary breaks across peak-calling pipelines; coordinates cost compute |

Intuition
- Rank encoding is a built-in normalization: it is robust to depth and batch scale, because only order matters. The price is losing magnitude. A "total-count then rank" pipeline is exactly what the strongest simple baseline does ([simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md): scTOP percentile/z-score ranks). **[mine]**: much of what rank tokenization buys may be the normalization, not the transformer.
- Value binning keeps magnitude but turns regression into classification-like prediction. Bins are relative within a cell, so they inherit depth effects.
- Whether the input is a set (no positions, scGPT) or a rank-ordered sequence (Geneformer) is a modeling bet: the first says order is meaningless, the second smuggles a signal into position.
- The context window (often a few thousand genes) forces a gene-selection step in most models; genes dropped here cannot be recovered downstream. Models using all genes without HVG selection ([scBERT](../02-paper-notes/scbert.md) claim) pay in compute.
- Fixed vocabularies make new species, new assays and new peak calls awkward; PLM-derived gene tokens are the main answer.

**Why it matters for the virtual cell**: a perturbation is a change to a specific token (delete/move a gene in Geneformer, set a value in scGPT). Whether that edit means "knockout" depends entirely on what the tokenizer preserves. Rank tokens make "delete the gene" simple but make magnitude (a 50% knockdown) unrepresentable; and ATAC context (research-proposal H1) needs a peak tokenization that survives across datasets.

Links: [Geneformer](../02-paper-notes/geneformer.md), [scGPT](../02-paper-notes/scgpt.md), [scFoundation](../02-paper-notes/scfoundation.md), [UCE](../02-paper-notes/uce.md), [Atacformer](../02-paper-notes/atacformer.md), [ChromFound](../02-paper-notes/chromfound.md).

---

## 3. Pretraining objectives

| Family | Idea | Notes | Main caution |
|---|---|---|---|
| Masked prediction (BERT-like) | Hide genes/values, predict them | [scBERT](../02-paper-notes/scbert.md), [Geneformer](../02-paper-notes/geneformer.md), [SSL benchmark](../02-paper-notes/ssl-single-cell-richter.md) | Can be solved by learning co-expression; says little about causality |
| Generative / autoregressive | Predict values or next genes with a gene-prompt or cell-prompt scheme | [scGPT](../02-paper-notes/scgpt.md), [MaxToki](../02-paper-notes/maxtoki.md) (adds time), [TranscriptFormer](../02-paper-notes/transcriptformer.md) | Genes have no natural order; needs an ordering trick |
| Replaced-token detection (ELECTRA) | Discriminate real vs substituted tokens | [Atacformer](../02-paper-notes/atacformer.md) | Cheap; less studied for RNA |
| Contrastive / metric learning | Pull similar cells together | [SCimilarity](../02-paper-notes/scimilarity.md), [Atacformer CRAFT](../02-paper-notes/atacformer.md) (RNA-ATAC CLIP-style), [scCLIP](../02-paper-notes/scclip.md) | Geometry depends on what counts as "similar" (labels leak in) |
| Latent prediction (JEPA-like) | Predict in embedding space, not in expression space | [CellOS](../02-paper-notes/cellos.md) (LLM-JEPA stage, abstract) | Unreviewed; collapse risks need monitoring |
| Diffusion / flow matching | Learn the distribution, not the mean | [Lingshu-Cell](../02-paper-notes/lingshu-cell.md) (masked discrete diffusion), [Squidiff](../02-paper-notes/squidiff.md), [flow-matching review](../02-paper-notes/flow-matching-bio-review.md), [STATE](../02-paper-notes/state-arc.md) (distributional losses over cell sets) | Mean predictors are favored by MSE; distributional models need distributional metrics (E0.3) |
| Perturbation-aware pretraining | Include interventional data in pretraining | [Tahoe-x1](../02-paper-notes/tahoe-x1.md), [LPM](../02-paper-notes/large-perturbation-model-lpm.md) | Does interventional data add causal knowledge or just more variation? |

Intuition
- Masked prediction is conditional density estimation: "given the other genes, what is this one?" A model can reach low loss by learning gene-gene correlation. That is why section 9 shows features that encode pathways but few TF-specific regulatory responses. **[mine]** over [scfm-sparse-autoencoders](../02-paper-notes/scfm-sparse-autoencoders.md).
- Reconstruction losses on sparse counts are dominated by zeros and abundant genes. Choice of likelihood (Poisson/NB/ZINB vs Gaussian on log) is not cosmetic (roadmap E0.1).
- The only controlled head-to-head in the notes ([ssl-single-cell-richter](../02-paper-notes/ssl-single-cell-richter.md)) reports masked autoencoders beating contrastive methods for single-cell data **(paper, abstract)**, and SSL helping mainly in transfer, not when pretraining on the same data you fine-tune on. Treat as one study.
- Latent-space and diffusion objectives are the current bet for "world model" behavior, but evidence here is abstract-level and self-reported ([CellOS](../02-paper-notes/cellos.md), [Lingshu-Cell](../02-paper-notes/lingshu-cell.md)).

**Why it matters for the virtual cell**: the virtual cell must predict a response to a perturbation, i.e. a conditional distribution of cell states. A pretraining objective that only learns p(gene | other genes) in observational data has no reason to know what happens when a gene is forced. This is the motivation to compare observational-only pretraining with perturbation-aware pretraining ([Tahoe-x1](../02-paper-notes/tahoe-x1.md), [STATE](../02-paper-notes/state-arc.md)).

---

## 4. Embeddings and why zero-shot evaluation matters

Intuition
- A cell embedding is a learned low-dimensional summary used for clustering, kNN lookup, label transfer and integration. Its value is realized when nobody has labels to fine-tune with: exploratory analysis, new tissues, new diseases.
- Fine-tuning benchmarks hide whether the pretraining helped: a fine-tuned model can learn the task from the labels alone. Zero-shot (frozen) evaluation isolates what pretraining stored. [zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md): scGPT (3 variants) and Geneformer were tested zero-shot on 5 human datasets with scIB-style metrics: HVG beat both on all cell-type metrics, scGPT won only on PBMC 12k AvgBIO, and Geneformer ranked last on batch integration **(paper; note status "read, PMC full text", though its header still says abstract-only)**. Not known: whether the result holds for newer scFMs (UCE, scFoundation, CellFM) and for tissues absent from pretraining.
- A frozen embedding is also a representation choice for downstream heads: UCE and the STATE embedding are designed to be used frozen ([UCE](../02-paper-notes/uce.md), [STATE](../02-paper-notes/state-arc.md)); SCimilarity is built purely for search ([SCimilarity](../02-paper-notes/scimilarity.md)).
- Probing protocol matters: linear probe vs kNN vs fine-tune answer different questions (is the information linearly accessible? is the geometry good? can it be learned at all?). **[mine]**

**Why it matters for the virtual cell**: the virtual cell has to work on states nobody has labeled (a patient's tumor, a new perturbation). If the frozen representation does not beat PCA there, the downstream perturbation head is doing all the work, and the "foundation" is decoration. This is the core of roadmap E2.1.

Links: [zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md), [scfm-context-dependent-utility](../02-paper-notes/scfm-context-dependent-utility.md), [vcbench-biollm](../02-paper-notes/vcbench-biollm.md).

---

## 5. Baselines that win

The recurring pattern in the notes: a well-normalized linear or statistical baseline matches or beats an scFM on its own benchmarks.

| Baseline | Where it wins | Note |
|---|---|---|
| HVG selection, Harmony, scVI | Zero-shot clustering and integration vs scGPT/Geneformer | [zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md) |
| Rank/percentile normalization + ANOVA genes + whitened PCA + logistic regression | Cell type, disease state, cross-species OOD vs TranscriptFormer, UCE, Geneformer, scVI. Reported: cross-species macro F1 0.679 vs 0.639 for the best FM; but Tabula Sapiens 0.887 vs 0.911 for TF-Sapiens, i.e. the FM wins there | [simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md) (preprint) |
| Seurat v5 statistical baseline | Cell typing under added Gaussian noise vs scGPT, SCMAMBA-2, Geneformer | [fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md) (abstract-only) |
| Gene-level summary stats (variance, mean, dropout) | Predicting which genes respond to a perturbation, vs attention edges | [attention-edges-no-value](../02-paper-notes/attention-edges-no-value.md) |
| Linear / mean-of-perturbations predictors | Perturbation-response benchmarks; STATE is described as the first to consistently beat them | [state-arc](../02-paper-notes/state-arc.md) (Arc announcement, unchecked) |

Intuition
- Single-cell data have low intrinsic dimension and strong shared structure (cell type, cell cycle, housekeeping). A mean or low-rank model captures that. Most evaluation signal sits in the "average" effect; benchmarks dominated by it reward mean predictors.
- Perturbation tasks: if most knockouts have small effects or a shared stress response, predicting the mean perturbed profile scores well on MSE/Pearson while missing the specific effect. Systema-style corrections and E-distance/discrimination metrics exist for this reason (roadmap E0.3, E4.4).
- Baseline strength is a design variable: a weak baseline (raw HVG + PCA) makes a model look good. A "few lines of linear code" is the minimum bar.

**Why it matters for the virtual cell**: every virtual-cell claim ("predicts unseen knockouts", "knows biology") must be reported next to PCA/HVG, linear, mean and kNN baselines on the same splits. [VCBench](../02-paper-notes/vcbench-biollm.md) bakes linear and kNN baselines into its protocol.

Known: simple baselines are competitive, not uniformly better (the Tabula Sapiens case above). Not known: whether this holds for perturbation prediction and for tissues with no pretraining coverage.

Caveat: simple-baseline papers are themselves preprints or abstract-level; one author group and a limited set of tasks. Equal skepticism applies. **[mine]**

---

## 6. Embedding metric pitfalls

- Supervised embeddings can win unsupervised metrics. [drifting-islands-embedding-metrics](../02-paper-notes/drifting-islands-embedding-metrics.md): Islander, an MLP trained on cell-type labels, scores best on scIB-style metrics yet yields "islands" per type with distorted inter-type geometry that drifts across runs; the proposed scGraph flags it **(paper)**. Islander tops all 12 scIB metrics on 11 atlases while distorting structure (full text read in the updated note; the earlier '7 of 11 atlases lowest on scGraph' figure was not found in the paper and is withdrawn). Lesson: bio-conservation metrics reward label-cluster coherence and within-cluster batch mixing. Not known: whether scGraph rankings predict downstream utility (e.g. perturbation transfer) better than scIB.
- Metric rank is not model rank across tasks or datasets. [scfm-context-dependent-utility](../02-paper-notes/scfm-context-dependent-utility.md): zero-shot evaluation of 20 methods on 6 tasks and 1,607 datasets (about 21.8M cells): no method wins across cell- and gene-level tasks; some top methods are fragile to cell number, gene number and class balance **(paper, abstract-level; whether PCA/HVG are among the 20 was not checked)**.
- Integration can erase biology: aggressive batch mixing removes disease or donor effects (roadmap E1.1; [scPoli](../02-paper-notes/scpoli.md) keeps sample-level embeddings for this reason).
- Contamination: no FM publishes a full cell-level training manifest, so test-set overlap with pretraining is hard to rule out ([vcbench-biollm](../02-paper-notes/vcbench-biollm.md), which proposes a Contamination Reporting Schema).
- Seed and split variance: report CIs across seeds and donor-level (not cell-level) splits. **[mine]**

**Why it matters for the virtual cell**: a perturbation predictor can inherit the same trap: a model that hits cluster-level metrics while distorting relationships between states looks good and fails when asked to interpolate between states or rank perturbations.

---

## 7. Scaling evidence: when it helps, when not

| Evidence | Direction | Status |
|---|---|---|
| [scfm-pretraining-data-scaling](../02-paper-notes/scfm-pretraining-data-scaling.md): about 400 models, 22.2M-cell corpus | Performance plateaus at a fraction of current corpus size; no clear LLM-like law; naive diversity tricks (cell-type reweighting, geometric sketching) do not reliably help | Abstract-level; Nature Methods pages not accessed; exact numbers not retrieved |
| [scfm-scaling-recipes](../02-paper-notes/scfm-scaling-recipes.md) | Scaling holds under some recipes and not others | Abstract-only; approach and results not retrieved (bioRxiv 429). A possibly related preprint (Kendiukhov, arXiv 2602.15253) reports a power law with a loss floor only in a data-rich regime; not confirmed to be this paper, do not attribute |
| [ssl-single-cell-richter](../02-paper-notes/ssl-single-cell-richter.md) | SSL helps in transfer (small target, large auxiliary corpus), not on same-data pretraining | Abstract-level |
| [CellFM](../02-paper-notes/cellfm.md) (800M, 100M curated cells), [scFoundation](../02-paper-notes/scfoundation.md), [Tahoe-x1](../02-paper-notes/tahoe-x1.md) (up to 3B, 266M cells), [GeneformerV2](../02-paper-notes/geneformer-v2.md), [CellOS](../02-paper-notes/cellos.md) (12B) | Bigger models report gains | Author-reported; self-selected benchmarks; compute-efficiency claims are company/preprint |
| [fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md) | Argues the gap is structural (missing biological context), not fixable by size | Abstract-only; no positive control with added context |

Reading the evidence (my synthesis, not a finding in any one paper)
- Pretraining corpora are highly redundant: millions of cells from the same few tissues and cell types. Adding a cell similar to many existing ones adds little. What matters may be coverage of states and conditions, which is why curation ([CellFM](../02-paper-notes/cellfm.md)) and new data types (perturbation, spatial, multi-omic) are plausible levers.
- The plateau is task-dependent: tasks where a linear baseline already saturates cannot show scaling gains. Scale might help harder tasks (perturbation) that the plateau studies did not cover. Unknown.
- Model size, data size, diversity and compute are confounded in many comparisons.

**Why it matters for the virtual cell**: the plan assumes context (ATAC, spatial, perturbation) matters more than scale. The plateau papers support the "scale alone is not the answer" half; they do not show context helps. That is what E4.1 must show. Not known: scaling in the perturbation regime, and when scaling laws do hold ([scfm-scaling-recipes](../02-paper-notes/scfm-scaling-recipes.md), abstract-only).

---

## 8. Batch effects and confounders

Intuition
- Every cell carries donor, protocol, depth, tissue and technology signals that are not the biology you care about, and sometimes are the biology (disease is partly donor). Pretraining on mixed atlases lets the model see these as the dominant variance unless normalized.
- Handling strategies in the notes: rank/depth-aware tokenization ([Geneformer](../02-paper-notes/geneformer.md), [scFoundation](../02-paper-notes/scfoundation.md)); condition-aware latent models ([scPoli](../02-paper-notes/scpoli.md): learned condition embeddings, prototypes); atlas-level metric learning ([SCimilarity](../02-paper-notes/scimilarity.md)); post-hoc integrators (Harmony, scVI) that beat several frozen scFMs in zero-shot ([zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md)).
- scBERT claims batch robustness **(paper, abstract)**; the zero-shot study suggests that claim should be tested frozen, not fine-tuned.
- Confounders for perturbation tasks: knockdown efficiency, cell cycle, donor, library depth (roadmap section on confounding; E4.4).
- Donor leakage: the same donors in train and test inflate results; donor-level splits and identifiability checks are part of E1.3.

**Why it matters for the virtual cell**: a virtual cell trained on mixed data may learn the dataset, not the cell. Perturbation effects are small relative to batch variance, so residualization, donor-level splits and negative controls are not optional.

---

## 9. Sparse autoencoders and mechanistic interpretability

Intuition
- Hidden activations superpose many features. A sparse autoencoder (SAE, often TopK) re-expresses an activation as a few active dictionary features that are easier to name, e.g. by enrichment on pathway databases.
- [scfm-sparse-autoencoders](../02-paper-notes/scfm-sparse-autoencoders.md): SAEs on residual streams of Geneformer V2-316M and scGPT found features organized by biology (29-59% annotate to databases; TopK SAEs on all layers, tested with genome-scale CRISPRi), but TF-specific regulatory responses held for only 3 of 48 TFs (5 of 48 with a multi-tissue control) in CRISPRi tests; a second study found cell-type features not unified across studies, and drug-encoding features that steer control cells dose-dependently **(paper, abstract-level; note status skimmed)**.
- Not known: whether the low TF hit rate reflects the models or the SAE/annotation method (no non-scFM control reported).
- Reading: the models encode co-expression and pathway structure well; causal regulatory logic much less. **[mine]**, consistent with masked-prediction learning correlations (section 3).
- The generic pipeline (SAE then association then replication then confounder adjustment) is demonstrated outside single-cell in [Glyph](../02-paper-notes/glyph.md) and warmed up in E2.3a.
- Steering (activating features to shift cell state) is a stronger test than annotation: it makes a causal prediction about the model, though not about the cell.

**Why it matters for the virtual cell**: "Explain" is a stated virtual-cell capability. SAEs offer a testable path from embeddings to named mechanisms, with a causal check against CRISPRi data rather than database enrichment alone.

---

## 10. Why attention is not a GRN

- Attention weights say how much one token reads another in one layer/head to improve its own prediction. They are not directional causal effects, they are not conditioned on interventions, and multiple heads/layers mix them.
- [attention-edges-no-value](../02-paper-notes/attention-edges-no-value.md): in scGPT and Geneformer, gene-level features (variance, mean, dropout) predicted CRISPR-responding genes with AUROC about 0.81 to 0.88, versus about 0.70 for attention or correlation edges, and edges added about zero beyond gene features over 559,720 perturbation-gene pairs; 37 analyses and 153 tests with residualization, matching and head ablations (ablating TRRUST-aligned heads changed nothing) **(paper, PMC full text read)**. Scope: two model families, attention pathway only. Likely explanation (my inference): a few highly expressed or variable genes carry the signal.
- [clamp-mechanistic-probe-scfm](../02-paper-notes/clamp-mechanistic-probe-scfm.md): a probe that fits one regulatory network through a frozen encoder found scGPT, scPRINT, Stack-Large and Tahoe-x1 recover less than a 512-d random projection in all but 3 of 36 comparisons, with the deficit in regulator-specific (Top-1 retrieval 0.13-0.30 vs 0.48 for a 64-d random projection on Norman) rather than shared response **(paper, ICLR 2027 submission, not peer-reviewed; main text read)**. Scope: four encoders, four Perturb-seq screens, probe mixes encoder and edit procedure; see [I30](./insights-and-open-questions.md#i30-a-frozen-scfm-embedding-may-carry-the-shared-perturbation-response-but-lose-the-regulator-specific-part-and-a-probe-has-to-be-fit-free-of-the-downstream-predictor).
- Positive attempts are model-specific: [scPRINT](../02-paper-notes/scprint.md) designs pretraining and architecture for GRN extraction (claims better than SOTA, abstract-level); [RegFormer](../02-paper-notes/regformer.md) builds GRN hierarchy into the input. Both need evaluation against the gene-level-feature baseline above.
- Same lesson for in silico perturbation in Geneformer: token deletion is only as causal as what the model learned (section 9).

**Why it matters for the virtual cell**: a GRN read from attention would be a main deliverable of "explain". The evidence says validate every inferred edge against interventional ground truth and trivial baselines first. Do not cite attention maps as mechanism.

---

## 11. LLM-bridge ideas

- Gene text as prior: [scGenePT](../02-paper-notes/scgenept.md) adds NCBI/UniProt/GO text embeddings to scGPT gene tokens; the note (abstract plus README only, no numbers) reports complementary value, with subcellular-location text helping single-gene and protein information helping combinatorial perturbations.
- LLM as a retriever, numeric model as predictor: [LangPert](../02-paper-notes/langpert.md) uses an LLM to select similar genes that guide a kNN aggregator. Interpretable, and a strong sanity check: is the gain from the LLM or from kNN on the measured effects?
- Cell-as-sentence: Geneformer ranks, CellOS cell-sentence LM ([CellOS](../02-paper-notes/cellos.md)), MaxToki time-aware prompts ([MaxToki](../02-paper-notes/maxtoki.md)).
- Reasoning agents on top: [VCR-Agent](../02-paper-notes/vcr-agent-mechanistic-reasoning.md), [VCWorld](../02-paper-notes/vcworld.md), [scLinguist](../02-paper-notes/sclinguist.md) (translation across modalities) for adjacent directions.
- Open question: LLM knowledge is literature-biased toward well-studied genes. Gains on common genes may vanish for the unseen/poorly annotated ones where priors are needed most. **[mine]**

**Why it matters for the virtual cell**: unseen perturbations have no data by definition; text and protein priors are the cheapest knowledge to inject, and play the same role as ATAC context in the proposal. They also open an attractive leak: if the LLM already memorized the benchmark's published results.

---

## 12. Parameter-efficient adaptation

- Frozen backbone plus a small head or adapter is the default when labeled data are scarce. [PertAdapt](../02-paper-notes/pertadapt-closing-the-loop.md): scFoundation or AIDO.Cell stay frozen; a perturbation encoder and masked attention adapter (GO-similarity mask) are trained, with a loss mixing all-gene and top-DE-gene MSE. The same note fine-tunes Geneformer with perturbation examples ("closing the loop").
- [GeneformerV2](../02-paper-notes/geneformer-v2.md): QLoRA 4-bit fine-tuning takes about 15% of the time and 34% of the memory; held-out loss follows a power law in model size (full text read).
- [scfm-context-dependent-utility](../02-paper-notes/scfm-context-dependent-utility.md) and [zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md) both discuss when frozen vs fine-tuned is appropriate; neither gives me a LoRA-specific number.
- Design principle: the adapter is where a second modality (ATAC) can enter without retraining the backbone. This is the natural implementation of H1 in the proposal.
- Risk: a head with enough capacity can learn the task alone (the fine-tuned-hides-pretraining problem in section 4); always include a randomly initialized or non-pretrained control. **[mine]**

**Why it matters for the virtual cell**: clinical cohorts are small and compute budgets limited; the practical question is whether a pretrained backbone with a light adapter beats a linear baseline at 100 to 1000 labeled cells (E2.2).

---

## 13. Claims: well-supported vs abstract-only

| Claim | Where | Support level |
|---|---|---|
| Rank-value tokenization: Geneformer ranks genes; scGPT bins values with no positions | [Geneformer](../02-paper-notes/geneformer.md), [scGPT](../02-paper-notes/scgpt.md) | Method-level read (solid for the design) |
| Frozen scGPT/Geneformer embeddings lose to HVG, Harmony, scVI on clustering | [zero-shot-scfm-limitations](../02-paper-notes/zero-shot-scfm-limitations.md) | Peer-reviewed; note read from PMC full text (5 datasets; HVG won all cell-type metrics; scGPT won only PBMC 12k AvgBIO) |
| Simple scTOP + PCA + LR pipeline matches/beats scFMs | [simple-models-beat-scfms](../02-paper-notes/simple-models-beat-scfms.md) | Note marked "read"; arXiv preprint; mixed result (FM wins on Tabula Sapiens 0.911 vs 0.887) |
| Attention edges add no value over gene-level features | [attention-edges-no-value](../02-paper-notes/attention-edges-no-value.md) | PMC full text read; 37 analyses, 153 tests; only scGPT and Geneformer |
| Embedding metrics can be gamed by supervised models (Islander) | [drifting-islands-embedding-metrics](../02-paper-notes/drifting-islands-embedding-metrics.md) | Paper claim (lowest on scGraph in 7/11 atlases), skimmed; abstract plus code README only, PDF not parsed |
| Pretraining data scaling plateaus early | [scfm-pretraining-data-scaling](../02-paper-notes/scfm-pretraining-data-scaling.md) | Abstract-level; paywalled |
| Scaling works under the right recipes | [scfm-scaling-recipes](../02-paper-notes/scfm-scaling-recipes.md) | Title/opening only |
| Failures are structural (missing context), not fixable by data | [fm-fundamental-limitations](../02-paper-notes/fm-fundamental-limitations.md) | Abstract-only; mechanism unproven (no positive control) |
| MAE beats contrastive SSL; SSL helps in transfer only | [ssl-single-cell-richter](../02-paper-notes/ssl-single-cell-richter.md) | Abstract-level |
| SAE features encode pathways but not TF-specific regulation (3/48) | [scfm-sparse-autoencoders](../02-paper-notes/scfm-sparse-autoencoders.md) | Abstract-level, two papers; note skimmed |
| No method wins across tasks; fragile to dataset shape | [scfm-context-dependent-utility](../02-paper-notes/scfm-context-dependent-utility.md) | Abstract-level; 20 methods, 6 tasks, 1,607 datasets; full text not retrieved |
| New models (scFoundation, UCE, TranscriptFormer, scPRINT, CellFM, RegFormer, Tahoe-x1, CellOS, GeneformerV2) beat prior SOTA | respective notes | Author or company claims; several via secondary sources or preprints; not independently verified |
| STATE beats linear baselines on perturbation | [state-arc](../02-paper-notes/state-arc.md) | Arc announcement; Cell text not checked |
| LLM/text priors improve perturbation prediction | [scGenePT](../02-paper-notes/scgenept.md), [LangPert](../02-paper-notes/langpert.md) | Abstract plus README only, not verified |
| JEPA/diffusion objectives improve world-model behavior | [CellOS](../02-paper-notes/cellos.md), [Lingshu-Cell](../02-paper-notes/lingshu-cell.md) | Self-reported, unreviewed |
| Virtual-cell capabilities: multi-scale and in-silico experiments not testable end-to-end today | [vcbench-biollm](../02-paper-notes/vcbench-biollm.md) | Paper claim; VCBench part from GitHub README (e.g. perturbation PRR Geneformer 0.627, scGPT 0.503, Arc State 0.402 vs additive 0.890 and mean 0.579), BioLLM part abstract-only |

---

## 14. Falsifiable experiments tied to the roadmap

Roadmap IDs from `../00-plan/roadmap.md`; thesis hypotheses from `../00-plan/proposals/research-proposal.md` (H1: ATAC context reduces OOD error for unseen knockouts).

| ID | Question from this file | Prediction that could fail | Decision rule |
|---|---|---|---|
| E2.1 | Do frozen scGPT, Geneformer, UCE embeddings beat HVG+PCA on a tissue with little pretraining coverage? (sections 4 to 6) | Null (expected from zero-shot papers): no gain beyond paired bootstrap CI | If null, the thesis model fine-tunes and always reports PCA/linear |
| E2.1 add-on | Is the simple baseline's win driven by rank normalization? Run scTOP-style rank normalization before PCA vs standard log-normalization (section 2) | If rank normalization is not responsible, the PCA gap should be unchanged | Attribute win to normalization vs ensemble choice |
| E2.1 add-on | Does the simple pipeline still lose where an FM wins (Tabula Sapiens-like tasks), beyond the paired CI? (section 5) | Baseline wins every task, contradicting the mixed 0.887 vs 0.911 result | Report per task, not pooled |
| E2.1 add-on | Does a label-supervised MLP (Islander-like) beat an FM on scIB while losing on scGraph? (section 6) | If scGraph agrees with scIB, metric-gaming concern is overstated on my data | Report both metrics in all later experiments |
| E2.2 | At which labeled-cell count does fine-tune or adapter (LoRA/PertAdapt-style) beat linear? Include random-init control (sections 4, 12) | Pretrained backbone beats random-init and linear only below some N | Crossover N written as a rule |
| E2.2 add-on | Does scaling help on perturbation tasks, which plateau studies did not test? (section 7) | Plateau holds there too | Drop size as a lever |
| E2.2 add-on | Does scaling help here? Fine-tune from checkpoints of different pretraining size if available (section 7) | If plateau papers hold, no gain from the larger corpus | Prefer smaller model or curation |
| E2.3 | Do SAE features align with Hallmark pathways better than PCA components but not with TF-target edges better than co-expression? (sections 9, 10) | Null in either direction | Motivates explicit regulatory input (Phase 3) |
| E2.3 add-on | Gene-level baseline for edge tasks: compare any attention/SAE edge score to variance/mean/dropout features | Edges add nothing (as in attention-edges-no-value) | No attention-based GRN claim in the thesis |
| E0.1 | Which likelihood fits counts? (section 3) | NB/ZINB vs Gaussian differ in held-out likelihood | Choose loss for later generative heads |
| E0.3 / E0.4 | Does a mean-of-perturbations baseline match a learned predictor on unseen knockouts, and does E-distance separate them? (section 5) | Mean baseline within CI of learned model | Decide whether MSE-only reporting is acceptable |
| E1.1 | Does integration erase disease signal? (sections 6, 8) | Batch score up while disease-conservation drops | Choose an integration that preserves donor/disease features |
| E1.2 | Curation vs size (section 7) | Smaller curated subset matches the full corpus | Prioritize curation in later pretraining |
| E1.3 | Donor identifiability in training data (section 8) | Donor can be predicted from embeddings above chance | Donor-level splits mandatory |
| E3.2 / E4.1 | Does an ATAC-context adapter on a frozen RNA backbone reduce unseen-knockout error vs the same adapter with RNA-only input? (sections 2, 12; H1) | Gain disappears after Systema correction or vs mean baseline | H1 falsified at this scale |
| E4.4 | Is the gain real or a shortcut (gene-level stats, depth, batch)? (sections 5, 8, 10) | Gene-level features reproduce the gain | Report the shortcut-adjusted result only |
| E4.5 | Does latent arithmetic (scGen) transfer to unseen cell types vs a text-prior kNN (LangPert-style)? (section 11) | The text prior adds nothing for poorly annotated genes | Decide if LLM priors enter the thesis model |
| E2.6 | Does one-token-per-gene rank truncation keep the annotation signal, and how badly do subword tokenizers fragment gene symbols? (CellGemma block) | K = 1000 rank sentences fall below 95% of HVG-PCA macro-F1, or K = 100 already matches PCA | H supported only if K = 1000 reaches >= 95% and K = 100 is lower by a margin outside the bootstrap CI |
| E4.7 | Does a simple linear model also show a shrinking gain over mean-shift along the split-difficulty ladder? (CellGemma block, [perturbation](./perturbation-and-causality.md)) | Gain does not shrink, or is within CI of zero on the easiest splits too | done: rejected; ridge on residual adds +0.015 / -0.015 / 0.000 / +0.005 (pair / drug / MoA / cell line) on Tahoe |

Standing rule for all of them (from VCBench): report linear and kNN baselines, donor-level splits, CIs across seeds, and a pretraining-overlap statement where possible.


## Data curation vs size (E1.2)

On CELLxGENE blood (139k cells, donor-level split, 7-class annotation, PCA + linear / MLP), a chemistry-uniform 8k corpus beat a mixed 8k corpus on its own chemistry (T_v3 F1 0.887 vs 0.871) but lost 0.03 to 0.04 macro-F1 against a 4× larger mixed corpus on mixed-chemistry unseen donors (95% donor-bootstrap CI excludes 0). Uniform data saturates early (8k → 32k: no gain) while mixed data keeps improving until about 32k and then flattens. Basic QC adds under 0.01 beyond 2k cells. Rule for the pipeline: curate for known covariates (chemistry, dataset) and keep diversity; do not scale cells of one kind. Caveat: dataset count is confounded with chemistry (19 vs 58 datasets) and Census cannot be reprocessed from reads. See [E1.2](../04-experiments/measurement-and-batch-effects/E1.2-curation-vs-size/README.md).


## Fine-tuning vs LoRA vs baselines by label budget (E2.2)

Real Geneformer V1-10M on PBMC (7 coarse classes, unseen donors, 5,000-gene panel, top-512 rank tokens). Pretraining is worth +0.17 to +0.34 macro-F1 over the same network from scratch, but fine-tuning (full or LoRA) stays 0.07 to 0.17 below HVG + PCA + logistic regression at 100, 300, 1,000, 3,000 and 8,000 labels (donor-bootstrap CIs exclude 0). A frozen embedding with a linear probe beats PCA only up to about 300 labels (+0.045 at 100). Frozen and fine-tuned models both plateau near 0.75 while PCA reaches 0.86, so the limit is the representation (rank encoding drops magnitude information; restricted panel), not the number of labels. LoRA (0.5% of parameters) matches full fine-tuning. Practical rule: frozen embedding + probe for ≤ 300 labels, PCA/HVG otherwise, LoRA instead of full fine-tuning, and always report scratch and PCA controls. Caveats: untuned fixed-epoch training (under-trained at n = 100), restricted panel, coarse labels. See [E2.2](../04-experiments/foundation-models/E2.2-finetune-vs-lora/README.md).

## Preprocessing is part of the model (from the single-cell best-practices note)

(note) [single-cell-best-practices](../02-paper-notes/single-cell-best-practices.md) recommends data-adaptive QC (MAD thresholds), ambient-RNA and doublet removal, shifted-log or Pearson-residual normalization, and benchmark-driven integration. **Why it matters for the virtual cell**: log1p shrinks fold changes of lowly expressed genes, so Δ-prediction metrics depend on normalization. Falsifiable check: re-rank perturbation models on the same data under log1p vs Pearson residuals; if the ranking flips, report both.

## Data container conventions (from the Scanpy/AnnData note)

(note) [scanpy-anndata](../02-paper-notes/scanpy-anndata.md): AnnData stores X plus obs/var/layers/obsm/obsp. **Why it matters for the virtual cell**: scFMs and generative decoders need raw counts, but normalized data often overwrites `X`. Rule for the pipeline: always keep `layers['counts']`, and record the normalization used for each metric. Falsifiable: Δ-metrics on log1p `X` and on counts disagree most for lowly expressed genes.

## scVI as the reference probabilistic model (from the scvi-tools note)

(note) [scvi-tools](../02-paper-notes/scvi-tools.md): scVI uses a latent z, an NB decoder with a latent library size, and batch as a covariate. **Why it matters for the virtual cell**: it is the strongest classical baseline and the template for conditional generative perturbation models (CPA, scGen-style). Batch conditioning removes technical variation but also removes disease signal when disease correlates with batch; this is what E1.1 measures. Falsifiable: NB beats Gaussian-on-log1p in held-out log-likelihood (E0.1).

## Metrics can lie (from the silhouette note)

(note, abstract-level) [silhouette-shortcomings](../02-paper-notes/silhouette-shortcomings.md): silhouette was built for data-driven clusters, but integration benchmarks use external labels, and batch scores are unreliable under nested batch effects. **Why it matters for the virtual cell**: the data a model trains on is chosen by integration rankings, so a bad metric propagates. Rule: pair local-mixing batch metrics with a functional downstream check (held-out donor classification). Falsifiable: rankings by silhouette and by local mixing differ on nested-batch data.

## Batch persists in pretrained embeddings (from the batch-barrier note)

(note, abstract-level) [batch-effects-scfm-barrier](../02-paper-notes/batch-effects-scfm-barrier.md): scFM embeddings keep batch signal, and per-batch centering partly helps. **Why it matters for the virtual cell**: pretraining scale does not buy lab invariance, so the Master's model needs batch covariates or a correction step. Falsifiable: centering closes most of the batch gap to scVI on held-out studies.

## Data loading is a modeling decision (from the scDataset note)

(note, abstract-level) [scdataset](../02-paper-notes/scdataset.md): block sampling plus batched fetching matches random sampling at >100x the speed on Tahoe-100M. **Why it matters for the virtual cell**: perturbation data is stored sorted by condition, so naive sequential or block reads give minibatches dominated by one perturbation, which biases Δ training. Falsifiable: held-out Δ quality drops as block size exceeds a few cells per condition.

## Compute backends for preprocessing (from the rapids-singlecell and annbatch notes)

(note, abstract-level) [rapids-singlecell](../02-paper-notes/rapids-singlecell.md) and [annbatch](../02-paper-notes/annbatch.md): GPU preprocessing (hundreds-fold) and AnnData-native out-of-core loaders (~10x) remove the engineering barrier to 100M-cell corpora. **Why it matters for the virtual cell**: data engineering gates pretraining, but backend choice (float precision, approximate neighbors) can shift embeddings; keep one backend per comparison. Falsifiable: model rankings are identical across CPU and GPU preprocessing.

## Corpus composition shapes the model (from the CELLxGENE note)

(note) [cellxgene-discover](../02-paper-notes/cellxgene-discover.md): a versioned schema with raw counts and ontology labels powers Census, but coverage is skewed (human/mouse RNA, mostly adult donors of European or unknown ethnicity) and no batch correction is applied. **Why it matters for the virtual cell**: a "universal" model inherits submission bias, and label quality depends on contributors. Falsifiable: annotation transfer to unseen donors varies with the labeling style of the contributing study.

## Curation by agents (from the scBaseCount note)

(note, abstract-level) [scbasecount](../02-paper-notes/scbasecount.md): an AI agent extracts SRA metadata and reads are uniformly reprocessed (>502M cells). **Why it matters for the virtual cell**: uniform alignment removes one batch source, but agent-extracted metadata can be silently wrong and donor/protocol effects remain. Falsifiable: a manual audit finds metadata error rates that matter for annotation transfer; compare with E1.2 where diversity beat uniformity across chemistries.

## Precomputed QC layers (from the cellNexus note)

(note, abstract-level) [cellnexus](../02-paper-notes/cellnexus.md): QC, annotation, pseudobulk and cell–cell communication layers over CELLxGENE, kept in sync with its releases. **Why it matters for the virtual cell**: shared QC reduces pipeline variance, but it also inherits upstream metadata gaps and a non-commercial license. Falsifiable: QC'd subsets improve unseen-donor annotation F1 over raw subsets of equal size.

## Federated fine-tuning (from the CLIFTI-GPT note)

(note, excerpt-level) [clifti-gpt](../02-paper-notes/clifti-gpt.md): scGPT fine-tuned across sites with SMPC stays within ~4% of centralized performance on annotation and reference mapping. **Why it matters for the virtual cell**: clinical data stays at hospitals, so adaptation must be federated; adapters (LoRA) are a natural fit because only small weights move. Falsifiable: federated LoRA keeps accuracy at lower communication than full fine-tuning.

## JEPA vs reconstruction (from the Cell-JEPA note)

(note) [cell-jepa](../02-paper-notes/cell-jepa.md): replacing/augmenting scGPT's masked-value loss with a latent JEPA loss raised zero-shot AvgBIO from 0.53 to 0.72 and absolute perturbation Pearson, but *worsened* every delta metric (Norman Δpearson 0.059 vs 0.103). **Why it matters for the virtual cell**: latent objectives can improve cell-state geometry without improving the quantity a perturbation model needs. Always report delta metrics and a PCA baseline. Falsifiable: the zero-shot gain vanishes against PCA on held-out donors.

## Fourier value encoding and latent "knockouts" (from the GeneJepa note)

(note) [genejepa](../02-paper-notes/genejepa.md): a JEPA with Fourier-feature value encoding (no binning) and a Perceiver encoder, trained on Tahoe-100M, gives much stronger frozen-probe PBMC3k Macro-F1 than scGPT (0.69 vs 0.23) and claims in-silico knockouts by latent arithmetic. **Why it matters for the virtual cell**: a latent move is not a validated knockout; the direction depends on proxy gene sets. Falsifiable: latent knockouts correlate with measured Perturb-seq Δ above a shuffled-gene control.

## Discrete diffusion as a pretraining objective (from the ScDiVa note)

(note) [scdiva](../02-paper-notes/scdiva.md): masked discrete diffusion with an absorbing mask state avoids gene-order assumptions and Gaussian-noise mismatch; ~94.5M parameters, 59.2M proprietary cells. **Why it matters for the virtual cell**: it is a candidate for generating identity and expression jointly. Evidence on perturbation is thin (two datasets, no delta/linear baselines visible) and data is proprietary. Falsifiable: gains appear for annotation but not unseen-perturbation Δ.

## Context as a prompt (from the Stack note)

(note, abstract-level) [stack](../02-paper-notes/stack.md): tabular attention conditions each cell on other cells from the same donor or perturbation, trained on 149M human cells. **Why it matters for the virtual cell**: it is a route to patient-specific predictions without retraining. Risk: if the context holds the target condition, the model may copy the context population. Falsifiable: the gain over a fixed embedding shrinks when context comes from a different batch than the query.

## Adapters for small cohorts (from the scPEFT note)

(note, abstract-level) [scpeft](../02-paper-notes/scpeft.md): adapters on scBERT/Geneformer/scGPT cut tuned parameters by >96% and GPU memory by half, and beat zero-shot and full fine-tuning on out-of-context tasks. **Why it matters for the virtual cell**: clinical and perturbation adaptation happen at small label budgets, and small updates enable federation. Falsifiable: adapters beat PCA+logistic regression only above a label-budget threshold (E2.2).

## Tokenization matters under shift (from the HEIMDALL note)

(note, abstract-level) [heimdall](../02-paper-notes/heimdall.md): tokenizer choices (gene identity, expression encoding, order) change results under cross-tissue, cross-species and cross-gene-panel shift but matter little in-distribution. **Why it matters for the virtual cell**: evaluating tokenizers in-distribution hides their effect; unseen perturbations and unseen cell types are shifts by definition. Falsifiable: value-encoding variants differ only on held-out tissue.

## Cells as text (from the Cell2Sentence note)

(note, abstract-level) [cell2sentence](../02-paper-notes/cell2sentence.md): order gene names by expression and fine-tune an off-the-shelf LLM. **Why it matters for the virtual cell**: it imports LLM priors and a language interface at the price of discarding magnitudes (rank only). Falsifiable: rank-only sentences lose delta signal on lowly expressed genes versus value-binned tokens.

## LLM reality check (from the CellVerse note)

(note) [cellverse](../02-paper-notes/cellverse.md): across 14 LLMs, best cell-type annotation accuracy from text was 42% (scRNA-seq), drug response ~55% (near random), perturbation direction 63%; specialist cell-sentence models hallucinate and few-shot rarely helps. **Why it matters for the virtual cell**: LLM bridges supply priors and interfaces, not predictions; claims need a classical baseline arm. Falsifiable: an LLM-prior-only perturbation predictor does not beat mean shift under Systema correction.

## PCA/scVI as the perturbation embedding bar (from the "one PCA" note)

(note) [one-pca-still-rules-them-all](../02-paper-notes/one-pca-still-rules-them-all.md): on Replogle 2022 known-relationship recall (CORUM), scVI 0.503 and PCA 0.450 beat UCE 0.366, scGPT 0.389 and Geneformer 0.149; FMs mix batches well but recover biology poorly. **Why it matters for the virtual cell**: batch mixing is not biology. Falsifiable: the gap shrinks after perturbation-specific fine-tuning.

## Mode collapse and loss design (from the Diversity-by-Design note)

(note) [diversity-by-design-mode-collapse](../02-paper-notes/diversity-by-design-mode-collapse.md): Pearson(Δ) correlates with control bias (r≈0.54–0.63); retraining GEARS with a DEG-weighted MSE raised Norman19 Rw² from −0.068 to 0.555. **Why it matters for the virtual cell**: MSE over all genes rewards predicting the mean, so models collapse. Falsifiable: a DEG-weighted loss raises Systema-corrected Pearson in the toy cell.

## Zero-shot embeddings under shift (from the PertEval-scFM note)

(note, abstract-level) [perteval-scfm](../02-paper-notes/perteval-scfm.md): zero-shot scFM embeddings give limited gains over simple baselines for perturbation prediction, especially under distribution shift. **Why it matters for the virtual cell**: frozen embeddings are the weakest use of an FM; perturbation data must teach the model. Falsifiable: the FM–baseline gap is largest on unseen cell types.

## LLM corpora for biology (from the TheBioCollection note)

(note, abstract-level) [thebiocollection](../02-paper-notes/thebiocollection.md): a 52.6B-token corpus across molecules, proteins, genomes, cells and pathways more than doubles a base LLM's Eval score. **Why it matters for the virtual cell**: LLM priors scale with text-form biology data but cellular content is the hardest to text-ify. Falsifiable: gains on the cellular domain are smaller than on protein/molecule domains.

## Survey landscape (from the omics-FM survey note)

(note, near-match) [survey-foundation-models-omics](../02-paper-notes/survey-foundation-models-omics.md): a broad omics FM survey; the exact paper was not verified. Use only as a map. Falsifiable: surveys' claims of FM benefits omit mean/PCA baselines.

## Oracle vs agent LLMs (from the LLMs-meet-virtual-cell survey note)

(note, abstract-level) [survey-llms-meet-virtual-cell](../02-paper-notes/survey-llms-meet-virtual-cell.md): LLMs split into oracles (direct cellular modeling) and agents (coordinating tasks). **Why it matters for the virtual cell**: it maps the roadmap's LLM-bridge and agent tracks. Falsifiable: oracle-type LLM predictors lose to linear baselines more often than agent-built ones.

## Tokenization lessons from genomics (from the tokenization review note)

(note, abstract-level) [survey-tokenization-genomics](../02-paper-notes/survey-tokenization-genomics.md): NLP-borrowed tokenizers can hurt scalability and mis-model motifs; biology-aware tokenization is urged. **Why it matters for the virtual cell**: same issue in scFMs (HEIMDALL). Falsifiable: biology-aware tokenizers beat NLP-style ones on regulatory tasks.

## Atlas reuse (from the large-atlases review note)

(note, abstract-level) [survey-large-cell-atlases](../02-paper-notes/survey-large-cell-atlases.md): a 30-author review of atlas progress, gaps and challenges for reuse. **Why it matters for the virtual cell**: reuse hinges on harmonization. Falsifiable: atlas-scale reuse is limited more by metadata harmonization than by model capacity (E1.2).

## What an SAE on a single-cell foundation model does and does not show (E2.3)

Tested on real Geneformer V1-10M embeddings of PBMC (12,000 train and 6,000 test cells). **Result: H1 rejected, H2 supported.** SAE units are not more enriched for MSigDB Hallmark sets than an SAE on expression, than PCA, or than random directions, and no representation recovers CollecTRI TF → target edges better than co-expression (AUPRC 0.046 vs prevalence 0.031). **Why it matters for the virtual cell**: "Explain" claims based on SAE features need a null: the plain enrichment test calls 99.6% of random directions biological. The backbone is not shown to know pathways beyond expression, and it does not know regulatory logic, so regulation has to come from explicit inputs (ATAC, GRN priors). **Known**: one 10M checkpoint, cell-level embeddings, PBMC. **Not known**: gene-token activations, larger models, other tissues. Source: [E2.3 write-up](../04-experiments/interpretability/E2.3-scfm-sae-pathways-vs-regulation/README.md), [Glyph note](../02-paper-notes/glyph.md).


## Do zero-shot scFM embeddings remove technical batch? (E2.5)

- On 6,000 PBMC-type cells from CELLxGENE Census (10 assay labels), frozen Geneformer V1-10M has lower within-cell-type assay leakage than HVG-PCA-50 (0.50 vs 0.55 above chance) but also lower cell-type kNN purity (0.65 vs 0.69). Leakage per unit of purity is 0.773 vs 0.800: rank-value encoding gives no real batch robustness, in line with the [harmonised](../02-paper-notes/harmonised-benchmarking-fms-sc-spatial.md) and [unified](../02-paper-notes/unified-framework-benchmark-scfms.md) benchmarks.
- The trained model predicts log total counts better than PCA does (R² 0.97 vs 0.83): depth and detected-gene count leak into the rank sequence length.
- A random-init Geneformer still shows assay structure (0.28) and has the lowest leakage per purity only because it has almost no signal. Never report leakage without purity and a random-init control.
- A 1,500-cell pilot reversed the purity ordering seen at 6,000 cells; small kNN benchmarks are unstable. Limits: assay is confounded with donor and dataset; one tissue; no batch-corrected PCA reference.

## Gene-native tokens, rank-truncated cell sentences and the residual target (from the CellGemma note)

(note) [cellgemma](../02-paper-notes/cellgemma.md) (Gemma 4 E4B, 4.5B effective parameters, Apache 2.0): five reusable ideas. **(1) Gene-as-token**: extend the vocabulary with one dedicated token per protein-coding gene (19,881) instead of letting a subword tokenizer split symbols such as `MT-CO1`; the authors report 2-5x shorter sequences. Cost: new embeddings must be learned in continued pretraining (445M cell sentences). **(2) Rank-truncated cell sentence**: only the top 1,000 expressed genes are shown, ordered by expression, so lowly expressed regulators and the exact values are discarded; depth and detected-gene count leak into sentence length (see E2.5). **(3) Residual-over-baseline target**: the prompt contains an empirical mean-shift prior (none / per-perturbation / per-cell-line / global, chosen by split regime) and the model generates only the signed deviation (`+GENE`, `-GENE`); an MLP fed the same priors goes from Pearson-delta 0.164 to 0.352, the LM adds to 0.426. **(4) Two stages**: an LM that outputs a ranked gene list and a small per-dataset decoder with an asymmetric loss that penalises over-predicted effect size; the decoders are assay-specific (bulk L1000 and single-cell Tahoe do not transfer). **(5) Effective parameters**: Gemma E4B uses per-layer embedding tables that are lookup-only, so 8B total parameters cost like 4.5B at inference, which matters for single-GPU use.

**Why it matters for the virtual cell**: it separates two things that earlier work blurred: the shared response (cheaply handled by a statistic) and the context-specific residual (what the model must learn). It also says what to scale: perturbation and context breadth beat depth (5% of data gives recovery 0.453 vs 0.489 at 100%; whole-perturbation subsampling hurts more than random subsampling at equal compute). **Caveat [mine]**: the gain over mean-shift is partly gained by handing the model the mean; the fair test is a linear model with the same priors. Falsifiable: *rank-truncated sentences at K = 1000 retain >= 95% of HVG-PCA annotation macro-F1 while K = 100 does not* (E2.6, supported); *a ridge model with the same priors shows the same shrinking gain along the split ladder* (E4.7, rejected: the gain is at most +0.015 and not monotone).

## What a rank-truncated cell sentence keeps (from E2.6)

On 80,850 Census lung cells (15 coarse classes, held-out donors): top-300 rank sentences match HVG+PCA (macro-F1 0.880), top-1000 reach 0.890, top-100 0.815; gene membership carries most of it (set only 0.874, shuffled order 0.867, random 1,000-gene panel 0.721, depth only 0.111). Gene symbols fragment into 3.5 to 3.9 tokens in GPT-2, Pythia and Gemma 4 tokenizers (over 99% multi-token), which is the cost gene-native tokens remove. Use K between 300 and 1000, include a set-only and a random-panel control, and note that this bounds the information in the sentence, not what an LLM extracts. Evidence: [E2.6](../04-experiments/foundation-models/E2.6-gene-tokens-and-rank-truncation/README.md).

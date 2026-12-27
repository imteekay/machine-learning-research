# CellGemma: a Gemma 4 cell-sentence LLM that predicts the residual over the mean perturbation response

> Wang E.*, Mahmoudieh P.*, et al. (incl. Perozzi B., Hassabis D., June C. H., Baker D. J., Azizi S.). *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma*. Google DeepMind / Google Research / UPenn / UMich preprint, 2026-12-01. [Report PDF](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf) · [Blog](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma) · [Model card / weights (Apache 2.0)](https://huggingface.co/google/cellgemma-e4b)

Conventions: **(paper)** = stated in the report; **(code)** = from the model card / released artifacts; **(my take)** = my own inference.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: read (main text 1-16 and the Methods prompt/training/ablation sections; the 92-page supplement's per-setting tables were skimmed only; model card and blog read in full)
- **Read on**: 2026-12-01

## Research summary

- **Context**: deep-learning and foundation models for perturbation response often fail to beat the population mean-shift baseline. **(paper)**
- **Gap**: a single model across drugs, CRISPR, cytokines and patient cohorts that predicts the *cell-specific residual* and not the shared response. **(paper)**
- **Approach**: Gemma 4 E4B (4.5B effective, 8B total with per-layer embeddings) with 19,881 dedicated gene tokens; continued pretraining on 445M cell sentences (45% CELLxGENE/HCA, 45% scBaseCount, 10% WikiCrow text), then SFT on 118M perturbation profiles (10 datasets, 15,905 perturbations, 235 cell lines). Prompt = baseline cell sentence + perturbation descriptor (SMILES, or a STRING top-20 interactor sentence for genes/cytokines) + an in-prompt mean prior; output = ranked signed residual DEGs (`+G`/`-G`); a small MLP decoder with asymmetric loss (alpha = 50) maps tokens back to expression. Trained on TPU v5p; 1.3e21 FLOPs at 100% data. **(paper)**
- **Results**: Pearson-delta Normalized Recovery 0.489 vs 0.327 for mean-shift and 0.308 for the best published model (TxPert); above mean-shift on all 32 splits on Pearson-delta; 1.00 pairwise win rate on 146 shared comparisons. Perturbation breadth, not depth, drives scaling. Prospective test: 5 compounds tested in 3 GPNMB-low thyroid lines; NVP-BHG712 raised surface GPNMB in all 3 and boosted CAR T killing in 2; marimastat and DMH-1 worked in B-CPAP only. **(paper)**
- **Implications**: the cleanest evidence yet that an LLM can beat mean-shift, but largely because the mean is handed to it in the prompt and the target is the residual. **(my take)**

## 1. TL;DR

- **What**: a perturbation-response LLM that conditions on the empirical mean shift and generates only the residual, tokenized with one token per gene.
- **Why it matters for the virtual cell**: it reframes the hard baseline as an input. A virtual cell that cannot beat the mean is not a cell model; one that does so on the *residual* is, and it must be scored on that residual. It also gives a worked virtual-screen-to-wet-lab loop.
- **Main claim**: a single set of LLM weights is the only broad-coverage model above mean-shift in all 32 held-out settings, and its screen hits validated experimentally. **(paper)**

## 2. Problem it solves

Mean-shift (average response of a perturbation, or of a cell line, across contexts) captures shared stress/metabolic programs and is hard to beat. Therapeutic value sits in the context-specific residual. Prior LLM approaches ([C2S-Scale](./c2s-scale.md), [Cell2Sentence](./cell2sentence.md)) predicted full responses and were not compared to mean-shift on delta metrics (see [CellVerse](./cellverse.md), [Systema](./systema.md)).

## 3. Method

- **Gene-native tokens** (**paper**): 19,881 protein-coding gene tokens added to the Gemma vocabulary; "2-5x" sequence compression vs subword symbols; unknown genes fall back to the base tokenizer **(code)**.
- **Cell sentence** (**code**): top-1,000 expressed genes, ranked by expression; pseudobulk, protein-coding genes, library-size normalisation, log1p.
- **Residual target** (**paper**): final prediction = mean-shift baseline + generated residual. Four prior types matched to the generalisation regime: none (zero-shot), per-perturbation mean (unseen cell context), per-cell-line mean (unseen perturbation/MoA), dataset-wide global mean (unseen cell line). Combinations use the additive prior (sum of two single mean shifts).
- **Perturbation context** (**paper**): SMILES for drugs; STRING top-20 interacting partners for genetic and cytokine targets (the "knowledge-graph sentence").
- **Decoder** (**paper/code**): per-dataset MLP with non-negative exponential bounding and an asymmetric MSE that penalises over-predicting effect size (alpha = 50 improves 25 of 32 splits: Benchmark Score 0.406 to 0.426).
- **Inference**: temperature 0.7 sampling; the model is non-conversational. **(code)**

## 4. Data

Pretraining: CZ CELLxGENE + HCA, scBaseCount (24 species), WikiCrow gene summaries. Fine-tuning: Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000 (drugs); Replogle/Nadig, VCC, Norman (genetic); Parse 10M PBMC, Dong PBMC (cytokines); TISCH2 (clinical). Cell counts per dataset are in the supplement. New datasets added to [datasets](../03-data/datasets.md). Training data is concentrated in cancer cell lines and immune cells. **(paper)**

## 5. Evaluation and results

- **Seven regimes, 32 settings** (**paper**): unseen pair, unseen context (cell line / cell type), unseen donor, unseen study, unseen perturbation, unseen mechanism of action, unseen gene pair (both / one / none seen). Splits are harmonised across co-trained datasets by canonical structure, modality, gene symbol and context.
- **Metrics**: Pearson-delta, DEG R2 (k = 10 to 100), DE Spearman LFC, ROC-AUC, overlap, MMD/Wasserstein. *Normalized Recovery* scales each setting between the control and the empirical replicate agreement (ceiling 0.59 on L1000 to 0.98 on Norman).
- **Headline (Pearson-delta)** (**paper**): CellGemma 0.489 recovery; mean-shift 0.327; TxPert 0.308; C2S-Scale 27B 0.205 (Benchmark Score, zero for unsupported splits: 0.426 / 0.285 / 0.250). Largest raw gaps over mean-shift: TISCH within-study +0.31, Tahoe unseen drug +0.30, TISCH cross-study +0.23, Norman both-seen +0.21; smallest: L1000 unseen cell line +0.02, Dong unseen cell type +0.03, Norman one-gene-seen +0.03 (model-card table).
- **Where it is weak** (**paper**): raw Pearson-delta stays low on VCC (0.16), L1000 unseen cell line (0.15), Parse unseen drug (0.16). On DEG R2 (k = 20) all published learned models fall below the unperturbed control. CellGemma loses to a dense predictor on 6 of 19 metrics (genome-wide ranking: ROC-AUC, PR-AUC), since it outputs a truncated ranked list. It trails Rhaister on two seen-perturbation splits (L1000 pair, Parse pair).
- **Ablations** (**paper**): same residual inputs fed to an MLP give Pearson-delta 0.352 vs 0.164 (non-residual MLP) vs 0.426 CellGemma, so the mean prior accounts for roughly 70% of the MLP's gain over the plain MLP, and the LM adds 0.074 on top (wins 30/32). STRING sentences raise Pearson-delta 0.429 to 0.444 on genetic/cytokine splits (largest on K562 0.372 to 0.453, Jurkat 0.379 to 0.448).
- **Scaling** (**paper**): 5% of data already gives recovery 0.453 vs 0.489 at 100% (chemical flat: 0.477 vs 0.474); dropping whole perturbations hurts more than dropping cells at the same compute; breadth-restricted runs reach lower training loss yet generalise worse. Model size not varied.
- **Prospective test** (**paper**): virtual KO of 19,880 genes and 15,000 compounds in B-CPAP, IHH-4, TPC-1, each repeated 10 times; target-drug concordance across the two screens picked leads (EPHA2/NVP-BHG712 #1, PPARA/tesaglitazar #2, PIK3CB/TGX-221 #3, MMP2/marimastat #7, BMPR1B/DMH-1 #8) after viability and toxicity filtering; 5 tested.

## 6. Critical analysis

- **Limitations (paper)**: priors depend on training coverage and are weaker for unseen perturbations/contexts; truncated residual hurts threshold-free metrics; data skew to cancer lines and immune cells; wet-lab only in established lines; shared model assumptions could make both screens wrong together.
- **Weaknesses I see (my take)**:
  - The strongest baseline is mean-shift plus published deep models retrained by the authors; no ridge/linear model on fingerprints or on gene embeddings (the kind of baseline in the reports they cite as [3, 30]) and no Systema-style correction in the main text.
  - Mean-shift is not a no-information baseline for the unseen-cell-line and unseen-perturbation splits where the paper reports the smallest gaps: those priors are computed from other conditions; in E4.7 the per-drug mean prior alone reaches Pearson 0.83 on held-out Tahoe lines.
  - Ranking is at the level of conditions and pseudobulk; no per-cell paired residuals, so the "cell-specific" claim is a claim about condition-level means.
  - The "+0.02 to +0.31" gaps come without confidence intervals; the model-card spread is undefined and overlaps for Dong.
  - Hit rate in the wet lab is 3 of 5 chosen leads with any effect, none vs a random-compound or mean-shift-ranked control arm; "enrichment" is untested. Selected leads were also filtered by hand for viability/toxicity/druggability.
  - Same-lab, same-split evaluation (the authors retrained all baselines); the headline score is normalised by replicate agreement, which helps comparisons but also lets low-ceiling assays look better.
- **What would change my mind**: a linear/ridge model with the same priors reaching within CI of CellGemma on unseen-perturbation splits; or a random-compound control arm giving a similar GPNMB hit rate.

## 7. Relevance to my research

- Hypotheses worth testing:
  - *the CellGemma gain over mean-shift shrinks monotonically with split difficulty even for a simple linear model* (applies to [E4.7](../04-experiments/perturbation-and-causality/E4.7-mean-shift-split-ladder/README.md); **result**: rejected, a ridge model with the same priors adds at most +0.015 on Tahoe and the gain is not monotone; the paper's own Tahoe gaps are not monotone either: +0.20 pair, +0.30 drug, +0.26 MoA, +0.14 cell line).
  - *rank-truncated cell sentences (K = 100 to 1000) retain annotation signal comparable to HVG-PCA, and gene symbols fragment into multiple subwords in standard tokenizers* (applies to [E2.6](../04-experiments/foundation-models/E2.6-gene-tokens-and-rank-truncation/README.md); **result**: supported, K = 1000 gives 0.890 vs 0.880 for PCA, K = 100 0.815, Gemma 4 tokenizer splits 99.2% of symbols).
  - *a simple predictor's top-k hit enrichment on held-out drugs survives removing same-mechanism drugs* (applies to [E6.7](../04-experiments/closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/README.md); **result**: rejected for a fingerprint ridge: top-20 enrichment 0.95x / 0.86x vs random 1x, Tanimoto neighbours 1.3 to 1.5x, oracle 3x).

## 8. Related work

[C2S-Scale](./c2s-scale.md), [Cell2Sentence](./cell2sentence.md), [CellVerse](./cellverse.md), [Systema](./systema.md), [Delta Gap](./delta-gap-world-models.md), [Tahoe-100M](./tahoe-100m.md), [STATE](./state-arc.md), [GEARS](./gears.md), [scGPT](./scgpt.md), [LLMs meet the virtual cell (survey)](./survey-llms-meet-virtual-cell.md). Foundation notes: [single-cell ML](../01-foundations/single-cell-ml-foundations.md), [perturbation](../01-foundations/perturbation-and-causality.md), [metrics](../01-foundations/evaluation-metrics-for-biology-models.md).

## Resources

- Report: https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf
- Blog: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma
- Weights and decoders: https://huggingface.co/google/cellgemma-e4b
- Model card: https://gemma.ai/models/cellgemma/model-card/

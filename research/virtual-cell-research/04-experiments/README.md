# 04-experiments

One folder per experiment. Each holds the pre-registered write-up (`README.md`), the code notes (`CODE.md`), and the runnable package (`src/`, `scripts/`, `tests/`, `results/`, `pyproject.toml`).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E0.2](./E0.2-tf-knockout-targets/) | Do knockouts move their known targets? | running | `perturbseq_mini` |
| [E0.4](./E0.4-minimal-virtual-cell/) | Can a minimal virtual cell predict unseen knockouts? | done | `vcell` |
| [E1.1](./E1.1-integration-without-erasing-disease/) | Can integration remove batch without erasing disease signal? | done (minimal) | `scpoli_mini` |
| [E2.1](./E2.1-mini-scgpt-vs-pca/) | Does a tiny scGPT beat HVG + PCA for annotation? | done (mini) | `scgpt_mini` |
| [E2.3a](./E2.3a-glyph-mini-sae-concept-discovery/) | Does a Glyph-style pipeline recover known truth? | done | `glyph_mini` |
| [E3.1](./E3.1-atac-regulatory-info/) | Is the ATAC information regulatory? | done | `get_mini` |
| [E4.5](./E4.5-scgen-unseen-cell-type/) | Does latent arithmetic predict an unseen cell type's response? | done | `scgen_mini` |
| [E2.5](./E2.5-zero-shot-batch-leakage/) | Do zero-shot scFM embeddings leave the technical batch behind? | done (H rejected) | `batchleak_mini` |
| [E4.6](./E4.6-delta-gap-norman/) | Does the delta gap hold on Norman double perturbations? | done (H1 supported, H2 rejected) | `deltagap_mini` |
| [E5.1](./E5.1-niche-context/) | Does niche context add information beyond cell type? | done (synthetic) | `nicheformer_mini` |
| [E6.1](./E6.1-clinical-value-of-cell-features/) | Do patient-level cell features add clinical value for checkpoint response? | done (not supported; internal validation, 19 patients) | `clinval_mini` |
| [E6.2](./E6.2-histology-to-expression/) | Can histology carry the virtual cell to patients? | done (synthetic) | `omiclip_mini` |
| [E0.1](./E0.1-count-likelihoods/) | Which likelihood fits single-cell counts? | done | `scvi_mini` |
| [E1.3](./E1.3-donor-reidentification/) | How identifiable are donors in your training data? | done | `privacy_mini` |
| [E2.3](./E2.3-scfm-sae-pathways-vs-regulation/) | Does a Geneformer SAE know pathways or only expression patterns? | done (H1 rejected, H2 supported) | `sae_real_mini` |
| [E2.4](./E2.4-cross-species-transfer/) | Do protein-language gene tokens transfer cell identity from mouse to human? | done | `uce_mini` |
| [E3.2](./E3.2-rna-atac-alignment/) | Can paired cells be matched across modalities? | done | `scclip_mini` |
| [E4.3](./E4.3-distributional-drug-response/) | Do distributional models capture responders vs non-responders to drugs? | done | `flowpert_mini` |
| [E5.3](./E5.3-cross-tissue-niches/) | Does a niche model generalize to unseen tissues? | done | `novae_mini` |
| [E5.5](./E5.5-vm2-marker-panel-robustness/) | Does VirTues-M2 degrade more gracefully than a mean-intensity baseline when markers are removed? | done (supported in 2 of 3 crops; 3 images only) | `panelrobust_mini` |
| [E5.4](./E5.4-masked-spot-gcn-vs-smoothing/) | Does a masked-spot GCN beat spatial smoothing on Visium? | done (H rejected) | `maskedspot_mini` |
| [E6.3](./E6.3-active-learning-loop/) | Does closing the loop make discovery cheaper? | done | `loop_mini` |
| [E0.5](./E0.5-coexpression-vs-intervention/) | Does observational co-expression predict knockout effects? | done (H rejected) | `coexp_mini` |
| [E1.2](./E1.2-curation-vs-size/) | Does curation matter more than data size? | done (H rejected) | `curation_mini` |
| [E2.2](./E2.2-finetune-vs-lora/) | Does fine-tuning a pretrained scFM beat baselines, at what label budget? | done (H rejected) | `peft_mini` |
| [E3.3](./E3.3-chromatin-predicts-response/) | Does baseline chromatin predict which cells respond to a TF knockout? | done (not supported) | `chromresp_mini` |
| [E3.4](./E3.4-atac-to-rna-within-type/) | Does ATAC predict RNA within a cell type on an unseen site? | done (H rejected, small real signal) | `atac2rna_mini` |
| [E4.1 / E4.2](./E4.1-context-conditioned-perturbation/) | Does ATAC context reduce OOD error for unseen knockouts and contexts, and where? | done (H rejected; E4.2 exploratory) | `ctxpert_mini` |
| [E4.4](./E4.4-target-or-shortcut/) | Are we learning the target or the shortcut? | done (H supported, small effect) | `shortcut_mini` |
| [D0](./D0-cfdna-planted-signal/) | Can the protocol tell a planted tumor signal from an injected batch shortcut? (synthetic cfDNA, diagnostic proposal E0) | done (H1–H3 supported, H4 not supported at N=600; synthetic) | `cfdna_planted_mini` |
| [E5.2](./E5.2-bystander-effects/) | Do knockout lesions change unperturbed neighbours (Perturb-map)? | done (not supported; exploratory pathway hint) | `bystander_mini` |
| [E6.4](./E6.4-multistep-rollouts/) | Is the world model stable over multi-step rollouts (JEPA vs recursive)? | done (H rejected) | `rollout_mini` |
| [E6.5](./E6.5-active-perturbation-selection/) | Can a cross-line prior choose which perturbations to run next? | done (H supported) | `activepert_mini` |
| [E2.6](./E2.6-gene-tokens-and-rank-truncation/) | Does one-token-per-gene rank truncation keep the annotation signal? | done (H supported) | `gene_tokens_mini` |
| [E4.7](./E4.7-mean-shift-split-ladder/) | Does the gain over mean-shift shrink along the split ladder, even for a linear model? | done (H rejected) | `meanshift_ladder` |
| [E6.7](./E6.7-virtual-screen-hit-enrichment/) | Do virtual screens enrich for real hits once same-mechanism drugs are removed? | done (H rejected) | `hit_enrichment` |
| [E4.8](./E4.8-zo1-retrieval-transport/) | Does retrieval transport across four Replogle-Nadig lines beat the mean, and does prediction size flag when to trust it? | done (H1-H3 supported; transport only) | `zo1_mini` |
| [E4.9](./E4.9-causal-graph-edit-validation/) | Does intervention-based graph-edit ranking beat observational fit on unseen intervention targets? | done (H not supported; abstract simulated graphs) | `benchmark.py` |

Cross-experiment learnings: [`LEARNINGS.md`](./LEARNINGS.md).

Other: [`_template.md`](./_template.md) (copy into a new `E<id>-<slug>/README.md`), [`_paper-selection/`](./_paper-selection/).

See each experiment's `CODE.md` for exact commands. Packaged experiments typically start with `uv sync && uv run pytest -q`.

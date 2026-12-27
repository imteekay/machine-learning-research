# Computational Oncology


## Essential Oncology Biology

* **Central Dogma & Omics:** Understand how genetic instructions flow from **DNA** (genomics) to **RNA** (transcriptomics) to **Proteins** (proteomics). Cancer is triggered when DNA mutations cause abnormal protein production or unchecked signaling.
* **Oncogenes vs. Tumor Suppressors:** Oncogenes (e.g., *KRAS*, *MYC*) act like stuck gas pedals driving cell growth. Tumor suppressor genes (e.g., *TP53*, *BRCA1/2*) act like broken brakes.
* **Hallmarks of Cancer:** Key biological capabilities cells acquire, such as evading growth suppressors, resisting cell death, inducing angiogenesis (blood vessel growth), and escaping immune destruction.
* **Tumor Microenvironment (TME):** Tumors do not exist in isolation. They interact with surrounding blood vessels, structural matrix, and immune cells (e.g., T-cells, macrophages), which can either attack or protect the tumor.
* **Intra-Tumor Heterogeneity & Evolution:** A single tumor contains multiple sub-clones with distinct mutation profiles. Under drug pressure, susceptible clones die while resistant clones survive, leading to treatment failure.

## Key Data Types in Computational Oncology

| Data Domain | Modality | Primary Formats & Characteristics | Common ML Tasks |
| --- | --- | --- | --- |
| **Genomics** | Next-Generation Sequencing (NGS) | BAM, VCF files. Identifies SNVs (single nucleotide variants), CNVs (copy number variants), structural mutations. | Biomarker discovery, mutation calling, variant pathogenicity prediction. |
| **Transcriptomics** | Bulk RNA-seq & Single-Cell RNA-seq (scRNA-seq) | Count matrices (gene × cell). High-dimensional, sparse ($p \gg n$). | Cell-type annotation, differential gene expression, trajectory inference, target discovery. |
| **Histopathology** | Whole Slide Images (WSI) | Gigapixel H&E or IHC stained tissue images (TIFF, SVS). | Tumor detection, subtyping, predicting gene expression directly from slides (Spatial Omics). |
| **Radiology** | CT, MRI, PET scans | DICOM files, 3D/4D volumetric data. | Radiomics feature extraction, lesion segmentation, tumor response tracking (RECIST criteria). |
| **Clinical & Longitudinal** | EHRs, Trial registries | Structured tabular data, survival times, unstructured clinical notes (NLP). | Survival analysis (time-to-event), real-world evidence (RWE) drug effectiveness studies. |

## What the notes say (and do not say)

Why it matters: cancer lines and tumours are the dominant source of perturbation and drug data, so oncology biology sets what a virtual cell can learn and where it will fail to transfer to patients.

- **Cancer-line bias (note).** Dixit 2016 used K562, and Replogle, Nadig and Tahoe-100M are largely cancer lines ([perturb-seq-dixit-2016](../02-paper-notes/perturb-seq-dixit-2016.md), [perturbation-response-decomposition](../02-paper-notes/perturbation-response-decomposition.md), [tahoe-x1](../02-paper-notes/tahoe-x1.md)). In the decomposition note about 27.8% of response variance is a cell-line template and 29.4% a conserved effect; DepMap priors suffice for those, but none of the tested models recovers the interaction share zero-shot.
- **TME and spatial perturbation (note).** [perturb-map](../02-paper-notes/perturb-map.md) links Tgfbr2 loss to T-cell exclusion in mouse lung cancer (abstract-level; full text not read). Not known: how well observational spatial models predict TME responses; [spatialprop](../02-paper-notes/spatialprop.md) only ties a k-hop mean baseline.
- **Histopathology to expression (note).** STORM reports prognosis C-index 0.701-0.741 on two cohorts ([deepspot-m-and-storm](../02-paper-notes/deepspot-m-and-storm.md), STORM half read in full; DeepSpot-M abstract-only). [hex-virtual-spatial-proteomics](../02-paper-notes/hex-virtual-spatial-proteomics.md) claims +22% prognostic and +24-39% immunotherapy-response accuracy (abstract-only, unverified). [stp-bench-and-st-prediction-review](../02-paper-notes/stp-bench-and-st-prediction-review.md) reports typical PCC 0.0-0.6 and leakage risks.
- **Target discovery claims.** [pertformer](../02-paper-notes/pertformer.md) reports 20.9-480.2% zero-shot gains and validated tumour targets, but baselines and metrics are unseen (abstract-only). [tahoe-x1](../02-paper-notes/tahoe-x1.md) claims strong cancer benchmarks (company preprint, full text not retrieved; note uses abstract plus Hugging Face model card, which gives no metric values). Treat both as unverified.
- **Clonal evolution / resistance.** No note tests prediction of resistant sub-clones; this remains not known here.

## Falsifiable experiments

1. *Hypothesis:* a model trained on cancer-line perturbation data loses most accuracy on non-cancer or primary cells beyond the template and conserved parts. *Refuted if* held-out-lineage error is within CI of held-out-line error. Grounding: [perturbation-response-decomposition](../02-paper-notes/perturbation-response-decomposition.md), [virtual-cells-need-context](../02-paper-notes/virtual-cells-need-context.md).
2. *Hypothesis:* H&E-predicted prognosis (STORM-style) is explained by tumour-type and composition covariates. *Refuted if* it adds C-index over those covariates on external cohorts. Grounding: [deepspot-m-and-storm](../02-paper-notes/deepspot-m-and-storm.md), [stp-bench-and-st-prediction-review](../02-paper-notes/stp-bench-and-st-prediction-review.md).
3. *Hypothesis:* spatial models predict Tgfbr2-loss-like neighbour effects better than a k-hop mean on Perturb-map-style ground truth. See [biology-of-the-cell](./biology-of-the-cell.md) section 10, item 10.

## Pharmacology at scale (from the Tahoe-100M note)

(note) [tahoe-100m](../02-paper-notes/tahoe-100m.md): ~100M cells, 50 cancer lines, 379 drugs, 1,135 drug-doses, replicates correlating ~0.975. Cell-line identity and cell cycle drive most structure; drug effects are modest, but genotype-matched effects appear (dabrafenib lowers RAS/RAF signatures in BRAF-mutant lines). **Why it matters for the virtual cell**: drug response is genotype- and context-dependent, and a model can score well by predicting line identity. Falsifiable: drug-specific variance after removing the cell-line mean is a small fraction.

## Spatial context as the clinical frame (from the Cancer Cell spatial omics note)

(note, abstract-level) [spatial-omics-forefront-cancer-cell](../02-paper-notes/spatial-omics-forefront-cancer-cell.md): spatial omics maps tumor-cell arrangement and interactions, with multimodal integration and spatial FMs highlighted. **Why it matters for the virtual cell**: tumor–immune borders are the prime setting for niche-aware prediction. Falsifiable: border-niche features predict immunotherapy response beyond bulk immune signatures.

## Composition beats annotation accuracy (from the CAR T scFM note)

(note, secondary-source) [scfm-car-t-response](../02-paper-notes/scfm-car-t-response.md): annotation F1 fell 0.21–0.25 on CAR T products, yet patient-level composition predicted long B-cell aplasia (LOO AUROC 0.879, n=33). **Why it matters for the virtual cell**: clinical prediction can survive noisy cell labels; but n=33. Falsifiable: a marker-gene composition baseline matches the AUROC.

## Do scFMs add clinical value? (from the cancer-outcomes evaluation note)

(note, abstract-level) [scfm-cancer-outcomes-evaluation](../02-paper-notes/scfm-cancer-outcomes-evaluation.md): scFMs annotate TME cells well but add little for patient-level outcomes over simpler baselines. **Why it matters for the virtual cell**: the Phase 6 hypothesis (clinical value beyond baselines) is currently unsupported. Falsifiable: scFM embeddings are within noise of pseudobulk + clinical covariates.

## Domain-matched pretraining (from the CancerFoundation note)

(note, abstract-level) [cancerfoundation](../02-paper-notes/cancerfoundation.md): malignant-only pretraining (~1M cells) with domain-invariant training and oversampling, reported to beat other scFMs on drug response. **Why it matters for the virtual cell**: tests whether disease-matched data beats scale. Falsifiable: gains vanish against PCA/linear on a held-out-drug, held-out-cell-line split.

## Immune-focused multimodal FMs (from the EVA note)

(note, secondary-source) [eva-immuno-inflammation](../02-paper-notes/eva-immuno-inflammation.md): immune-domain RNA (+histology) foundation model with a 39-task translational benchmark; treatment-outcome AUROC 0.650. **Why it matters for the virtual cell**: immunology is the likely first clinical use. Falsifiable: the AUROC does not exceed a pseudobulk logistic baseline.

## Pooled vs cross-data scores (from the scDrugMap note)

(note, abstract-level) [scdrugmap](../02-paper-notes/scdrugmap.md): pooled F1 reached 0.971 (scFoundation) but cross-data fell to 0.774 (UCE fine-tuned); scGPT led zero-shot at 0.858. **Why it matters for the virtual cell**: split design drives conclusions. Falsifiable: pooled F1 drops to cross-data levels under sample-level splits.

## Concept bottlenecks for clinical prediction (from the Compass note)

(note, abstract-level) [compass-immunotherapy](../02-paper-notes/compass-immunotherapy.md): a bulk-transcriptome FM with a 44-concept immune bottleneck predicted ICI response across 16 cohorts and beat 22 baselines (HR 4.7). **Why it matters for the virtual cell**: interpretable intermediate concepts make patient predictions auditable. Falsifiable: a pseudobulk+clinical baseline matches it.

## Bulk FMs as clinical baselines (from the BulkFormer note)

(note, abstract-level) [bulkformer](../02-paper-notes/bulkformer.md): ~150M-parameter GNN+Performer model pretrained on >500k bulk profiles; reported wins over single-cell FMs on imputation, prognosis, drug response, perturbation and essentiality. **Why it matters for the virtual cell**: clinical cohorts are mostly bulk. Falsifiable: gains vanish against bulk PCA+ridge.

## The patient-level baseline (from the RisQ note)

(note, abstract-level) [risq](../02-paper-notes/risq.md): a shared-structure patient model on 488k UK Biobank participants, validated on 257k All of Us, beating disease-specific and tabular FMs. **Why it matters for the virtual cell**: it defines the baseline a cell-derived feature must add value over. Falsifiable: virtual-cell features add predictive value on top of patient embeddings for treatment response.

## Digital twins in oncology (from the AIVC oncology note)

(note, abstract-level) [ai-virtual-cell-precision-oncology](../02-paper-notes/ai-virtual-cell-precision-oncology.md): a perspective on patient-specific digital twins from single-cell and spatial data; limits named: incomplete data, validation, compute. **Why it matters for the virtual cell**: it states the oncology endpoint without validation evidence. Falsifiable: patient drug-response predictions do not beat clinical-covariate baselines.

## Where AI helps in drug discovery (from the Koller essay note)

(note) [drug-discovery-no-magic-wands](../02-paper-notes/drug-discovery-no-magic-wands.md): AI helps only if it improves mechanism-to-patient understanding; clinical trials are the true ground truth; virtual-cell efforts sample a vanishing fraction of perturbations in narrow cell lines. **Why it matters for the virtual cell**: tie objectives to clinical benefit proxies. Falsifiable: virtual-cell target rankings enrich for human-genetics-supported targets beyond a genetics-only baseline.

## Clinical translation partners (from the Einstein–Siemens news note)

(note, news-level) [einstein-siemens-cci](../02-paper-notes/einstein-siemens-cci.md): Einstein and Siemens Healthineers are co-developing precision-medicine solutions in a five-year innovation center with a clinical-validation focus. **Why it matters for the virtual cell**: hospital–industry partnerships are the realistic path for Phase 6 validation; patient data is governed by LGPD. No hypothesis; an access question: what data-use terms would permit research use.

## LLMs in the drug pipeline (from the LLM drug-discovery review note)

(note, abstract-level) [survey-llms-drug-discovery](../02-paper-notes/survey-llms-drug-discovery.md): specialized (SMILES/FASTA) vs general LLMs across the discovery pipeline. **Why it matters for the virtual cell**: target nomination by LLMs must beat genetics-based baselines. Falsifiable: LLM nominations enrich for human-genetics-supported targets only at chance level.

## Do patient-level cell features add clinical value? (E6.1)

Tested on pre-treatment melanoma immune cells (Sade-Feldman, 19 patients, internal validation only; the second candidate cohort had no response labels). **Result: not supported.** Cell-state composition and a mean Geneformer embedding reach AUROC 0.74 to 0.78, the same as a six-gene IFN-γ signature (0.77), with ΔAUROC CIs of about ±0.3. A cell-level split inflates AUROC to 0.89 versus 0.64 patient-level. **Why it matters for the virtual cell**: the clinical claim needs patient-level splits, pre-treatment samples only, comparison with an established signature (not a weak clinical baseline) and a permutation null; with under 20 patients nothing can be demonstrated. **Known**: protocol and pitfalls. **Not known**: any added value; it needs a larger cohort with outcomes and an external one. Source: [E6.1 write-up](../04-experiments/closed-loop-and-translation/E6.1-clinical-value-of-cell-features/README.md).


## Which perturbation should the next experiment be? (E6.5)

- With 1,374 perturbations active in both K562 and RPE1 (Replogle), a kernel model whose prior is the *other* cell line's profile of the same perturbation reaches random selection's final held-out centered Pearson (0.53) with 200 labels instead of 550 when labels are chosen by posterior variance. A shuffled prior removes the saving (500 labels), so the gain is the prior's geometry. This is directionally the [ITERPERT](../02-paper-notes/iterpert-active-learning-perturb-seq.md) claim (about one third of the perturbations).
- K-center diversity reaches the same point (200): the saving is coverage of redundant response clusters such as essential complexes, not calibrated uncertainty. Closed-loop designs should be compared with a diversity rule before crediting a model's uncertainty.
- Limits: in-distribution test set, one cell-line pair, essential screens, pseudobulk, no cost model. Whether coverage helps on function-held-out (OOD) targets is untested.

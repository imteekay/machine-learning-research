# Disease Foundation: disease segmentation learned from radiology reports (abdominal CT)

> Bassi, Płotka, Li, Ozga, Kolton, Yang, Wang, Sitek, Bagci, Yang, Wang, Yang, Yuille, Zhou. *Disease Foundation*. arXiv 2612.41372 v1 (cs.CV, submitted 2026-12-24; not peer-reviewed). [PDF](../papers/disease-foundation.pdf) · arXiv: [2612.41372](https://arxiv.org/abs/2612.41372) · Code: [MrGiovanni/DiseaseFoundation](https://github.com/MrGiovanni/DiseaseFoundation)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling) (tissue-scale models), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical translation); Evaluation Science
- **Status**: read (full PDF, 28 pages, text extracted; figures not inspected visually)
- **Read on**: 2026-12-28
- **Evidence limits**: repo evidence is the README and commit page only. No code, weights or data were opened or run, so nothing here is tagged **(code)** beyond README claims.

## 1. TL;DR

- **What** (paper): a U-Net-style CT vision-language model (MedFormer backbone) pretrained to *segment diseases named in a text prompt*, supervised only by constraints extracted from radiology reports (presence, organ location, extent, attributes), not by masks.
- **Why it matters for the virtual cell** (my take): it is an off-domain but clean example of turning coarse, free-text annotations into spatial constraints on a dense model. Tissue-scale analogue for Phase 5/6: curated phenotype text as constraints on a spatial model. It does not test any cell-level hypothesis.
- **Main claim** (paper): report-supervised segmentation beats contrastive (CLIP-style) pretraining for disease detection: +6% mean AUC over RADAR on Merlin test (113 diseases), +3% on TestVerse (94 diseases), +14% over five VLMs retrained on the same data.

## 2. Problem it solves

(paper) CLIP-style medical VLMs align whole scans with whole reports, but a disease can be a few voxels and a few words; flagship VLMs are reported to miss >90% of abdominal tumors in cited work [8, 9]. Mask supervision fixes this but masks are scarce (~30 min per mask). Reports are plentiful.

## 3. Method

- **Report extraction** (paper §3.1): zero-shot LLM (Qwen, 35B AWQ) extracts disease, organ, extent and attributes, linked to SNOMED/RadLex so synonyms/ancestors/descendants of a reported disease are not penalized. Checked on 345 cases: 94.16% F1.
- **Architecture** (§3.2): backbone runs once per CT; each text prompt (frozen Qwen3-Embedding-8B, then MLP) becomes a 1×1×1 conv kernel giving a per-voxel disease mask. So 1,024 prompts cost ~18 s per CT vs ~20 min for VoxTell (Fig. 3).
- **Losses** (§3.3–3.5): presence-and-location (segmentation must sit inside the reported organ, dilated 2 cm; empty if not reported); extent (segmented volume within a range derived from report measurements); attribute loss (RadLex terms). Dice/CE added when masks exist (1,420 tumor-mask cases in training set).
- **Disease-conditioned ranked pooling** turns per-voxel probabilities into one disease probability, so presence gradients are not restricted to one voxel as with max-pool.
- Organ masks required in training come from a public model (AtlasNet); reports are not needed at inference.

## 4. Data

- Train: Disease-Foundation-Set, 127,496 abdominal CTs (58,258 patients; private California data + public Merlin 25k); XL set 186,395 CTs (adds CancerVerse, CT-RATE, RexGroundingCT, drops Merlin). Ten organs only.
- Test: TestVerse (4,316 CTs from CancerVerse; 94 diseases with ≥35 positives; negatives = no report mention). Merlin official test set (113 diseases, ≥20 positives). Merlin Plus test (1,174 CTs; 36 diseases) for the same-data comparison.
- No cell/omics data. Not added to the single-cell catalogue; see `03-data/datasets.md` entry.

## 5. Evaluation and results (author-reported)

| Comparison | Result (paper) | Ref |
| --- | --- | --- |
| vs 7 public VLMs, TestVerse mean AUC | DF 78.1 vs RADAR 75.2* (RADAR has no prostate), next best RadFinder 69.9 | Table 1 |
| vs same, Merlin test mean AUC | DF 89.9 vs RADAR 83.8* | Table 1 |
| Retrained on same 40k CTs, Merlin Plus test | DF 78.6 vs HLIP 64.6, fVLM 62.3 | Table 3 |
| Ablations (TestVerse) | no segmentation 54; max-pool 60; classifier 71; no attribute/SNOMED 72; full 78 | Table 2 |
| vs VoxTell, tumor detect/segment | AUC 78 vs 67; DSC 30 vs 19; HIT@10% 55 vs 35 | Table 4 |
| Significance | paired permutation tests (1,000 perms); significant vs best baseline in all tables except downstream classification (p>0.05) | App. C.5, Table 8 |

Downstream fine-tuning (segmentation, classification, report generation) and a chest-CT extension are in Tables 5–7, Fig. 6 and App. A; I did not extract those numbers for this note.

## 6. Critical analysis

- Limitations (paper): objective is detection, not precise delineation; tumors are the only diseases with masks, so segmentation quality is only measured on tumors; only 10 organs; LLM extraction errors (5.84% F1 loss).
- Weaknesses I see (my take):
  - **Table 1 is not a matched-data comparison**: baselines use public weights with different training sets (the paper notes some saw Merlin or CancerVerse, which favours them). DF's Merlin result comes from the XL set, which includes CancerVerse; its TestVerse result comes from a set that is partly private and cannot be inspected. Only Table 3 matches training data.
  - Negatives are "not mentioned in the report", which is label noise in both directions; AUC is macro-averaged by organ over few diseases per organ (3–27), so per-organ numbers are noisy. Table 1 shows DF behind RADAR on pancreas (73.2 vs 76.3) and stomach (76.0 vs 79.1) and tied on kidney (71.4) on TestVerse.
  - The 113-disease label set is itself LLM-extracted from reports, the same pipeline family that generates training supervision (shared extraction biases are not tested). The 345-case audit is the only check.
  - Private data and an LLM-defined label space limit reproducibility; only the Merlin-Plus/CancerVerse comparison (Table 3) is fully public.
  - Disease classification ablation (−24% AUC) mixes "segmentation" with "dropping the decoder and the extent loss" (Table 2 caption), so it does not isolate masks-as-output from extent supervision.
- What would change my mind: Table 1 repeated with RADAR-style baselines retrained on the same CTs; a label-noise sensitivity analysis; an external site not seen by the LLM extraction audit.

## 7. Relevance to my research

- Hypotheses in the [research proposal](../00-plan/proposals/research-proposal.md): none tested. Domain is organ-scale radiology, not cells or perturbations.
- **Decision: no POC.** (1) Off-domain, so no result could change a Phase 2–5 decision. (2) Reproduction needs Merlin CTs (credentialed, Stanford AIMI), Linux + NVIDIA GPU, ~0.6 TB, and the license is CC BY-NC-ND 4.0 (README). (3) Running `reproduce.sh` or the Hugging Face download was not authorized or needed.
- Open idea only (not an experiment): can free-text phenotype descriptions be converted into spatial presence/extent constraints for a tissue-level model (Phase 5/6)? Needs a spatial dataset with text annotations before it is testable.
- Transferable lessons: (a) a pooling layer that gives dense gradients beat max-pool by 18 points in the authors' ablation, a reminder that readout design matters; (b) comparing against baselines trained on 10× more data without matching data is a data-efficiency claim, not a method claim, until Table 3-style retraining supports it (it does here).

## 8. Related work

RADAR (organ-level CLIP, 1.5M CTs), Merlin, HLIP, fVLM, CT-CLIP, SPECTRE, VoxTell (text-prompted segmentation), R-Super (report-supervised tumor segmentation, same group).

## Resources

- Repo (README only): weights `AbdomenAtlas/DiseaseFoundation` on Hugging Face; `infer.py`, `score.py`, `reproduce.sh`; the README's manual download command uses `--repo-type dataset` while its badge links a model URL, so verify before running. Requires torch 2.1/cu121.

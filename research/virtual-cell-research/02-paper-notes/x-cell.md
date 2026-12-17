# X-Cell: scaled diffusion language model for causal perturbation prediction

> Xaira Therapeutics. *X-Cell: Scaling Causal Perturbation Prediction Across Diverse Cellular Contexts via Diffusion Language Models*. bioRxiv (2026). DOI: 10.64898/2026.03.18.712807 · Project: [xaira-therapeutics.github.io/X-Cell](https://xaira-therapeutics.github.io/X-Cell) · 55M 'Mini' weights on Hugging Face

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim. Preprint full text partly retrieved (2026-12-17 update, section 9); the sections above are from the project page and abstract.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (partial: project page only)
- **Read on**: 2026-11-25

## 1. TL;DR

- **What**: diffusion language model over sets of cells, trained on interventional (CRISPRi) data with distribution-matching objectives; largest version X-Cell-Ultra has 4.9B parameters. **(paper / project page)**
- **Why it matters for the virtual cell**: the first evidence of LLM-like power-law scaling for causal perturbation prediction, and a new genome-wide multi-context dataset (X-Atlas/Pisces). **(my take)**
- **Main claim**: loss follows a power law (α ≈ 0.32, R² 0.96 over 83M–3.1B params); Pearson Δ 0.51 on held-out iPSC perturbations; zero-shot prediction of T-cell inactivating perturbations confirmed in an independent primary T-cell screen. **(project page)**

## Research summary

- **Context (already known)**: Perturbation models trained on one context do not transfer, and scaling had not been tested systematically. **(paper)**
- **Gap (not known)**: Whether LLM-like scaling holds for causal perturbation prediction across contexts. **(paper)**
- **Hypothesis / what they try to determine**: Scaling a diffusion language model on large interventional data improves held-out perturbation prediction. **(paper)**
- **Approach (how they investigated)**: Diffusion LM over cell sets trained on X-Atlas/Pisces (25.6M CRISPRi cells). Project page: cross-attention integrates multimodal biological priors; X-Cell Mini (55M) is initialised from scGPT; scaling runs span 83M to 4.9B parameters; test-time adaptation on unlabeled controls is used for new cell types. **(project page)**
- **Results (what they found)**: Power-law loss scaling (alpha about 0.32, R2 0.96), Pearson delta 0.51 on held-out iPSC, T-cell zero-shot validation (project page). **(paper)**
- **Implications (what it means)**: Scale is a strong arm of the context-vs-scale question, but loss scaling may not transfer to residualized metrics. **(my take)**

## 2. Problem it solves

Perturbation models trained on one context do not transfer; data and model scale had not been tested systematically. **(paper)**

## 3. Method

Masked/discrete diffusion LM over gene-expression tokens of cell sets, conditioned on perturbation and context; distribution-matching loss. Abstract-level only. **(paper)**

## 4. Data

X-Atlas/Pisces: 25.6M perturbed single-cell transcriptomes, genome-wide CRISPRi, seven CRISPRi screens per the project page: HCT116 (18,924 perturbations), HEK293T (18,312), HepG2 (9,735), iPSC (10,095), Jurkat resting (10,872), Jurkat active (10,878), iPSC multi-differentiation (12,175). Subset released. **(project page)**

## 5. Evaluation and results

Pearson Δ 0.51 (iPSC held-out); scaling curves; T-cell validation. The project page names only an unnamed 'next-best method' (the 0.51 is said to be over 5x it), reports no error bars or split definitions, and lists LRBA and APPL2 as predicted T-cell regulators confirmed by an independent primary screen. **(project page)**

## 6. Critical analysis

- Limitations (paper): not retrieved from the paper. The project page states weights are 'coming soon' for anything beyond Mini, the preprint link is a placeholder, and the licence is CC BY-NC-SA 4.0. **(project page)**
- Weaknesses I see (my take): loss scaling is not the same as task scaling; Pearson Δ is inflated by generic responses. Industrial dataset, partial release, so results are hard to reproduce. **(my take)**
- What would change my mind: scaling curves on a residualized metric (E4.4) that still follow a power law.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: if scale alone closes the OOD-context gap, H1's argument for explicit epigenetic context weakens; X-Cell is the 'scale' arm of 'context vs scale'. **(my take)**
- Hypotheses worth testing (each could become an experiment in `../04-experiments/`): (1) *H*: X-Cell-Mini + ATAC context beats X-Cell-Mini alone on held-out contexts; falsified if no gain. (2) *H*: residual Pearson (Systema) saturates at much smaller model size than raw loss.

## 8. Related work

STATE ([note](state-arc.md)), LPM ([note](large-perturbation-model-lpm.md)), scGPT ([note](scgpt.md)).

## Resources

- Project: https://xaira-therapeutics.github.io/X-Cell

## 9. Preprint full-text update (2026-12-17, partial)

**Access**: bioRxiv v1 (posted 2026-03-20; 31 authors, all Xaira employees; CC-BY-NC 4.0). The HTML full text is ~281k characters: about 80k were read verbatim (Introduction, Results 2.1–2.4), ~100k reached me only as a model-generated summary, ~100k were not read. The PDF could not be fetched (size limit). Methods details below are therefore **unverified summary**; items marked *verbatim* were read in the text. Fetched via a subagent, so numbers are second-hand. No local PDF saved.

- **Data (paper)**: Pisces 25.6M cells, 16 contexts. X-Cell trains on ~10.2M cells / 36,816 perturbation-context conditions (HCT116, HEK293T, HepG2, iPSC). X-Cell-Ultra: ~20.3M cells / 151,180 conditions, adding Jurkat and iPSC Multi-Diff. Median knockdown 78.7% across screens *(verbatim)*. Phenotype detectability ranges from 25.3% (HEK293T) to 72.8% (iPSC) of perturbations *(verbatim)*.
- **Model (summary)**: X-Cell 55M, scGPT-initialised discrete diffusion; Ultra 4.87B, LLaMA-style. Priors: GenePT, ESM-2, STRING, DepMap, JUMP (the text says five in one place and six in another).
- **Held-out results (verbatim)**: iPSC / HepG2-200 Pearson Δ 0.51 and 0.48 vs STATE 0.10 (the text says "more than five-fold"; 0.48/0.10 = 4.8x). Replogle-Nadig HepG2 (380 held-out perturbations): first on all six metrics. Tahoe zero-shot Pearson Δ 0.31 vs STATE 0.22, MAE 0.08 vs 0.16. Randomising DepMap and STRING priors hurts most.
- **Scaling (summary)**: train-loss exponent 0.32 (R² 0.96) but **test-loss exponent 0.03 (R² 0.97)**, and DE-r rises 0.291 (83M) to 0.315 (1.6B) then plateaus at 0.312 (3.1B). The abstract's "exponent matching LLMs" is the train-loss figure. This supports the (my take) in section 6 that loss scaling does not carry over to held-out metrics, but the numbers need verification in Supp. Table A4.
- **Ablation (summary)**: a contrastive-style loss plus removal of a hidden residual shortcut raised DE-r from 0.05 to 0.33.
- **Caveats (paper / my take)**: baselines were not retrained at Pisces scale (C2S zero-shot, STATE on subsets); "zero-shot" Jurkat is fine-tuning on resting Jurkat; melanocyte and primary-T-cell results use test-time adaptation on target controls; Ultra's corpus includes Jurkat. APPL2/LRBA mechanisms are untested by the authors' own caveat.
- **Status change**: still *skimmed (partial)*. Metrics, splits, and methods remain to be confirmed from the PDF.
- Follow-on from the same group: [PRM continual learning](./xaira-continual-learning-prm.md) (blog, no preprint).

# Research Log

A dated record of what I did, what I learned and what comes next, newest first. Keep entries short. Link to the paper note, experiment or roadmap section they concern.

Entry format:

```markdown
## YYYY-MM-DD: <short title>

- **Did**:
- **Learned**:
- **Open questions**:
- **Next**:
```

---

## 2026-12-28: Disease Foundation (arXiv 2612.41372), notes only

- **Did**: read the full PDF (text extracted with a throwaway `uv` env) and the repo README/commit page; wrote [disease-foundation](./02-paper-notes/disease-foundation.md), a short [B7 entry](./01-foundations/multimodal-and-spatial.md), a roadmap Phase 5 reading, a README row and a "not usable here" dataset entry.
- **Learned**: (paper, author-reported) report-derived presence/location/extent constraints on a dense segmentation output beat contrastive pretraining for abdominal-CT disease detection, including in the one matched-data comparison (Table 3). Only that table controls training data; Table 1 does not. Off-domain for this repo.
- **Open questions**: can text phenotypes act as spatial constraints for a tissue-level virtual cell? No dataset in hand to test it.
- **Next**: no POC (off-domain, credentialed 0.6 TB data, GPU/Linux only, license, no decision it could change). Nothing was downloaded beyond the paper PDF; the repo code was not inspected or run.

## 2026-12-27: Synthetic sandbox for the multimodal-diagnostic data types

- **Did**: created [05-synthetic-sandbox](./05-synthetic-sandbox/) (all content labeled SYNTHETIC, not evidence) and moved D0 there as S0. Built [S1](./05-synthetic-sandbox/S1-data-types-gallery/) (generators and figures for fragment lengths, end motifs, bin coverage/CNV, methylation counts vs beta, cfRNA, protein) and [S2](./05-synthetic-sandbox/S2-cohort-confounding-tour/) (mock profiles of Zeng, FinaleDB, SPOT-MAS, Tao, Olink; PCA and shortcut ceiling).
- **Learned**: (mock, pattern only) when controls come from other studies, study+age+depth alone predicts the label almost as well as the features; stage I-II tumor fractions are nearly invisible in each view.
- **Open questions**: which normalization per view to use on real tables; whether real center effects are as strong as assumed.
- **Next**: check real Zeng/SPOT-MAS table schemas against the S1/S2 mocks.

## 2026-12-27: Incorporated the public AIxBio beginner roadmap

- **Did**: read the full Notion page (456 blocks, via its public page API, since the normal fetch returns an empty shell). Wrote [aixbio-roadmap-mapping](./01-foundations/aixbio-roadmap-mapping.md), six paper notes (five metadata-only because Nature returned 503 and bioRxiv 429; Crossref supplied the citation data), an optional from-scratch ladder in Phase 0, an optional GPT-2 reimplementation before E2.1, a Phase 6 "generate and design" reading group, two drills (P0-5, P0-6) and two craft-doc patterns.
- **Learned**: the page is a beginner map and the repo is much deeper. Its useful additions are the references, the prediction-to-generation framing, from-scratch builds and the open-collaboration pattern. A blind RNA-structure competition was won by a non-deep-learning template pipeline (abstract), echoing the linear-baseline results.
- **Open questions**: the five metadata-only notes need a real read. Would a nearest-neighbor perturbation baseline match learned models on Virtual Cell Challenge splits (hypothesis in the RNA note)?
- **Next**: re-read the six references when publisher pages are reachable. No new experiments were added (scope decision). Rust-vs-Python and the author's funding plan were deliberately not adopted.

---

## 2026-12-26: Reorganized 04-experiments by domain, with per-proposal indexes

- **Did**: moved the 39 experiment folders into 8 domain folders (measurement-and-batch-effects, foundation-models, interpretability, multiomics-chromatin, perturbation-and-causality, spatial-and-tissue, closed-loop-and-translation, cfdna-diagnostics) with IDs and slugs unchanged; added a README per domain and one `proposal-*.md` index per research proposal at the root of [04-experiments](./04-experiments/README.md) (role, domain, contribution, status, and what has not been run yet). Rewrote about 416 links and fixed 16 cross-experiment data paths in scripts; fixed the links broken by the earlier proposal move (112 broken links down to 4, all unrelated placeholders or old). Removed six duplicated entries from this log.
- **Learned**: a folder has one parent, so the per-proposal view has to be an index, not a second tree. Experiments that read another experiment's `data/` make the domain split a code concern too, not only a documentation one.
- **Open questions**: should the three older proposals also become folders with their own experiment map? Which of the experiments with no proposal (spatial, closed loop, E0.1, E1.2) belong in a proposal?
- **Next**: run the proposal's E1 on a real cohort or the semi-synthetic D0.

## 2026-12-26: D0, synthetic cfDNA experiment (planted tumor signal, reversed batch)

- **Did**: built and ran [D0](./05-synthetic-sandbox/S0-cfdna-planted-signal/README.md), the fully synthetic version of the diagnostic proposal's E0: three simulated cfDNA views (fragment lengths, methylation, copy number), a planted tumor signal at known tumor fraction, an injected batch effect, training with label–batch confounding and a reversed test. 20 simulated worlds, thresholds pre-registered, generator constants calibrated on separate pilot seeds.
- **Learned**: H1 (reversed-batch test), H2 (detection limits, about 1% tumor fraction, one decade wide) and H3 (fusion, stacking only; gain +0.077 AUC near 1% and shrinking to +0.016 when view errors are correlated) were supported. H4 (interpretability tools) was not supported at N = 600: group ablation flags a used shortcut but confirms the planted tumor features in only 35% of worlds (80% at N = 3000, exploratory), and single-feature attribution does worse than chance under redundancy. Realized specificity falls to 0.9% on the reversed test while sensitivity can look acceptable, and an independent test is also inflated when the training set is confounded. Tumor and constants are synthetic assumptions.
- **Open questions**: does the reversed-test gap survive when the planted signal is injected into real healthy cfDNA (FinaleDB)? What N do the real cohorts need for the E3 ablation check?
- **Next**: add realized specificity and a reversed or unconfounded reference to the shared protocol; restrict E3 claims to group-level ablation with random-group nulls and a power check; semi-synthetic version before E1.

## 2026-12-26: Tightened the multimodal diagnostic proposal

- **Did**: reworked the [multimodal diagnostic proposal](00-plan/proposals/multimodal-diagnostic/proposal.md) after outside reviews. Narrowed the research question to cfDNA views paired by construction; added a Scope section (Track 1 core E0/E1/E3/E4/E5, Track 2 partner accelerator E7, E8 as descriptive context, E2/E6 as future work); added a "Limits of scale" section; moved controlled and auxiliary datasets to an appendix; shortened the virtual-cell section. Added a note on the NHS-Galleri trial ([note](./02-paper-notes/nhs-galleri-asco-2026.md)).
- **Learned**: NHS-Galleri missed its primary endpoint (706 vs 688 stage III–IV cases, IRR 1.03; abstract level), but it measures stage shift, not stage-specific sensitivity, so it is not proof of a detection ceiling. Two figures from the review (p = 0.6324; sensitivity 30.7%) were not found in the sources read and were left out. The compact neural model has to stay in the core because E4 (decodable vs used) needs intermediate representations.
- **Open questions**: do FinaleDB or Foda have usable benign or inflammatory controls? Is any partner willing, and what do they already have sequenced? How many stage I–II cases and controls does each open cohort really give (feasibility gate, about month 6)?
- **Next**: run the coverage audit and the feasibility gate; map partner assets with the advisors.
- **Later refinement (same day)**: added a two-layer evaluation (all stages on open data, stage I–II only where stage is verified at the month-6 gate), a three-outcome rule for the partner validation, null controls for the interpretability claims (random same-size ablations, mean-ablation instead of zeroing, feature-group permutation), and renumbered the experiments to E0–E4, C1 and FW1–FW3.

## 2026-12-24: CLAMP, a mechanistic probe of regulatory structure in scFMs (ICLR 2027 submission), no POC

- **Did**: OpenReview blocked automated fetches (browser check, not bypassed), so the PDF was saved manually to [`papers/`](./papers/a-mechanistic-probe-of-regulatory-structure-in-single-cell-foundation-models.pdf). Extracted its text locally and read the main text plus Appendices A, B and K (the other appendices, including J, M and N, were not read). Wrote [the paper note](./02-paper-notes/clamp-mechanistic-probe-scfm.md), added [I30](./01-foundations/insights-and-open-questions.md), a line in [`single-cell-ml-foundations.md`](./01-foundations/single-cell-ml-foundations.md), a README row and a Phase 2 roadmap reading marked done.
- **Learned**: the paper reports (Table 1, Norman) that Identity recovers SGI 0.72 / DGI 0.78 (oracle 0.83 / 0.90), while the four scFMs reach SGI 0.15-0.35 and Top-1 0.13-0.30, below a 512-d random projection in all but 3 of 36 comparisons. A 64-d random projection scores SGI 0.20 but Top-1 0.48. Regulator-specific effective dimensionality is 2.4-4.5 at scFM outputs vs 8.4 in gene space, already reduced at the first block. All numbers are author-reported. The source is anonymous, unreviewed, with code unreleased.
- **POC decision**: none warranted. Replicating it needs the four scFM checkpoints and about 500 H200 GPU-hours (Appendix K). A cheap simulation would be built to produce the asymmetry and could not change a research decision. Existing runs ([E0.5](./04-experiments/perturbation-and-causality/E0.5-coexpression-vs-intervention/README.md), [E2.3](./04-experiments/interpretability/E2.3-scfm-sae-pathways-vs-regulation/README.md), [E4.7](./04-experiments/perturbation-and-causality/E4.7-mean-shift-split-ladder/README.md)) already cover the "simple baseline vs foundation model" question at the scale I can run.
- **Open questions**: is the lost specificity in the encoder or in the synthetic count-edited inputs? Does an intervention-contrastive objective restore it? Does Top-1 retrieval after mean subtraction separate frozen-feature regressors from PCA in my own Norman runs?
- **Next**: when the code is released, check whether a small encoder can be probed on CPU. Otherwise add a mean-subtracted retrieval metric to the next perturbation experiment, as a cheap borrowed readout.

---

## 2026-12-22: Boltz-1 (Nature Methods 2026), full text read, no POC

- **Did**: downloaded the open-access PDF ([`boltz-1-democratizing-biomolecular-interaction-modeling.pdf`](./papers/boltz-1-democratizing-biomolecular-interaction-modeling.pdf)) and read the full text of Wohlwend, Corso, Passaro et al. (*Nature Methods*, 2026-12-21, DOI `10.1038/s41592-026-03389-z`) from the publisher HTML. Wrote [the paper note](./02-paper-notes/boltz-1.md), recorded [I29](./01-foundations/insights-and-open-questions.md#i29-aggregate-geometric-accuracy-hides-domain-validity-failures-and-inference-time-steering-only-guarantees-the-constraints-you-encode), updated [`virtual-cell-foundation.md`](./01-foundations/virtual-cell-foundation.md) and added a row to [`README.md`](./README.md). Supplementary Algorithms 1–5 and the GitHub repo (`v1.0.0`, MIT) were not inspected.
- **Learned**: Boltz-1 reaches near-AlphaFold3 cofolding accuracy at ~1/4 the training compute (128 A100s × 20 days; intraprotein lDDT 0.85 vs 0.87, ligand–protein lDDT 0.66 vs 0.69), while base cofolding models fail PoseBusters physical checks on 42–73% of top-1 poses (Boltz-1 43%, Chai-1 ~27%, AF3 ~58%). Inference-time Feynman–Kac steering + gradient guidance (Boltz-1x) raises physical validity to 97% with minimal lDDT change, though the validity suite mirrors the steering potentials; unified pocket conditioning adds +6.6 ligand–protein lDDT points (0.515 → 0.581, 0.59 with steering). Under structural novelty (Foldseek TM < 0.5), accuracy drops most sharply on intermolecular interfaces rather than monomers. The AR antiandrogen resistance case study is hypothesis-generating only (misses the F877L conformational change; W742L–bicalutamide predates the 2021-09-30 cutoff).
- **POC decision**: none warranted. Boltz-1 is a 128-A100 3D biomolecular structure model, and Boltz-steering enforces atomic geometry constraints; neither tests a falsifiable decision gap in the Master's/PhD single-cell multi-omic or spatial perturbation roadmap.
- **Open questions**: do Boltz-1x poses stay physically sound under unchecked downstream physics (MD, FEP)? In a later drug-perturbation phase, would frozen Boltz-1/Boltz-2 binding features beat SMILES/MoA baselines on unseen compounds?
- **Next**: continue with the active single-cell perturbation / roadmap priorities; revisit Boltz-1/Boltz-2 only if a drug-response experiment needs an open structural verifier or binding-feature arm.

---

## 2026-12-17: X-Cell preprint (partial full text) and Xaira continual-learning blog

- **Did**: updated the [X-Cell note](./02-paper-notes/x-cell.md) with the preprint HTML (about 80k of 281k characters read verbatim, the rest summarized or unread; PDF fetch failed). Wrote a [note on the PRM blog](./02-paper-notes/xaira-continual-learning-prm.md). Added [I28](./01-foundations/insights-and-open-questions.md#i28-no-forgetting-in-a-perturbation-model-needs-a-per-context-mean-shift-baseline-and-a-pretraining-retention-check), a README row and a roadmap annotation.
- **Learned**: the abstract's "LLM-matching exponent" refers to the train-loss exponent (0.32); the test-loss exponent in the summary is 0.03 and DE-r plateaus near 0.31 (to verify in Supp. Table A4). The blog's 0.6% forgetting covers four staged lines only; pretraining retention dropped 0.679 to 0.120 unless protected, which raised staged forgetting to 18.9%.
- **POC decision**: none. PRM has no code, and a generic synthetic continual-learning sim would not change a decision. The one decision-relevant check is a per-context mean-shift baseline for "forgetting".
- **Open questions**: do the unread Methods and Supp. Table A4 confirm the scaling numbers? Which X-Cell size and checkpoint did PRM use?
- **Next**: download the PDF manually and verify splits, metrics and Table A4. Roadmap reading stays unchecked. If the E4.7 harness can stage-train, scope the mean-shift forgetting baseline.

---

## 2026-12-15: Hybrid signaling models in breast cancer

- **Did**: wrote separate notes for the [BSB chapter](./02-paper-notes/sousa-2023-hybrid-identifiability.md) (abstract only), [Sousa's thesis](./02-paper-notes/sousa-2025-hybrid-signaling-thesis.md) (targeted full-text read), and [Tognetti et al.](./02-paper-notes/tognetti-2021-breast-cancer-signaling.md) (main text and selected STAR Methods). Indexed the [cytometry dataset](./03-data/datasets.md#tognetti-breast-cancer-signaling) and recorded [I27](./01-foundations/insights-and-open-questions.md#i27-a-correct-trajectory-does-not-identify-the-missing-dynamics).
- **Learned**: the thesis holds out treatments within AU565 and scores population-median trajectories. Tognetti holds out IC50 outcomes by line, but uses measured signaling features for those lines. Neither identifies the neural correction as a unique biological mechanism or measures transfer of unobserved signaling trajectories to a new line.
- **POC decision**: deferred. A generic synthetic fit would overlap with the thesis and would not resolve the dataset-dependent transfer question. [E4.9](./04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md) already illustrates that predictive and structural outcomes can diverge; it does not test the UDE. No dataset or author code was run.
- **Open questions**: which markers, treated/control conditions and independent replicates overlap across lines? Which baseline profiles or initial conditions can a model legitimately receive for a held-out line?
- **Next**: audit the public cytometry manifest for a shared time-course panel. If there is enough coverage, preregister a comparison of the hybrid, ODE-only, capacity-matched neural-only and mean-trajectory baselines, with equal inference inputs and a split by cell line.


## 2026-12-10: SCCVAE (table row 18a), read main text, no POC

- **Did**: the table credits SCCVAE to the Tejada-Lapuerta review, which does not name it. Found the primary paper through Europe PMC (Liu, Zhang, Uhler; PLOS Comput Biol 2026, e1013194, DOI 10.1371/journal.pcbi.1013194, PMC12885384, open access) and read the main text from the XML. Wrote [the note](./02-paper-notes/sccvae.md), a README row and a roadmap reading. Did not read S1 Text, the tables or the figures, so the note quotes no numbers. Code not located.
- **Learned**: a linear SCM on a 512-module latent space, with perturbations as shifts on those modules. Beats GEARS and control on most metrics; the authors report parity with the linear baseline on bulk metrics. Penetrance for each held-out perturbation is fitted to that perturbation's own bulk expression, so the "unseen perturbation" setting leaks a bulk measurement. The perturbation label is control-expression PCA, so co-expression is a confound for the "causal" benefit. The 279-perturbation subset is filtered to those separable from controls.
- **POC decision**: none warranted; needs Replogle data and the authors' code, outside this loop's scope.
- **Open questions**: does a linear model with a fitted scale close the gap? What does S1 Text Note A prove about identifiability? What do the tables report?
- **Next**: scConCRL (primary paper not yet found), then AVICI / DCD-FG / Bicycle / Intersort.

## 2026-12-10: Celcomen (table row 17c, the table's "Causal Spatial Graph Model"), read, no POC

- **Did**: resolved the table's label to Celcomen (Nature Communications 17(1):4126, 2026, DOI 10.1038/s41467-026-69856-5, open access, PMC13149852, seven authors). Downloaded the article XML to the scratchpad and read the Results, Discussion and the theory, simulation, interferon and in vivo methods myself. Wrote [the note](./02-paper-notes/celcomen.md), a README row and a ticked roadmap reading. Did not read the supplementary proofs, supplementary figures or the peer-review file; code not opened (the paper names a reproducibility repository without a URL in the text I read).
- **Learned**: the table's description (separates intra- from inter-cellular regulation and models spatial counterfactuals) matches the paper, but the evidence is thinner than the wording. The identifiability check regenerates data from the model's own generator; the Discussion concedes that observational data identify only the undirected skeleton (Markov equivalence class); causal sufficiency is assumed; "baseline" does not appear in the text; the in vivo comparison (Perturb-map Tgfbr2 and Jak2 knockout lesions, one random positive spot knocked out in silico per lesion) is scored against a shuffled-ranking null and over DEGs selected from the observed knockout itself. At Visium resolution it separates intra-spot from inter-spot regulation. The interferon knockout is one cell and a qualitative check.
- **POC decision**: none warranted. The right independent test is a baseline comparison on the Perturb-map lesions, which E5.2 already covers on the dataset side; running Celcomen needs its code and the spatial data, which are not inspected here and are outside this repo's scoped compute.
- **Open questions**: what are the per-lesion correlation values in Figs. 3c and 3e, and how many lesions? What does the Supplementary Note prove, and does it cover the real-data (non-self-generated) case?
- **Next**: row 18 (SCCVAE and scConCRL), which the table sources to the Tejada-Lapuerta review, whose text names neither; I will look for the primary papers.

## 2026-12-10: CRADLE-VAE (table row 17b, the table's "Causal VAE"), read, no POC

- **Did**: resolved the table's "Causal VAE" to CRADLE-VAE (AAAI 2025, 39(15):15445-15452, DOI 10.1609/aaai.v39i15.33695, seven authors) through the tracker's link, downloaded the 8-page PDF to the scratchpad, extracted it and read the introduction, method, experiments, ablation and conclusion. Wrote [the note](./02-paper-notes/cradle-vae.md), a README row and a ticked roadmap reading. The PDF was not saved (AAAI copyright); algorithms 2 and 3, the distribution figures and the t-SNE analysis were not read; code not opened.
- **Learned**: the table's description (separates technical artifacts from perturbation signal) is right. Problems for the evidence: the QC-pass-rate metric uses the same MAD thresholds that define the artifact labels it trains on, so it is partly circular; baselines are VAE-family only (no mean or linear baseline), and sVAE+ scores about 0.02 ATE-rho on Norman, which looks like a misconfigured baseline; unseen-perturbation evidence exists only for Norman and Dixit combinations; the "counterfactual" is a latent-alignment loss, not an identified causal quantity. Reported margins on the multi-gene sets are large (Norman 0.712 vs 0.539), but smaller on single-gene sets (Replogle 0.719 vs 0.702).
- **POC decision**: none warranted. H-a (does QC-failure rate depend on the perturbation, which would make a perturbation-independent artifact embedding remove real signal?) is cheap in principle but needs QC metrics per perturbation from a dataset I have not downloaded, and no pending decision depends on it.
- **Open questions**: do released scripts reproduce the sVAE+ near-zero baseline? Does the 5-seed spread cover the Replogle margin?
- **Next**: row 17c (Celcomen, Nature Communications 2026).

## 2026-12-10: CausalGRN (table row 17a), abstract only, no POC

- **Did**: row 17 bundles three papers known to the table only through the Virtual Cell Lab tracker. I read the tracker's README (last checked 3 November 2026) to resolve them: "CausalGRN" is a bioRxiv preprint (10.64898/2025.12.30.692369), "Causal VAE" is **Cradle-VAE** (AAAI 2025), and "Causal Spatial Graph Model" is **Celcomen** (Nature Communications 2026). To keep one commit per paper, I am handling them as 17a, 17b and 17c. For 17a I got the abstract from the Europe PMC preprint record; the bioRxiv page is behind a Cloudflare challenge, which I did not work around. Wrote [an abstract-only note](./02-paper-notes/causalgrn.md), added a README row and an unticked roadmap reading. Checked only the code repository's public metadata.
- **Learned**: the table's description (orients a skeleton with CRISPR effects) matches the abstract. Everything else it implies (results, baselines, datasets) is unverified. The table's generic labels "Causal VAE" and "Causal Spatial Graph Model" are the tracker's figure captions, not paper titles.
- **POC decision**: none. No full text; nothing to design a test from.
- **Open questions**: which baselines and datasets, and are observational and DE-based ranking baselines included? Needs the full text.
- **Next**: row 17b (Cradle-VAE, AAAI 2025).

## 2026-12-10: PerturbDiff (table row 16), audit against the ICML proceedings, no POC

- **Did**: confirmed the paper is in the ICML 2026 proceedings (PMLR 306:151890-151937, 48 pages) and that arXiv 2602.19685 has only v1 (2026-02-23). Downloaded the proceedings PDF to the scratchpad, extracted the text and checked the existing [note](./02-paper-notes/perturbdiff.md) against it. Checked the public metadata of the GitHub repository (existence, license, dates) via the API; did not open or run its contents.
- **Learned**: the note's dataset sizes, "second best on Replogle" and "win rates above 96-100%" are confirmed. Two updates: the abstract moved from "will be made publicly available" (arXiv v1) to "are publicly available" (proceedings), and the repository now exists (MIT, created 2026-03-06, last push 2026-08-23), so "announced, not released" is superseded. The proceedings appendix has a seed-wise variability analysis (stable qualitative trends, only in a reduced setting, no numbers read) and a Nyström KME variant. The table's "awaiting broad cross-benchmark comparison" remains a fair caveat; I did not find an independent comparison.
- **POC decision**: none warranted. Its claims are on large datasets (Tahoe100M 101M cells) that are out of scope for this repo's compute and data limits, and the question it raises (is the learned variance biological or batch?) needs the released code plus a design I have not worked out.
- **Open questions**: do the released weights and scripts reproduce the Replogle second-place result? Is Fig. 27's seed spread small relative to the margins over STATE?
- **Next**: row 17 (CausalGRN, Causal VAE, Causal Spatial Graph Model), tracked through the Virtual Cell Lab list rather than standalone links.

## 2026-12-10: PerturbNet (table row 15), read, no POC

- **Did**: verified the record in Europe PMC (Mol Syst Biol 21(8):960-982, DOI 10.1038/s44320-025-00131-3, open access, PMC12322087, four authors). Downloaded the article XML to the scratchpad and read the Introduction, Results, Discussion and the key methods and tables myself. Wrote [the note](./02-paper-notes/perturbnet.md) with the results tables, added a README row and a ticked roadmap reading. The Appendix, Table 5, figures and the GATA1 analysis were not read in detail; code not opened.
- **Learned**: the table's "inverse intervention design" is **not in the paper**: the only "inverse" is the cINN's reverse translation, and there is no design task. "Extrapolation bounded by training coverage" holds, with the authors' own statements that it cannot handle unseen perturbations in unseen cell types or unseen proteins. The paper's tables show thin margins over simple baselines: LINCS-Drug mean R² 0.894 vs the training mean 0.881 (median DEG Pearson tied at 0.971), Norman DEG R² 0.535 vs linear 0.489. The clearest gain is for completely unseen genetic targets on large-effect genes. The paper's stereoisomer analysis shows leakage inflating scores until duplicates are removed.
- **POC decision**: none now. A KNN-on-GenotypeVAE-embedding check (H-a) is feasible on Norman but needs the released model and overlaps the retrieval question E4.8 already answered with Zo-1.
- **Open questions**: what does the Appendix (A.6, integrated gradients) show, and does Table 5 on the Jorge data hold the same pattern?
- **Next**: row 16 (PerturbDiff, ICML 2026), which has an existing note to audit.

## 2026-12-10: scLDM, Scalable Single-Cell Gene Expression Generation (table row 14), partial read, no POC

- **Did**: verified the PMLR record (ICML 2026, PMLR 306:95607-95648, published 2026-09-29, eight authors including P. Dibaeinia and A. Khan, code czi-ai/scldm). Downloaded the 42-page PDF to the scratchpad, extracted the text, and read the contribution list, Sections 4.1 to 4.3 with Tables 1 to 4, the limitations, the compute table and Appendix K.6 to K.7. Wrote [the note](./02-paper-notes/scldm-latent-diffusion.md) and added a README row and an unticked roadmap reading. The PDF was not saved (9.9 MB, license not verified). Method derivations and most appendices were not read; the code was not opened.
- **Learned**: three table claims do not hold up against the paper. "`scLDM.CD4` tuned on about 14.5M CD4+ T cells": the string `scLDM.CD4` is absent, "14.5" is a GPU-hours figure (Tabula Muris, 8 x A100), and CD4 appears only as the CD4 Naive holdout; the related context paper uses scLDM on CD4+ T-cell Perturb-seq, which may be the real source. "ICML / Bioinformatics": the only Bioinformatics in the paper is the scDiffusion reference. "Single-species": the text does not say, and the datasets by name include a mouse atlas. On the perturbational datasets scLDM is competitive, not uniformly best: CellFlow has lower W2 and MMD² on both, and CPA matches its W2 on Replogle. No linear or mean baseline appears in the tables I read.
- **POC decision**: none warranted. It needs the released model and a large data setup, and the roadmap's baseline question is already covered by E4.4 to E4.8.
- **Open questions**: where does the `scLDM.CD4` and 14.5M figure come from (a CZI model card, the Dibaeinia paper, a Bioinformatics version)? What do the cell-eval values in Figure 16 show?
- **Next**: row 15 (PerturbNet, Yu and Welch, Mol Syst Biol 2025), which has no note.

## 2026-12-10: Zo-1, arXiv 2612.04139 v2 (table row 13), version diff, no new POC

- **Did**: audited the full-text [note](./02-paper-notes/zo1-retrieval-not-pretraining.md) against the table. The table's numbers (86 of 92 paired comparisons against State; 0.756 vs 0.597 pooled Pearson Δ on five held-out Tahoe lines) match the PDF text. Found that the note and saved PDF are v1 while the table cites v2, so I downloaded [v2](./papers/zo1-retrieval-not-pretraining-v2.pdf), extracted both texts and diffed them word by word.
- **Learned**: v2 (2026-12-04) differs from v1 in 14 places and none is a number: the abstract drops "against every method with released code or weights", the code link moves from GitHub to Hugging Face, and the date line changes. The table omits a caveat the note already carries: the 0.756 headline uses plate identity as a batch covariate (controls-only arm 0.683), so the comparison with State is partly about who uses metadata better. Everything is still author-reported on a preprint.
- **POC decision**: none new. E4.8 already tested this paper's central claim in my own harness, and the v2 change does not touch its numbers.
- **Open questions**: does the Hugging Face repository (gated) open for review, so the 86/92 tally can be re-run on released per-line predictions?
- **Next**: row 14 (scLDM, Palla et al., ICML/Bioinformatics 2026), which has no note.

## 2026-12-10: STATE, Predicting cellular responses with State (table row 12), abstract-level correction, no POC

- **Did**: checked the Cell record in Europe PMC (Cell 189(19):5914-5931.e20, DOI 10.1016/j.cell.2026.07.052, PMID 42673963, first published 2026-08-31, 32 authors, not open access, no PMCID). The bioRxiv preprint exists (10.1101/2025.06.26.661135) but is not in PMC, and its page returned a Cloudflare challenge, which I did not work around. Updated the citation, author list and status of [the note](./02-paper-notes/state-arc.md) and added a verification note.
- **Learned**: the published abstract says discrimination improved by "more than 30%" on large datasets and mentions 167M observational cells. The note's earlier "~50% on Tahoe-100M, ~2x DE recovery" came from an Arc announcement about the preprint and does not match the published abstract, so it is now flagged as unverified preprint-era numbers. The table's ">100M perturbed cells" and its "concurrent audit found a low-rank attention bottleneck in the decoder" are not in the abstract and I found no source for the second; both are marked unverified. The note stays `skimmed`.
- **POC decision**: none warranted. No methods or results were readable, and the question the note raises (does the DE advantage survive Systema-style residualization?) is already covered by E4.4 to E4.8 harnesses; a STATE run would need weights under a non-commercial license and a large download, which is out of scope.
- **Open questions**: do the full-text numbers (30% vs 50%) differ between preprint and Cell, and why? Where is the low-rank bottleneck audit published?
- **Next**: row 13 (Zo-1, arXiv:2612.04139v2), which has a full-text note and a saved PDF to audit.

## 2026-12-10: LCD-CLIPR, Latent causal diffusions (table row 11), read, no POC

- **Did**: verified the PNAS record through Europe PMC (PNAS 123(41):e2602630123, open access, PMC13663777; six authors; a preprint is arXiv:2601.15341). Downloaded the article XML to the scratchpad, parsed it locally, and read the Results, Discussion and Materials and Methods myself instead of relying on a subagent's partly summarised read. Wrote [the note](./02-paper-notes/lcd-clipr-latent-causal-diffusions.md), a section in [perturbation-and-causality](./01-foundations/perturbation-and-causality.md), insight [I26](./01-foundations/insights-and-open-questions.md), a README row and a ticked roadmap reading. Did not open or run the code repository, and did not read the SI Appendix or the preprint.
- **Learned**: the table's claims hold, with two refinements. "Genome-wide screens" means the K562 genome-wide assay but only 1,000 genes were modeled. "Provably identifies under linear drift" is right, and the simulations also use linear truth, so nonlinear identification has no ground-truth test. The K562 check (top-50 accuracy 0.66 vs base rate 0.138) is a DE-implication test on the same screen, and the authors note large CLIPR effects align with DE. LCD predicts only combinations of perturbations seen individually.
- **POC decision**: none now. H-a (nonlinear drift misattribution) and H-b (CLIPR vs a plain DE ranking on the same pairs) are recorded in the note. Testing them needs the authors' drift learner or a reimplementation, which I have not inspected; the cheaper H-b could be folded into the planned amortized-causal experiment if its design allows.
- **Open questions**: what does the SI show about seeds, run-to-run variation and the proof's conditions? Which top-50 edges are not ribosomal-protein genes?
- **Next**: row 12 (STATE, Adduri et al., Cell 2026), which has an existing skimmed note to audit; the Ruan survey's reference gives Cell 189(19):5914-5931.

## 2026-12-10: TabPFN-CFM, A Causal Foundation Model for Structure and Outcome Prediction (table row 10), read, POC deferred

- **Did**: verified arXiv 2606.26467 (v1 only, 2026-06-25, four authors, CC BY 4.0). The page says it is a workshop paper (ICML 2026 Workshop on Foundation Models for Structured Data), which the table did not mention. Extracted the PDF text locally and re-checked every table number a subagent reported against the PDF before using it. Wrote [the note](./02-paper-notes/tabpfn-cfm-causal-foundation-model.md), saved the [PDF](./papers/tabpfn-cfm-causal-foundation-model.pdf), added a README row and a ticked roadmap reading.
- **Learned**: the abstract's "improved performance over structural and outcome baselines" is not uniform in the tables: AVICI beats it on ancestral AUROC on Amazon Sales (0.872 vs 0.701), Do-PFN edges it on Law School interventional MSE (0.900 vs 0.904), and baselines are better on Amazon observational MSE (0.001 vs 0.013). It reports no seeds or intervals. The prior has at most 35 nodes with one binary treatment, and no code URL is given. Appendices E, G, H and Tables 12 to 17 were not read in detail.
- **POC decision**: deferred, not dropped. H-a (amortized estimator trained on one SCM family, tested with added latent confounding or a new function family) now has two source papers (CInA, TabPFN-CFM) and a third coming (AVICI, row 17). I will pre-register it once, after row 17, using my own small amortized estimator on abstract synthetic SCMs, since neither paper releases a usable model for this.
- **Open questions**: what do Appendices F and H show about OOD limits? Is there a released codebase?
- **Next**: row 11 (LCD-CLIPR, Lorch et al., PNAS 2026), which has no note.

## 2026-12-10: CInA, Towards Causal Foundation Model (table row 9), main-text read, no POC

- **Did**: verified the PMLR record (ICML 2024, 235:59042-59065, six authors; the table's title and venue are right). Extracted the PDF text locally and read the abstract, the duality derivation (Sections 3 to 4), the three experiment groups (Section 5) and the discussion; the appendices and proofs were not read. Wrote [the note](./02-paper-notes/cina-causal-inference-with-attention.md), saved the [PDF](./papers/cina-causal-foundation-model-duality.pdf), added a README row and a ticked roadmap reading. Did not open or run the causica code.
- **Learned**: CInA is amortized ATE estimation under unconfoundedness on tabular data (ER-5000 synthetic graphs; Twins, IHDP, ACIC, LaLonde real data). The table's "zero-shot causal inference across out-of-distribution datasets" holds only within that scope, and the real-data zero-shot test rests on two multi-dataset benchmarks. The abstract's "matches or surpasses" is milder in the results text (loses on LaLonde PSID and Twins for some baselines). No latent-confounding case, so it does not cover the single-cell setting directly.
- **POC decision**: none yet. The gap it exposes (amortized estimator trained on one SCM family, tested with added latent confounding) is recorded as H-a in the note and will be pre-registered once, together with rows 10 (TabPFN-CFM) and 17 (AVICI family), so it is one experiment instead of three.
- **Open questions**: do the appendices (cross-domain generalization, App. H) show a failure under mechanism shift? Seeds and intervals are not visible in the text I read.
- **Next**: row 10 (TabPFN-CFM, arXiv:2606.26467), which has no note; mappfn is a different paper.

## 2026-12-10: Ruan et al., A Survey of AI Virtual Cells (table row 8), partial read, no POC

- **Did**: fetched the Preprints.org PDF (the fetch tool returned raw bytes; I extracted the text locally with `pypdf` from the harness-saved copy). Verified it is the right paper: posted 2026-11-09, v1, Review, not peer-reviewed, CC BY 4.0, DOI 10.20944/preprints202611.0779.v1, five authors (Ruan, He, Yang, Luo, Quan). Wrote [the note](./02-paper-notes/ai-virtual-cells-survey-ruan.md), saved the [PDF](./papers/ai-virtual-cells-survey-ruan.pdf), added a README row and an unticked roadmap reading. Read verbatim the abstract, introduction start, table captions, Sections 6.5 to 7.3, Section 9 and the conclusion; Sections 2 to 6.4 and the table contents were not read in detail.
- **Learned**: two table discrepancies. The PDF's title is "Representation Learning, Perturbation Prediction, and Intervention Design", not the table's wording. The table says it "compares out-of-distribution generalization", but in the sections I read it has no quantitative cross-model comparison; it discusses OOD design and cites other groups' findings, which I did not check against the originals. Its useful addition is the information-matching rule (a completion model needs a comparator that sees the same observed layer), which fits the existing E4.4 to E4.9 evaluation structure. Its reference list also gives State as Cell 189(19):5914-5931 (doi 10.1016/j.cell.2026.07.052), a second-hand pointer to confirm at row 11.
- **POC decision**: none warranted. A survey with no new measurements, and its open question (corpus coverage vs size) is already H-CTX1.
- **Open questions**: do Sections 2 to 6.4 or Table 4 hold claims that matter for later rows (CInA, LCD-CLIPR, scLDM, PerturbNet, Stack, X-Cell)?
- **Next**: start the Causal Foundation Models group with row 9 (CInA, ICML 2024), which has no note.

## 2026-12-10: Dibaeinia et al., Virtual Cells Need Context, Not Just Scale (table row 7), audit with small correction, no POC

- **Did**: audited the full-text [note](./02-paper-notes/virtual-cells-need-context.md) against the table row by extracting text from the saved PDF (`pypdf` in a scratchpad virtualenv). Confirmed the table's figures against the data-filtering appendix: about 18M cells across 10,570 perturbations after keeping perturbations with at least 50% knockdown in at least two donors per timepoint and at least 100 cells; the raw corpus is 22M cells and about 12,000 knockdowns. The note only had the raw numbers, so I added the post-filter ones with their source.
- **Learned**: the table and the paper agree. Its "diminishing returns" claim is the paper's argument (more data from the same contexts refines training contexts, not the mechanism in a new context), supported by its scLDM experiment, which is the authors' own run, not an independent measurement. The two sample sizes (22M raw, 18M filtered) must not be mixed when this dataset enters [datasets](./03-data/datasets.md) at row 20.
- **POC decision**: none warranted. The note already carries H-CTX1 (contexts vs cells at fixed compute), and the CD4 data (about 18M cells) is far beyond the scoped compute and download limits.
- **Open questions**: appendices C and D remain unread in detail (as the note says).
- **Next**: row 8 (Ruan et al., AI Virtual Cells survey, Preprints.org), which has no note.

## 2026-12-10: Evaluating AI Virtual Cells as Causal World Models (table row 6), blocked, no note, no POC

- **Did**: searched the repo for the OpenReview ID `qjIq4JWFVs` and the title; no note exists. It is a different submission from [vcwm-three-gaps](./02-paper-notes/vcwm-three-gaps.md) (`YyI469JbU3`). The OpenReview PDF returned a browser-verification page. I did not try to get past the check or use alternate endpoints on the same host.
- **Learned**: nothing from the paper. The only description I have is the table's one-line summary (evaluation should test held-out intervention outcomes and counterfactuals, not scalar fit), which is unverified, so I wrote no note and made no foundations, roadmap or README edits.
- **POC decision**: none; there is no evidence to base one on. The "held-out intervention outcomes beat scalar fit" point is already measured by E4.6 to E4.8 on their own data.
- **Open questions**: title, authors (anonymous per the table), venue status and the proposed evaluation framework are all unverified.
- **Next**: if the user can paste the title and abstract or the PDF text, or give an arXiv mirror, write a note with the correct read-status. Otherwise continue with row 7 (Dibaeinia et al., Virtual Cells Need Context), which has a full-text note to audit.

## 2026-12-10: Dimitrov et al., Interpretation, extrapolation and perturbation of single cells (table row 5), abstract-level check, no POC

- **Did**: checked the DOI in Europe PMC (PMID 41478891). Authors are Dimitrov, Schrod, Rohbeck and Stegle; online 2026-01-02, print Nature Reviews Genetics 27(5):349-370 (May 2026). Not open access and no PMCID, so the full text stays unread. Updated the citation and status in [the note](./02-paper-notes/interpretation-extrapolation-perturbation-review.md) and added a verification note.
- **Learned**: the table's "Jan 2026" matches the online date. Its claim that extrapolation requires capturing causal gene-gene relationships is not in the abstract, so it is marked unverified rather than copied into the note as a finding. The review's taxonomy (representation learning, causal inference, mechanistic discovery, disentanglement, population tracing) is confirmed at abstract level.
- **POC decision**: none warranted. It is a review with no new benchmark, and the abstract gives nothing testable beyond what E4.7 to E4.9 already cover.
- **Open questions**: what does the review say about when extrapolation to unseen contexts is identifiable? Needs the full text.
- **Next**: row 6 (Evaluating AI Virtual Cells as Causal World Models, OpenReview), which may overlap the existing vcwm-three-gaps note.

## 2026-12-10: Tejada-Lapuerta et al., causal ML for single-cell genomics (table row 4), full-text note, no POC

- **Did**: verified arXiv 2310.14935 (title, six authors, v1 only, 2023-10-23, CC BY 4.0; no journal reference on the arXiv page). The web fetch returned the PDF as binary, so I extracted its text locally with `pypdf` in a throwaway scratchpad virtualenv and read the introduction, Box 1, the cellSCM assumption audit, the generalisation section and the conclusion. Wrote [the note](./02-paper-notes/causal-ml-single-cell-genomics.md), saved the [PDF](./papers/causal-ml-single-cell-genomics.pdf), added a section to [perturbation-and-causality](./01-foundations/perturbation-and-causality.md), insight [I25](./01-foundations/insights-and-open-questions.md), a README index row, and a ticked roadmap reading in Phase 4. Ran no author code (the linked Colab was not opened).
- **Learned**: the paper's value is a checklist of what a causal perturbation model assumes and the point that a failure cannot be attributed to assumptions vs inference without simulations where the assumptions hold. Figures were not viewed (captions only) and the reference list was not checked. **Table discrepancy**: the table credits this review's page as the source for SCCVAE and scConCRL, but the text has no mention of either name (nor of DCD-FG, Bicycle, AVICI, GEARS or CPA). Rows 15 and 17 must be sourced from their own papers, not from this review.
- **POC decision**: none warranted now. H-a (imperfect vs perfect interventions on abstract synthetic SCMs) is recorded in the note as untested; it overlaps the setup of E4.9 and no pending research decision depends on it. The stronger candidate remains the amortized-graph-inference test under latent confounding (rows 10 and 17).
- **Open questions**: does a published version exist (the arXiv page lists none)? Which citations in the reference list correspond to SCCVAE and scConCRL?
- **Next**: row 5 (Dimitrov et al., Nature Reviews Genetics 2026), which has an existing note to audit.

## 2026-12-10: Xing and Song, A world model of the virtual cell (table row 3), abstract-level upgrade, no POC

- **Did**: looked up the table's PubMed ID 42753692 in Europe PMC. It matches the title and authors. Corrected the citation in [the note](./02-paper-notes/cell-world-models-perspectives.md) to Cell 189(19):5831-5844 (2026), doi 10.1016/j.cell.2026.08.042; the record shows no PMCID and no open access, so full text stays unread. Added the abstract's core claim (a VCWM models a persistent cellular state under interventions, unlike endpoint-specific predictors; it outlines architecture, data, training and evaluation principles) with its abstract-only tag.
- **Learned**: the table's description is consistent with the abstract. The paper stays `skimmed`; the architecture and evaluation details are unverified, so [I-level](./01-foundations/insights-and-open-questions.md) claims resting on it stay Low and the roadmap reading is not ticked.
- **POC decision**: none warranted. It is an agenda paper with no empirical claim; the testable version (multi-step vs one-step error) is already H-a under E6.4.
- **Open questions**: what evaluation principles does it propose, and do they include held-out interventions?
- **Next**: row 4 (Tejada-Lapuerta et al., causal ML for single-cell genomics), which has no note yet.

## 2026-12-10: Rood, Hupalowska, Regev Perturbation Cell and Tissue Atlas (table row 2), blocked on full text, no POC

- **Did**: audited the existing [note](./02-paper-notes/perturbation-cell-tissue-atlas.md) (status skimmed, built from secondary summaries; verbatim abstract never read). Tried the primary sources: PubMed search returned a browser-verification page, the Cell full-text page returned 403, and the DOI resolver redirected to a publisher stub with no content. No PMCID was found, so PMC was not reached.
- **Learned**: nothing new. The table's description (conceptual vision for a Perturbation Cell and Tissue Atlas, not a trained model) matches the note, but it is itself a summary, so it cannot upgrade the note's evidence level.
- **POC decision**: none warranted. It is a vision paper with no empirical claim to test.
- **Open questions**: the paper's concrete proposals (atlas scales, readouts, validation plan) remain unverified from the primary text.
- **Next**: if the user can supply the PDF or a PMC link, upgrade the note to full text and then tick the roadmap reading; until then it stays `skimmed`, and [I-level](./01-foundations/insights-and-open-questions.md) claims that rely on it stay Low. Continue with row 3 (Xing and Song, world model of the virtual cell).

## 2026-12-10: Bunne et al. AIVC perspective (table row 1), audit only, no POC

- **Did**: started the causal-FM / virtual-cell table loop (41 rows, one commit per row). Row 1 already has a full-text [note](./02-paper-notes/ai-virtual-cell-priorities.md) (status read, [PDF](./papers/how-to-build-the-virtual-cell-with-ai.pdf), arXiv 2409.11654). Checked the table's claims against it: AIVC as a multi-scale simulator, a conceptual agenda with no implemented model, and open needs in evaluation. All match the note; the table adds only a ResearchGate link, which is a mirror, not a new version.
- **Learned**: nothing new; no note, foundations or roadmap edit needed. The table's row is a summary of evidence already recorded.
- **POC decision**: none warranted. A perspective has no empirical claim to test, and the evaluation gap it names is already covered by E4.7 to E4.9.
- **Open questions**: none new.
- **Next**: row 2 (Rood, Hupalowska, Regev, Perturbation Cell and Tissue Atlas), which has an existing note to audit.

## 2026-12-09: NanoFold (arXiv 2612.09436), notes only, no POC

- **Did**: verified the source (v1, 2026-12-06, CC BY 4.0) and read the arXiv HTML verbatim through Appendix A.1.2; Table 5 onward, Appendices A.2–A.6, Tables 7 and 9 were model-summarised only, and the saved PDF could not be text-extracted (no PDF tool installed). Wrote [the note](./02-paper-notes/nanofold.md), saved the [PDF](./papers/nanofold-reproducible-protein-structure-benchmarks.pdf), added insight [I24](./01-foundations/insights-and-open-questions.md), a README index row, a [datasets](./03-data/datasets.md) entry, a checklist bullet in [evaluation metrics](./01-foundations/evaluation-metrics-for-biology-models.md), and a design addition to E-eval-DNA in the [roadmap](./00-plan/roadmap.md). Inspected only the code README and the dataset card; ran no author code and downloaded no data.
- **Learned**: the paper's value for this repo is benchmark design (similarity-component splits, sealed set, budget-normalised AUC), not protein results. Its ablations are single-seed on public validation, and some gaps (0.455 vs 0.457) are too small to call. The abstract's 94M/368M parameter counts are unreconciled with the summary-only Table 7.
- **POC decision**: none warranted. Reproducing training needs about 262 H100-hours and would not change a virtual-cell decision. A cheap random-vs-grouped leakage test on protein chains would re-confirm a known effect already measured by the authors (Table 5) and overlaps the planned E-eval-DNA random-vs-grouped arm and the logged random-halves lesson. The new ideas (learning-curve AUC, component-grouped arm, seed-std rule) were folded into E-eval-DNA instead.
- **Open questions**: do the hidden-set and public-validation rankings agree? Do 94M/368M match Table 7? Does a component-grouped split change DNA-benchmark rankings beyond chromosome grouping?
- **Next**: extract the PDF text (`brew install poppler`) to verify Tables 5/7/9 and Appendix A.6, then mark the roadmap reading complete; run E-eval-DNA with the added arms.

## 2026-12-09: CELLens intake and E4.9 graph-edit selection

- **Did**: read the [CELLens preprint](./02-paper-notes/cellens.md), added [I23](./01-foundations/insights-and-open-questions.md#i23-model-counterfactuals-propose-graph-edits-independent-outcomes-test-them), and pre-registered and ran [E4.9](./04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md) on 160 abstract linear Gaussian DAGs after an eight-graph smoke run.
- **Learned**: CELLens shows how edits change a simulator, not whether the change matches an independently measured intervention. In E4.9, intervention-based ranking beat no edits but lost to observational ranking on unseen target effects (0.1240 vs. 0.0941 RMSE); predictive and structural outcomes diverged.
- **Open questions**: Does greater validation target coverage or more samples per target change the ordering? Can allowing zero edits improve either selector?
- **Next**: Keep observational selection as a baseline and independent intervention targets for final evaluation. Do not treat this abstract POC as CELLens or rice validation.

## 2026-12-06: E4.8 Zo-1-style retrieval transport on four lines

- **Did**: pre-registered and ran [E4.8](./04-experiments/perturbation-and-causality/E4.8-zo1-retrieval-transport/README.md): leave-one-line-out transport over K562, RPE1, HepG2, Jurkat (1,743 shared knockdowns, 2,000 genes; HepG2/Jurkat streamed from GEO, ~400k cells), donor average vs closed-form diagonal + rank-128 operator vs shuffled controls, and prediction norm as a reliability score.
- **Learned**: H1-H3 supported. Donor average centered Pearson 0.37-0.47, operator 0.50-0.69, shuffled ≈ 0-0.10; norm ranks accuracy at Spearman ~0.6 but is largely an effect-size proxy. Raw Pearson Δ would have hidden this. Transport task only, no model comparison.
- **Open questions**: does a STRING kernel beat E4.4's response-embedding prior for unseen perturbations? Does Eq. 11 control rescaling hold in log1p-delta space for zero-shot lines?
- **Next**: STRING unseen-perturbation arm; effect-size-matched reliability check.

## 2026-12-06: Zo-1 paper (retrieval, not pretraining)

- **Did**: read [Zo-1](./02-paper-notes/zo1-retrieval-not-pretraining.md) (arXiv 2612.04139, PDF in `papers/`) and added insight I22 to [insights-and-open-questions](./01-foundations/insights-and-open-questions.md). Weights are gated, so no code was read.
- **Learned**: a closed-form kernel-retrieval + rescaling operator is claimed to beat State on transport and zero-shot lines; with no evidence the model reduces to a control-expression rescaling of the average response; prediction norm may serve as a reliability score. All author-reported.
- **Open questions**: does control-rescaling (Eq. 11) explain line-specific gains on Replogle data? Does prediction norm rank accuracy outside the authors' setup?
- **Next**: design and run a PoC re-implementation on public data.

## 2026-12-04: Pentanucleotide repeat architecture

- **Did**: wrote [pentanucleotide-repeat-architecture.md](./02-paper-notes/pentanucleotide-repeat-architecture.md) and added section 9 to the [human-genetics primer](./01-foundations/human-genetics-and-variant-effects.md). That finishes the six new AJHG papers. I read the summary, results through Figure 3's start, and the full discussion; figures and supplement were not seen.
- **Learned**: all 11 disease PNTR loci are extreme outliers in population length variability and allele size, and 9 of 11 are among the 1.4% of loci with motif diversity. Catalog features alone do not separate them. Sequence-resolved calls show 37.5% to 132.8% more allele states than length.
- **Open questions**: does repeat-variability rank new loci prospectively, and does motif-resolved input beat counts for host-gene expression?
- **Next**: fetch the original SOX3 article (the PDF was a correction), then decide whether any of the six warrant a cross-paper insight (I22) in [insights-and-open-questions.md](./01-foundations/insights-and-open-questions.md).


## 2026-12-04: ABI2 p.Tyr491Cys hotspot

- **Did**: wrote [abi2-tyr491cys-denovo.md](./02-paper-notes/abi2-tyr491cys-denovo.md) and added section 8 to the [human-genetics primer](./01-foundations/human-genetics-and-variant-effects.md).
- **Learned**: a recurrent SH3-domain missense (7 of 9 people) had a consistent MRI phenotype while two outside-SH3 variants did not. Mechanism is untested, and transcript numbering differs by isoform (Tyr491 vs. Tyr462).
- **Open questions**: does AlphaMissense rank the hotspot above other SH3 missense variants?
- **Next**: paper 6 (pentanucleotide repeats).


## 2026-12-04: SOX3 position effect (correction notice only)

- **Did**: wrote [sox3-position-effect.md](./02-paper-notes/sox3-position-effect.md) and added section 7 to the [human-genetics primer](./01-foundations/human-genetics-and-variant-effects.md). The PDF is a 7-page correction (corrected and original Figures 4, S10, S11), not the original article; figures were read by eye from extracted images.
- **Learned**: in the edited iPSCs, deleting more of the insertion raised *SOX3* graded up to ~6× while neighbouring genes barely moved, and inversions lowered it. The mechanism and CTCF direction need the original article.
- **Open questions**: can a sequence-plus-chromatin model order these edits better than a distance baseline?
- **Next**: get the original article (AJHG 113, 1736–1753), then paper 5 (ABI2).


## 2026-12-04: Collagen IV paralogs in UK Biobank

- **Did**: wrote [population-scale-pathogenic-variants.md](./02-paper-notes/population-scale-pathogenic-variants.md) and added section 6 to the [human-genetics primer](./01-foundations/human-genetics-and-variant-effects.md).
- **Learned**: truncating and NC1 variants are strongly pathogenic in *COL4A4* but weak in *COL4A3* (proteinuria case rates 52.7% vs. 17.1% for truncating), while glycine substitutions are alike. Variant class alone does not transfer across paralogs.
- **Open questions**: do Perturb-seq paralog pairs in one complex show distinct responses that shared gene embeddings blur?
- **Next**: paper 4 (SOX3 position effect).


## 2026-12-04: TP53 deep-mutagenesis scores vs. Li-Fraumeni outcomes

- **Did**: wrote [deep-crispr-mutagenesis-liver-cancer-risk.md](./02-paper-notes/deep-crispr-mutagenesis-liver-cancer-risk.md) and added section 5 to the [human-genetics primer](./01-foundations/human-genetics-and-variant-effects.md). The slug says "liver" from the truncated file name; the paper is about Li-Fraumeni syndrome.
- **Learned**: a cell-line saturation-mutagenesis score stratified patient cancer-free survival (HR 0.41), but the cut-point was tuned on the same cohort and no computational predictor was compared.
- **Open questions**: does the score beat AlphaMissense on the same carriers, and does it transfer across cell types?
- **Next**: paper 3 (population-scale pathogenic variants).


## 2026-12-04: SRSF3 de novo variants paper and a human-genetics primer

- **Did**: wrote [splicing-factor-denovo-variants.md](./02-paper-notes/splicing-factor-denovo-variants.md) and started [human-genetics-and-variant-effects.md](./01-foundations/human-genetics-and-variant-effects.md). Six new human-genetics PDFs arrived; this is the first. PDF text was extracted with pypdf because `pdftoppm` is not installed.
- **Learned**: variants are not knockouts. Five SRSF3 variants gave five different molecular defects, and an NMD-targeted allele was fully compensated in fibroblasts.
- **Open questions**: do perturbation models trained on knockdowns capture cell-type-specific compensation?
- **Next**: read the remaining five papers and extend the primer.


## 2026-12-02: E5.5 VirTues-M2 marker-panel robustness

- **Did**: ran [E5.5](./04-experiments/spatial-and-tissue/E5.5-vm2-marker-panel-robustness/README.md) on the 3 example crops shipped with the repo (disk had ~3 GB free, so no spora cohort): frozen VirTues-M2 tokens vs mean-intensity ridge for held-out-marker completion under 75/50/25% panels. Cleared the uv cache (3 GB, regenerable) to make room.
- **Learned**: robustness holds in the 2 CyCIF crops (D at f=0.25 = +0.18 and +0.24, CIs above 0) but not in the 13-marker CODEX crop; the baseline is slightly better on the full panel. Only 13 of crop 3's 56 markers have shipped ESM-2 embeddings.
- **Open questions**: does it hold across many tissues with patient-level splits, and against a matched-capacity baseline?
- **Next**: repeat on a spora cohort once there is disk space.

## 2026-12-02: Foundations for spatial proteomics and multimodal tissue models

- **Did**: wrote [spatial-proteomics-and-multimodal-tissue-models.md](./01-foundations/spatial-proteomics-and-multimodal-tissue-models.md) (platforms, crops/registration, DINO/iBOT/KDE, ESM-2 marker tokens, fusion, frozen-encoder metrics, virtual staining), each concept with its why. Kept it separate from [multimodal-and-spatial.md](./01-foundations/multimodal-and-spatial.md), which is the roadmap-level survey.
- **Learned**: panel-robustness claims need a mean-intensity baseline; small survival validation cohorts need CIs, not point C-indices.
- **Open questions**: does ESM-2 identity beat a learned marker-ID embedding for rare markers?
- **Next**: design the panel-robustness experiment.

## 2026-12-02: VirTues-M2 paper and code notes

- **Did**: wrote [virtues-m2.md](./02-paper-notes/virtues-m2.md) from the arXiv paper (Methods, Tab. S31, results text) and the repo (model, multiplex tokenizer). Did not store the 47 MB PDF; linked arXiv instead. Added the paper to Phase 5 of the roadmap and spora to [datasets](./03-data/datasets.md).
- **Learned**: multiplex tokens are made channel-count independent by marker attention at each spatial position (ESM-2 identity added per channel); the repo pins CUDA/xformers, so a Mac run needs a workaround.
- **Open questions**: is there a controlled panel-removal curve vs a mean-intensity baseline? Does the open spora release match the 37 pretraining cohorts?
- **Next**: foundations note, then a panel-robustness experiment.

## 2026-12-02: Causality across biological scales (foundation note)

- **Did**: wrote [causality-across-biological-scales.md](./01-foundations/causality-across-biological-scales.md) from two Chris Hayduk posts (opinion, no data; Noble attribution secondhand). Proposed E0.6, E2.7, E4.8, E5.5, E6.8 (not yet in the roadmap, not run).
- **Learned**: the cardiac channel-voltage loop is a clean example of up/down causation; existing causal notes assume modularity, which strong cross-level feedback would break.
- **Open questions**: read Noble's primary papers; read the OpenAI protein-design preprint; check dataset availability for E4.8, E5.5, E6.8.
- **Next**: run E0.6 (reanalysis only), then decide whether to add the experiments to the roadmap.

## 2026-12-01: CellGemma notes and three new experiments

- **Did**: read the [CellGemma](./02-paper-notes/cellgemma.md) blog, model card and report (main text, prompt/training/ablation methods; supplement tables skimmed); added foundation blocks ([single-cell](./01-foundations/single-cell-ml-foundations.md), [perturbation](./01-foundations/perturbation-and-causality.md), [metrics](./01-foundations/evaluation-metrics-for-biology-models.md)), dataset rows, roadmap readings/concepts, and experiments [E2.6](./04-experiments/foundation-models/E2.6-gene-tokens-and-rank-truncation/README.md), [E4.7](./04-experiments/perturbation-and-causality/E4.7-mean-shift-split-ladder/README.md), [E6.7](./04-experiments/closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/README.md) (all planned, not run).
- **Learned**: the win over mean-shift comes from conditioning on the mean and generating the residual (an MLP with the same priors gets 0.352 vs 0.426 Pearson-delta); perturbation breadth beats depth when scaling; the wet-lab hit rate (3 of 5) has no random-compound control; the reported gaps carry no CIs.
- **Open questions**: does a ridge model with the same priors close the gap; Gemma 4 tokenizer fragmentation of gene symbols; per-dataset cell counts and the supplement's per-setting tables are unread.
- **Next**: run E4.7 and E6.7 on a Tahoe-100M subset (untested domain, large real data).

## 2026-12-01: E2.6 gene tokens and rank truncation (run)

- **Did**: ran [E2.6](./04-experiments/foundation-models/E2.6-gene-tokens-and-rank-truncation/README.md) on 80,850 Census lung cells (15 coarse classes, donor-level split).
- **Learned**: top-300 rank sentences match HVG+PCA (0.880), top-1000 slightly exceed it (0.890), top-100 lose 0.066; set membership carries most of it (set only 0.874); the Gemma 4 tokenizer splits 99.2% of gene symbols (mean 3.9 tokens).
- **Open questions**: does an LLM extract this signal; does sentence length leak depth; a held-out-dataset split.
- **Next**: E4.7 on Tahoe-100M.

## 2026-12-01: E4.7 mean-shift ladder on Tahoe-100M (run)

- **Did**: streamed 424 of 3,388 Tahoe shards (5 uM + DMSO), built 16,591 drug x line pseudobulk rows, ran [E4.7](./04-experiments/perturbation-and-causality/E4.7-mean-shift-split-ladder/README.md) (4 rungs x 3 splits, ridge on residual vs mean-shift prior).
- **Learned**: H rejected. Prior Pearson-delta 0.832 / 0.435 / 0.406 / 0.832 (pair / drug / MoA / cell line); ridge adds +0.015 / -0.015 / 0.000 / +0.005. Difficulty is whether the drug is seen. My H also misstated the paper: its Tahoe gaps are not monotone.
- **Open questions**: do an MLP or CellGemma beat ridge-on-residual on DEG metrics; a replicate noise ceiling.
- **Next**: E6.7 reuses these rows.

## 2026-12-01: E6.7 virtual-screen hit enrichment (run)

- **Did**: ran [E6.7](./04-experiments/closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/README.md) on the E4.7 Tahoe rows: top-20 screens per cell line for an MHC-I program, drug split and MoA split, with random, ridge, Tanimoto-neighbour and oracle arms.
- **Learned**: H rejected. Ridge enrichment 0.95x / 0.86x (random 1x); Tanimoto 1.33x / 1.52x; oracle 3.2x / 3.0x. A model with +0.015 Pearson over mean-shift has no screening value; Pearson does not forecast hit enrichment.
- **Open questions**: does an MLP, GEARS-style model or CellGemma beat the Tanimoto baseline; DEG-based hit definition; the missing TAP/PSMB genes.
- **Next**: add a non-linear predictor to E4.7/E6.7 on the same rows; run zero-shot CellGemma on the held-out drugs if a GPU is available.

## 2026-12-01: Genomic language model benchmarking notes

- **Did**: read the [Living Models post](./02-paper-notes/genomic-language-benchmarking-livingmodels.md) and its linked resources (causal-variant page, DNALLM-Mark, PlantCAD2, Xi & Beer 2018, Sasse 2023); added a genomic-LM metrics table to [evaluation metrics](./01-foundations/evaluation-metrics-for-biology-models.md) and a proposed experiment to the roadmap.
- **Learned**: the same eval failures recur: leaky splits (F1 0.84 to 0.13), trivial baselines that beat models (no-DNA kNN 0.716; majority stop codon 0.466), and genome-wide metrics hiding per-gene failure (mean r 0.01). The post is vendor-authored.
- **Open questions**: Sbal and the 22 tasks (technical report full text unread); PlantCAD2 leaderboard and four paywalled sources unread; are DNALLM-Mark splits chromosome-grouped?
- **Next**: run the trivial-baseline vs gLM experiment on real DNA tasks (untested domain); read the Botanic-1 report full text.

## 2026-11-30: E3.4 ATAC to RNA within a cell type

- **Did**: [E3.4](./04-experiments/multiomics-chromatin/E3.4-atac-to-rna-within-type/README.md) on BMMC Multiome, leave-one-site-out, within-type residual scoring.
- **Learned**: ATAC adds a real but small amount (r = 0.034) beyond cell type; total correlation 0.226 vs 0.219.
- **Open questions**: noise ceiling; do peak-level or sequence models do better?
- **Next**: first wave of new experiments (E4.6, E2.5, E5.4, E6.5, E3.4) is complete; pick the next wave from the unreferenced notes (scimilarity, nichecompass, tahoe-100m).

## 2026-11-30: E6.5 active perturbation selection

- **Did**: [E6.5](./04-experiments/closed-loop-and-translation/E6.5-active-perturbation-selection/README.md), ITERPERT-style selection with a cross-line prior on K562/RPE1.
- **Learned**: 200 labels instead of 550 for the same accuracy; the shuffled-prior control removes it; k-center does as well as variance.
- **Open questions**: does coverage still help on a function-held-out test set?
- **Next**: E3.4 ATAC-to-RNA prediction (EpiAgent/ChromBERT-style) on OpenProblems multiome.

## 2026-11-30: E5.4 masked-spot GCN vs smoothing

- **Did**: [E5.4](./04-experiments/spatial-and-tissue/E5.4-masked-spot-gcn-vs-smoothing/README.md) on a 10x Visium mouse brain section.
- **Learned**: the SAGE-FM-style GCN is a smoother: equal to neighbour mean, 0.03 below tuned kernel smoothing, 0 with a shuffled graph; block holdouts are much harder.
- **Open questions**: does a larger pretrained spatial FM beat smoothing across sections?
- **Next**: E6.5 active learning for perturbation selection (ITERPERT-style).

## 2026-11-30: E2.5 zero-shot batch leakage

- **Did**: [E2.5](./04-experiments/measurement-and-batch-effects/E2.5-zero-shot-batch-leakage/README.md), frozen Geneformer vs PCA on kNN purity and within-type assay leakage.
- **Learned**: no batch robustness from rank encoding (0.773 vs 0.800 leakage per purity); more depth sensitivity.
- **Open questions**: does a batch-corrected PCA reference or a bigger scFM change this?
- **Next**: E5.4 spatial niche baseline.

## 2026-11-30: Literature expansion and E4.6 (delta gap on Norman)

- **Did**: added 9 paper notes (benchmarks, spatial FMs, ITERPERT) and ran E4.6 on Norman 2019 doubles ([E4.6](./04-experiments/perturbation-and-causality/E4.6-delta-gap-norman/README.md)).
- **Learned**: global Pearson is uninformative (control 0.99); additive is near the ceiling on top-DE delta (0.975) and simple learned combiners do not beat it.
- **Open questions**: does GEARS or CPA recover synergistic pairs? Does the finding hold with single-cell-level metrics?
- **Next**: E2.5 zero-shot scFM embeddings vs PCA.

## 2026-11-27: Virtual Cell Challenge 2026 top-3 report

- **Did**: read Arc's wrap-up and data-design posts and the X-Cell project pages; wrote [virtual-cell-challenge-2026.md](./01-foundations/virtual-cell-challenge-2026.md) (architecture, data learnings, biology for the three winners), added insights I16-I18, and updated the foundations index, README and the Phase 4 reading.
- **Learned**: all three winners are modular pipelines (transfer pseudobulk effects, adapt with the target's controls, generate cells); the winner is a meta-analysis plus SVD and ridge with no deep generative model, and public data alone gave second place. Models recover the cross-line average (cosine 0.77-0.89 vs 0.55 measured) and over-call DE genes. None of the three has public code or a paper, so everything is self-reported.
- **Open questions**: how much of the win is data vs method (no ablations)? Does a context-aware model close the cross-line cosine gap? Is the 300-target test set a subset of the 10k+ screen?
- **Next**: re-read the X-Cell preprint and the 2026 metrics preprint; run the proposed E4.4 extensions (transfer baseline, cosine gap) on public screens.

## 2026-11-26: E6.3 active-learning loop on the K562 essential screen (loop-mini)

- **Did**: downloaded the Replogle K562 essential screen (1.55 GB; Zenodo throttles each connection, so I fetched it in 8 parallel ranges) and built a 1,661-knockdown pool with two pre-defined program scores and features from untreated cells (co-expression, ESM2 protein embedding). Built [`loop_mini`](./04-experiments/closed-loop-and-translation/E6.3-active-learning-loop/CODE.md) (bootstrap ensemble, 7 acquisition arms, calibration) and ran [E6.3](./04-experiments/closed-loop-and-translation/E6.3-active-learning-loop/): 2 programs, 30 seeds, 15 rounds of 48.
- **Learned**: H supported. UCB finds half of the erythroid hits after 523 experiments vs 696 for random (25% fewer), and replicates on the proliferation program; the shuffled-feature control sits at random. UCB does not beat greedy, and the ensemble's uncertainty is badly overconfident (errors 3.5× its spread), so the gain is exploitation of the mean. Hits are functional families: replication genes for erythroid induction (29 of 45), translation and integrator for proliferation suppression.
- **Open questions**: does a calibrated (conformal) uncertainty make UCB beat greedy? Does the saving hold with noisy rounds and a genome-wide pool?
- **Next**: this completes the 7 planned experiments (E0.1 to E6.3).

## 2026-11-26: E5.3 cross-tissue niche transfer (novae-mini), on mouse brain MERFISH

- **Did**: tried to get human multi-tissue Xenium data and could not (no valid 10x paths found; the Vizgen bucket returned access-denied and I did not go around it; CELLxGENE has only mouse brain MERFISH). Switched to the whole-mouse-brain MERFISH atlas: tissue = major brain region (10), niche = CCF region, 1.9M cells in 66 coronal sections plus a sagittal set from another animal. Built [`novae_mini`](./04-experiments/spatial-and-tissue/E5.3-cross-tissue-niches/CODE.md): a GraphSAGE niche encoder with a SwAV-style objective, leave-one-tissue-out, a transfer matrix and an unseen-animal test.
- **Learned**: H rejected: the multi-tissue model beats a one-section model in 1/10 tissues. It beats expression alone and controls everywhere and transfers to another animal and plane, but never beats hand-crafted neighbour smoothing (0.274 vs 0.331 NMI). The transfer matrix is flat by training tissue and varies 5× by test tissue (cerebellum is hard). The gene basis and the objective are not the cause; why one section beats the whole tissue is open.
- **Open questions**: does a gene-embedding input or a deeper encoder beat smoothing? Does the result hold on human tumour tissue?
- **Next**: E6.3 active-learning discovery loop.

## 2026-11-26: E4.3 distributional drug response (flowpert-mini) + E0.3 simulation

- **Did**: built [`flowpert_mini`](./04-experiments/perturbation-and-causality/E4.3-distributional-drug-response/CODE.md): a two-pass stream of the 3 GB sci-Plex 3 matrix, a shared condition encoder, mean-shift predictors, a CPA-lite VAE with an adversary and conditional flow matching (OT or random coupling). Ran [E4.3](./04-experiments/perturbation-and-causality/E4.3-distributional-drug-response/) on 443,705 cells and 2,259 conditions: unseen-dose and unseen-drug splits, 3 seeds each. Ran the E0.3 energy-distance simulation.
- **Learned**: H rejected. Flow does not beat a mean-shift MLP on E-distance (worse for unseen doses, narrowly better for unseen drugs, no gain on heterogeneous conditions). Only 10.6% of active conditions are heterogeneous beyond a mean shift, mostly HDAC and Aurora kinase inhibitors at high dose. The remaining error is mean-shift error for unseen drugs. Energy distance sees bimodality only in low dimension. A responder fraction cannot tell bimodal from shifted.
- **Open questions**: do chemistry-based drug embeddings fix the unseen-drug mean? Does a gene-space flow with a count decoder see more heterogeneity?
- **Next**: E5.3 cross-tissue niches.

## 2026-11-26: E3.2 RNA↔ATAC alignment (scclip-mini)

- **Did**: built [`scclip_mini`](./04-experiments/multiomics-chromatin/E3.2-rna-atac-alignment/CODE.md): TF-IDF/LSI and PCA features, a contrastive dual encoder, gene-activity matching and (fused) Gromov–Wasserstein. Ran [E3.2](./04-experiments/multiomics-chromatin/E3.2-rna-atac-alignment/) on the NeurIPS 2021 BMMC multiome (69k cells): leave one site out, unseen-donor pools of 2,000 cells, 4 sites × 3 seeds.
- **Learned**: H supported in 4/4 sites. FOSCTTM 0.036 (contrastive) vs 0.118 (gene activity); controls at 0.50; GW fails. The matcher resolves state within a cell type but exact top-1 is only 6.6%. Easiest for progenitors and activated T, hardest for CD16+ monocytes and naive B. Plain RNA-kNN imputes ATAC better than the contrastive embedding (R² 0.587 vs 0.554). Caught a top-k tie bug that gave hard GW plans a free perfect top-10, and donors overlapping across sites.
- **Open questions**: do stronger baselines (GLUE, MultiVI) close the gap? Does imputed ATAC help perturbation prediction (E4.1)?
- **Next**: E4.3 distributional drug response.

## 2026-11-26: E2.4 cross-species transfer (uce-mini)

- **Did**: built [`uce_mini`](./04-experiments/foundation-models/E2.4-cross-species-transfer/CODE.md): ESM2-8M protein tokens for 16k mouse and 20k human genes, a mini UCE set transformer, and a mouse-train / human-test protocol with 9 arms. Ran [E2.4](./04-experiments/foundation-models/E2.4-cross-species-transfer/) on 75k mouse + 75k human cells (35 shared labels, 10 tissues, 3 seeds, 40 min on the Apple GPU).
- **Learned**: H rejected. Human macro-F1: ortholog PCA 0.277, mini UCE 0.097, untrained 0.060, random tokens 0.02, chance 0.003. Protein tokens do add signal and transfer cell identity with no ortholog genes (0.056 vs 0.006). Parenchymal cells transfer, immune cells do not. Within-species F1 (0.85) overstates cross-species skill 3×.
- **Open questions**: does ESM2-650M close the gap? How much of the immune failure is label granularity?
- **Next**: E3.2 RNA↔ATAC alignment.

## 2026-11-26: E1.3 donor re-identification audit (privacy-mini)

- **Did**: built [`privacy_mini`](./04-experiments/measurement-and-batch-effects/E1.3-donor-reidentification/CODE.md) and ran [E1.3](./04-experiments/measurement-and-batch-effects/E1.3-donor-reidentification/) on OneK1K (981 donors, 117,720 cells, from Census). Aggregate metrics only.
- **Learned**: donors are linkable far above chance (0.50 vs 0.002). Removing the pre-registered sensitive genes cuts that by only 6%. Removing 1000 donor-specific genes cuts it 27% and costs 0.13 macro-F1. Part of the signal is technical.
- **Open questions**: how much remains when the two halves come from different samples?
- **Next**: E2.4 cross-species transfer.

## 2026-11-26: E0.1 count likelihoods (scvi-mini)

- **Did**: built [`scvi_mini`](./04-experiments/measurement-and-batch-effects/E0.1-count-likelihoods/CODE.md): a VAE with Poisson, NB, ZINB and discretised-Gaussian decoders, scored in count space. Ran [E0.1](./04-experiments/measurement-and-batch-effects/E0.1-count-likelihoods/) on 10x PBMC v3 (11k cells) and v2 (8.4k cells): 3 seeds, 6 models.
- **Learned**: NB wins in 6/6 runs (by +0.010 on v3 and +0.003 on v2 over Poisson). ZINB adds less than 0.13% of the LL, and its gain changes sign between chemistries. As a count PMF, the Gaussian on log data is the worst model. Overdispersion is mostly cell state: θ is 0.09 marginally and ≈ 1 given the latent. Caught θ stuck at its init in the first run and fixed it with a 10× learning rate on dispersion.
- **Open questions**: does θ differ between cell types? Does zero-inflation matter for non-UMI (Smart-seq2) data?
- **Next**: E1.3 donor re-identification.

## 2026-11-26: Second experiment wave planned (one untested domain per phase)

- **Did**: reviewed all 9 experiments against the roadmap. Pre-registered 7 new experiments, one per phase, each in a domain not tested before and on real data 10–100× larger: [E0.1](./04-experiments/measurement-and-batch-effects/E0.1-count-likelihoods/), [E1.3](./04-experiments/measurement-and-batch-effects/E1.3-donor-reidentification/), [E2.4](./04-experiments/foundation-models/E2.4-cross-species-transfer/), [E3.2](./04-experiments/multiomics-chromatin/E3.2-rna-atac-alignment/), [E4.3](./04-experiments/perturbation-and-causality/E4.3-distributional-drug-response/), [E5.3](./04-experiments/spatial-and-tissue/E5.3-cross-tissue-niches/), [E6.3](./04-experiments/closed-loop-and-translation/E6.3-active-learning-loop/). Started the [learnings ledger](./04-experiments/LEARNINGS.md).
- **Learned**: no experiment so far has used more than ~30k real cells. Phases 5 and 6 have only synthetic results.
- **Open questions**: what compute (GPU) is available for sci-Plex3 (E4.3) and Replogle (E6.3)?
- **Next**: build E0.1 (`scvi_mini`), then run the rest in phase order.

## 2026-11-25: OmiCLIP paper + omiclip-mini PoC (E6.2)

- **Did**: wrote the [OmiCLIP / Loki note](./02-paper-notes/omiclip-loki.md) (chosen by the Phase 6 citation ranking and preferred over UNI). Built [`omiclip-mini/`](./04-experiments/closed-loop-and-translation/E6.2-histology-to-expression/): synthetic H&E tiles and spot counts from shared cells, a CNN + gene-sentence CLIP, and kNN PredEx. Ran [E6.2](./04-experiments/closed-loop-and-translation/E6.2-histology-to-expression/README.md) with patient-grouped CV over 3 worlds.
- **Learned**: partially supported. The immune ranking survives (ρ 0.70–0.81) while median gene r is about 0.47. The IFN program fails (1/3 worlds) because its patient gain is invisible in H&E. kNN retrieval ranks worse than a linear probe or hand-crafted ridge. A constant baseline is anti-correlated under grouped CV.
- **Open questions**: how much of real PD-L1/IFN variance is morphology-visible? Does stain augmentation matter on real slides?
- **Next**: a HEST-1k multi-patient subset with a pathology-FM linear probe and a segmentation-based composition ceiling.

## 2026-11-25: E4.5 scGen latent arithmetic on an unseen cell type

- **Did**: read scGen ([note](./02-paper-notes/scgen.md)). Built [`scgen-mini/`](./04-experiments/perturbation-and-causality/E4.5-scgen-unseen-cell-type/) (VAE + baselines + Systema-style residuals, 5 tests) and ran [E4.5](./04-experiments/perturbation-and-causality/E4.5-scgen-unseen-cell-type/README.md) on Kang 2018 PBMC IFN-β (GEO), holding out CD4 T, B and CD14 Mono, 3 seeds.
- **Learned**: H1–H3 supported. The VAE beats the gene-space shift (R² top-100: 0.96/0.97/0.64 vs 0.87/0.92/0.33) and keeps a residual correlation of ~0.8 after removing the shared response; negative controls sit at no-change level. The shared ISG program explains 70–84% of each type's Δ, but amplitude differs 2.4× (monocytes respond hardest), so a plain subtract-the-generic residual also rewards amplitude: project it out instead. The VAE decoder smooths cells and loses on energy distance for lymphocytes.
- **Open questions**: is the monocyte skill just borrowed from FCGR3A Mono/DCs in training? Would it survive holding out a whole lineage or a donor?
- **Next**: lineage-level and donor-level holdouts; reuse the harness for E4.1's unseen-context arm.

## 2026-11-25: E3.1 ATAC regulatory info + get-mini (GET PoC)

- **Did**: read GET ([note](./02-paper-notes/get-general-expression-transformer.md)). Built [`get-mini/`](./04-experiments/multiomics-chromatin/E3.1-atac-regulatory-info/): 10x Multiome PBMC 3k loader, EDA, metacells, ridge baselines, TinyGET with region tokens. Ran [E3.1](./04-experiments/multiomics-chromatin/E3.1-atac-regulatory-info/README.md) with 3 seeds plus a synthetic positive control.
- **Learned**: H rejected on PBMC. The ATAC gain correlates with tau (ρ = 0.14), but shuffled peaks give the same gain and correlation, so the signal is a cell-type proxy. The gene-identity-free TinyGET does use gene-specific regions (r 0.21 vs 0.07 shuffled) and attends to promoter-proximal peaks. More peaks hurt the ridge (p ≈ n).
- **Open questions**: do motif/TF-activity features recover a gene-specific gain? Does ATAC help where RNA can't see the state (stimulation, unseen cell types)?
- **Next**: E3.1b: chromVAR-style motif features, a held-out cell type, strand-aware TSS and GTEx tau.

---

## 2026-11-25: scGPT note + scgpt-mini PoC (E2.1 mini)

- **Did**: wrote the [scGPT note](./02-paper-notes/scgpt.md). Built [`scgpt-mini/`](./04-experiments/foundation-models/E2.1-mini-scgpt-vs-pca/): gene + value-bin tokens, GEP + GEPC pretraining, and frozen `<cls>` probes, with 7 tests. Ran [E2.1 mini](./04-experiments/foundation-models/E2.1-mini-scgpt-vs-pca/README.md): pretrained on pbmc3k, probed on pbmc3k held-out cells and on pbmc68k (transfer).
- **Learned**: H rejected. On transfer with a linear probe, PCA scores 0.69 macro-F1 vs 0.24 for scGPT-mini, and it wins beyond the CI in 3/3 seeds. The trained model is barely better than random-init, even though its pretraining loss beat the mean floor. 70% of nonzero UMIs are 1, so per-cell bins collapse into one tied block, and scGPT's `np.digitize` puts that block in the top bin.
- **Open questions**: does `<cls>` encode depth or the number of nonzero genes instead of cell type? Does GEPC matter?
- **Next**: an E2.1b diagnostic regression and a GEP-only ablation, then the full E2.1 with real checkpoints and donor splits.

## 2026-11-25: E1.1 integration without erasing disease (scPoli-mini)

- **Did**: read scPoli ([note](./02-paper-notes/scpoli.md)). Built [`scpoli-mini/`](./04-experiments/measurement-and-batch-effects/E1.1-integration-without-erasing-disease/) (cVAE with learned condition embeddings + prototype loss, 10 tests). Ran [E1.1](./04-experiments/measurement-and-batch-effects/E1.1-integration-without-erasing-disease/README.md) on synthetic multi-study data (3 seeds) and Kang 2018 IFN-β PBMCs.
- **Learned**: H supported on synthetic (batch R² 0.49 → 0.003, held-out disease AUROC kept at 0.999). Kang is inconclusive: donors were multiplexed, so there is almost no batch to remove. Conditioning on donor when disease is donor-level erases it (AUROC 0.75). Under-trained VAEs silently drop the ISG program.
- **Open questions**: do scPoli sample embeddings separate disease with many donors? How does query mapping change this?
- **Next**: E1.1b on a CELLxGENE lupus/COVID multi-study PBMC set with a held-out query study.

## 2026-11-25: E5.1 niche context (nicheformer-mini)

- **Did**: read Nicheformer ([note](./02-paper-notes/nicheformer.md)). Built [`nicheformer-mini/`](./04-experiments/spatial-and-tissue/E5.1-niche-context/): a synthetic tumor section with known niches and spillover, ridge/neighbor-aggregation models and a rank-token mini transformer. Ran [E5.1](./04-experiments/spatial-and-tissue/E5.1-niche-context/README.md) with spatial block CV on 3 seeds. All 4 pre-registered criteria pass: IFN R² gain +0.12 at the border vs +0.05 far away; shuffled neighbors and housekeeping genes gain nothing.
- **Learned**: cell type alone predicts neighborhood composition with R² 0.36, so it is the baseline to beat. The mini transformer (0.48) matched but did not beat ridge (0.49). Neighbor features that don't encode depth miss the hypoxic core.
- **Open questions**: how large are spillover and spatial leakage on real MERFISH/Xenium? Does pretraining (not tested) make rank tokens worth it?
- **Next**: run the harness on a public MERFISH/Xenium tumor section, then E5.2.

## 2026-11-25: E0.2 TF knockout targets (Perturb-seq, Dixit 2016)

- **Did**: picked one driving paper per phase ([paper selection](./04-experiments/_paper-selection/paper-selection.md)). Read Dixit 2016 ([note](./02-paper-notes/perturb-seq-dixit-2016.md)), built [`perturbseq-mini/`](./04-experiments/perturbation-and-causality/E0.2-tf-knockout-targets/) (MIMOSCA-style ridge + expression-matched target-set test), and ran [E0.2](./04-experiments/perturbation-and-causality/E0.2-tf-knockout-targets/README.md) on the paper's own K562 TF screen (GEO GSM2396858) with CollecTRI targets.
- **Learned**: H rejected: 0/10 TFs enrich their targets; negative controls clean; synthetic positive control works. Only YY1 moves the transcriptome above the shuffled noise floor. Cas9 KO does not lower the TF's own mRNA, so knockdown QC needs CRISPRi or protein data. The public guide dictionary has no MOI > 1 cells.
- **Open questions**: how much signal does MIMOSCA's EM escaper step recover? Is the null due to the prior (multi-cell-type CollecTRI) or the knockouts?
- **Next**: E0.2b, add the EM step; then rerun on Replogle 2022 CRISPRi.

## 2026-11-22: Glyph paper deep dive + glyph-mini PoC

- **Did**: read Glyph ([note](./02-paper-notes/glyph.md), [PDF](./papers/glyph-interpretability-engine-for-ai-driven-scientific-discovery.pdf), [code](https://github.com/StanfordMIMI/Glyph)). Built [`glyph-mini/`](./04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/), a minimal PoC with 18 tests, and ran [E2.3a](./04-experiments/interpretability/E2.3a-glyph-mini-sae-concept-discovery/README.md) on synthetic data with known truth. H1–H5 pass on seeds 0–4.
- **Learned**: Matryoshka SAEs give up a little full-dictionary R² for much better small-prefix R². Odds ratios are non-collapsible, so adjustment can raise them. Rare features cause separation and spurious p ≈ 0 (hence the ≥ 25-activation rule). Polysemantic features appear even in perfectly sparse toy data.
- **Open questions**: do SAE concepts beat PCA/ICA components on *replication* (the paper doesn't test this)? Is the |r| ≥ 0.35 confounder rule reasonable for single-cell batch/cell-cycle confounders?
- **Next**: E2.3b, the same pipeline on scFM embeddings of a Perturb-seq dataset, with PCA/ICA baselines and donor-level replication.

## 2026-10-31: E0.4 minimal virtual cell

- **Did**: built `vcell/`, a toy GRN simulator plus a harness and a Δ-MLP. Pre-registered E0.4, passed the pilot, and ran worlds 0–4.
- **Learned**: H rejected. The co-expression signal is real but tiny, ridge beats the MLP, and the models cannot tell regulators from nulls.
- **Next**: E0.5, a bilinear decoder with GRN priors.

## 2026-10-31: Reorganized the research folder

- **Did**: split the flat folder into `00-plan/`, `01-foundations/`, `02-paper-notes/`, `03-data/` and `04-experiments/`. Added a [README](./README.md) index, this log, and templates for [paper notes](./02-paper-notes/_template.md) and [experiments](./04-experiments/_template.md).
- **Learned**: the [roadmap](./00-plan/roadmap.md) already defines falsifiable experiments (E0.1, E0.2, ...). The experiment template mirrors that format, so each one can become its own file when I run it.
- **Open questions**: none yet.
- **Next**: start Phase 0 of the roadmap. E0.1 (count likelihoods) is the first experiment to write up in `04-experiments/`.

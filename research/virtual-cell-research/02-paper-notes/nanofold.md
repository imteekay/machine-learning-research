# NanoFold: reproducible protein-structure benchmarks through principled sampling

> Chris Hayduk, Krithik Ramesh (equal contribution; affiliations listed as OpenAI and Lyra Labs). *NanoFold: Designing Reproducible Protein Structure Benchmarks through Principled Sampling*. arXiv v1, 2026-12-06, cs.LG, CC BY 4.0; comment on the abstract page: accepted at NeurIPS 2026 Evaluations & Datasets Track, 31 pages. [PDF](../papers/nanofold-reproducible-protein-structure-benchmarks.pdf) · arXiv: [2612.09436](https://arxiv.org/abs/2612.09436) · Code: [ChrisHayduk/nanoFold-Competition](https://github.com/ChrisHayduk/nanoFold-Competition) · Data: [ChrisHayduk/nanofold-public](https://huggingface.co/datasets/ChrisHayduk/nanofold-public)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo (only the README was inspected); **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Evaluation Science](../00-plan/roadmap.md) (cross-cutting track). Not a cell paper.
- **Status**: read, partial. I read the arXiv HTML verbatim through Appendix A.1.2 (abstract, intro, §3, §4, §5.1–5.2). **Table 5 onward, Appendices A.2–A.6, Table 7 and Table 9 were seen only through a model-written summary** and are marked *(summary-only)*. The PDF is saved locally but I could not extract its text (no PDF tooling installed), so it was not read.
- **Read on**: 2026-12-09

## 1. TL;DR

- **What** (paper): a compact fixed-data benchmark for AlphaFold-style training studies, with three tracks (limited, research_large, unlimited), a training codebase and a sealed hidden test set.
- **Why it matters for the virtual cell** (my take): it is a worked example of benchmark *design* — cluster-disjoint and stratified splits, a sealed hidden set, and a budget-normalised learning-curve score — that cell-perturbation benchmarks mostly lack. The protein results themselves do not transfer to cells.
- **Main claim** (paper): the benchmark is "learnable but unsaturated", scales predictably with budget, and separates training primitives (recycling, FAPE clamping, loss schedule).

## 2. Problem it solves

(paper) Comparing AlphaFold-style training recipes is hard because data, budget and evaluation differ across papers. NanoFold fixes the data, the sample budget and the evaluation path so that training choices can be compared at small scale.

## 3. Method

- Task (paper, §3): one protein chain per example; the model predicts an L×14×3 atom14 array from sequence and MSA features. No templates or external data in official runs.
- **FoldScore** (paper, §3.2): `0.25·GDT_HA_Cα + 0.09375·(lDDT_atom14 + CAD_aa + SG + SC) + 0.125·(Clash + BB + DipDiff)`, weights renormalised over supported components; ASE and reLLG excluded.
- **Budget-normalised score** (paper, §3.3): `AUC = (1/B) Σ_k (F_k + F_{k+1})/2 · (s_{k+1} − s_k)`, with F_k the mean hidden FoldScore at checkpoint k and B the sample budget.
- **Tracks** (paper, Table 1): limited 240,000 samples, research_large 960,000, both ranked by hidden FoldScore AUC; unlimited ranked by final hidden FoldScore.
- **Models** (paper): AF2-style (a minAlphaFold2 variant), a Protenix-based AF3-style model and an RFdiffusion-style model. The abstract says up to 94M (AF2-style) and 368M (AF3-style) parameters. *(summary-only)* Table 7 lists tiny 88,898 and medium 3,106,642 parameters. **I could not reconcile these; the 94M/368M figures did not appear in the verbatim body I read.**

## 4. Data

- (paper, §4.2) 10,000 train, 1,000 public-validation and 1,000 sealed-hidden chains. Public manifests are fixed before the hidden set is generated; units containing any public train/validation chain are excluded from hidden selection; the hidden selection is matched to the public splits on balancing metadata; hidden coordinates stay with the maintainers.
- (paper, intro) stratification uses CATH, SCOPe and ECOD structural metadata. *(summary-only)* chains are grouped into connected components linked by shared MMseqs2 clusters (30% identity, 80% coverage) or PDB entries, and each component stays in one split; stratification uses secondary structure, domain category, length bin and resolution bin. Verification: metadata balance (Table 2), ESM2 embedding coverage (Tables 3–4, Fig. 2), a randomization study over 1,000 alternative splits (Table 5).
- (code, dataset card) public release: 11,000 rows, 1.02 GB Parquet, CC-BY-4.0 (OpenProteinSet CC BY 4.0, RCSB PDB data CC0). Columns include `aatype`, `msa`, `atom14_positions`, `ca_coords`, `length` (40–256), `resolution`, SHA-256 fingerprints. MSA rows homologous to validation/hidden targets are filtered out. No hidden labels are released. See [datasets](../03-data/datasets.md#nanofold-public-protein-structure-methodology-set).

## 5. Evaluation and results

All paper runs train from scratch on the public training split and evaluate on **public validation, using no hidden labels** (paper, §5). **One training seed per model** (paper, §5.1).

| Experiment | Result (public-validation FoldScore) | Ref |
| --- | --- | --- |
| AF2-style tiny / medium / large | 0.355 / 0.457 / 0.649 | §5.1 (paper) |
| Medium, max recycling 2 → 8 | 0.457 → 0.472; fixed four cycles also 0.472 | §5.1/5.2 (paper) |
| RFdiffusion-style, three sizes | 0.212 / 0.381 / 0.475 | §5.1 (paper) |
| AF3-style, three sizes | 0.234 / 0.622 / 0.606 (lDDT-Cα 0.224 / 0.649 / 0.722) | §5.1 (paper) |
| Fully unclamped backbone FAPE | 0.484 (best in sweep) | §5.2 (paper) |
| Clamp 90% / 50% | 0.455 / 0.457 | §5.2 (paper) |
| 90/10 clamped–unclamped mixture | 0.424 | §5.2 (paper) |
| Uncap only in fine-tuning | 0.419 | §5.2 (paper) |
| No fine-tune phase | 0.400 (lDDT-Cα 0.293 → 0.413) | §5.2 (paper) |
| Fixed-4 recycling + unclamped FAPE + no fine-tune | 0.504 FoldScore, 0.534 lDDT-Cα | §5.2 (paper) |

- The authors say the combined result "cannot establish which interaction caused the improvement" (paper, §5.2).
- Compute: 15 core runs, 261.6 H100-hours, about $782 at $2.99/h *(summary-only, Appendix A.6)*.
- Baselines: the only comparisons are other training recipes of the same family; the repo leaderboard has one entry (`minalphafold2_full`, limited track, rank score 0.2634, dated 2026-05-01) (code, README).

## 6. Critical analysis

- Limitations (paper): single-chain only, 40–256 residues, interaction partners omitted (§6, *summary-only*); one seed per model; interaction effects in ablations untested.
- Weaknesses I see (my take):
  - Single seeds with FoldScore gaps of 0.015–0.03 (recycling 0.457→0.472; clamp 0.455 vs 0.457): without seed variance, these cannot be called separations. "Separates training primitives" is only supported for the larger effects.
  - AF3-style medium (0.622) beats large (0.606) on FoldScore while lDDT-Cα rises: "scales predictably" depends on the metric and is not monotone for that family.
  - FoldScore weights are hand-set; a composite can hide trade-offs (the no-fine-tune result moves FoldScore and lDDT-Cα in opposite directions).
  - The headline ablations use public validation, which is also the development/selection split (paper, §3.1), so the numbers are not hidden-set results.
  - The "unsaturated" claim is relative to the models they ran, not to a ceiling.
- What would change my mind: a multi-seed rerun showing the recycling and clamp differences within seed noise; or the hidden-set ranking disagreeing with public-validation ranking for the same runs.

## 7. Relevance to my research

- Relates to the Evaluation Science track and the leakage lessons already logged (random cell halves overstate ceilings, [shared-clones-random-halves](./shared-clones-random-halves.md); within-species held-out sets overstate cross-species skill, [LEARNINGS](../04-experiments/LEARNINGS.md)). NanoFold is the protein-side analogue: split by *connected component* of a similarity graph, not by row.
- Transferable design ideas (my take), each testable in [E-eval-DNA](../00-plan/roadmap.md): (1) group splits by similarity components, stratified on metadata; (2) report a budget-normalised learning-curve AUC next to the final score; (3) require seed-std below the gap before claiming a separation; (4) keep a sealed set whose labels the model developer never sees.
- Not transferable: FoldScore, the folding recipes and the compute figures.
- Hypothesis candidates: see [insight I24](../01-foundations/insights-and-open-questions.md). No standalone POC was built (reasons in the [research log](../research-log.md)).

## 8. Related work

(paper) positions itself against compact training-speed benchmarks (the repo cites nanoGPT slowrun as inspiration) and full-scale structure benchmarks. I did not verify the related-work section beyond the README.

## Resources

- [arXiv abstract](https://arxiv.org/abs/2612.09436) · [HTML](https://arxiv.org/html/2612.09436) · [code](https://github.com/ChrisHayduk/nanoFold-Competition) · [dataset](https://huggingface.co/datasets/ChrisHayduk/nanofold-public)
- Open verification items: parameter counts (94M/368M vs Table 7), Tables 5/7/9, Appendix A.6, the component-grouping details in §4.

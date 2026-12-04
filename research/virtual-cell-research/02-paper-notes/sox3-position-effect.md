# SOX3 position effect: CTCF sites in an interchromosomal insertion (correction notice only)

> Terkelsen et al. *Position effect at the SOX3 locus by an interchromosomal insertion causes hereditary spastic paraplegia*, **Correction**. The American Journal of Human Genetics 113, 2458–2464 (2026), correcting 113, 1736–1753 (6 Aug 2026). [PDF](../papers/Position-effect-at-the-SOX3-locus-by-an-interchrom.pdf) · DOI: 10.1016/j.ajhg.2026.11.002 · Code: none

> **Scope warning**: the PDF is a 7-page *correction* (corrected and original versions of Figure 4, S10 and S11 plus a one-paragraph statement). It is **not** the original article. I did not read the clinical findings, the insertion's origin, the Hi-C/CTCF data or the discussion. Everything below is limited to the correction text and what the figure panels visibly show, read from rendered images (no figure legends were extractable). Re-read the original article before relying on this note.

Conventions: **(paper)** = stated in the correction text; **(figure)** = read by eye from a figure panel; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md) (epigenetic and regulatory context). This is the closest of the six papers to the Master's hypothesis.
- **Status**: skimmed (correction notice only)
- **Read on**: 2026-12-04

## 1. TL;DR

- **What**: the correction fixes the naming of some stem-cell clones and the sizes of the CRISPR-Cas9 edits in main-text Figure 4 and Figures S10 and S11. The authors state the errors "do not affect the interpretation of the data". **(paper)**
- **Why it matters for the virtual cell**: the article is a worked **regulatory-context** case. A sequence inserted next to *SOX3* on the X chromosome, with CTCF-binding sites (CBS1, CBS2) and an enhancer element (E), changes *SOX3* expression in patient-derived iPSCs, and nested CRISPR deletions dissect which parts matter. Figure 4's title states that the dysregulation "is dependent on CTCF-binding sites present in the insertion". **(paper, figure title)**
- **Main claim visible here**: distal cis-regulatory sequence and its orientation, not the *SOX3* coding sequence, set *SOX3* expression. **(my take, from the figures)**

## 2. Problem it solves

Not stated in the correction. From the title: a hereditary spastic paraplegia case explained by a non-coding structural change (an interchromosomal insertion) acting through position effect.

## 3. Method (as visible)

- Edited iPSC lines: five nested deletions of the inserted segment (Δ54k, Δ55k, Δ103k, Δ104k, Δ149k) relative to a Δ0k control edit, and three inversions (inv54k, inv55k, inv104k) that flip the enhancer orientation. Edits are drawn against the CTCF-binding sites CBS1/CBS2. **(figure)**
- Readouts: RNA-seq differential expression across ~45 genes around the locus (Δ0k vs. each edit, log₂ fold change and −log₁₀ adjusted p) and *SOX3* mRNA by expression plot. **(figure)**

## 4. Data

Patient-derived iPSC lines with CRISPR edits; RNA-seq. Counts of clones per edit are visible as dots (roughly 4–15 per condition) but the legend that defines them was not extractable. No public dataset is named in the correction.

## 5. Evaluation and results (figure panels, my reading)

- Among genes in the window, *SOX3* is the standout: with the corrected labels, deleting more of the insertion raises *SOX3* mRNA in a graded way (about 0.8× for Δ54k vs. a Δ0k-normalised control, then roughly 1.7× Δ55k, 2× Δ103k, 3× Δ104k, 6× Δ149k on the log axis; significance stars from none to ***). Neighbouring genes *RBMX* (−3.5 Mb) and *ZIC3* (−2.8 Mb) barely move. **(figure)**
- Inversions lower *SOX3* (inv54k ≈ 0.7×, inv55k ≈ 0.5×, inv104k ≈ 0.45×), and none of the pairwise inversion differences is significant. **(figure)**
- Reading the direction (which part of the insertion silences or enhances *SOX3*) needs the legends and main text, so I do not state a mechanism. **(my take)**

## 6. Critical analysis

- Limitations (paper): only the correction text, which asserts that the naming and edit-size errors do not change the interpretation.
- Weaknesses I see (my take): I cannot check that claim, because the original-vs-corrected panels differ in labels and the clone-to-edit mapping is exactly what was wrong. A reader reusing these numbers should take the corrected panels only. iPSCs may not express the disease-relevant regulatory program, since spastic paraplegia affects motor neurons.
- What would change my mind: a motor-neuron differentiation showing the same *SOX3* graded response, and Hi-C or Micro-C showing the insertion's CTCF sites reshape the contact map.

## 7. Relevance to my research

- Proposal hypotheses: the Master's hypothesis (epigenetic context lowers OOD error when predicting knockout responses) is about local and distal regulatory information. This is a natural-experiment-style test of whether a model can predict the expression consequence of a **non-coding edit** from sequence plus chromatin context.
- Hypotheses worth testing:
  1. **(untested domain first)** A sequence model with chromatin context (an AlphaGenome-class model, see [alphagenome.md](./alphagenome.md)) predicts the sign and rank order of *SOX3* change across the Δ and inversion series better than a distance-to-gene baseline. Falsified if the distance baseline already orders the edits. This needs the original article's exact edit coordinates.
  2. An RNA-only perturbation model, given no sequence input, cannot represent these edits at all. Falsified only if some input encoding of deletion coordinates exists in that model, so check its inputs first.

## 8. Related work

[AlphaGenome](./alphagenome.md), [Borzoi](./borzoi.md) (sequence-to-expression models whose non-coding variant effect predictions this series could test).

## Resources

- Primer: [human-genetics-and-variant-effects.md](../01-foundations/human-genetics-and-variant-effects.md)

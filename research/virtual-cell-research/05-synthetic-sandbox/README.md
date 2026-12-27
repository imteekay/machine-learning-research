# 05-synthetic-sandbox

> **SYNTHETIC / MOCK. For understanding and learning only.** Nothing here is evidence about biology, and nothing here is a result for any proposal. Real, hypothesis-driven experiments live in [04-experiments](../04-experiments/).

**Why this folder exists.** Before touching real cfDNA cohorts, I need intuition for what each data type looks like (shape, scale, sparsity, noise), how datasets differ in what they deliver, and how batch/center structure shows up. Synthetic data with known structure is the cheapest way to build that. Keeping it apart prevents mock outputs from being read as findings.

## Conventions

1. Folders are `S<n>-<slug>`; each README starts with the synthetic notice and ends with **What NOT to conclude**.
2. Constants are assumptions (textbook shapes, not measurements). Each README lists what is real knowledge vs assumed.
3. Plots and data files carry `SYNTHETIC` in the title or filename.
4. No entries in `LEARNINGS.md`, no rows in proposal evidence tables. The proposal can only cite these as "design intuition".
5. Generators emit the schema the real source would, so analysis code can later be pointed at real tables.

## Index

| ID | What it teaches | Proposal | Status |
|---|---|---|---|
| [S0](./S0-cfdna-planted-signal/) | Does the evaluation protocol recover a planted signal and expose a batch shortcut? (formerly D0) | diagnostic E0 | done |
| [S1](./S1-data-types-gallery/) | What each data type looks like: fragment lengths, end motifs, bin coverage, methylation (counts vs beta), CNV, cfRNA, protein | diagnostic, Datasets | done |
| [S2](./S2-cohort-confounding-tour/) | How the candidate datasets differ in structure and how center/batch/depth dominate PCA | diagnostic, E1 | done |

New one: copy [_template.md](./_template.md).

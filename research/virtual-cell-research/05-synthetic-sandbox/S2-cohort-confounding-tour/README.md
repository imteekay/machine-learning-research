# S2: How do the candidate datasets differ, and what dominates their structure?

> **SYNTHETIC / MOCK. For learning only.** Generated data with assumed constants; not evidence about biology or a result for the proposal.

- **Mimics**: cohort structure of Zeng et al. (9 studies, controls from other studies), FinaleDB (8 studies, fragment tables only), SPOT-MAS (4 paired views, age imbalance), Tao (161 people, single center, paired cfDNA + cfRNA), Olink pan-cancer (no healthy controls). Sizes and views follow the proposal; study effects and ages are assumed.
- **Real knowledge used**: n, number of studies, which views each source provides, that cohort often equals cancer type and controls come from separate studies.
- **Assumed**: per-study feature shifts and depth multipliers, tumor fractions by stage, age distributions.
- **Why it matters**: tells me before touching real data what a "random split" would flatter, which datasets can support a leave-one-study-out test at all, and which cannot (Tao: single center; Olink: no controls).
- **What to look at**: `outputs/SYNTHETIC_pca_*.png` and [`outputs/SYNTHETIC_tour_summary.md`](./outputs/SYNTHETIC_tour_summary.md). With the assumed center effects, PCs track study (R² 0.4-0.8) several times more than label (0.06-0.15), and study+age+depth alone predicts the label with AUC 0.89-0.995 where controls come from other studies, nearly matching the feature model.
- **What NOT to conclude**: the specific AUCs or R² (they scale with my assumed center strength `s`); only the pattern (shortcut ceiling close to feature AUC under confounded design) is the lesson. This is the same mechanism [S0](../S0-cfdna-planted-signal/) tested with a known answer.
- **Run**: `uv sync && uv run python -I scripts/run_tour.py`

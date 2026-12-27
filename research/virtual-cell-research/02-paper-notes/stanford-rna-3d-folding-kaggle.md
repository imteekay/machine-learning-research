# Template-based RNA structure prediction advanced through a blind code competition (Stanford RNA 3D Folding)

> Lee Y., He S., Kretsch R.C., Oda T., Rao G.J., Kim Y., Kim R., Kim H., et al. *Template-based RNA structure prediction advanced through a blind code competition*. bioRxiv (30 Dec 2025, preprint). DOI: 10.64898/2025.12.30.696949 · Competition: https://www.kaggle.com/c/stanford-rna-3d-folding

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (evaluation and community), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: skimmed (abstract only; the preprint page returned HTTP 429 and the Kaggle page rendered no content)
- **Read on**: 2026-12-27

## 1. TL;DR

- **What**: (paper, abstract via Crossref) a Kaggle code competition with over 1700 teams and 43 previously unreleased RNA structures, run to tackle RNA 3D structure prediction from sequence.
- **Why it matters for the virtual cell**: (my take) a worked example of an **open, blind, prospective benchmark** with unreleased test data and global participation, the format the [Virtual Cell Challenge](../01-foundations/virtual-cell-challenge-2026.md) also uses.
- **Main claim (paper)**: the top three algorithms scored within statistical error of the CASP16 winners. Unexpectedly, the top Kaggle strategy was a pipeline for **discovering 3D templates, without deep learning**. Combining that pipeline with other Kaggle strategies produced a single model, RNAPro, which retrospectively outperformed individual approaches (the abstract continues beyond what I read).

## 2. Problem it solves

Automatic RNA 3D structure prediction from sequence is described as unsolved (paper).

## 3. Method

Blind code competition with unreleased test structures. Details of the evaluation metric and split were not retrieved.

## 4. Data

43 previously unreleased structures as the blind test set (paper). Training data and split rules not retrieved.

## 5. Evaluation and results

Headline numbers above. Not retrieved: metric definition, leaderboard spread, RNAPro scores.

## 6. Critical analysis

- Limitations (paper): not retrieved.
- Weaknesses I see (my take): 43 test structures is small, so ranking differences among top teams are fragile. The paper itself says the top three are within statistical error of CASP16 winners.
- What would change my mind: the full paper showing the strong template baseline was defined before the competition.

## 7. Relevance to my research

- **Strong-simple-baseline lesson (my take)**: a non-deep-learning template pipeline won, echoing the linear-baseline results in perturbation prediction ([Ahlmann-Eltze et al., see the perturbation foundations](../01-foundations/perturbation-and-causality.md)). Good support for the baselines-first rule in Evaluation Science.
- **Community venue**: an example for the "Find your people and be seen" section of the [craft doc](../../craft-of-research/the-craft-of-ml-research.md): open competitions as a way for outsiders to contribute and co-author.
- Hypothesis worth testing: would a template/nearest-neighbor perturbation baseline (copy the response of the most similar training perturbation) match learned models on the Virtual Cell Challenge-style splits? Cheap to run in Phase 4.

## 8. Related work

- [Virtual Cell Challenge 2026](../01-foundations/virtual-cell-challenge-2026.md), [NanoFold](./nanofold.md)
- [AIxBio roadmap mapping](../01-foundations/aixbio-roadmap-mapping.md)

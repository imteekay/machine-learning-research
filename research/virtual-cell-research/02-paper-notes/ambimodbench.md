# AmbiModBench: perturbation prediction scored against a training-mean reference

> Sikai Huang, Zhiwen Yang, Kai Yu, Jiayuan Chen, Stan Z. Li. *AmbiModBench: Benchmarking Gene Perturbation Prediction Beyond Shared Responses*. arXiv preprint (2026-09). arXiv: 2609.32527 · Code: https://anonymous.4open.science/r/ambimod-4D5B/

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (full text via arXiv HTML, last ~600 chars not read; code not inspected)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: (paper) A paired benchmark protocol that scores each predictor against a training-mean reference on the same split, with gene-identity calibration and a coverage analysis.
- **Why it matters for the virtual cell**: (my take) Separates "shared response" from target-specific prediction, the core question for any perturbation model.
- **Main claim**: (paper) Only on RPE1 do learned predictors beat the training mean on direction agreement (kernel ridge +2.31 pp, 95% CI [1.45, 3.18]); on K562 they sit at the reference and Norman is unresolved.

## 2. Problem it solves

(paper) Absolute scores lack a reference (shared responses score well); energy and Wasserstein distances over marginals are unchanged by gene-label shuffling; training-set size is a poor proxy for coverage, test-to-train distance in representation space matters.

## 3. Method

- (paper) Paired training-mean contrast with target-cluster bootstrap CIs.
- (paper) Gene-identity calibration via gene-coordinate permutation and independent-replicate calibration.
- (paper) Coverage: test-to-training embedding radius delta_t and an "ambiguity modulus"; Theorem 1 gives E||mu_hat - mu||^2 <= L^2 delta_t^2 + v under a Lipschitz assumption.
- (paper) Primary readout: direction agreement on the k strongest responses, k = max(20, round(0.02 G)).

## 4. Data

(paper) K562 (Replogle CRISPRi, 490 TFs, 1,000 genes, 15 instances, ESM2 embeddings); RPE1 (1,089 targets, 4,063 genes, 6 splits, ProTrek-650M embeddings); Norman (105 CRISPRa single perturbations, 5,045 genes, 3 splits, ESM2). Already standard datasets.

## 5. Evaluation and results

(paper) Predictors: training mean, zero, nearest embedding, ridge, RBF kernel ridge, spectrally normalized response network. RPE1 top-100: kernel ridge +2.31 pp, ridge +1.60 pp [0.76, 2.44]; zero and nearest embedding negative (nearest -2.82 pp). K562 kernel ridge -0.12 pp [-0.36, 0.11]. Norman kernel ridge +1.44 pp [-1.33, 4.43] (unresolved). Training-fraction curve on RPE1: 0.01 pp at 10% to 2.38 pp at 100%. On K562, energy and Wasserstein are exactly unchanged by gene permutation; squared error is minimized at mixture weight 0.2 while Pearson keeps rising. The response network does not separate from the reference anywhere. The training mean is the baseline, and it is hard to beat.

## 6. Critical analysis

- Limitations (paper): Lipschitz constant not estimated (bound qualitative); one family of sequence-derived embeddings; Norman CI includes zero; one fixed network config; only direction agreement gets the paired contrast.
- Weaknesses I see (my take): effect sizes are about 2 pp; no expression-based or foundation-model embeddings; no modern deep models (GEARS, STATE) in the comparison; authors disclose generative-AI help in proofs and editing, so Theorem 1 deserves independent checking.
- What would change my mind: estimating the Lipschitz constant empirically and showing delta_t predicts per-target gain.

## 7. Relevance to my research

- (my take) Gives a reference-anchored protocol I can reuse; the training-mean baseline is the right null.
- Hypotheses worth testing:
  1. On Replogle K562 essential, ridge on a non-sequence embedding (e.g. scGPT gene embeddings or PCA of co-expression) beats the training mean on top-k direction agreement; falsified if CI includes zero over 5 splits.
  2. On Norman 2019, direction agreement gain correlates (Spearman) with test-to-train embedding distance; falsified if rho is not significantly negative.
  3. Shuffling gene labels leaves energy distance unchanged but drops direction agreement for a trained model on Norman; falsified if energy distance changes.

## 8. Related work

(paper text I read focused on the benchmark itself; related-work specifics not extracted). See [delta-gap-world-models](delta-gap-world-models.md) for a similar critique.

## Resources

- https://arxiv.org/abs/2609.32527
- https://anonymous.4open.science/r/ambimod-4D5B/

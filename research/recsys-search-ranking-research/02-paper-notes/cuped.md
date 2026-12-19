# CUPED: variance reduction for online A/B tests using pre-experiment data

> Deng, Xu, Kohavi, Walker. *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data*. WSDM 2013 (Rome, Feb 4-8; author preprint "To appear in WSDM 2013"). [PDF](../papers/cuped-variance-reduction-online-experiments.pdf) · DOI/arXiv: none verified (copy from exp-platform.com) · Code: none · Blog: none
>
> Version note: this is the author-hosted camera-ready preprint, not the ACM page; I did not compare against the ACM version.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 9](../00-plan/roadmap.md#phase-9-evaluation-science-and-marketplace-experiments)
- **Funnel stage**: evaluation
- **Status**: read (full text; text extracted from the PDF with a local script, figures not viewed, so figure values below are from the surrounding prose only)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: Adjust the A/B delta with a control variate built from pre-experiment data, `Y_cv = Ybar - theta*Xbar + theta*E[X]`, theta = cov(Y,X)/var(X). Unbiased, variance shrinks by (1 - rho^2). (paper, Sec. 3.2)
- **Why it matters for recsys/search**: Ranking changes move metrics by fractions of a percent; lower variance means smaller populations or shorter runs for the same power. (paper, Sec. 1)
- **Main claim**: At Bing, the same metric from a 1-2 week pre-period cuts variance about 50 percent (45/52/49 percent in three recent experiments with 1 week pre and 1 week experiment). (paper, Sec. 6)

## 2. Problem it solves

Metrics such as queries-per-user are dominated by between-user heterogeneity (heavy vs light users), so the t-test is underpowered for small effects. Prior covariate-adjustment (ANCOVA, semi-parametric GEE) was assumed to need strong modeling; the paper reframes it as Monte Carlo variance reduction (stratification, control variates). (paper, Sec. 2-3)

## 3. Method

- Stratification (Eq. 2) and control variates (Eq. 3-5) are equivalent for categorical covariates (Appendix A); control variates generalize to continuous X and equal OLS with R^2. (paper)
- Validity condition: E[X(t)] = E[X(c)], guaranteed when X is computed before treatment exposure (or before the user triggers the feature). The same theta must be used in both arms, estimated pooled. (paper, Sec. 3.2.2, 4.3)
- Missing pre-period users: add a "was present" indicator and set the covariate to a constant (a free extra stratification). (paper, Sec. 4.2)
- Non-user metrics (CTR): combine with the delta method for page-level analysis units (Appendix B). (paper)
- Nonlinear f(X) = E[Y|X] is optimal in principle (Eq. 6); the paper only uses linear in practice. (paper)

## 4. Data

Bing production experiments: a deliberate 250 ms slowdown experiment (2 weeks, small fraction of users), and a 3-week A/A test used to study covariates and pre-period length. User counts are not reported. (paper, Sec. 5) Proprietary, not reproducible. No new dataset for [datasets](../03-data/datasets.md).

## 5. Evaluation and results

All author-reported, single organization, not independently verified.
- Slowdown experiment: vanilla t-test barely hit p<0.05 after 2 weeks (a larger run gave p=2e-13); with 2-week pre-period CTR as covariate the p-value curve is significant from day 1, and still more sensitive on half the users (Fig. 2). (paper)
- A/A test, queries-per-user: entry-day covariate alone gives about 9-10 percent reduction; 1-week pre-period queries-per-user gives over 45 percent; combining adds only 2-3 points (Fig. 3). (paper)
- Pre-period length: longer gives more reduction (Fig. 4); with a 2-week pre-period about 50 percent over a wide range of experiment durations. Reduction peaks near 2 weeks of experiment then declines because coverage falls as late-arriving users are new or churned. (paper, Sec. 5.2.2)
- Revenue-per-user: under 5 percent reduction, low pre/in-experiment correlation. (paper, Sec. 5.2.3)
- Negative example: using in-experiment distinct-queries-per-user as covariate flipped the sign of a known-positive effect (Fig. 7). (paper, Sec. 5.3)
- No baselines beyond the plain t-test; no comparison with stratification numerically. Not a ranking-quality paper, so no splits or full-ranking issues apply.

## 6. Critical analysis

- Limitations (paper): no help for new users or retention metrics; covariate selection and multi-covariate optimization left to future work; randomization-aware assignment suggested as future work. (Sec. 4, 6)
- Weaknesses I see (my take): assumes SUTVA, so it reduces variance but does nothing about interference bias; gain depends on the metric having stable per-unit history, which is false for a user who buys a home once; Bing reports no confidence intervals on the 45-52 percent figures.
- What would change my mind: a marketplace dataset where pre/post correlation of the primary metric is under 0.2, which would make CUPED nearly useless there.

## 7. Relevance to my research

- Research proposal: supports the Phase 9 requirement that marketplace A/B tests be power-efficient before adding interference corrections.
- Transfer to a housing marketplace (my take): the gain is rho^2. Rare, delayed outcomes (visit request, rental, sale) have low per-user history correlation, so the Bing 50 percent will not transfer to the primary metric; it may transfer to dense proxies (searches, listing views, saves). Better unit to adjust on may be the listing or the neighbourhood (supply-side pre-period demand), which also suits location. Interference is untouched.
- Hypotheses worth testing:
  - H1: On a synthetic marketplace, pre-period covariates cut variance by at least 30 percent for view counts but under 10 percent for the rare conversion metric. Matters because it says which metric class justifies the pipeline; null = similar reduction.
  - H2: Under CR randomization with competition, CUPED leaves bias unchanged while reducing CI width (so it can make a biased estimate look more certain). Matters because it warns against reading tighter CIs as better validity.

## 8. Related work

Kohavi et al. controlled experiments survey (2009); Tsiatis semi-parametric covariate adjustment; later extensions (CUPAC, ML-based covariates) not read. See [Johari et al.](johari-two-sided-experiments.md) for interference and [interleaving](chapelle-interleaving.md) for a different sensitivity route.

## Resources

- Source: https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf

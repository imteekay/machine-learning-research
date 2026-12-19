# Johari et al.: bias of customer-side vs listing-side vs two-sided randomization

> Johari, Li, Liskovich, Weintraub. *Experimental Design in Two-Sided Platforms: An Analysis of Bias*. arXiv (v1 13 Feb 2020; the abs page lists v1-v5, I read the PDF served at arxiv.org/pdf/2002.05670 on 2026-12-19, which should be the latest, but I did not read the version string inside the PDF). Published venue not verified. [PDF](../papers/experimental-design-two-sided-platforms.pdf) · arXiv: 2002.05670 · Code: none · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 9](../00-plan/roadmap.md#phase-9-evaluation-science-and-marketplace-experiments)
- **Funnel stage**: evaluation
- **Status**: read (theory and simulation setup; proofs and Appendix B/C details skimmed; text extracted by script, figures not viewed)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A stochastic booking-market model (listings become occupied, then free) with a mean-field limit, used to compute the bias of customer-randomized (CR), listing-randomized (LR) and new two-sided randomized (TSR) experiments. (paper, Sec. 3-5)
- **Why it matters**: Naive A/B tests on marketplaces violate SUTVA through competition for scarce inventory; the bias direction depends on market balance.
- **Main claim**: Demand-constrained market: CR unbiased, LR biased. Supply-constrained: LR unbiased, CR biased. TSR (treat only when treated customer meets treated listing) is unbiased at both extremes and low-bias between, at a variance cost. (paper, Sec. 1, 6)

## 2. Problem it solves

Estimating the global treatment effect (GTE) on long-run booking rate when treated and control units compete for the same listings. Prior empirical work cites bias as large as the effect (factor-2 error in auctions, 50 percent overestimate in simulation, about 1/3 of effect in Holtz et al.). (paper, Sec. 2)

## 3. Method

- N listings with types, Poisson customer arrivals, consideration sets formed by independent inclusion probability, multinomial-logit choice with outside option, exponential occupancy. State = available listings per type (CTMC); mean-field ODE limit shown globally stable by Lyapunov argument, with the fluid-limit result established. (paper, Sec. 3-4)
- Treatment changes the choice parameters (example: badges). Designs CR, LR, TSR; naive estimators plus three TSR estimators (TSRI variants; TSRI-2 lowest bias, highest variance). (paper, Sec. 5, 7, App. C)
- Customer supply/demand balance is parameterized by lambda/tau (relative demand). (paper)

## 4. Data

None real. Simulations: 500 runs, N=5000, T from 5 to 25 after burn-in, lambda in {0.1, 1, 10}, bootstrap 95 percent intervals. (paper, App. C.1) Synthetic only; no dataset to add.

## 5. Evaluation and results

Author-reported simulations of their own model; no real A/B data.
- Theory: bias signs and limits as in TL;DR (Sec. 6).
- Simulation: TSR lowers bias vs CR and LR at moderate balance, with higher standard error; lower bias goes with higher variance. TSRI-2 minimizes RMSE for N=5000, T=25, though this depends on market size and horizon (bias constant, SE shrinks). At lambda/tau=1, LR bias is about 1.7 percent of GTE and TSR under 3 percent. (paper, Sec. 7, App. C)
- Cluster randomization comparison (Sec. 8): cluster design beats TSR when preferences are tightly clustered (best case with perfect cluster knowledge); TSR wins when the market is highly interconnected. (paper)
- Baselines are the standard designs, not tuned systems; choice-model robustness only probed in an appendix (fixed-size consideration sets).

## 6. Critical analysis

- Limitations (paper): simplifying choice-model and booking assumptions; LR-unbiased-when-supply-constrained result may be sensitive to choice model, CR-unbiased-when-demand-constrained likely robust. TSR estimator design space unexplored. (Sec. 9)
- Weaknesses I see (my take): treatment is assumed to act only through choice parameters, not through ranking changes that reshuffle the whole consideration set; listings are fungible within a type, whereas a home is unique and sold once (no re-availability); no delay in outcomes; TSR requires the intervention to be separable per customer-listing pair, which a ranking model change is not.
- What would change my mind: a simulation where a ranking change is implemented as a re-ordering of top-K and CR/LR/TSR bias signs differ from the paper's.

## 7. Relevance to my research

- Research proposal: directly supplies the bias mechanism for the Phase 9 "naive vs corrected estimator" experiment.
- Transfer to a housing marketplace (my take): sale and rental homes are extremely supply-constrained and do not replenish, which puts the market near the LR-favourable end, yet the model's replenishment assumption fails, so extrapolating the sign is risky. Location creates tight clusters, favouring cluster or geo randomization. Rare delayed labels mean the booking-rate estimand is unobservable in the experiment window.
- Hypotheses worth testing:
  - H1: In an abstract simulator with non-replenishing listings and a top-K ranking intervention, the CR estimator overstates GTE and LR is closer. Matters because it decides which side a marketplace should randomize; null = CR within 10 percent of GTE.
  - H2: Geographic-cluster randomization beats TSR in RMSE when cross-city substitution is low, and the order flips as inter-neighbourhood substitution rises. Matters because it gives a rule for choosing designs by measurable market structure.

## 8. Related work

Holtz et al. 2020, Fradkin, Blake and Coey (interference magnitude); Bajari et al. 2019 (multiple randomization, independent TSR); Ugander et al. 2013 (graph cluster randomization); switchback testing. None read directly (cited via this paper).

## Resources

- https://arxiv.org/abs/2002.05670

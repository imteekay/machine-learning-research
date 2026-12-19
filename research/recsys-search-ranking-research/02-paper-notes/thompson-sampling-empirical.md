# Thompson sampling: empirical evaluation on simulation, ads and news

> Chapelle, Li. *An Empirical Evaluation of Thompson Sampling*. NIPS 2011 (Advances in Neural Information Processing Systems 24), pp. 2249-2257. [PDF](../papers/empirical-evaluation-of-thompson-sampling.pdf) · DOI/arXiv: none (NIPS proceedings) · Code: none · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 11](../00-plan/roadmap.md#phase-11-exploration-bandits-and-reinforcement-learning)
- **Funnel stage**: policy
- **Status**: read (text extracted; Fig 5 values not readable, so no numeric news results recorded)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: shows that Thompson sampling (draw parameters from the posterior, act greedily on the draw) matches or beats tuned UCB and epsilon-greedy in simulation, a display-ads simulator and Yahoo news replay. (paper, Sec 3-5)
- **Why it matters for recsys/search**: parameter-free (or one knob), simple with a diagonal-Gaussian logistic model, and more robust to delayed batch feedback than deterministic UCB. (paper)
- **Main claim**: TS should be a standard baseline; randomisation makes it robust under delay. (paper, Sec 6)

## 2. Problem it solves

TS was little used due to lack of theory; no broad empirical comparison existed. (paper, Sec 1)

## 3. Method

Algorithm 1 (generic TS), Alg 2 (Beta-Bernoulli), Alg 3 (L2-regularised logistic regression with batch updates; Laplace approximation, diagonal precision q_i += sum x_ij^2 p_j(1-p_j)). Variants: optimistic TS (score >= posterior mean), posterior reshaping (scale std by alpha<1 to exploit more). LinUCB baseline uses the same posterior with mean + alpha*std. (paper, Sec 2-4)

## 4. Data

- Simulation: K in {10,100} arms, best p=0.5, others 0.5-eps (eps .02/.1), 100 repetitions, updates every 100 steps. (Sec 3)
- Delay study: 10 items, retire w.p. 1e-3 per step, rewards ~Beta(4,4), feedback every delta steps, T=1e6. (Table 1)
- Display ads: real contexts and ads (66,373 ads; eligible ads per context mean 1,364, median 514; ~13,000 contexts/hour; hashed 2^24 features), but clicks simulated from a perturbed learned weight vector, hourly updates, 4-day test. Proprietary dataset, not public. (Sec 4)
- News: Yahoo Today Module, 34M randomised events over 7 days June 2009, pool ~20 articles, 21 PCA user features, per-article logistic regression, update delays 10/30/60 min, unbiased replay evaluation. (Sec 5)

## 5. Evaluation and results

- Simulation: TS regret logarithmic with slope near the Lai-Robbins lower bound and lower than a tuned Chernoff-based UCB; optimistic TS only marginally better (Fig 1-2). (paper)
- Delay (Table 1, T=1e6 regret, UCB / TS): delta=1 24,145 / 9,105 (2.65x); delta=100 37,141 / 11,550 (3.22x); delta=1000 226,220 / 59,256 (3.82x). TS degrades less. (paper)
- Posterior reshaping: alpha<1 lowers regret early but increases variance across runs (some very large) and is worse asymptotically (Fig 3). (paper)
- Ads (Table 2, CTR regret %): TS alpha .25 4.45, .5 3.72, 1 3.81; LinUCB 4.99/4.22/4.14; epsilon-greedy 5.05-5.22; exploit-only 5.00; random 31.95. Posterior variance calibrated: 95.1% coverage of 95% intervals. Exploit-only is close, which authors attribute to contextual variation inducing implicit exploration. Parameters swept per method (small grid). (paper)
- News (Fig 5): (optimistic) TS competitive at all delays; UCB degrades with delay; at 60 min TS significantly better. Numeric values not extracted. (paper)
- No CIs shown on ads/news; replay not used for ads because it wastes data when K is large. (paper)

## 6. Critical analysis

- Limitations (paper): no finite-time regret theory; ads clicks are simulated.
- Weaknesses I see (my take): the ads result relies on a simulated environment that matches the model class (logistic) so posterior calibration is flattered; exploit-only being within ~1 point of TS means gains are small in absolute terms; delay is modelled as batch lag, not as rare conversion labels; no cost accounting of the exploration traffic.
- What would change my mind: TS losing to a well-tuned UCB when the model is misspecified.

## 7. Relevance to my research

- Transfer to a housing marketplace (location, perishable inventory, interference): listings have short lives and conversions arrive days later, so the paper's delay finding (randomised policies degrade less) is the most relevant piece; TS also gives a natural per-listing exposure randomisation. Interference: exposure given to one listing is taken from others and tenant demand is finite, so per-arm independent posterior draws double count the same demand; location groups arms into local markets.
- Roadmap: [Phase 11](../00-plan/roadmap.md#phase-11-exploration-bandits-and-reinforcement-learning)
- Hypotheses worth testing:
  1. With feedback delay of D days vs listing lifetime L, TS beats UCB by a larger regret ratio as D/L grows (prevents committing a whole listing lifetime to a stale estimate); simulate with delay and retiring arms as in Table 1.
  2. Exploration with posterior scale alpha around 0.5 beats alpha=1 on cumulative reward within a listing lifetime, at the cost of higher run-to-run variance.
  3. Exploit-only plus feature diversity is within X% of TS on our traffic, meaning explicit exploration is not worth its engineering cost for mature listings (only for new ones).

## 8. Related work

LinUCB ([note](linucb.md)); Li et al. 2011 replay; Scott 2010; Graepel 2010 (Bing ads); May et al. optimistic Bayesian sampling; Agrawal and Goyal (later regret bounds).

## Resources

[PDF source](https://papers.nips.cc/paper_files/paper/2011/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf)

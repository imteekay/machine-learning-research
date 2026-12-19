# LinUCB: contextual-bandit news recommendation with unbiased offline replay

> Li, Chu, Langford, Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW 2010 (arXiv v1 28 Feb 2010; v2 1 Mar 2012 read). [PDF](../papers/linucb-contextual-bandit-news-recommendation.pdf) · DOI 10.1145/1772690.1772758 · arXiv: 1003.0146 · Code: none inspected · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 11](../00-plan/roadmap.md#phase-11-exploration-bandits-and-reinforcement-learning)
- **Funnel stage**: policy
- **Status**: read (text extracted from the PDF without rendering figures; Algorithm 2 / hybrid derivation, Sec 3.2, skimmed only; figure plots not viewed, only table and captions)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: LinUCB picks the arm maximising ridge-regression mean plus alpha times predictive std (x'A^-1x)^0.5, closed form, per-arm (disjoint) or with shared features (hybrid). Also introduces replay offline evaluation. (paper, Sec 3, 4)
- **Why it matters for recsys/search**: gives guided exploration for new items with feature-based generalisation, and a way to evaluate explore/exploit policies from logged randomised traffic. (my take)
- **Main claim**: ~10-12.5% CTR lift over context-free epsilon-greedy; LinUCB hybrid wins most when data is scarce (paper, Table 1, Sec 5.5.2).

## 2. Problem it solves

Dynamic content pool (editor-curated, refreshed hourly), many cold users and items, so CF is inapplicable; need exploration per user/context. (paper, Sec 1) Offline evaluation of a bandit is hard because only the chosen arm's reward is seen and simulators are biased. (paper, Sec 4)

## 3. Method

- Disjoint model: E[r|x_a] = x' theta_a; A_a = D'D + I, b_a = D'c; select argmax x'theta_hat + alpha sqrt(x'A^-1 x) (Eq 3-5, Alg 1). O(d^2) update, cubic in d for inverse (cacheable); regret bound ~O(sqrt(KdT)) for fixed arm set (paper, Sec 3.1, adapted from LinRel; proof not given).
- Hybrid: adds shared coefficients across arms so feedback on one article transfers to others (Sec 3.2, Alg 2; skimmed).
- Replay evaluator (Alg 3): step through logs from a uniformly random logging policy; keep an event only if the policy picks the logged arm; Theorem 1 says histories are distributed identically to the real world, needing K*T logged events in expectation for T retained. Assumes i.i.d. events and uniform (or rejection-sampled) logging. (paper, Sec 4)

## 4. Data

Yahoo! Front Page Today Module random bucket: tuning day 1 May 2009 (~4.7M events), evaluation 3-9 May 2009 (~36M events); only story-position clicks on F1 used to avoid exposure bias. User raw features >1000 binary, article ~100; reduced via bilinear LR + k-means (5 clusters) to 6-dim features (+ 36-dim outer product for hybrid), fit on Sept 2008 random data. Dataset: Yahoo! R6 (public via Yahoo Webscope, application required; not checked). (paper, Sec 5.2)

## 5. Evaluation and results

- Metric: relative CTR (algorithm CTR / random policy CTR), in a learning bucket (small, bandit explores) and deployment bucket (greedy using learned estimates). Replay on random-bucket logs, temporal split (tune on one day, evaluate next week). Single run, no confidence intervals; authors argue size makes it reliable. (paper, Sec 5.4-5.5)
- Baselines: random, omniscient context-free CTR (1.615), epsilon-greedy, UCB1, warm-start variants, segment (5 clusters) variants. Parameters (epsilon, alpha) tuned on the tuning day for every method, so baselines are tuned. (paper, Sec 5.5.1)
- Table 1 (100% data): epsilon-greedy 1.596 deploy / 1.326 learn; linucb hybrid 1.73 / 1.663 (+8.4% / +25.4%); linucb disjoint 1.795 / 1.647 (+12.5% / +24.2%); ucb 1.594 / 1.569. At 1% data: epsilon-greedy 1.234 deploy, ucb 1.354 (+9.7%), linucb hybrid 1.482 (+20.1% vs epsilon-greedy; text cites 10.3% over ucb with 1.493, a small inconsistency with the table cell as extracted). (paper, Table 1, Sec 5.5.2).

## 2. Problem it solves

Dynamic content pool (editor-curated, refreshed hourly), many cold users and items, so CF is inapplicable; need exploration per user/context. (paper, Sec 1) Offline evaluation of a bandit is hard because only the chosen arm's reward is seen and simulators are biased. (paper, Sec 4)

## 3. Method

- Disjoint model: E[r|x_a] = x' theta_a; A_a = D'D + I, b_a = D'c; select argmax x'theta_hat + alpha sqrt(x'A^-1 x) (Eq 3-5, Alg 1). O(d^2) update, cubic in d for inverse (cacheable); regret bound ~O(sqrt(KdT)) for fixed arm set (paper, Sec 3.1, adapted from LinRel; proof not given).
- Hybrid: adds shared coefficients across arms so feedback on one article transfers to others (Sec 3.2, Alg 2; skimmed).
- Replay evaluator (Alg 3): step through logs from a uniformly random logging policy; keep an event only if the policy picks the logged arm; Theorem 1 says histories are distributed identically to the real world, needing K*T logged events in expectation for T retained. Assumes i.i.d. events and uniform (or rejection-sampled) logging. (paper, Sec 4)

## 4. Data

Yahoo! Front Page Today Module random bucket: tuning day 1 May 2009 (~4.7M events), evaluation 3-9 May 2009 (~36M events); only story-position clicks on F1 used to avoid exposure bias. User raw features >1000 binary, article ~100; reduced via bilinear LR + k-means (5 clusters) to 6-dim features (+ 36-dim outer product for hybrid), fit on Sept 2008 random data. Dataset: Yahoo! R6 (public via Yahoo Webscope, application required; not checked). (paper, Sec 5.2)

## 5. Evaluation and results

- Metric: relative CTR (algorithm CTR / random policy CTR), in a learning bucket (small, bandit explores) and deployment bucket (greedy using learned estimates). Replay on random-bucket logs, temporal split (tune on one day, evaluate next week). Single run, no confidence intervals; authors argue size makes it reliable. (paper, Sec 5.4-5.5)
- Baselines: random, omniscient context-free CTR (1.615), epsilon-greedy, UCB1, warm-start variants, segment (5 clusters) variants. Parameters (epsilon, alpha) tuned on the tuning day for every method, so baselines are tuned. (paper, Sec 5.5.1)
- Table 1 (100% data): epsilon-greedy 1.596 deploy / 1.326 learn; linucb hybrid 1.73 / 1.663 (+8.4% / +25.4%); linucb disjoint 1.795 / 1.647 (+12.5% / +24.2%); ucb 1.594 / 1.569. At 1% data: ucb 1.354 deploy, linucb hybrid 1.482 (+9.7% vs epsilon-greedy cell; abstract-level claim of 10.3% vs ucb in text), hybrid learn +27%. (paper, Table 1, Sec 5.5.2)
- Warm-start (offline model as prior) beat omniscient on tuning data but was unstable and UCB could not correct its initialisation bias; online-learning variants were therefore preferred and warm variants not run on evaluation data. (paper, Sec 5.5.1)
- Disjoint LinUCB ~ UCB(seg) because features are near-hard cluster memberships (85% of users have max membership >0.5). (paper, Fig 5)

## 6. Critical analysis

- Limitations (paper): small feature space for cost; replay needs uniform random logging and i.i.d. events; analysis of regret is sketched.
- Weaknesses I see (my take): only 6-dim pre-clustered features, so "linear" is mostly segment CTR; no CIs or multi-seed; metric is clicks (no long-term value); replay discards (K-1)/K of data and has high variance when K is large (Chapelle and Li make this point); static arm lifetime assumptions ignored; no interference between users (reasonable for news, not for scarce inventory).
- What would change my mind: a replication on a pool with larger K and richer features where LinUCB no longer beats tuned UCB/TS.

## 7. Relevance to my research

- Transfer to a housing marketplace (location, perishable inventory, interference): new listings are cold by definition and live briefly, which matches the editor-pool setting; the per-arm disjoint model with location-aware features would learn a listing's CTR/visit-request rate quickly; but listings are unique inventory (one tenant), so exposure is a rival resource and arms interfere, breaking the i.i.d. replay assumption; labels (lease/visit) are delayed and rare, so CTR-only bandit rewards may mislead.
- Roadmap: [Phase 11](../00-plan/roadmap.md#phase-11-exploration-bandits-and-reinforcement-learning).
- Hypotheses worth testing:
  1. Feature-sharing (hybrid) LinUCB beats per-listing UCB on new-listing time-to-first-N-impressions-quality when listing lifetime is short; prevents wasting exposure on the 1-2 weeks a listing is live.
  2. Replay estimates computed on a small uniform-random slice have unacceptable variance beyond K around 50 candidates per request; the fix is rejection or importance sampling (checks whether replay is usable for our candidate sets).
  3. Bandit rewards on early proxy (click/favorite) rank listings the same as delayed labels (visit request) only above some correlation threshold; below it exploration optimises the wrong target.

## 8. Related work

Chapelle and Li 2011 (Thompson sampling, [note](thompson-sampling-empirical.md)); DropoutNet ([note](dropoutnet.md)); Li et al. WSDM 2011 unbiased replay; Auer 2002 LinRel; epoch-greedy.

## Resources

[arXiv](https://arxiv.org/abs/1003.0146v2)

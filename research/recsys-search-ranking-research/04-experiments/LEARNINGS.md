# Learnings

What the toy experiments taught about architecture, separate from paper evidence. Every item is **synthetic-data evidence** and carries limits on transfer. Paper claims live in [02-paper-notes](../02-paper-notes/); cross-paper insights in [insights-and-open-questions.md](../01-foundations/insights-and-open-questions.md).

## Mechanisms (what I now understand)

- **logQ (E3.3).** In-batch negatives are drawn proportional to popularity, so popular items are over-penalised and an uncorrected softmax behaves like an *anti-popularity* ranker (full catalogue coverage, but below a home-city popularity list). logQ restores the true interaction distribution. It is a sampling-bias correction, not a debiasing knob: tail recall dropped to ~0 while overall recall rose from 0.103 to 0.282. The right p_j is the distribution the batch actually samples from: the batch-conditional version fixed cross-city ranking but was 9.6% worse in-city.
- **Cross layers (E4.1).** `x_{l+1} = x0 * (W x_l + b) + x_l` raises the polynomial degree by one per layer, and low-rank `W = U V^T` keeps it cheap. With smooth, low-order planted crosses a plain MLP matched DCN-V2 (about 5× the parameters), so the cross layer's edge was parameter efficiency, not accuracy. GBDT needed hand-made gap features (+0.023 NDCG@5) to express the cross.
- **Re-ranking (E8.2).** A re-ranker is only as good as its similarity. Gains grow with satiation strength and shrink with relevance noise. The calibrated arm won mostly because it used true categories. Demand balancing removes hot-item concentration but is pure cost unless the world has a capacity externality.
- **Interference (E9.1).** The treated arm shrinks the control arm's inventory, so user-side A/B overstates effects under scarcity. In the tightest regime the global effect was ≈0 while the user-side A/B showed a gain (ranker only reallocates matches). City-cluster randomization cut bias at a variance cost. CUPED reduced SD by only 1% and cannot touch bias. Interleaving always showed positive preference, even where the true effect was ~0.
- **Exploration (E11.1).** Randomised rules (Thompson) spread a batch across listings, deterministic rules pile onto one, which hurts under delay and demand caps. A content-based cold-start prior mattered more than the action rule. Offline replay is unbiased but only 1/K of logs match, so error grows ~sqrt(K).

## Surprises and corrections

- My reading of the Yi 2019 note ("logQ helps tails") was wrong in this toy: see E3.3. Insights #1–#2 in the insights file were corrected.
- E8.2's pre-registered circularity check (R4) came out just under its threshold (9.8% vs 10%): treat as weak evidence either way.
- E9.1's pre-registered supply regime had a true effect ≈0, so a tight-supply regime was added post hoc (labelled).
- E4.1's numeric-embedding control was confounded (the bucket MLP was worse than DCN even with no planted cross), so that hypothesis is inconclusive.

## Limits on transfer

All worlds are simulators I wrote: smooth low-order crosses, one satiation form, a single ranker-noise definition of treatment, popularity that is real signal, non-replenishing listings, short training. None of these results shows what happens on real logs. Several verdicts are one threshold away from flipping (E9.1 H1, E8.2 R4). Next steps worth doing: a tempered `alpha*logQ` arm and Zipf sweep (E3.3), a contextual-greedy control (E11.1), a PRM-style feature-parity control (E8.2, not built), better numeric embeddings (E4.1, post hoc).

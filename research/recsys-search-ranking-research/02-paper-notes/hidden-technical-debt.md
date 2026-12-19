# Hidden Technical Debt in ML Systems: a perspective on ML-specific maintenance cost

> Sculley, Holt, Golovin, Davydov, Phillips, Ebner, Chaudhary, Young, Crespo, Dennison (Google). *Hidden Technical Debt in Machine Learning Systems*. NeurIPS (NIPS) 28 (2015). [PDF](../papers/hidden-technical-debt-in-ml-systems.pdf) · Source: https://papers.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html · DOI/arXiv: none (no arXiv ID) · Code: none · Blog: none

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(blog)** = from a company post; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 10](../00-plan/roadmap.md#phase-10-production-recommender-systems)
- **Funnel stage**: serving / evaluation (system-level)
- **Status**: read (full text, 9 pages, text extracted from PDF; no figures beyond Fig. 1 box diagram)
- **Read on**: 2026-12-19

## 1. TL;DR

- **What**: A perspective paper (no experiments) that applies the technical-debt metaphor to ML systems and catalogs ML-specific debt. (paper)
- **Why it matters for recsys/search**: Recommenders are the canonical self-influencing, many-consumer, many-feature ML systems, so every debt category applies.
- **Main claim**: ML systems have a special capacity for hidden, compounding maintenance cost at the system level, which code-level refactoring does not address; tiny accuracy gains at large complexity cost are rarely wise. (paper, Sec. 1, 9)

## 2. Problem it solves

(paper) Building and deploying ML is fast and cheap but maintaining it is hard and expensive; classic software abstraction and testing do not carry over because ML is used exactly where behavior cannot be specified without external data.

## 3. Method

Not applicable (perspective paper). Argument structure (paper):
- **Boundary erosion (Sec. 2)**: Entanglement / CACE ("Changing Anything Changes Everything", applies to features, hyperparameters, sampling, thresholds); correction cascades (a model m' on top of m_a creates an improvement deadlock); undeclared consumers (visibility debt, hidden coupling and feedback loops).
- **Data dependencies (Sec. 3)**: unstable dependencies (signals from other models or lookup tables that change; mitigate with versioned copies, at the cost of staleness), underutilized dependencies (legacy, bundled, epsilon, correlated features; detect by leave-one-feature-out), static analysis of data dependencies (annotated feature management).
- **Feedback loops (Sec. 4)**: direct (model influences its own training data; mitigation: some randomization, isolate data) and hidden (two systems influence each other through the world).
- **Anti-patterns (Sec. 5)**: glue code (mature system maybe at most 5% ML code, 95% glue; Fig. 1), pipeline jungles, dead experimental code paths (Knight Capital $465M in 45 minutes cited), abstraction debt, smells (plain-old-data type, multiple-language, prototype).
- **Configuration debt (Sec. 6)**, **external-world changes (Sec. 7)**: fixed thresholds in dynamic systems, monitoring: prediction bias, action limits, upstream producers.
- **Other (Sec. 8)**: data testing, reproducibility, process management, cultural debt. **Conclusions (Sec. 9)**: diagnostic questions, e.g. "What is the transitive closure of all data dependencies?" and "Does improving one model or signal degrade others?"

## 4. Data

Not applicable (no datasets; evidence is the authors' experience at Google, anecdotal). No dataset to add.

## 5. Evaluation and results

Not applicable: no experiments, metrics, or baselines. Only quantitative statements are illustrative: "at most 5% machine learning code and at least 95% glue code" and the Knight Capital loss, both anecdotal/cited. (paper)

## 6. Critical analysis

- Limitations (paper): technical debt "does not provide a strict metric that can be tracked over time" (Sec. 9); paper offers awareness and questions, not novel methods.
- Weaknesses I see (my take): no measurement of any debt category; claims are untestable as stated. 2015 context (pre-TFX/feature stores); some mitigations (e.g., bandits for direct feedback loops) are dismissed on scalability grounds that have since changed.
- What would change my mind: empirical studies showing that teams adopting the listed practices (leave-one-out pruning, versioned signals) have lower incident rates or faster iteration.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/research-proposal.md) hypotheses: frames Phase 10 failure modes (skew, version coupling, stale embeddings) as debt categories.
- Transfer to a housing marketplace (location, perishable inventory, interference): (my take) Direct feedback loop is severe: the ranker decides which listings get exposure, hence which listings generate clicks and leads, and a unique unit rented after a few views leaves little to learn from; use exploration slots or logged propensities. Hidden loops: a search ranker, a price-suggestion model and a recommender email all shape the same demand, so improving one shifts the others' inputs (interference between models, on top of interference between users). Unstable data dependencies: geo/neighborhood embeddings, price-estimate models and market-demand features produced by other teams. Delayed labels make prediction-bias monitoring (Sec. 7) slow, so monitor input distributions and proxy labels.
- Hypotheses worth testing:
  - H1: Leave-one-feature-out on a trained ranker finds a non-trivial fraction of features whose removal changes NDCG by less than noise (null: every feature matters beyond noise). Why: each underutilized data dependency is future breakage risk.
  - H2: Freezing a versioned copy of an upstream signal (e.g., a price estimate) vs letting it update causes a measurable ranking regression on the day it updates. Why: quantifies "unstable data dependency" cost.

## 8. Related work

Predecessor workshop paper (SE4ML, NIPS 2014: "high-interest credit card of technical debt"); Bottou et al. 2013 counterfactual reasoning; [ML Test Score](ml-test-score.md) (operationalizes this paper's monitoring and data-testing points); [Monolith](monolith.md).

## Resources

- Local PDF: ../papers/hidden-technical-debt-in-ml-systems.pdf

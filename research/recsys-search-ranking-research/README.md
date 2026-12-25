# Recommender Systems & Search (Re)Ranking Research

**North star**: master the full discovery stack, from **retrieval → ranking → policy/re-ranking**, well enough to design, train, evaluate and ship recommender and search-ranking systems for a **two-sided marketplace** (housing is the running example), and to do research-grade work on its open problems.

- **Mastery track (months 0–9)**: rebuild every layer of a modern industrial stack on public data: classic CF → learning-to-rank → two-tower retrieval → sequential/multimodal user models → multi-task ranking → marketplace-aware re-ranking → trustworthy evaluation.
- **Research track (months 9+)**: one capstone question. Can a single sequential, multimodal model replace separate retrieval and search-ranking models *and* stay marketplace-aware (demand balancing, diversity), when judged with interference-corrected evaluation?

Details are in the [research proposal](./00-plan/research-proposal.md).

## Folder Layout

The numbered folders follow the research loop: **plan → learn → read papers → pick data → run experiments → log**.

| Folder / file | What goes here |
| --- | --- |
| [`00-plan/`](./00-plan/) | Proposal, roadmap and study guide. Defines the goals, phases and hypotheses |
| [`01-foundations/`](./01-foundations/) | Background primers: the recsys funnel and metrics, contrastive two-tower learning, marketplace recommendation |
| [`02-paper-notes/`](./02-paper-notes/) | One note per paper. Start from [`_template.md`](./02-paper-notes/_template.md) |
| [`03-data/`](./03-data/) | Dataset catalogue and notes on access, splits and preprocessing |
| [`04-experiments/`](./04-experiments/) | One file per experiment (`EX.Y-slug.md`). Start from [`_template.md`](./04-experiments/_template.md) |
| [`papers/`](./papers/) | Source PDFs. Each one should have a matching note in `02-paper-notes/` |
| [`research-log.md`](./research-log.md) | Dated log of progress, findings and next steps, newest first |

## Index

### 00-plan: What to do and why

| File | Purpose |
| --- | --- |
| [research-proposal.md](./00-plan/research-proposal.md) | Motivation, mastery and research goals, hypotheses, metrics and data |
| [roadmap.md](./00-plan/roadmap.md) | Phases 0–12 with concepts, readings, milestones, falsifiable experiments (EX.Y) and exit checks |
| [study-guide.md](./00-plan/study-guide.md) | For each roadmap phase: books, courses, foundational papers, engineering blogs and codebases to study |
| [practice-guide.md](./00-plan/practice-guide.md) | How to practice each phase: recall questions, from-memory drills, exit tests, tracker |

### 01-foundations: Background knowledge

| File | Purpose | Roadmap phase |
| --- | --- | --- |
| [recsys-funnel-and-metrics.md](./01-foundations/recsys-funnel-and-metrics.md) | Retrieval → ranking → policy, implicit feedback, offline metrics, splits and leakage | 0, 2, 9 |
| [industrial-recsys-architecture.md](./01-foundations/industrial-recsys-architecture.md) | Stage-by-stage design principles of a multi-stage stack (secondary-source structure, paper-checked) | 3, 4, 5, 7–10, 12 |
| [insights-and-open-questions.md](./01-foundations/insights-and-open-questions.md) | Cross-paper insights with confidence, open questions, POC gate decisions | all |
| [contrastive-two-tower-primer.md](./01-foundations/contrastive-two-tower-primer.md) | Two towers, InfoNCE, temperature, negatives, false-negative masking, collapse | 3, 5, 7 |
| [marketplace-recsys.md](./01-foundations/marketplace-recsys.md) | Two-sided markets: perishable inventory, congestion, demand balancing, interference in A/B tests | 8, 9 |

### 02-paper-notes: Paper deep dives

39 notes from the architecture pass (2026-12-19), grouped by first roadmap phase. **read** = full text seen, but check each note: many were read as extracted text without viewing figures; **skimmed** = partial text or HTML only; **skimmed (abstract only)** = no full text accessible, no local PDF. See [insights-and-open-questions.md](./01-foundations/insights-and-open-questions.md).

| Note | Paper | Status | Phase |
| --- | --- | --- | --- |
| [covington-2016-youtube-dnn](./02-paper-notes/covington-2016-youtube-dnn.md) | Covington 2016: YouTube two-stage DNN (candidate generation as extreme classification + watch-time ranking) | read | 3 |
| [ebr-facebook-search](./02-paper-notes/ebr-facebook-search.md) | Huang 2020: Embedding-based Retrieval in Facebook Search (unified embedding, hard mining, hybrid ANN) | read | 3 |
| [faiss-gpu](./02-paper-notes/faiss-gpu.md) | Faiss GPU: billion-scale similarity search with GPUs | read | 3 |
| [hnsw](./02-paper-notes/hnsw.md) | HNSW: Hierarchical Navigable Small World graphs for approximate nearest neighbor search | read | 3 |
| [mind](./02-paper-notes/mind.md) | MIND: multi-interest user vectors via capsule dynamic routing | skimmed | 3 |
| [pinnersage](./02-paper-notes/pinnersage.md) | PinnerSage: several medoid embeddings per user for retrieval | skimmed | 3 |
| [pinsage](./02-paper-notes/pinsage.md) | PinSage: random-walk graph convolutions for web-scale item embeddings | skimmed | 3 |
| [scann](./02-paper-notes/scann.md) | ScaNN: anisotropic (score-aware) vector quantization for maximum inner product search | read | 3 |
| [yi-2019-sampling-bias-two-tower](./02-paper-notes/yi-2019-sampling-bias-two-tower.md) | Yi 2019: logQ-corrected in-batch softmax for two-tower retrieval with streaming frequency estimation | read | 3 |
| [dcn-v2](./02-paper-notes/dcn-v2.md) | DCN V2: explicit low-rank cross layers, with tuned baselines | skimmed | 4 |
| [deepfm](./02-paper-notes/deepfm.md) | DeepFM: shared-embedding FM plus DNN for CTR | skimmed | 4 |
| [dlrm](./02-paper-notes/dlrm.md) | DLRM: Meta's reference embedding + dot-interaction recommender and its parallelism | skimmed | 4 |
| [practical-lessons-facebook-ads](./02-paper-notes/practical-lessons-facebook-ads.md) | Practical Lessons (Facebook): GBDT leaves + online LR for ad CTR | read | 4 |
| [qr-trick-compositional-embeddings](./02-paper-notes/qr-trick-compositional-embeddings.md) | QR trick: compositional embeddings from complementary partitions | read | 4 |
| [din](./02-paper-notes/din.md) | DIN: target-aware attention over user behaviors for CTR | read | 5 |
| [sasrec](./02-paper-notes/sasrec.md) | SASRec: self-attention for next-item sequential recommendation | read | 5 |
| [sim](./02-paper-notes/sim.md) | SIM: search-based lifelong user interest modeling for CTR | read | 5 |
| [esmm](./02-paper-notes/esmm.md) | ESMM: Entire Space Multi-Task Model for post-click conversion | read | 7 |
| [mmoe](./02-paper-notes/mmoe.md) | MMoE: Multi-gate Mixture-of-Experts for multi-task learning | skimmed (abstract only) | 7 |
| [ple](./02-paper-notes/ple.md) | PLE: Progressive Layered Extraction for multi-task recommendation | skimmed (abstract only) | 7 |
| [yang-es-dfm](./02-paper-notes/yang-es-dfm.md) | ES-DFM: delayed-feedback CVR with elapsed-time sampling and importance weights | read | 7 |
| [calibrated-recs](./02-paper-notes/calibrated-recs.md) | Calibrated Recs: KL-divergence calibration metric plus greedy submodular re-rank | skimmed | 8 |
| [fast-greedy-dpp](./02-paper-notes/fast-greedy-dpp.md) | Fast Greedy DPP: O(N^2 M) exact greedy MAP inference for diverse top-N lists | read | 8 |
| [prm](./02-paper-notes/prm.md) | PRM: Transformer re-ranker over the whole list with a pre-trained personalized vector | read | 8 |
| [agarwal-position-bias-harvesting](./02-paper-notes/agarwal-position-bias-harvesting.md) | Intervention Harvesting: position-bias propensities from logs of multiple rankers | read | 9 |
| [chapelle-interleaving](./02-paper-notes/chapelle-interleaving.md) | Chapelle et al.: large-scale validation of interleaved search evaluation | skimmed | 9 |
| [cuped](./02-paper-notes/cuped.md) | CUPED: variance reduction for online A/B tests using pre-experiment data | read | 9 |
| [joachims-propensity-svmrank](./02-paper-notes/joachims-propensity-svmrank.md) | Propensity SVM-Rank: unbiased learning-to-rank from position-biased clicks via IPS | read | 9 |
| [johari-two-sided-experiments](./02-paper-notes/johari-two-sided-experiments.md) | Johari et al.: bias of customer-side vs listing-side vs two-sided randomization | read | 9 |
| [cold-pre-ranking](./02-paper-notes/cold-pre-ranking.md) | COLD: compute-cost-aware, fully online deep pre-ranking | read | 10 |
| [hidden-technical-debt](./02-paper-notes/hidden-technical-debt.md) | Hidden Technical Debt in ML Systems: a perspective on ML-specific maintenance cost | read | 10 |
| [ml-test-score](./02-paper-notes/ml-test-score.md) | ML Test Score: a 28-test rubric for ML production readiness | read | 10 |
| [monolith](./02-paper-notes/monolith.md) | Monolith: collisionless embedding table plus minute-level online training | read | 10 |
| [dropoutnet](./02-paper-notes/dropoutnet.md) | DropoutNet: input dropout on preference embeddings to handle cold start | read | 11 |
| [linucb](./02-paper-notes/linucb.md) | LinUCB: contextual-bandit news recommendation with unbiased offline replay | read | 11 |
| [thompson-sampling-empirical](./02-paper-notes/thompson-sampling-empirical.md) | Thompson sampling: empirical evaluation on simulation, ads and news | read | 11 |
| [hstu](./02-paper-notes/hstu.md) | HSTU: trillion-parameter sequential transducers for generative recommendation | skimmed | 12 |
| [onerec](./02-paper-notes/onerec.md) | OneRec: single generative model replacing the retrieve-then-rank cascade | skimmed | 12 |
| [tiger](./02-paper-notes/tiger.md) | TIGER: generative retrieval with semantic IDs | skimmed | 12 |

### 03-data: Datasets

| File | Purpose |
| --- | --- |
| [datasets.md](./03-data/datasets.md) | Public recsys / LTR / search / marketplace datasets, which phase uses each, and split recipes |

### 04-experiments: Experiments

| Experiment | Question | Verdict |
| --- | --- | --- |
| [E7.0](./04-experiments/E7.0-mini-recsys-poc.md) | Does a toy rebuild of a geo → sequential two-tower → search head → policy stack reproduce its design claims on synthetic data? | Search head beats GBDT and the policy trade-off holds; geo, sequence and city-batch ablations did **not** help at toy scale |
| [E3.3](./04-experiments/E3.3-logq-two-tower/README.md) | Does logQ boost the tail under city-grouped batches? | Rejected: logQ restores the interaction distribution, not exposure (toy) |
| [E4.1](./04-experiments/E4.1-crosses-vs-gbdt/README.md) | Do DCN V2 / DLRM crosses beat an MLP and close the gap to GBDT? | DCN ≈ MLP; GBDT with gap features is the bar (toy) |
| [E8.2](./04-experiments/E8.2-diversity-rerankers/README.md) | Which re-ranker wins on ground-truth slate utility? | Not supported overall; depends on similarity and satiation (toy) |
| [E9.1](./04-experiments/E9.1-interference-sim/README.md) | Which A/B design recovers the true global effect under shared inventory? | Customer-side biased under scarcity; CUPED no help (toy) |
| [E11.1](./04-experiments/E11.1-exploration-bandits/README.md) | Does exploration pay off for retiring, cold-start listings? | Thompson + cold-start prior beat greedy; replay error ~ sqrt(K) (toy) |

Index and learnings: [04-experiments/README.md](./04-experiments/README.md), [LEARNINGS.md](./04-experiments/LEARNINGS.md). All five are synthetic learning prototypes.

## Suggested Reading Order

1. [research-proposal.md](./00-plan/research-proposal.md): the goal
2. [recsys-funnel-and-metrics.md](./01-foundations/recsys-funnel-and-metrics.md): the core mental model
3. [roadmap.md](./00-plan/roadmap.md): North Star, Concept Dependency Map, Hypothesis Ladder
4. Work through each roadmap phase together with the matching [study-guide.md](./00-plan/study-guide.md) section
5. Use the other foundations notes and [datasets.md](./03-data/datasets.md) as references when a phase calls for them

## Conventions

- **New paper**: put the PDF in `papers/` (kebab-case title), copy `02-paper-notes/_template.md`, link the note from the roadmap phase it serves, and add a row to the index above.
- **New experiment**: copy `04-experiments/_template.md` to `EX.Y-slug.md` using the roadmap's experiment ID. Write the hypothesis, null and success criterion **before** running.
- **Claims**: tag statements as **(paper)**, **(code)**, **(blog)** or **(my take)**.
- **Every session**: add an entry to [research-log.md](./research-log.md) covering what I did, what I learned and what comes next.
- **Links**: use relative links (`../00-plan/roadmap.md#...`) so they keep working in previews and on GitHub.
- **Public repo**: only public papers, blogs and datasets go here. Never commit employer-internal code, metrics, A/B results or data.

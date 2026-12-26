# Foundations: biology, statistics and ML for the multimodal cfDNA thesis

This folder is a **separate foundations track**. It builds the knowledge the [multimodal diagnostic proposal](../virtual-cell-research/00-plan/proposals/multimodal-diagnostic-proposal.md) assumes, and it is the prerequisite layer under the [virtual-cell practice guide](../virtual-cell-research/00-plan/practice-guide.md). The research thread then *reuses* it.

| File | What it is |
| --- | --- |
| [biology.md](./biology.md) | Nine biology nodes (B0 to B8), from a high-school refresher to cfDNA, cancer, proteomics and cell types |
| [ml-and-statistics.md](./ml-and-statistics.md) | Eight nodes (M1 to M8): the statistics and ML a production-ML background does not usually cover |
| this README | How the graph was derived, the weekly schedule, how to study a node, how to measure progress |

Learning-science background: [effective learning](../learning/effective-learning.md), [card craft](../learning/memory-systems-and-card-craft.md), [daily practice](../craft-of-research/practicing-research.md).

## Why separate, and how the research still gets the benefit

- Mastery needs prerequisites in place first. A cfDNA paper uses chromatin, sequencing, statistics and deep learning at once; one shaky layer turns reading into memorizing phrases.
- Starting from high-school biology, you are a novice there. Novices learn best from explanations and worked examples, then retrieval. Open-ended research suits the fluent.
- You do **not** wait until the track is done. Every node ends with a **bridge task**: read a specific paper note or proposal section with the new knowledge and correct or extend it. That is the reuse, and it also produces public notes.
- When a paper needs something outside the graph, write a one-page stub, add a node later, and keep going.

## Reverse-engineering the goal

Method: take each part of the proposal, write what you must be able to *do* to run or defend it, then back-chain to the nodes that give you that ability. Node names refer to [biology.md](./biology.md) (B) and [ml-and-statistics.md](./ml-and-statistics.md) (M).

| Proposal part | You must be able to | Nodes |
| --- | --- | --- |
| **E0** planted tumor signal in healthy cfDNA | Simulate methylation and fragment-length data at a known tumor fraction; reason about detection limits; build a batch effect that reverses | B2, B3, B4, M1, M3, M5 |
| **E1** random vs cross-cohort validation | Split by patient and cohort; run batch-, center- and age-only controls; report sensitivity at fixed specificity with honest intervals | B4, M1, M2, M3 |
| **E2** fusion across views | Build stacking and concatenation correctly (no leakage); know what cfRNA and protein measure and how they differ from cfDNA | B6, B7, M4 |
| **E3** interpretability | Probe, use sparse autoencoders, intervene; know the biology the probes target (nucleosomes, motifs, tissue-of-origin methylation) | B3, B4, B8, M7 |
| **E4** transfer across cancer types and centers | Know why cancers differ and which signals should be shared; know ancestry and population structure | B1, B5, M3 |
| **C1** Brazilian context (descriptive) and **FW1** clinical partner | PPV at screening prevalence; staging; public-health data | B5, M2 |
| **FW2** sequence encoders (future) | Explain what a DNA language model sees in a 100-200 bp fragment; build the strong hand-crafted baselines; use multiple-instance learning | B2, B3, B4, M4, M6 |
| **FW3** single-cell bridge (future) | Know cell types of blood and tissues, methylation atlases, deconvolution | B8, B6, M5 |
| Reading the 40+ paper notes | Parse every term in a methods section | all |

Reading of the table: B0 to B4 and M1 to M3 are on the **critical path** for E0/E1 (months 1 to 12 in the proposal). B5 to B7, M4, M5 come before E2. M6 and M7 come before FW2/E3. B8 comes before FW3. This ordering is the schedule below.

## How the order was chosen

1. Biology first, because it starts near zero. Nodes B0 to B4 are the minimum viable path.
2. ML and statistics nodes are scheduled by *when the thesis needs them*, not by textbook order, because your base is strong.
3. Each ML node starts with a **cold audit**: take its recall questions closed-book. At 85% or more, skip the node and only keep its build task.

## Weekly schedule (about 8 hours)

| When | Time | What |
| --- | --- | --- |
| Mon, Tue, Thu | 1h | **Biology** node: 10 min review (cards), 40 min learn or solve, 10 min cards and log |
| Wed | 1h | **ML/statistics** node, same shape |
| Fri | 1h | Research thread: bridge task or paper note, using the latest node |
| Sat or Sun | 3h | 1h foundations (exit test, or the node's build task) plus 2h research thread |

That is about 5h foundations (3h biology, 2h ML) and 3h research. Move the balance toward research as nodes get mastered. The first two nodes set your real pace; re-estimate all hour guesses after node 2 (they are my estimates, not measured values).

### How to study one node

1. **Cold test first** (10 min): attempt the recall questions without reading. The misses tell you where to focus. Failing is expected; it still helps learning more than rereading.
2. **Learn**: read or watch with a question in mind. Stop each section and write 5 to 10 lines from memory before moving on.
3. **Draw or derive**: biology gets diagrams drawn from memory (pathways, workflows). Statistics gets derivations and simulations.
4. **Build**: the node's small computational task. Use *tweak and predict*: write the expected result before running.
5. **Cards**: follow the [card checklist](../craft-of-research/templates/card-checklist.md). Understand first, one idea per card, 5 to 20 per source, at most 5 new cards a day. Image cards (a labeled diagram with a missing part) are useful in biology.
6. **Exit test** (below), then the **bridge task**.

### Exit test (same for every node)

All three parts pass, or you go back to the weakest part:

- **Recall:** at least 85% of the node's questions closed-book on the first attempt.
- **Explain:** a plain-language explanation of the "You can" statements, to a smart ML engineer who knows no biology (write it, or dictate it and have an AI question you).
- **Transfer:** the node's real-paper or real-data task, done without help.

Retake the recall set after **30 days**. Passing the first time but dropping below 80% at day 30 means the node goes back into review, not forward.

## Measuring progress

| What | How often | Signal |
| --- | --- | --- |
| Nodes started and mastered | weekly | The progress tables at the end of each file |
| Exit-test scores at day 0 and day 30 | per node | Retention, the real measure |
| Calibration | per build task | Prediction written before the run vs result |
| Cold quarterly test | every 3 months | Redo a fixed sample of recall questions from all mastered nodes |
| Bridge tasks done | per node | Each should produce one corrected or extended note |
| Thesis-readiness checks | milestones | See below |

### Thesis-readiness checks

Do these without notes; each is a 10 to 15 minute explanation or write-up.

1. **After B4:** explain why cfDNA fragments peak near 167 bp, why tumor-derived fragments tend to be shorter, why the tumor fraction in early disease is small, and why most cfDNA is not from the tumor.
2. **After M3 and M5:** write the design of E0 on one page, including the reversed batch effect and the decision rule.
3. **After M2:** compute the positive predictive value of a test with given sensitivity and specificity at a screening prevalence, and say what it means for a published result.
4. **After B7:** explain what an Olink value (NPX) is and why a plasma proteomics study cannot be compared across platforms like a count.
5. **After M7 and B8:** state the "decodable, not used" claim rule and name one probe, one intervention and one confounder test for a given feature.

## What the sources are, and caveats

- Resources named in the nodes come from my general knowledge of the field, plus what the repo already holds (`books/`, `courses/`). Editions, availability and cost are **unchecked**; verify before you buy or plan around one.
- Biology answers in the recall sections come from general knowledge and are marked as such. Numbers marked "about" are approximate. An independent reviewer checked them from general knowledge (no lookups) and found no wrong numbers or citations, only wording fixes, which are applied; that is not the same as a textbook check, and a textbook is the final authority; when a question and a textbook disagree, trust the textbook and fix the file.
- The existing summaries in [`01-foundations/`](../virtual-cell-research/01-foundations/biology-of-the-cell.md) were written as reading aids for the paper notes, not as mastery material. Use them after you have attempted a node, as a map of how the pieces connect to the virtual-cell work.
- Beyond the thesis path (immunology, perturbation tools, pharmacology, spatial biology) is intentionally left for later; see the last section of [biology.md](./biology.md).

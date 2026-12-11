# The Craft of ML Research

Start with a question whose answer would change what someone believes or does. Pick an ambitious destination, then design a small experiment that can change your mind about how to get there.

## Crafting a research topic

Move from a broad topic to a focused question, then ask **“So what?”** If neither a positive nor a negative answer would change a decision or clarify an important uncertainty, narrow or replace the question.

1. **Topic:** I am studying ___.
2. **Question:** Because I want to find out whether or how ___.
3. **Significance:** In order to help ___ understand or decide ___.

For example, “transformers for recommendation” is a topic. “Does modeling item order improve next-item ranking over an order-agnostic baseline under a chronological split?” is a question. The answer helps a recommender team decide whether the evidence justifies the added complexity of a sequence model. A null result would still help answer that question within the tested setting.

## Choose a direction worth pursuing

- **Start with a capability or a gap in understanding.** Schulman distinguishes idea-driven work (“can I improve this method?”) from goal-driven work (“what capability is missing, and what prevents it?”). Use the goal to decide which methods to try. Keep the specific testbed separate from what you hope will transfer to other settings.
- **Look for recurring confusion.** Nielsen distinguishes solving a well-posed problem from creating a better problem to solve. Survey the literature for inconsistent definitions, incomparable metrics, or results that change across settings. A clean comparison or a clearer formulation can matter more than a technically difficult model.
- **Test the upside and the timing.** Khattab asks why the problem matters now, how much room there is to improve (**headroom**), and how many downstream problems would benefit (**fanout**). Write down who would use the result and what it would let them do. Treat projected impact as a hypothesis, not a guarantee.
- **Think two steps ahead.** Identify the obvious approach and where it is likely to break once people adopt it. Test that limitation early. The obvious approach still makes a good baseline.
- **Build your own taste instead of chasing what is hot.** Hot areas push toward obvious work and raise the risk of being scooped. Start from questions you are curious about, whether or not they are listed as open problems; scrutinizing existing ideas often reveals what a paper left unexplained (Noukhovitch, Zhang).
- **Pick a problem that probably won't work.** If you can already see how to solve it, it is not ambitious enough (Mireshghallah). Pair it with the small, tractable steps described below so a failure still teaches you something.
- **Treat being scooped as information, not a verdict.** Read the competing work closely: gaps usually remain, and one often gives you a sharper angle. Hold ideas loosely, since fast progress can make a whole direction obsolete (Brand).

Sources: [Schulman][schulman], [Nielsen][nielsen], [Khattab][khattab], [Lambert's guide][lambert-guide] (Noukhovitch, Zhang, Mireshghallah, Brand).

## Run the smallest experiment that can change your mind

Schulman recommends climbing toward ambitious goals in small steps; Khattab recommends finding a version of the problem with a short feedback loop. In ML, that means:

1. **State the hypothesis and its nearest alternative.** For example: “The gain comes from event order” versus “The gain comes from seeing more recent items.”
2. **Name what would change your mind before running.** Choose the evaluation split, primary metric, strong simple baseline, and the result that would make you continue or revise. Use the same candidate set and evaluation rules across models. Keep the final test set separate from exploratory decisions.
3. **Get the pipeline working on a small case.** Inspect examples and splits, reproduce a known baseline, and verify that the model can overfit a tiny training batch. These checks are evidence that the experiment can run, not evidence that the hypothesis is true.
4. **Change the factor that separates the explanations.** To test order, compare the same architecture with ordered versus shuffled histories while keeping the observed items and split fixed. Keep a recency baseline to check whether a cheaper explanation suffices. Investigate when the difference disappears before scaling up.
5. **Decide: continue, reformulate, or park.** A first failed run may expose a bug or a bad formulation; check those before giving up. If the experiment is sound and the core assumption keeps failing, record the boundary of the result and move on. Keep tempting ideas in a backlog so novelty alone doesn't reset the project.

Sources: [Schulman][schulman], [Khattab][khattab], [Nielsen][nielsen]. The recommender example and evaluation checks are applications of their advice.

## Keep a research log and develop research taste

- **Each research session:** Record the question, prediction, run details (data and split, configuration, commit, seed), observations, interpretation, and next test. Keep failed runs and unexpected behavior; separate what you observed from why you think it happened.
- **Every one or two weeks:** Review the log for findings, new ideas, code progress, and unanswered questions. Ask what changed your mind, what previous lead you didn't follow up, and what one experiment would resolve the most consequential uncertainty.
- **Make time to read deeply and test your taste.** Skim broadly to map a field, but read a few pivotal papers closely. For each, ask what it enabled, which assumptions it depended on, and why apparently promising alternatives didn't stick. Bring a specific claim or failure case to a colleague or reading group and ask them to challenge your explanation.
- **Build a sustainable mix of work.** Pair an ambitious direction with tractable steps that produce value even if the main idea fails: a strong baseline, a clean benchmark, or clear notes on a confusing area. Protect time for skills that will pay off across projects, not just for the current run.
- **Go deep in a narrow niche first.** Read papers closely, question their claims, and look for contradictions in the literature. Depth is what produces a real contribution; breadth can come later, and AI models lower the cost of getting started (Lambert).
- **Treat the repetitive work as the work.** Reading, derivations, reimplementations, failed experiments, and close reading of examples build the intuition you cannot shortcut. Many strong PhD students publish little in their first years (Mireshghallah).
- **Use toy models.** Interesting experiments run on a laptop, so lack of compute is rarely a reason to wait (Vinitsky). This is the "smallest experiment" idea applied to resources.

Sources: [Schulman][schulman], [Nielsen][nielsen], [Lambert's guide][lambert-guide] (Mireshghallah, Vinitsky).

## Make the work useful beyond the paper

Khattab's advice focuses on open-source research impact: invest in a coherent project, with papers as milestones. When a result is useful to others, give it a home they can actually build on.

- **Explain the claim first.** Say what changed, what evidence supports it, when the obvious alternative is sufficient, and where the result does not apply.
- **Make it runnable, useful, and easy to try.** For a benchmark, document the split and metrics, provide a baseline and a small quickstart, and show how to evaluate a new model. A repository that reproduces your results and an artifact someone else can adapt are different milestones.
- **Use feedback to choose the next question.** Share early when the artifact is usable. Look for independent reruns, unexpected uses, and failure cases. Turn what you learn into the next experiment or release rather than starting an unrelated project by default.
- **Optimize for adoption.** The best work does not always win best paper, but it often gets adopted. Favor ideas others can pick up simply and that change how people see a tool or method (Carr, Lambert).
- **Spend real time presenting.** Implementation is cheap now, so a project that is not well rounded has no excuse. Presenting ideas, results, and products clearly is part of the work (Soldaini).

Sources: [Khattab][khattab], [Lambert's guide][lambert-guide] (Carr, Soldaini).

## Use coding agents without outsourcing judgment

Agents make first drafts of code cheap, so your value shifts to knowing what to ask for and whether the result is right.

- **Learn the fundamentals and the agent workflow.** Fundamentals let you ask good questions, develop taste, and steer; agent workflows automate tedious work so you are not left behind (Raschka).
- **Match rigor to stakes.** Quick and sloppy is fine for one-off probes and proofs of concept. Code or data changes that feed a high-stakes run need careful verification, and the last 5 to 20 percent that agents do poorly is what shows who did the real work (Lo, Soldaini).
- **Know your whole experimental stack.** For example, a post-training researcher should know how data becomes tokens and what the code does at each abstraction layer. That knowledge comes from fixing bugs at every layer (Lambert).
- **Never send slop.** This covers code, emails, and paper text. If AI helped, say how it was used and how to read the output (Lambert).
- **Don't settle at the first good result.** Anticipate the questions others will ask and close the remaining uncertainties before you share (Lambert).

Sources: [Lambert's post][lambert-post], [Lambert's guide][lambert-guide] (Raschka, Lo, Soldaini).

## Find your people and be seen

The bottleneck for newcomers is usually persistence and social connection, not technical skill. This advice is survivorship-biased and tuned to one author's style (fast writing, a large audience), so use it to design your own experiments rather than as a recipe.

- **Build in public.** Write posts, publish repositories, and investigate open artifacts. Building tests your understanding in a way reading alone does not, even when few people see the work.
- **Explain what you built from scratch, as to a beginner.** It is mostly for your own learning (Trask).
- **Find a community.** Research is not solo work, and the months to years before you are noticed are easier with peers. At a university, start with local researchers. Start collaborations, ask people for advice or discussion (most are kind), and organize visiting talks, which expose gaps in your knowledge (Pyatkin, Carr).
- **Make cold emails give something.** Offer an idea so the recipient has a reason to reply. It is rarely taught and underused; practice it.
- **Plan for a long horizon.** Even once outreach or open-source work lands, noticing may take 6 to 12 months. Distribution compounds, but it can wait: for a PhD, start around the end of year two and focus on research and skills first.
- **Normalize stress that pays off.** Grades and award chasing loom large early and matter little later; effort on your narrative, research statement, and talks pays off (Mireshghallah).

Sources: [Lambert's post][lambert-post], [Lambert's guide][lambert-guide] (Trask, Pyatkin, Carr, Mireshghallah).

## Self-check: signs you are no longer new

Score yourself honestly, and gather evidence for each:

1. I never send slop, and I disclose how I used AI.
2. I can explain my area clearly out loud within a few minutes.
3. I can trace my experiment from raw data to output across every layer.
4. I resolve the open uncertainties instead of stopping at the first result.

Source: [Lambert's post][lambert-post] (his hiring signals).

## Sources

- [John Schulman, *An Opinionated Guide to ML Research*][schulman]
- [Omar Khattab, *On Impactful AI Research*][khattab]
- [Michael A. Nielsen, *Principles of Effective Research* (PDF)][nielsen]
- [Nathan Lambert, *Advice for new people in ML*][lambert-post]
- [Nathan Lambert, *Advice for New in ML* (guide with advice from 11 researchers)][lambert-guide]

Pending review: LinkedIn showed a sign-in page for both [the first post](https://www.linkedin.com/feed/update/urn:li:activity:7533217096500158466/) and [the second post](https://www.linkedin.com/feed/update/urn:li:activity:7532099335522566145/). This guide does not yet include ideas from those posts.

[schulman]: https://joschu.net/blog/opinionated-guide-ml-research.html
[khattab]: https://github.com/okhat/blog/blob/main/2024.09.impact.md
[nielsen]: https://aykuterdem.github.io/resources/principles-of-effective-research.pdf
[lambert-post]: https://www.interconnects.ai/p/advice-for-new-people-in-ml
[lambert-guide]: https://natolambert.com/guides/new-in-ml

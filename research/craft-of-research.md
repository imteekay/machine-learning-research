# The Craft of ML Research

Start with a question whose answer would change what someone believes or does. Pick an ambitious destination, then design a small experiment that can change your mind about how to get there.

## Crafting a research topic

Move from a broad topic to a focused question, then ask **“So what?”** If neither a positive nor a negative answer would change a decision or clarify an important uncertainty, narrow or replace the question.

1. **Topic:** I am studying ___.
2. **Question:** Because I want to find out whether or how ___.
3. **Significance:** In order to help ___ understand or decide ___.

For example, “transformers for recommendation” is a topic. “Does modeling item order improve next-item ranking over an order-agnostic baseline under a chronological split?” is a question. The answer helps a recommender team decide whether the evidence justifies the added complexity of a sequence model. A null result would still help answer that question within the tested setting.

**Why this comes first:** choosing the problem is most of the contribution (Welsh says "at least 80%", Jakobsson "more than half": identify exactly what the problem is). A perfect answer to the wrong question is wasted.

## Choose a direction worth pursuing

- **Pick a problem that is important and has a reasonable attack.** Hamming: if you do not work on important problems, you are unlikely to do important work, but importance alone is a wish without a way in. Set aside regular time to think about what is important in your field, and adjust a problem until it is both solvable and still important (Hamming, Karpathy).
- **Do real stuff.** Solve a problem someone else cares about (Patterson). This extends the “So what?” test.
- **Start with a capability or a gap in understanding.** Schulman distinguishes idea-driven work (“can I improve this method?”) from goal-driven work (“what capability is missing, and what prevents it?”). Use the goal to decide which methods to try. Keep the specific testbed separate from what you hope will transfer to other settings.
- **Look for recurring confusion.** Nielsen distinguishes solving a well-posed problem from creating a better problem to solve. Survey the literature for inconsistent definitions, incomparable metrics, or results that change across settings. A clean comparison or a clearer formulation can matter more than a technically difficult model.
- **Test the upside and the timing.** Khattab asks why the problem matters now, how much room there is to improve (**headroom**), and how many downstream problems would benefit (**fanout**). Write down who would use the result and what it would let them do. Treat projected impact as a hypothesis, not a guarantee.
- **Think two steps ahead.** Identify the obvious approach and where it is likely to break once people adopt it. Test that limitation early. The obvious approach still makes a good baseline.
- **Treat taste as a habit.** Taste is knowing which node in the map of research directions has leverage, and the map changes whenever a new technique or result lands, so re-read it then (Ying). You build taste by finishing projects and by getting feedback (Patterson), not by chasing what is hot. Hot areas push toward obvious work and raise the risk of being scooped. Start from questions you are curious about; scrutinizing existing ideas often reveals what a paper left unexplained (Noukhovitch, Zhang).
- **Think bigger than feels comfortable.** Thinking 10x bigger often forces a better approach (Karpathy). Pick a problem that probably won't work (Mireshghallah), and pair it with the small steps below so a failure still teaches you something.
- **Keep a portfolio of short projects.** You learn per project, not per year, and a doomed project is better discovered early (Patterson). Run a few in parallel and expect about half to fail; document the failures (Jakobsson, Stearns).
- **Treat being scooped as information, not a verdict.** Read the competing work closely: gaps usually remain, and one often gives you a sharper angle. Hold ideas loosely, since fast progress can make a whole direction obsolete (Brand).

Sources: [Schulman](https://joschu.net/blog/opinionated-guide-ml-research.html), [Nielsen](https://aykuterdem.github.io/resources/principles-of-effective-research.pdf), [Khattab](https://github.com/okhat/blog/blob/main/2024.09.impact.md), [Lambert's guide](https://natolambert.com/guides/new-in-ml) (Noukhovitch, Zhang, Mireshghallah, Brand), [Hamming](http://www.cs.virginia.edu/~robins/YouAndYourResearch.html), [Karpathy](http://karpathy.github.io/2016/09/07/phd), [Patterson](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf), [Ying](https://kejunying.com/blog/research-taste), [Welsh](http://matt-welsh.blogspot.my/2012/03/do-you-need-phd.html), [Jakobsson](http://www.markus-jakobsson.com/advice-for-students-and-junior-researchers), [Stearns](http://stearnslab.yale.edu/some-modest-advice-graduate-students).

## Run the smallest experiment that can change your mind

Schulman recommends climbing toward ambitious goals in small steps; Khattab recommends finding a version of the problem with a short feedback loop. In ML, that means:

1. **State the hypothesis and its nearest alternative.** For example: “The gain comes from event order” versus “The gain comes from seeing more recent items.” Use intuition to ask questions, not to answer them (Ousterhout, in Patterson).
2. **Name what would change your mind before running.** Choose the evaluation split, primary metric, strong simple baseline, and the result that would make you continue or revise. Use the same candidate set and evaluation rules across models. Keep the final test set separate from exploratory decisions. If nothing could prove you wrong, nothing can prove you right (Patterson).
3. **Get the pipeline working on a small case.** Inspect examples and splits, reproduce a known baseline, and verify that the model can overfit a tiny training batch. These checks are evidence that the experiment can run, not evidence that the hypothesis is true. Small, even “dumb” benchmarks are often surprisingly valuable (Shen).
4. **Change the factor that separates the explanations.** To test order, compare the same architecture with ordered versus shuffled histories while keeping the observed items and split fixed. Change one factor per experiment, so the result has one explanation. Keep a recency baseline to check whether a cheaper explanation suffices. Investigate when the difference disappears before scaling up. Test the riskiest assumption first (Sakana).
5. **Decide: continue, reformulate, or park.** A first failed run may expose a bug or a bad formulation; check those before giving up. If the experiment is sound and the core assumption keeps failing, record the boundary of the result and move on. For each subproblem, write the likely failure modes and a fallback in advance (Stearns). Keep tempting ideas in a backlog so novelty alone doesn't reset the project.
6. **Keep the solution simple and explain the phenomenon.** Innovate at a few chosen points and stay standard elsewhere; the best results look obvious in retrospect, and complexity costs design, debug and test time (Patterson). Don't build elaborate machinery on shaky ideas (Stearns). Produce a phenomenon, then explain it; numbers and hacking without a principle are not a contribution (Kung, quoting Simon).
7. **Report so others can reproduce.** If others can't get your numbers, you can't convince them. Benchmarks shape a field: a good one accelerates progress, a bad one misleads it (Patterson).

Sources: [Schulman](https://joschu.net/blog/opinionated-guide-ml-research.html), [Khattab](https://github.com/okhat/blog/blob/main/2024.09.impact.md), [Nielsen](https://aykuterdem.github.io/resources/principles-of-effective-research.pdf), [Patterson](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf), [Kung](http://www.eecs.harvard.edu/htk/phdadvice), [Stearns](http://stearnslab.yale.edu/some-modest-advice-graduate-students), [Shen](https://blog.shenjiasi.com/20190527.html), [Sakana guide](https://pub.sakana.ai/Unofficial_Guide). The recommender example and evaluation checks are applications of their advice.

## Read papers deliberately

Reading is a skill that is rarely taught, and a researcher spends hundreds of hours a year on it (Keshav). Use passes instead of reading front to back.

1. **Pass 1 (5 to 10 minutes):** title, abstract, introduction, section headings, conclusion, references. Answer the five Cs: **Category** (what kind of paper), **Context** (what it relates to), **Correctness** (are the assumptions valid), **Contributions**, **Clarity**. Many papers should stop here.
2. **Pass 2 (about an hour):** read carefully but skip proofs. Study the figures: axes labeled, error bars present, conclusions supported. Mark unread references. You should be able to summarize the paper and its evidence to someone else.
3. **Pass 3 (4 to 5 hours for a beginner, about 1 for an expert):** virtually re-implement the paper under the same assumptions, then compare with the real one. The differences reveal its innovations and its hidden failings. Note ideas for future work.

- **Literature survey recipe (Keshav):** find 3 to 5 recent papers, read their related-work sections, note shared citations and repeated authors, scan recent proceedings of the top venues, and iterate until the same key papers keep appearing. Organize the survey by theme and include work that contradicts your view; a survey that starts every paragraph with an author’s name is a list, not a synthesis (U Toronto).
- **Think, not only read.** Keep a notebook with ideas and the assumptions of each paper (Kung). Read the things you are supposed to know (Shen). A paper is a crystallized idea; you can’t be too dumb to read one (Bernstein).
- **Trade-off:** Jakobsson suggests sketching your own ideas for a few days before reading related work so you don’t copy it; Keshav and Kung want you to know the frontier first. A reasonable compromise: sketch first, then read.
- **Be your own reviewer.** The same one-pass reading will happen to your own paper (see below).

Sources: [Keshav](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf), [Kung](http://www.eecs.harvard.edu/htk/phdadvice), [Jakobsson](http://www.markus-jakobsson.com/advice-for-students-and-junior-researchers), [Bernstein](http://michaelrbernste.in/2014/10/21/should-i-read-papers.html), [Klein](https://organizationsandmarkets.com/2010/08/31/how-to-read-an-academic-article), [U Toronto](http://www.writing.utoronto.ca/advice/specific-types-of-writing/literature-review), [Shen](https://blog.shenjiasi.com/20190527.html).

## Keep a research log and develop research taste

- **Each research session:** Record the question, prediction, run details (data and split, configuration, commit, seed), observations, interpretation, and next test. Keep failed runs and unexpected behavior; separate what you observed from why you think it happened.
- **Every one or two weeks:** Review the log for findings, new ideas, code progress, and unanswered questions. Ask what changed your mind, what previous lead you didn't follow up, and what one experiment would resolve the most consequential uncertainty.
- **Finish what you start.** People count the projects you finish, not those you start. Every successful project hits an unglamorous phase of making it work, and finishing is how taste forms. When a project runs late, cut scope rather than add people (Patterson).
- **Be tenacious without burning out.** Do something every day that moves you toward done (Azuma). Sprint-then-crash cycles cost more than they give (Yang); rest is part of the work (Jakobsson).
- **Expect to feel stupid.** Research is hard, and floundering and failing are how you become a good researcher (Regehr, Yang). Count invisible progress: an unproductive stretch can build skills for the next one (Shen).
- **Make time to read deeply and test your taste.** Skim broadly to map a field, but read a few pivotal papers closely. For each, ask what it enabled, which assumptions it depended on, and why apparently promising alternatives didn't stick. Bring a specific claim or failure case to a colleague or reading group and ask them to challenge your explanation.
- **Build a sustainable mix of work.** Pair an ambitious direction with tractable steps that produce value even if the main idea fails: a strong baseline, a clean benchmark, or clear notes on a confusing area. Protect time for skills that will pay off across projects, not just for the current run.
- **Go deep in a narrow niche first.** Read papers closely, question their claims, and look for contradictions in the literature. Depth is what produces a real contribution; breadth can come later, and AI models lower the cost of getting started (Lambert).
- **Treat the repetitive work as the work.** Reading, derivations, reimplementations, failed experiments, and close reading of examples build the intuition you cannot shortcut. Many strong PhD students publish little in their first years (Mireshghallah).
- **Use toy models.** Interesting experiments run on a laptop, so lack of compute is rarely a reason to wait (Vinitsky). This is the "smallest experiment" idea applied to resources.

Sources: [Schulman](https://joschu.net/blog/opinionated-guide-ml-research.html), [Nielsen](https://aykuterdem.github.io/resources/principles-of-effective-research.pdf), [Lambert's guide](https://natolambert.com/guides/new-in-ml) (Mireshghallah, Vinitsky), [Patterson](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf), [Azuma](http://www.cs.unc.edu/~azuma/hitch4.html), [Regehr](https://blog.regehr.org/archives/743), [Yang](http://jxyzabc.blogspot.my/2012/02/life-of-academic-explained.html), [Shen](https://blog.shenjiasi.com/20190527.html), [Jakobsson](http://www.markus-jakobsson.com/advice-for-students-and-junior-researchers).

## Make the work useful beyond the paper

Khattab's advice focuses on open-source research impact: invest in a coherent project, with papers as milestones. When a result is useful to others, give it a home they can actually build on.

- **The question is the point, not the code.** Software is a tool or a prototype, not the contribution; say what the scientific claim is and decouple it from the implementation (Welsh). The code still matters, because it is how others check and adopt the claim.
- **Explain the claim first.** Say what changed, what evidence supports it, when the obvious alternative is sufficient, and where the result does not apply.
- **Make it runnable, useful, and easy to try.** For a benchmark, document the split and metrics, provide a baseline and a small quickstart, and show how to evaluate a new model. A repository that reproduces your results and an artifact someone else can adapt are different milestones. Write a README for your future self (Karpathy).
- **Use feedback to choose the next question.** Share early when the artifact is usable. Look for independent reruns, unexpected uses, and failure cases. Turn what you learn into the next experiment or release rather than starting an unrelated project by default.
- **Optimize for adoption.** The best work does not always win best paper, but it often gets adopted. Favor ideas others can pick up simply and that change how people see a tool or method (Carr, Lambert). Ideas rarely get “stolen”; the hard part is making people pick them up (Aiken, in Patterson).
- **Spend real time presenting.** Implementation is cheap now, so a project that is not well rounded has no excuse. Presenting ideas, results, and products clearly is part of the work (Soldaini). Learn to sell your work in writing and in talks (Hamming).

Sources: [Khattab](https://github.com/okhat/blog/blob/main/2024.09.impact.md), [Lambert's guide](https://natolambert.com/guides/new-in-ml) (Carr, Soldaini), [Welsh](http://matt-welsh.blogspot.my/2011/11/software-is-not-science.html), [Patterson](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf), [Karpathy](http://karpathy.github.io/2016/09/07/phd), [Hamming](http://www.cs.virginia.edu/~robins/YouAndYourResearch.html).

## Write for the one-pass reader

The README has a dedicated writing section; this is the minimum that affects how you do research.

- **Most reviewers and readers read once.** Titles, headings, and the abstract must carry the gist; if it isn’t clear after five minutes, the paper likely won’t be read (Keshav).
- **One core contribution per paper, not a laundry list** (Karpathy). State the problem, the solution, the results, and what is new. Write the results and conclusion first and the introduction last (Schulzrinne, Kung).
- **Define terms, state drawbacks, cite related work.** Patterson’s list of bad-career writing habits (don’t define terms, hide drawbacks, skip citations) is the checklist in reverse.
- **Separate drafting from checking.** Draft for content; then make separate passes for typos, logic flow, and content. Read aloud, mark up a printed copy, and keep a personal list of your recurring mistakes (Xie).
- **Writing exposes gaps in your thinking.** Use it early, not only at the end (Kung).

Sources: [Keshav](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf), [Schulzrinne](http://www.cs.columbia.edu/~hgs/etc/writing-style.html), [Xie](http://asegrp.blogspot.my/2011/06/coping-with-issues-of-sloppiness-and.html), [Kung](http://www.eecs.harvard.edu/htk/phdadvice), [Karpathy](http://karpathy.github.io/2016/09/07/phd), [Patterson](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf).

## Use coding agents without outsourcing judgment

Agents make first drafts of code cheap, so your value shifts to knowing what to ask for and whether the result is right.

- **Learn the fundamentals and the agent workflow.** Fundamentals let you ask good questions, develop taste, and steer; agent workflows automate tedious work so you are not left behind (Raschka).
- **Match rigor to stakes.** Quick and sloppy is fine for one-off probes and proofs of concept. Code or data changes that feed a high-stakes run need careful verification, and the last 5 to 20 percent that agents do poorly is what shows who did the real work (Lo, Soldaini).
- **Know your whole experimental stack.** For example, a post-training researcher should know how data becomes tokens and what the code does at each abstraction layer. That knowledge comes from fixing bugs at every layer (Lambert).
- **Never send slop.** This covers code, emails, and paper text. If AI helped, say how it was used and how to read the output (Lambert).
- **Don't settle at the first good result.** Anticipate the questions others will ask and close the remaining uncertainties before you share (Lambert). “Good enough” is fine for a draft, not for open questions a reviewer will find (Might).

Sources: [Lambert's post](https://www.interconnects.ai/p/advice-for-new-people-in-ml), [Lambert's guide](https://natolambert.com/guides/new-in-ml) (Raschka, Lo, Soldaini), [Might](http://matt.might.net/articles/ways-to-fail-a-phd).

## Find your people and be seen

The bottleneck for newcomers is usually persistence and social connection, not technical skill. This advice is survivorship-biased and tuned to one author's style (fast writing, a large audience), so use it to design your own experiments rather than as a recipe.

- **Build in public.** Write posts, publish repositories, and investigate open artifacts. Building tests your understanding in a way reading alone does not, even when few people see the work.
- **Explain what you built from scratch, as to a beginner.** It is mostly for your own learning (Trask).
- **Find a community.** Research is not solo work, and the months to years before you are noticed are easier with peers. At a university, start with local researchers. Start collaborations, ask people for advice or discussion (most are kind), and organize visiting talks, which expose gaps in your knowledge (Pyatkin, Carr). Most of your time is spent with your cohort, not your advisor, so pick peers you can learn from (Yang).
- **Seek out critics.** Feedback is how taste is acquired. Build in outside reviews (Patterson used two a year with guests, which also created deadlines). Closed-door isolation is a recurring failure mode (Hamming, Kung). Do your own homework before asking an expert for help, and give credit (Azuma).
- **Choose advisors on fit.** Ask how hands-on they are, how they handle you choosing your own project, and how their former students turned out; ask current students what is left unsaid. Don’t attach to one advisor, since people leave and interests change (Yang). Your legacy is people, not papers (Patterson).
- **Make cold emails give something.** Offer an idea so the recipient has a reason to reply. It is rarely taught and underused; practice it.
- **Plan for a long horizon.** Even once outreach or open-source work lands, noticing may take 6 to 12 months. Distribution compounds, but it can wait: for a PhD, start around the end of year two and focus on research and skills first.
- **Normalize stress that pays off.** Grades and award chasing loom large early and matter little later; effort on your narrative, research statement, and talks pays off (Mireshghallah).

Sources: [Lambert's post](https://www.interconnects.ai/p/advice-for-new-people-in-ml), [Lambert's guide](https://natolambert.com/guides/new-in-ml) (Trask, Pyatkin, Carr, Mireshghallah), [Patterson](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf), [Yang](http://jxyzabc.blogspot.my/2009/02/some-notes-on-picking-grad.html), [Azuma](http://www.cs.unc.edu/~azuma/hitch4.html), [Hamming](http://www.cs.virginia.edu/~robins/YouAndYourResearch.html).

## How researchers fail: a pre-mortem

Check your project against this list at each review. Each item is a failure mode named by at least one source.

- **Nobody cares about the problem,** or it is a solved problem solved again (Welsh, Hamming). Fix: restate the “So what?”.
- **Too safe or too big** (Might, Kung): aiming too low gives nothing new; aiming too big gives nothing finished. Fix: split into steps with a result at each.
- **Complexity as a shield** (Patterson): if nobody can follow it, nobody can refute it, and nobody will adopt it. Fix: ablate until the simplest version that works is clear.
- **Never testing the idea** (Patterson): avoiding experiments or benchmarks to avoid being wrong. Fix: write the falsifying result before the run.
- **Isolation** (Hamming, Kung): no outside reader until the end. Fix: schedule a critic.
- **Counting papers instead of impact** (Patterson, Might, Regehr). Aim for something others build on; a good milestone is a few strong papers with a shared theme, not a long list (Might).
- **Chasing grades, perfection, or procrastination** (Might). “Good enough” beats “perfect” for drafts; steady daily progress beats bursts.
- **Treating the tool as the research** (Welsh). Fix: say what scientific claim the code supports.

Sources: [Might](http://matt.might.net/articles/ways-to-fail-a-phd), [Patterson](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf), [Hamming](http://www.cs.virginia.edu/~robins/YouAndYourResearch.html), [Kung](http://www.eecs.harvard.edu/htk/phdadvice), [Welsh](http://matt-welsh.blogspot.my/2011/11/software-is-not-science.html), [Regehr](https://blog.regehr.org/archives/743).

## Self-check: signs you are no longer new

Score yourself honestly, and gather evidence for each:

1. I never send slop, and I disclose how I used AI.
2. I can explain my area clearly out loud within a few minutes.
3. I can trace my experiment from raw data to output across every layer.
4. I resolve the open uncertainties instead of stopping at the first result.
5. I can state my current question and its “So what?” in two sentences.
6. I write down what would change my mind before I run an experiment.
7. I can read a paper in three passes and name its assumptions and what it leaves out.
8. I finish projects, and I have asked a critic to challenge one this month.

Items 1 to 4: [Lambert's post](https://www.interconnects.ai/p/advice-for-new-people-in-ml) (his hiring signals). Items 5 to 8 are from the sources above.

## Sources

- [John Schulman, *An Opinionated Guide to ML Research](https://joschu.net/blog/opinionated-guide-ml-research.html)*
- [Omar Khattab, *On Impactful AI Research](https://github.com/okhat/blog/blob/main/2024.09.impact.md)*
- [Michael A. Nielsen, *Principles of Effective Research* (PDF)](https://aykuterdem.github.io/resources/principles-of-effective-research.pdf)
- [Nathan Lambert, *Advice for new people in ML](https://www.interconnects.ai/p/advice-for-new-people-in-ml)*
- [Nathan Lambert, *Advice for New in ML* (guide with advice from 11 researchers)](https://natolambert.com/guides/new-in-ml)

- [S. Keshav, *How to Read a Paper* (PDF)](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf)
- [Richard Hamming, *You and Your Research](http://www.cs.virginia.edu/~robins/YouAndYourResearch.html)*
- [David Patterson, *How to Have a Bad Career in Research/Academia* (PDF)](https://people.eecs.berkeley.edu/~pattrsn/talks/research.pdf)
- [Andrej Karpathy, *A Survival Guide to a PhD](http://karpathy.github.io/2016/09/07/phd)*
- [Kejun Ying, *On research taste](https://kejunying.com/blog/research-taste)*
- [Sakana AI, *An Unofficial Guide to Prepare for a Research Position Application](https://pub.sakana.ai/Unofficial_Guide)*
- [Matt Might, *10 Easy Ways to Fail a Ph.D.](http://matt.might.net/articles/ways-to-fail-a-phd)*
- [Matt Welsh, *Do You Need a PhD?](http://matt-welsh.blogspot.my/2012/03/do-you-need-phd.html)* and *[Software Is Not Science](http://matt-welsh.blogspot.my/2011/11/software-is-not-science.html)*
- [John Regehr, *The PhD Grind, and Why Research Isn't Like Sex](https://blog.regehr.org/archives/743)*
- [Jiasi Shen, *How I transformed into a senior PhD student](https://blog.shenjiasi.com/20190527.html)*
- [H. T. Kung, *Useful Thoughts About Research](http://www.eecs.harvard.edu/htk/phdadvice)*
- [Markus Jakobsson, *Advice for Students and Junior Researchers](http://www.markus-jakobsson.com/advice-for-students-and-junior-researchers)*
- [Stephen Stearns, *Some Modest Advice for Graduate Students](http://stearnslab.yale.edu/some-modest-advice-graduate-students)*
- [Ronald Azuma, *So long, and thanks for the Ph.D.!](http://www.cs.unc.edu/~azuma/hitch4.html)*
- Jean Yang: *[Some Notes on Picking Grad Schools/Advisors](http://jxyzabc.blogspot.my/2009/02/some-notes-on-picking-grad.html)*, plus posts on the PhD experience ([life of an academic](http://jxyzabc.blogspot.my/2012/02/life-of-academic-explained.html)).
- [Henning Schulzrinne, *Writing Technical Articles](http://www.cs.columbia.edu/~hgs/etc/writing-style.html)*; [Tao Xie, *Coping with sloppiness in writing](http://asegrp.blogspot.my/2011/06/coping-with-issues-of-sloppiness-and.html)*
- [Peter Klein, *How to Read an Academic Article](https://organizationsandmarkets.com/2010/08/31/how-to-read-an-academic-article)*; [Michael Bernstein, *Should I Read Papers?](http://michaelrbernste.in/2014/10/21/should-i-read-papers.html)*; [U Toronto, *The Literature Review](http://www.writing.utoronto.ca/advice/specific-types-of-writing/literature-review)*

Pending review: LinkedIn showed a sign-in page for both [the first post](https://www.linkedin.com/feed/update/urn:li:activity:7533217096500158466/) and [the second post](https://www.linkedin.com/feed/update/urn:li:activity:7532099335522566145/). This guide does not yet include ideas from those posts. Several README links could not be read when this guide was updated (dead, paywalled, or blocked): Guo's early-stage PhD advice, the UCSD advice page, Cochrane's writing tips, the Adobe abstract guide, Ashby's *How to Write a Paper*, *Poster Perfect*, *The Elements of Style*, the Elsevier manuscript guide, the "14 Essential PhD Questions" article, and the "de-mystifying good research" notes. Admissions-only pages were skipped as out of scope.

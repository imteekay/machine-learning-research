# Effective Learning

What the science of learning says, why it works, and how to use it for ML research. Based on *[The Math Academy Way](https://docs.google.com/document/d/1LLZK_34Oer9LwuqAv-pqxfXlR8n7V8zJ_MO323R7egI/edit)* by Justin Skycak.

To turn this into a routine, go to [Practicing Research](../craft-of-research/practicing-research.md). For the craft of writing cards, turning papers into cards and running a review queue, see [Memory Systems and Card Craft](./memory-systems-and-card-craft.md), which adds ideas from a set of practitioner essays and one meta-analysis.

## Table of Contents

- [How to read this](#how-to-read-this)
- [The one model behind everything](#the-one-model-behind-everything)
- [A. Knowing what to learn](#a-knowing-what-to-learn)
- [B. Learning something new](#b-learning-something-new)
- [C. Keeping it](#c-keeping-it)
- [D. Practicing well](#d-practicing-well)
- [E. Myths to drop](#e-myths-to-drop)
- [How the pieces fit into one loop](#how-the-pieces-fit-into-one-loop)
- [Where this stops working](#where-this-stops-working)

## How to read this

Each insight has the same parts: **the idea**, **why it works**, **evidence**, **the trap**, **research example** and **do this week**. `Ch` numbers point to the book.

Evidence ratings are my judgment, not the book's:

- **Strong**: many controlled studies or meta-analyses.
- **Moderate**: a few studies, or solid but in a narrow setting.
- **Weak**: analogy, anecdote, one small study, or the company's own data.

Two warnings before you start. The book is written by people who sell a math-learning product, and its studies are mostly about students solving problems with known answers. The research examples here are **my extrapolation**, not something the book tested. The book itself says its system does not cover original research.

## The one model behind everything

*Ch 3, 14, 15*

```text
input ──► working memory ──► long-term memory
          (tiny, ~4 items,      (huge, but only what you
           lasts seconds)        can retrieve counts)
                 ▲                        │
                 └──── retrieved chunks ──┘
                       cost almost no space
```

- **Learning is a lasting change in long-term memory.** If you cannot retrieve or use it later, little was learned, however clear it felt.
- **Working memory is the bottleneck.** You can hold only about four things while also manipulating them.
- **Knowledge in long-term memory gets around the bottleneck.** A well-learned idea behaves like one item. This is why an expert reads a methods section easily and you may not: they are not holding more, they are holding bigger pieces.

Almost every insight below is a way to move something into long-term memory, or to stop working memory from overflowing.

**Example.** A paper says "we train with InfoNCE and a logQ correction". If softmax, cross-entropy and sampling bias are each automatic, this is one thought. If each one has to be reconstructed, the sentence alone fills your working memory and the next paragraph does not land.

## A. Knowing what to learn

### 1. Knowledge is a prerequisite graph

*Ch 4, 13*

**The idea.** Topics depend on other topics. Work at the **frontier**: things whose prerequisites you have and that you have not learned yet.

**Why it works.** A new idea is built out of old ones. With the parts missing, you spend working memory rebuilding them and nothing is left for the new idea.

**Evidence.** Moderate. Mastery-based teaching, which enforces the graph, gains about 0.5 standard deviations (Kulik et al. 1990 meta-analysis). The graph itself is a design tool, not an experiment.

**Which nodes first.** Learn what the most other things depend on; it gets the most later practice (*Ch 32*). Fill only what your current goal needs, not "all the maths first".

**The trap.** Treating a reading list as a graph. "Papers 1 to 40 in order" says nothing about what depends on what. The opposite trap: spending months on foundations before touching the problem.

**Research example.** To reproduce a perturbation-prediction baseline you need: pseudobulk → train/test split over perturbations → mean-shift baseline → correlation of changes. If the split is shaky, debugging the model is wasted effort.

**Do this week.** Take one goal (a paper or an experiment). Write what it assumes, three levels deep. Mark each node **solid / shaky / unknown** by testing yourself, not by feeling. Start at the deepest shaky node.

### 2. Test before you study (diagnose)

*Ch 4, 13*

**The idea.** Before studying a topic, try to use it. Start at the first thing that fails.

**Why it works.** It finds gaps that reading hides, and skips what you already know.

**Evidence.** Moderate. Follows from mastery learning; direct evidence in the book is thin.

**The trap.** Self-assessing by recognition ("yes, I know attention"). Recognition is not recall.

**Research example.** Before reading a flow-matching paper, on a blank page: write the training loss, and say what is sampled at each step. Failing that, read a primer first.

**Do this week.** For your next paper, list three to five assumed concepts and spend two minutes on each, closed-book.

### 3. When stuck, look below, not harder

*Ch 7, 21*

**The idea.** Struggle usually has a fixable cause: a missing prerequisite, too little practice, poor practice or low motivation. It is weak evidence that you "can't".

**Why it works.** The step that fails depends on some specific earlier skill. Repairing that skill repairs the step, and every other step that uses it.

**Evidence.** Moderate. The remediation ladder is the company's design; its pass rates (95% first try, 99% within two) are self-reported.

**The trap.** Rereading the same hard page. Or letting a solution (or an AI) do the hard step and counting it as done.

**Research example.** Your two-tower model trains but recall is at chance. Instead of tuning, check the prerequisite: can you write the in-batch softmax with shapes, and say which entries are positives?

**Do this week.** Keep a **stuck log**: where exactly, which prerequisite you suspect, retry date. Use this ladder:

1. Try again with a few more examples.
2. Stop, work on something unrelated, retry another day.
3. Still stuck at the same spot: drill the specific prerequisite.
4. Whatever you failed, review it again soon.

Never lower the bar. Add practice or split the step.

## B. Learning something new

### 4. Produce, don't consume (active learning)

*Ch 10*

**The idea.** Solving, deriving, coding and predicting teach far more than watching, reading or highlighting.

**Why it works.** Memory is strengthened by using it. Following along uses the author's reasoning, not yours.

**Evidence.** Strong. Freeman et al. 2014 meta-analysis of university STEM courses.

**The trap.** Effortful study **feels** less effective than smooth study. In a controlled physics course, students in active classes scored higher and believed they had learned less (Deslauriers et al. 2019). Do not pick methods by how they feel.

**Research example.** After a methods section, close the PDF and write the loss and a 20-line forward pass. Where you stop is what you did not understand.

**Do this week.** End each study block with one question: *what can I now do that I could not an hour ago?*

### 5. Worked example first, then remove the support

*Ch 8, 11, 14*

**The idea.** For something new to you, study a solved example, then do a similar one, then do it from a blank page. Unguided discovery is a poor way to learn things that are already known.

**Why it works.** A novice solving from scratch spends all working memory searching. A worked example shows the structure first. Once you have the structure, the same support starts to slow you down (**expertise reversal**).

**Evidence.** Strong for novices in well-structured subjects (worked-example effect). Contested as a general claim: "productive failure" research disagrees, and research work itself is discovery.

**The trap.** Staying on tutorials forever. Or "learning by building" something whose parts you have never seen. You are a novice or expert **per topic**, not as a person.

**Research example.** New to DPP re-ranking: read a reference implementation (example), complete one with the key function removed (completion), write it from nothing (blank page).

**Do this week.** Climb one ladder: `worked example → fill the gaps → near variant → mixed review → blank page`.

### 6. Make the steps smaller

*Ch 14*

**The idea.** If a step overloads you, split it until each part is learnable.

**Why it works.** It keeps each step inside working memory.

**Evidence.** Moderate to strong for cognitive load; grouping steps under named purposes (**subgoal labels**) improves transfer. The book's "10x finer than textbooks" is a product claim.

**The trap.** Trying harder at a step that is too big.

**Research example.** "Implement scVI" becomes: negative binomial log-likelihood → encoder and reparameterization → KL term → decoder → training loop → sanity check on simulated counts.

**Do this week.** For one derivation, label each block with *why* it is there, then rebuild it from the labels alone. Draw the architecture from memory with tensor shapes (words plus a picture is **dual coding**).

### 7. Build on what you just learned (layering)

*Ch 16*

**The idea.** Choose next topics and projects that reuse recent ones.

**Why it works.** Using old knowledge inside new knowledge reviews the old and gives the new something to attach to. It also exposes weak foundations.

**Evidence.** Moderate, from older studies.

**The trap.** Polishing one topic to perfection, or jumping between unconnected ones.

**Research example.** In a marketplace recommender: two-tower retrieval → add logQ correction → add a ranker on its candidates → re-rank for diversity. Each layer exercises the previous one.

**Do this week.** Write one sentence connecting this week's topic to last month's. If you cannot, find out why.

### 8. Separate look-alikes at first, contrast them later

*Ch 17*

**The idea.** Do not learn two very similar things on the same day. Once both are solid, compare them side by side.

**Why it works.** Similar items learned together get mixed up (**interference**).

**Evidence.** Weak for concepts. Strong for arithmetic facts; the spacing study is old and used word pairs.

**The trap.** A whole week of "all the contrastive losses". Or reading this as "never compare".

**Research example.** Learn IPS on Monday and doubly robust estimation on Thursday. Two weeks later, do a drill: "which estimator, and why?"

**Do this week.** Alternate the type of topic across days (statistics, systems, domain biology).

## C. Keeping it

### 9. Retrieve from memory (the testing effect)

*Ch 20*

**The idea.** Testing yourself is a way of learning, not only of measuring. Close the book, recall, then check.

**Why it works.** The effort of pulling something out of memory strengthens it. Rereading only refreshes familiarity.

**Evidence.** Strong. A meta-analysis of 222 classroom studies (48,000+ students) found g = 0.50 (Yang et al. 2021). Frequent low-stakes quizzes also **reduce** test anxiety (g = −0.52).

**When you are truly stuck** (*Ch 25*): look **once**, only at the missing piece, close the source, rebuild that piece from memory and finish without looking. Count your peeks and try to lower the count. Solving with the reference open feels productive and stores little.

**The trap.** Highlighting, rereading, rewatching, or reading an AI summary and feeling done. Also flailing closed-book at something you never learned: retrieval needs something to retrieve.

**Research example.** Card: "Why can a random train/test split of cells overstate perturbation-prediction skill?" Answer out loud before flipping.

**Do this week.** Turn each study session into two or three questions. Answer them tomorrow without looking. Time yourself only on skills you can already do correctly untimed.

### 10. Space the reviews

*Ch 18*

**The idea.** Review again later, at growing intervals. A successful, slightly effortful recall lets you wait longer next time.

**Why it works.** Recalling something a bit rusty strengthens it more than recalling something fresh. The exact mechanism is still debated.

**Evidence.** Strong for retention, among the most robust effects in learning research. Moderate for helping transfer to new problems.

**The trap.** Cramming, or re-reading twice today. Also believing that using a library function reviews its math: it does not.

**Research example.** Derive the ELBO today, then in 1, 3, 7, 21 and 60 days, each time on a blank page.

**Do this week.** Start a [review queue](../craft-of-research/templates/review-queue.md). The book gives **no** general interval table (its software computes intervals per person and topic). The 1-3-7-21-60 ladder used here is a simple default: pass, move up one step; fail, move down one.

### 11. Advanced practice reviews the basics (implicit review)

*Ch 4, 18*

**The idea.** A harder task that *contains* easier skills reviews them. Choose tasks that cover many due items at once. The book calls the accounting version of this **fractional implicit repetition**.

**Why it works.** You retrieve the components while doing the whole.

**Evidence.** Weak to moderate: a sensible design with no controlled comparison given.

**The trap.** "I did a project, so everything is reviewed." Only what you produced **yourself, without copying** counts. A prerequisite is not automatically exercised. Skills that are hard for you need their own direct review.

**Research example.** One training loop written from scratch exercises backpropagation, cross-entropy, data splits and metrics. The same project built on a trainer library exercises almost none of them.

**Do this week.** After a build, tick which queue items you really exercised unaided and reschedule only those.

### 12. Mix problem types (interleaving)

*Ch 19*

**The idea.** After a short block on something new, mix it with other things.

**Why it works.** Mixing forces you to decide **which method applies**. Blocked practice removes that decision, and in research that decision is often the whole problem.

**Evidence.** Strong in math and motor skills. In one classroom study the advantage was +25% after a day and +76% after a month (Rohrer et al. 2015).

**The trap.** Mixing before you understand any one piece. Or switching every ten minutes during deep debugging, where setup cost is high.

**Research example.** A weekly quiz with five unrelated prompts: one derivation, one snippet to write, one "design the experiment", one "what is wrong with this evaluation", one statistics question.

**Do this week.** Do that five-prompt quiz. Predict your score first.

## D. Practicing well

### 13. Deliberate practice

*Ch 12*

**The idea.** Improvement comes from repeated work on a **specific weakness**, just beyond what you can do reliably, with feedback after each attempt.

**Why it works.** Routine activity rarely exercises your weak spots, so performance settles at "acceptable" and stays there.

**Evidence.** Moderate, mostly correlational. The book presents it as a dominant factor. A meta-analysis outside the book (Macnamara et al. 2014) found it explains much less of the difference between people in professions than in games or music, so do not expect practice alone to explain research skill.

**The trap.** Practicing what you already do well because it is pleasant. Experienced players chose comfortable drills and did not improve; hours and years predict performance poorly.

**Research example.** "Get better at papers" is not practice. "Before reading the results, predict which baseline is closest and why; check; repeat on three papers" is.

**Do this week.** Name one weak sub-skill, one repeatable drill and one checkable result. Aim for many short feedback cycles. A two-week experiment is **one** cycle, so add fast inner loops: toy data, predictions checked in minutes.

### 14. Make the basics automatic

*Ch 15*

**The idea.** Practice core operations until they are fast **and** accurate.

**Why it works.** Automatic skills take almost no working memory, leaving it for reasoning. Fluency supports creativity instead of competing with it.

**Evidence.** Strong for working-memory limits and chunking; moderate for the link to creativity.

**The trap.** Drilling things that are cheap to look up and rarely used. Or timing yourself before you are accurate.

**Research example.** Candidates to automate: tensor shapes and einsum, Bayes' rule, cross-entropy and KL, bootstrap confidence intervals, a training-loop skeleton, leakage checks, your field's metric definitions.

**Do this week.** Pick two. Write each from memory, note time and errors, repeat on three later days.

### 15. Advance on mastery, not on schedule

*Ch 13, 19*

**The idea.** Define what "done" means before practicing. Pass it, then move on. Do not keep drilling what you just passed.

**Why it works.** Too little leaves a gap under later topics. Extra repetitions right after success fade quickly, and the time is better spent reviewing older material.

**Evidence.** Moderate (mastery learning) to strong (diminishing returns of overlearning).

**The trap.** Marching by calendar ("week 3, so chapter 3"). "Seen it" counted as mastered.

**Research example.** Mastery criterion: "write SASRec's forward pass with shapes and the causal mask, unaided, on two separate days."

**Do this week.** Write a pass rule for your current topic.

### 16. Keep yourself accountable

*Ch 5, 12*

**The idea.** Decide the pass rule in advance, measure against it, and give someone else a chance to see the result.

**Why it works.** You are both student and teacher, and you will drift toward whatever feels good now. Trainers who never see delayed results drift the same way.

**Evidence.** Weak to moderate. The book argues from grade inflation, which shows lenient marks hide gaps.

**The trap.** A tracker full of ticks while recall stays flat.

**Research example.** A public experiment note with the prediction written before the run.

**Do this week.** Put a date on one public or peer-visible output.

### 17. Points and streaks, carefully

*Ch 22*

**The idea.** Game elements help if they reward the real goal and are hard to cheat. The book's unit is about one point per minute of focused work, with less for poor work.

**Evidence.** Moderate for gamification in general; the book's own numbers are uncontrolled.

**The trap.** Optimizing the counter: easy cards, trivial tasks to keep a streak, counting hours.

**Research example.** Count only closed-book or produced work. A negative result with a written prediction counts fully.

**Do this week.** Track one outcome (delayed recall) next to any streak. Expect progress to look slower as your review load grows; that is normal.

### 18. Make showing up a habit

*Ch 26, FAQ*

**The idea.** Tie study to a fixed cue (same time, same place). Short, frequent sessions beat rare long ones; keep each at least about 20 minutes.

**Why it works.** A habit starts without a decision, so it does not depend on willpower. Frequent sessions also give you spacing.

**Evidence.** Moderate. In a study of 96 people, a daily action took a median of 66 days to become automatic, with a range of 18 to 254, and one missed day did not matter much (Lally et al. 2010). Most habit research is about health behaviors. The "21 days" rule has no support.

**The trap.** Quitting in week three because it still takes effort. Or stopping completely on a bad week; restarting is the hard part.

**Research example.** "After coffee, at the desk, I answer yesterday's recall questions before opening email."

**Do this week.** Write one if-then plan. Define a ten-minute version for bad days.

### 19. Protect focus

*Ch 3, 25*

**The idea.** Do one thing per block.

**Why it works.** Switching spends the working memory that learning needs.

**Evidence.** Strong enough. In one experiment, people who texted while reading needed about two thirds more time for the same comprehension. People underestimate the cost.

**The trap.** "Quick" checks of messages during a derivation.

**Research example.** An agent is running your sweep while you derive a loss. Look at it at the end of the block, not every two minutes.

**Do this week.** Phone in another room and chat closed for the study block.

### 20. Use AI to question you, not to answer for you

*FAQ*

**The idea.** A clearer explanation is rarely the missing part. Attempting, checking and repeating is.

**Why it works.** If the tool does the retrieval, you do not.

**Evidence.** Weak. This is the author's opinion, and they sell a competing product. It does follow from insights 4 and 9.

**The trap.** A fluent chat that leaves you unable to reproduce anything the next day.

**Research example.** Ask the assistant for five questions on a paper, answer closed-book, then have it check your answers **against the paper** and name the missing prerequisite. Verify what it says.

**Do this week.** Adopt one rule: no solution before your own attempt.

### 21. Write cards that test one thing

*From [Memory Systems and Card Craft](./memory-systems-and-card-craft.md); not in the book.*

**The idea.** A review queue is only as good as its cards. Write each card so that it asks for one answer that you must produce, understand it first, and give each idea a few related cards.

**Why it works.** An ambiguous or multi-part card cannot be graded honestly, and a card about something you do not understand fails over and over. Several practitioners say card quality and the daily habit, not the software, decide whether the system works.

**Evidence.** Weak. These are practitioner rules that agree with each other, with no controlled test of card design in the sources I read. Retrieval and spacing underneath them are strong.

**The trap.** Cards for trivia you can look up, whole-topic cards ("explain attention"), yes/no cards, and enumerations.

**Research example.** For a derivation, one card per step plus one overview card for the strategy. For a paper, five to twenty cards: notation, core claim and its conditions, baseline, evaluation setup, one figure.

**Do this week.** Rewrite any card you failed twice: split it or make it more specific. Use the checklist in the [card craft guide](./memory-systems-and-card-craft.md#2-writing-good-cards).

### 22. Keep the memory system small and decide what is worth a card

*From [Memory Systems and Card Craft](./memory-systems-and-card-craft.md); not in the book.*

**The idea.** Put only foundations and things you will use in the queue, cap the daily review time, and stop adding new cards when you are over budget.

**Why it works.** Overload collapses habits. Quitting for two weeks and facing hundreds of overdue cards is the common way these systems die.

**Evidence.** Weak. The rules of thumb come from long-time users: card it if a lookup or not knowing would cost you more than about 5 to 10 minutes over your life; if you need something within about 5 days, cram instead; keep reviews to about 10 to 20 minutes a day.

**The trap.** Treating the queue as a collection. Aiming for 100% retention.

**Research example.** Cards for the loss you use every week, not for a hyperparameter in a paper you read once.

**Do this week.** Set a daily review cap. If you stay over it, stop adding cards for a week. After a break, raise the cap in steps instead of clearing the backlog.

## E. Myths to drop

*Ch 6 to 9*

| Myth | What holds instead |
| --- | --- |
| "I'm a visual learner" | Preferences are real; matching teaching to them does not help. Use words **and** diagrams |
| "Brain training makes me smarter" | You improve at the trained task. Train the skill you want. A meta-analysis of dual n-back found the gain shrank to a statistically uncertain d = 0.14 once the comparison group did something active (see [card craft guide](./memory-systems-and-card-craft.md#8-what-to-skip)) |
| "Rereading is good enough" | Rereading and highlighting rate low in the large Dunlosky review. Retrieve instead |
| "Effective study feels easy" | Useful difficulty feels slower (**desirable difficulty**). Not all difficulty helps: it must be surmountable |
| "Just learn by doing real projects" | True for experts in a topic, poor for novices in it |
| "Good instruction makes everyone equally fast" | People differ in how much practice they need, not in the kind |
| "Drilling kills creativity" | Fluent basics free attention for new ideas |
| "If I struggle, I can't" | Check gaps, practice quality, practice amount and motivation first |

The test for any study tip: what is the real finding, what jump does the advice make beyond it, and was the advice tested on the outcome you care about?

Claims in the book I would **not** repeat as fact: "4x faster learning" (internal accounting, no controlled comparison), tutoring's "2 sigma" (later estimates are much smaller) and the company's pass rates.

## How the pieces fit into one loop

```text
pick a goal
   └─► diagnose: which prerequisite fails? (1, 2)
         └─► worked example, small steps, then produce it (4, 5, 6)
               └─► question it tomorrow, then at growing gaps (9, 10)
                     └─► mix it with other topics (12)
                           └─► use it inside something bigger (7, 11)
                                 └─► stuck? go down a level (3)
                                       └─► measure on a delay, adjust (13, 15, 16)
```

**One worked pass through the loop** (learning the logQ correction):

1. **Goal:** explain why in-batch negatives bias a retrieval model.
2. **Diagnose:** write softmax cross-entropy and define sampling probability. Sampling probability fails.
3. **Example, then produce:** study the importance-sampling argument, then derive `logit − log q(item)` yourself.
4. **Question it:** tomorrow, "which items does the uncorrected loss penalize too much, and why?"
5. **Mix:** next week's quiz puts it beside a calibration question and a leakage question.
6. **Use it:** add the correction to a small two-tower and predict which way head and tail recall move **before** running.
7. **Measure:** at 30 days, derive it from a blank page.

## Where this stops working

The book's advice against long unguided struggle and against heavy note-taking is about learning **known** material. Do not carry it over to research: stay with open problems, and keep a detailed research log (recall before rereading it). The book's warning signs, such as failing more than one lesson in ten, do not apply to experiments, where failure is normal.

| Transfers well (checkable answers) | Transfers poorly or unknown |
| --- | --- |
| Math and derivations | Choosing the problem |
| Implementing methods | Research taste |
| Metrics, statistics, evaluation checks | New ideas |
| Recalling what a paper claims and assumes | Long-horizon persistence |
| Choosing a method from a description | Judging what nobody has judged yet |

Research gives slow, noisy feedback and has no answer key, so build feedback yourself: predictions written before runs, unit tests, reference implementations, numbers to reproduce, and people who disagree with you. Retrieval and spacing build the base that research stands on. They do not replace doing research. For that side, read [The Craft of ML Research](../craft-of-research/the-craft-of-ml-research.md).

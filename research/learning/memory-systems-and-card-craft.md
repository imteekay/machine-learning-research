# Memory Systems and Card Craft

A complement to [Effective Learning](./effective-learning.md). The book behind that document tells you **why** retrieval and spacing work. This one covers **how to run them yourself**: how to write cards, how to turn papers into cards, how much time to spend, and what the evidence is for the tricks people recommend.

The sources are the readable resources in the [awesome-learning](https://github.com/wrongbyte/awesome-learning) list. Most are practitioner essays, not experiments, so almost every number below is an anecdote or a model. I say so each time.

## Table of Contents

- [What I read, and how far to trust it](#what-i-read-and-how-far-to-trust-it)
- [1. What the evidence supports](#1-what-the-evidence-supports)
- [2. Writing good cards](#2-writing-good-cards)
- [3. Cards for math and derivations](#3-cards-for-math-and-derivations)
- [4. Turning papers into cards](#4-turning-papers-into-cards)
- [5. Running the system](#5-running-the-system)
- [6. Measuring it](#6-measuring-it)
- [7. Beyond cards](#7-beyond-cards)
- [8. What to skip](#8-what-to-skip)
- [9. Where these sources refine the book](#9-where-these-sources-refine-the-book)
- [What I could not read](#what-i-could-not-read)

## What I read, and how far to trust it

| Source | What it is | Read | Evidence quality |
| --- | --- | --- | --- |
| [Nielsen, *Augmenting Long-term Memory*](http://augmentingcognition.com/ltm.html) | Two and a half years and about 10,000 cards by a researcher; includes a short science review | Fully | Personal experience and a cost model; says so itself |
| [Matuschak and Nielsen, *Transformative tools for thought*](https://numinous.productions/ttft/) | The "mnemonic medium" (cards inside an essay) plus a case for tools for thought | Fully | Early, self-selected user data; small tests; one claim retracted by the authors |
| [Borretti, *Effective spaced repetition*](https://borretti.me/article/effective-spaced-repetition) | Practitioner rules for cards and habit | Fully | Anecdote, no data |
| [Gwern, *Spaced repetition for efficient learning*](https://gwern.net/spaced-repetition) | A long literature review plus practice notes | Fully, but read through a summarizing fetch, so details are secondhand | Strong for the classic findings; opinion elsewhere |
| [Cronokirby, *Spaced repetition for mathematics*](https://cronokirby.com/posts/spaced-repetition-for-mathematics.html) | Card types for math | Fully | About one month of personal use |
| [Wozniak, *Knowledge structuring*](https://www.supermemo.com/en/blog/knowledge-structuring-and-representation-in-learning-based-on-active-recall) | Rules for building items, from 1994 | First 100k of 109k characters | Author's experience; vendor page |
| [FSRS, *The optimal retention*](https://github.com/open-spaced-repetition/fsrs4anki/wiki/The-Optimal-Retention) | How to choose a target retention | Fully | A modeling method, not a study |
| [*Learning how to learn (and 20+ studies)*](https://www.lesswrong.com/posts/BzxbZqWoP9DRrznFi/learning-how-to-learn-and-20-studies) | Survey of techniques by a non-expert | Fully; no effect sizes in the text | Mixed; I rate each technique below |
| [Gwern, dual n-back meta-analysis](https://gwern.net/dnb-meta-analysis) and [FAQ](https://gwern.net/dnb-faq) | Does working-memory training transfer? | Meta-analysis fully; FAQ about 200k of 512k characters | Good: a careful meta-analysis |

The strength labels used below follow [Effective Learning](./effective-learning.md#how-to-read-this): **strong**, **moderate**, **weak**. I added "background" where a statement comes from my own knowledge of the literature, not from the sources.

## 1. What the evidence supports

These are the numbers behind "retrieve and space", as reported by the sources. They are from Gwern's review unless noted. They come from classic lab studies, mostly with words or short texts, so treat them as direction, not as predictions for your research skills.

| Finding | Numbers | Strength |
| --- | --- | --- |
| Spaced beats massed | Ebbinghaus: 68 massed repetitions did the work of about 38 spread over 3 days. A meta-analysis found d = 0.42 overall, smaller for harder tasks (Donovan and Radosevich 1999). After a week one study had massed recall falling from 5.9 to 2.1 items and spaced from 5.5 to 5.0 | Strong |
| Testing beats restudy | About 80% versus 35% recalled after a week (Karpicke and Roediger 2003). 29 of 35 studies positive | Strong |
| Free recall beats multiple choice for learning | Multiple choice can plant wrong answers; feedback fixes most of it | Moderate |
| We misjudge it | About 90% of people did better with spacing, yet 72% felt massing worked better (Kornell 2009) | Moderate |
| Expanding intervals versus equal ones | A small difference, if any. Do not agonize over the schedule | Moderate |
| Gap size (lag) | For verbal material, wider gaps help, with an optimum (an inverse U). For skills such as typing, shorter gaps often win. Interleaving seems to help math. Results for spacing in math are mixed, in medicine positive | Moderate |
| Study past a limit | No extra gain beyond about 2 hours a day in one study (Baddeley and Longman) | Weak |
| Elaborative questions ("why?") and self-explanation | Supported by small studies on facts and on learning from text | Weak to moderate |

Two pieces of advice follow:

1. **Do not choose methods by how they feel.** The evidence and the book agree on this. Check your own delayed results instead (the metrics in [section 6](#6-measuring-it)).
2. **Treat intervals as a dial, not a law.** Several sources report that the exact schedule matters less than showing up and writing good cards.

## 2. Writing good cards

Several sources say card quality and the daily habit are the bottlenecks, not the software. A bad card is expensive: it is reviewed for months and fails late, so feedback arrives slowly.

**Rules that more than one source agrees on**

1. **Understand first, card second.** A memory system keeps things you already understand; it does not teach them. A high failure rate on a card usually means you did not understand it. (Borretti, Gwern, Wozniak)
2. **One fact per card (atomic).** Multi-part answers are hard to grade honestly. Keep a few larger "integration" cards that test several small ones together. (Borretti, Nielsen, Wozniak)
3. **Ask for production, not recognition.** The order of usefulness given by Gwern is free recall, then short answer, then multiple choice, then cloze (fill in the blank), then yes/no recognition. Avoid yes/no cards. (Gwern, Nielsen)
4. **No orphans.** Make two or three related cards per idea, so each links to others. A card on a single isolated fact tends to be forgotten or to feel pointless. (Nielsen)
5. **Ask the same idea several ways.** Formal, informal, intuition, example, and in both directions (term to meaning and meaning to term). This keeps you from learning the surface cue instead of the idea. (Borretti, Nielsen, Matuschak and Nielsen, Wozniak)
6. **Avoid enumerations.** Unordered lists are unstable to recall. Ask for "two of the limitations", or one card per item, or hide one item at a time (cloze). (Wozniak, Borretti)
7. **Keep numbers out** except a few anchor values. Wozniak names numbers as a top cause of bad items.
8. **Separate look-alikes with context.** If two prompts are similar but have different answers, add a cue such as the method name or the source. (Wozniak)
9. **Write your own cards.** Writing is part of the learning. Nielsen is skeptical of shared decks. Matuschak and Nielsen suggest expert-made cards might also work, but that is untested. (Nielsen; Matuschak and Nielsen)
10. **One deck per source, not per topic hierarchy.** (Borretti) Nielsen uses a single mixed deck but is unsure it helps.
11. **After a miss, add a follow-up card** on the thing you missed. (Matuschak and Nielsen)
12. **Cache what you derived.** A result you verified by reasoning is worth a card so you do not redo the reasoning. (Borretti)
13. **Keep it plain.** Basic question and answer, plus cloze. Do not spend time on tooling. (Nielsen's "95/5" rule)

**Extras**

- **Graphics.** Cards with an image, such as an architecture diagram with one block hidden, use two ways of encoding. (Matuschak and Nielsen; Wozniak)
- **Story cards** that give context, even at a cost to atomicity. (Matuschak and Nielsen)
- **Vary the review context** (place, time). One 1978 study found about a 40% gain; the authors of the essay note doubts about replication. (weak)
- **Mnemonics** suit arbitrary facts and spatial layouts, not abstract concepts. (Matuschak and Nielsen)

**Bad and better**

| Weak card | Why | Better |
| --- | --- | --- |
| "Explain the transformer" | Huge, ungradeable | "In scaled dot-product attention, why divide by √d?" |
| "What are the properties of AUROC?" | Enumeration | "Does AUROC depend on the class prevalence? Why or why not?" |
| "Is InfoNCE a lower bound on mutual information? (yes/no)" | Recognition | "What does InfoNCE lower-bound, and what limits the bound in terms of batch size?" |
| "Learning rate of the paper: 3e-4" | A number you can look up | Skip, or keep in your notes |

## 3. Cards for math and derivations

Cronokirby's card types are the most directly usable for this field. He used them for mathematics for about a month, so they are one person's practice, not evidence. The ML examples are mine.

| Card type | Prompt shape | ML example |
| --- | --- | --- |
| Definition | Name → definition | "Define KL divergence." |
| Characterization | Concrete definition ↔ defining property | "Softmax as the maximum-entropy distribution under what constraint?" |
| Comparison | "How are X and Y alike and different?" (after each has its own card) | Adam versus RMSProp; VAE versus diffusion objective |
| Motivation | "Why does X exist, what problem does it solve?" | "Why importance weighting? Why layer norm?" |
| Proof strategy | The main approaches, high level | "Two ways to derive the policy gradient." Doubles as an overview card for a long proof |
| Short proof | Enough to rederive on paper, not word for word | "Show the gradient of softmax cross-entropy is p − y" |
| Condition reversal | A theorem with one condition removed: "what is missing?" | "SGD converges if ... (a condition on the step sizes)" |
| Equivalent conditions | A list of equivalent statements, plus per-implication cards | Equivalent forms of positive semidefinite |

**Decomposing a derivation.** One small card per step, plus one overview card for the strategy and how the steps link. Give each concept several card types. Keep proof cards short and split long proofs. Do the work on paper first; the cards are for retention afterwards. (Cronokirby)

**Cards for code.** None of the sources covers this, so this is my extension of the same types:

- "Write a numerically stable log-softmax."
- "In this training loop, where does gradient clipping go and why?"
- "What is the shape of `attn` after this line?"
- Nielsen's rule for APIs: start from a small working program and tweak one to five lines. Card only what you use at the center of your work. If you will not use an API within about a year, delete its card when it shows up. Recalling a command is not the same as being able to use it; practice using it as well.

## 4. Turning papers into cards

Nielsen describes his own method; the numbers are his experience.

1. **Skim first.** One shallow pass takes 10 to 60 minutes and yields about 5 to 20 cards, from the abstract, introduction, conclusion and figures.
2. **If you cannot write at least five good questions, write none.** The paper is not worth the cost, or you have not understood it yet.
3. **Deep-read only a few anchor papers per subfield** (he suggests around 5 to 10) and skim dozens. For his best-known case he made several hundred cards over days and weeks.
4. **What to card:** notation, the core claim and its conditions, the baseline, the evaluation setup, one figure ("what does this plot show?"), tricks, and open problems.
5. **Phrase doubtful claims as attributions:** "Paper X claims that ... under ...". That keeps a conjecture from turning into a belief.
6. **Stop** when your time is worth more elsewhere. Later papers on the same topic need fewer cards: one report says reading a follow-up took under an hour.

Put the cards in the [review queue](../craft-of-research/templates/review-queue.md) or your flashcard tool, with the source in the card.

## 5. Running the system

| Question | What the sources say | My default |
| --- | --- | --- |
| How much time? | Nielsen: 15 to 20 minutes a day typically; if you stay above 20, you are adding too fast or falling behind. Gwern reports about 90 to 100 reviews a day in under 20 minutes (anecdote) | 10 to 15 minutes a day, from the 60-minute daily session |
| How many new cards? | Gwern: 3 to 20 a day (anecdote). Reviews fall when you stop adding | At most 5 new cards per session day; pause new cards when the queue is over budget |
| Time per card over its life | Roughly 4 to 7 minutes over 20 years in Nielsen's model, with an 8-second review; Gwern 30 to 40 seconds per card across 3 years (anecdotal). Both models are sensitive to assumptions | Budget minutes, not cards |
| Worth carding? | Gwern's **5-minute rule**: card it if looking it up or not knowing it will cost more than about 5 minutes over your life. Nielsen uses about 10. Foundational "bricks" are an exception | Card foundations, not trivia |
| Too urgent for cards? | Gwern's **5-day rule**: if you need it within about 5 days, cram instead | Cram, then decide whether it deserves a card |
| After a break | Quitting for two weeks and facing hundreds overdue is the classic failure (Borretti). Nielsen's recovery: cap daily reviews, raising the cap 100, 150, 200, 250, 300 | Ramp up the cap; never clear the whole backlog in one day |
| What is the target retention? | FSRS: a retention target trades knowledge against workload; the curve has a minimum, and modest extra time buys a lot of retention (their example: going from 80% to 90% cost about one extra minute a day). The page gives **no recommended number** | Start near 90% and move it by your budget. Lower it for peripheral cards. If reviews exceed the budget, lower the target instead of skipping days |
| Habit | Pick a fixed slot. Nielsen got started with a fun first project. Gwern says time of day does not matter | Same cue every day (see insight 18) |

The cheapest fix for overload is to **stop adding**, then delete or merge the worst cards.

## 6. Measuring it

In addition to the measures in [Practicing Research](../craft-of-research/practicing-research.md#measuring-progress):

| Metric | How | Why |
| --- | --- | --- |
| Retention at about one month | Of the cards that reached a 30-day gap, the share you still pass | Reference: one essay reports 195 users keeping at least 80% of its cards at one month (self-selected readers, so not a target) |
| Longest successful interval | The biggest gap any card has survived | Nielsen's suggestion for tracking growth |
| Cards that keep failing | Count of cards that lapsed three or more times | Usually a bad card, not a bad memory; rewrite or split it |
| Minutes per day, trend | From the daily log | Rising without new cards means overload |

A small test in one essay found that reviewing on schedule raised accuracy from 89% to 96% (n = 16), while a two-week delay lowered it from 91% to 87% (n = 25). The cards overlapped between conditions, which inflated the result, so it supports the direction only.

## 7. Beyond cards

**Learn by making things (Matuschak and Nielsen).** Their argument is that understanding comes from building artifacts, and that a good test of a tool is whether serious practitioners use it for original work. For you this points to **executable notebooks**: take a claim, reproduce it, then change one to five lines and predict the effect before you run it. This is the same as the "tweak and predict" idea in the book's layering insight, with a concrete rule.

**Self-explanation and elaborative questions.** After each paper section, ask "why this loss, why not the alternative?" and write one plain-language page a week. The evidence for self-explanation from text is moderate and for elaborative questions on facts is weak to moderate (my rating of the LessWrong survey's sources). Use them as habits that expose gaps, not as proven boosters.

**Sleep.** The best-supported physical factor in that survey. Exercise has some support but probably a smaller effect than headlines claim (background). Nutrition, supplements, caffeine with theanine and air quality are mostly correlational or weak. A late-night session that costs you sleep is a bad trade.

## 8. What to skip

- **Working-memory training (dual n-back).** Gwern's meta-analysis of 74 comparisons found an overall d = 0.35, but with passive controls it was 0.49 and with active controls 0.14 (confidence interval including zero), no dose-response, and the active-control analysis had low power. His conclusion is that the gain is mostly expectancy and weak controls. He estimates at least 15 hours before any effect might show, which is two to four weeks of your research time. Later meta-analyses found near-zero far transfer (background, not verified from the pages). Spend the time on domain practice instead. This agrees with the book's chapter on working memory.
- **Rereading and highlighting.** Low utility in the large Dunlosky review cited by the survey.
- **Learning styles.** No good evidence for matching.
- **Multitasking.** Costs time and comprehension.
- **Pomodoro, "deep work" and similar productivity techniques.** The survey gives only anecdotes. Use them if they help you, without expecting a measured effect.
- **Shared decks and plugin tinkering.** See the card rules.
- **Carding things you do not yet understand, or "someday" trivia.** Cards without a purpose feel lifeless and make the queue pile up.

A general lesson from the n-back story: demand **active controls**. When you test a learning tactic on yourself, compare it with an equal-effort alternative, not with doing nothing. The "test the system itself" experiments in Practicing Research follow this rule.

## 9. Where these sources refine the book

| Topic | The book | These sources |
| --- | --- | --- |
| Review by use | A harder task reviews the easier skills inside it | Nielsen agrees in spirit (tie cards to projects), but says recalling a fact does not give you the skill, and that cards for "someday" use feel lifeless |
| Schedules | Adapt per person and topic; no table given | Expanding versus equal intervals differ little; gap size depends on the task |
| Intervals | Heavy bookkeeping, so software | A simple tool is enough; the bottleneck is writing good cards and the habit |
| Card design | Not covered | Large literature of practitioner rules (above) |
| Retention target | Not covered | A target retention is a dial; FSRS gives the method but no number |
| Working-memory training | No transfer | Same conclusion, with a worked meta-analysis |
| Elaborative interrogation, self-explanation | Not a focus | Weak to moderate evidence |
| Motivation | Incentives, habit | Adds: start with a fun project and make cards for something you are building |

## What I could not read

- **Incremental reading (SuperMemo), and "The roots of creativity and genius".** The fetch tool refused the `web.archive.org` addresses. I did not work around that. I did not summarize them from memory. If you want them covered, paste the text or give me another route.
- **The Anki tips post (senrigan.io).** The site did not resolve.
- **The cloze paper (ERIC EJ387352).** A scanned image PDF with no text layer. The only cloze material used here is the practical advice from Nielsen, Borretti and Wozniak; the research on cloze itself is not covered.
- **Wozniak's article:** the last 9k characters were not read.
- **Gwern's n-back FAQ:** about 200k of 512k characters, so his final verdict and the later meta-analyses he discusses were not read.
- **Other items in the list** (the software tools, Engelbart's *Augmenting Human Intellect*, the two epistemology entries, the histories of spaced repetition, the Anki-versus-SuperMemo comparison, and the empty "Zettelkasten" and "Knowledge systems" sections) I left out. Most are tools, history or off-topic. Engelbart's essay is long and foundational and could be a separate reading.

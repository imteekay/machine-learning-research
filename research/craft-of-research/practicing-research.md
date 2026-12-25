# Practicing Research

A routine for getting better at research, and a way to check that you are. It applies [Effective Learning](../learning/effective-learning.md) and [Memory Systems and Card Craft](../learning/memory-systems-and-card-craft.md) to [The Craft of ML Research](./the-craft-of-ml-research.md). Numbers in parentheses, such as (13), point to the insights there.

The learning evidence is about skills with checkable answers. Applying it to research is an extrapolation, so treat this whole system as an experiment and [test it](#test-the-system-itself).

## Table of Contents

- [The idea](#the-idea)
- [The skill graph](#the-skill-graph)
- [The week](#the-week)
- [The daily session](#the-daily-session)
- [Spaced review](#spaced-review)
- [Start here: the baseline week](#start-here-the-baseline-week)
- [Measuring progress](#measuring-progress)
- [When you are stuck or flat](#when-you-are-stuck-or-flat)
- [Test the system itself](#test-the-system-itself)

## The idea

"Do research" is too big to practice. Split it into sub-skills, drill the weak ones with fast feedback, and use real projects to put them together. Feel is a poor guide, so measure on a delay.

## The skill graph

Work on the lowest weak skill first (1, 3). **Needs** lists what to shore up before it.

| ID | Skill | Needs | Drill (one rep) | Mastery test |
| --- | --- | --- | --- | --- |
| A | Math and statistics basics | — | Write one identity or derivation on a blank page | Correct and quick on two separate days |
| B | Implement from blank | A | Write one component with no references; run a check against a library | Passes the check unaided, twice |
| C | Read a paper | A | Pass 1 on one paper, then answer the five Cs with the PDF closed | A day later, state claim, evidence and main assumption |
| D | Frame a question | C | Write topic, question and "so what?" for one idea | Someone can say which result would change a decision |
| E | Design a falsifiable experiment | D | Hypothesis, rival explanation, baseline, metric, decision rule, prediction | A critic finds no result you could not have explained away |
| F | Run and debug | B | Inspect data, overfit one batch, find a planted bug | Locates a planted bug within a time box |
| G | Judge results | A | Given a table, say what it does and does not show; add an interval | Names the leak, weak baseline or noise explanation |
| H | Write | E, G | 150 words: claim, evidence, limit | A reader repeats your claim correctly after one pass |
| I | Explain and take critique | H | Five-minute talk without slides; answer three hard questions | You can answer, or say precisely what you do not know |

**Levels**, scored only from what you actually did:

| Level | Meaning |
| --- | --- |
| 0 | Cannot yet |
| 1 | Can with a worked example open |
| 2 | Can unaided, slowly or with errors |
| 3 | Can unaided, correctly and fluently |
| 4 | Can adapt it to a new case or teach it |

Record them in the [skill tracker](./templates/skill-tracker.md).

## The week

About 8 hours: five weekdays of 60 minutes and 3 hours at the weekend. One **primary** track gets the new material. The other two are kept alive by review.

| Day | 40-minute focus block | Skills |
| --- | --- | --- |
| Monday | Learn one new idea at your frontier: worked example, then produce it | A |
| Tuesday | Build it from blank | B, F |
| Wednesday | Read one paper (pass 1, or one section of pass 2), then write its cards (5 to 20, or none if you cannot write 5 good ones) | C, G |
| Thursday | Design or advance one experiment; write the prediction first | D, E |
| Friday | Mixed quiz on the **other two tracks**, then the weakest drill of the week | all |
| Weekend | 2 h experiment or from-scratch build · 30 min [weekly review](./templates/weekly-review.md) · 30 min public note | E to I |

- **Primary track:** virtual cell. To switch, change this line. Switch every 6 to 8 weeks, or at the end of a phase.
- **Friday** alternates: recsys questions one week, healthcare the next, with a few from each.
- **Bad day:** do only the 10-minute review. That keeps the habit (18).
- **Deep debugging:** let it run past the block on the weekend rather than switching topics every few minutes (12).

## The daily session

| Minutes | Step | Rule |
| --- | --- | --- |
| 10 | **Review**: answer what is due in the [queue](./templates/review-queue.md) | Closed-book. Say or write the answer before checking (9) |
| 40 | **Focus**: one drill or task just beyond what you can do | One thing. Phone away. Peek once, then rebuild (5, 13, 19) |
| 10 | **Log**: fill the [daily log](./templates/daily-log.md), add 2 or 3 questions to the queue | Write what you produced, not what you read |

Start each session by writing: *the one thing I will be able to do at the end*. Finish by checking it.

## Spaced review

- Each card is a **question you must produce an answer to**: explain, derive, write, predict or choose. Not "what is the definition of". Write them with the [card checklist](./templates/card-checklist.md); the reasons are in [Memory Systems and Card Craft](../learning/memory-systems-and-card-craft.md#2-writing-good-cards).
- **Understand first, then card.** Cards keep what you understand; they do not teach it.
- **One idea per card**, plus an overview card for long derivations. Rewrite any card you fail twice.
- Intervals: **1, 3, 7, 21, 60 days**. This ladder is a chosen default, not a researched optimum.
  - Clean recall: next step.
  - Recalled after one peek: same step.
  - Failed: one step down, and check the prerequisite.
- Keep reviews within the 10 minutes. If the queue overflows, **stop adding cards** and merge or cut old ones.
- **Is it worth a card?** Card it if not knowing it would cost you more than about 5 to 10 minutes over your life (a rule of thumb from long-time users), or if it is foundational. If you need it within about 5 days, cram instead and decide later. Skip things you can look up and rarely use.
- **New cards:** at most 5 per session day. Tie cards to what you are building; cards for "someday" use tend to be dropped.
- **After a break,** do not clear the backlog in one day. Raise the daily cap in steps (for example 20, 30, 40, 50 reviews) until you are caught up.
- **Retention is a dial.** Around 90% is a reasonable start. Lower it for peripheral cards and raise it for foundations. If reviews go over budget, lower the target instead of skipping days.
- If you used a skill unaided in a project this week, mark its card as passed (11).
- Aim to pass about 80 to 90%. Much lower: cards or steps are too big. Near 100%: intervals are too short.
- Anki works too. Use one system, not both.

## Start here: the baseline week

Do these once before changing your habits, within that week's 8 hours. Write down time, peeks and errors. No preparation: the point is a true starting line.

| # | Task | Time box | Score |
| --- | --- | --- | --- |
| 1 | Derive cross-entropy from maximum likelihood, and the gradient of softmax cross-entropy | 20 min | Level 0-4 |
| 2 | Write a training loop with a validation split from a blank file | 45 min | Time, peeks, does it run |
| 3 | Read a new paper (pass 1), close it, write claim, evidence, assumption, weakness | 30 min | 0-4, checked against the paper |
| 4 | Turn one broad topic into question, "so what?", baseline and falsifying result | 30 min | 0-4 |
| 5 | Explain your current project out loud, recorded | 5 min | 0-4 |

Then fill the skill tracker and put 10 cards in the queue. Keep the outputs: you will compare against them.

## Measuring progress

Track few numbers. Each one should be able to show that you are **not** improving.

### Weekly (effort and hygiene)

| Metric | How | Good |
| --- | --- | --- |
| Sessions done | Count of daily logs | 5 or more of 6 |
| Due reviews answered | Answered / due | 90% or more |
| Recall pass rate | Passed / answered | 80 to 90% |
| Things produced | Code, derivations, predictions, notes | At least 3 |

These show that you practiced, not that you improved.

### Monthly (learning)

| Metric | How | Improving means |
| --- | --- | --- |
| Delayed recall | 10 random cards learned 30 or more days ago, closed-book | Rising or steady as the queue grows |
| Unaided build | Implement one component from blank | Less time, fewer peeks for similar difficulty |
| Paper from memory | New paper, one day later | You catch assumptions and weak baselines you used to miss |
| Question quality | Score your newest question with the [craft doc](./the-craft-of-ml-research.md#crafting-a-research-topic) test; ask one other person | Fewer revisions before it is testable |
| Calibration | See below | Score falls |
| Retention at 30 days | Of cards that reached a 30-day gap, the share you pass | Steady near 80 to 90% |
| Cards failing repeatedly | Count of cards that lapsed 3 or more times | Falls as you rewrite them |
| Longest successful interval | Largest gap any card has survived | Rises |

### Every experiment: predict first

Before running, write the expected result and your probability that the hypothesis holds. After, record 1 or 0.

**Brier score** = average of (probability − outcome)². Lower is better; always saying 50% gives 0.25.

*Example:* you predict 0.8, 0.7 and 0.6, and the outcomes are 1, 0, 1. The score is (0.04 + 0.49 + 0.16) / 3 = 0.23. You are barely better than a coin, mostly because of one confident miss. Ask what that miss assumed.

### Quarterly (the real answer)

Repeat the five baseline tasks with **new material of similar difficulty** (a different paper, a related component). Reusing the same task mostly measures memory of the task. Compare side by side with your old outputs.

Also count finished experiments, public notes, and times a critic changed your plan.

With one person and a handful of tasks, any single month is noisy. Judge by the direction over three months.

## When you are stuck or flat

| Sign | Likely cause | Do |
| --- | --- | --- |
| Same error twice | A missing prerequisite | Drill that skill on its own (3) |
| Recall pass rate under 80% | Cards too big, or never understood | Split them; go back to a worked example |
| Many peeks, not falling | Moved on too early | Set a pass rule and hold it (15) |
| Sessions with nothing produced | Reading has replaced practice | Start the block by writing, not reading |
| Flat after 6 weeks with good hygiene | Drills too comfortable, or no feedback | Pick a harder drill; get a critic |
| Missed days in a row | Block too big or cue too weak | Shrink to 10 minutes; fix time and place |
| Review queue growing | Too many new cards | Pause new cards for a week |
| One card keeps failing | A bad card, or the idea is not understood | Split it, make it specific, or go back to the derivation |
| Cards pass but you cannot use the idea | Recall without skill | Reimplement it and change 1 to 5 lines, predicting the effect first |

In a research problem (not a study exercise), do not apply the peek rule after five minutes. Set a time box of 30 to 60 minutes, write your hypothesis, then look or ask.

## Protect the basics

- **Sleep.** It is the best-supported physical factor for learning in the sources I read. A late session that costs you sleep is usually a bad trade.
- **Do not spend time on working-memory training** such as dual n-back. A careful meta-analysis found the gain shrank to a statistically uncertain size once controls were active. Put the time into the drills above.
- **Do not trust how a session felt.** Rereading feels productive and tests poorly. Retrieval feels hard and tests well.
- **Tweak and predict.** After you reproduce a result, change 1 to 5 lines, write down what you expect to change, and then run it. It builds the link between recall and use, and it gives you a prediction to score.

## Test the system itself

Run one of these for 6 weeks. With so few items the result is a hint, not proof.

- **P1, spacing.** Split 20 new concepts at random: half go in the queue, half are reread once. Predict: the queued half scores higher at 30 days. If not, the queue is not earning its 10 minutes.
- **P2, building.** For 6 ideas, implement 3 from blank and only read about 3, chosen by coin flip. Predict: built ones are explained better a month later.
- **P3, prediction.** Predict every result for 8 runs. Predict: the Brier score of the last 4 is lower than the first 4.
- **P4, card design.** For 10 cards you keep failing, rewrite 5 following the checklist and leave 5 unchanged. Predict: the rewritten ones lapse less over the next month.

## Privacy note

This repository is on GitHub. If you do not want your scores public, keep your filled-in copies of the templates in a folder listed in `.gitignore`.

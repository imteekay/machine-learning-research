# Habit Tracker and Learning in Public: a proposal for [iamtk.co](http://iamtk.co)

It answers two questions:

1. Does the daily practice in [Practicing Research](../craft-of-research/practicing-research.md) fit the habit tracker?
2. How do notes from this repository become public writing on the site?

What I inspected in `iamtk.co`: `src/lib/habits.ts`, `data/habit-tracker/`, the content folders, `data/updates.ts` and `data/updates.json`, and `docs/roadmap/`. A few details (feeds, tags, the importer scripts) come from an exploration I did not re-read myself, and are marked **to confirm**.

## Table of Contents

- [Habit Tracker and Learning in Public: a proposal for iamtk.co](#habit-tracker-and-learning-in-public-a-proposal-for-iamtkco)
  - [Table of Contents](#table-of-contents)
  - [Summary](#summary)
  - [What the habit tracker is](#what-the-habit-tracker-is)
  - [What fits and what does not](#what-fits-and-what-does-not)
  - [Recommended habits](#recommended-habits)
  - [Optional tracker changes](#optional-tracker-changes)
  - [Where the measurements live](#where-the-measurements-live)
  - [Learning in public](#learning-in-public)
  - [From notes to a post: a checklist](#from-notes-to-a-post-a-checklist)
  - [Importer design (not built)](#importer-design-not-built)
  - [Cautions](#cautions)
  - [Suggested order](#suggested-order)

## Summary

- **Tick three things in the tracker, keep the numbers in this repo.** The tracker answers "did I do it today?". The routine's value comes from scores, intervals and predictions, which it cannot hold.
- **Public writing already has homes** on the site: `/papers`, `/notes`, `/updates`. A note's `kind` field already has `lab-log`, `derivation` and `reproduction`.
- **Publish by hand at first,** from a short checklist. Automate only after you have done it a few times.

## What the habit tracker is

Verified in the code:

- A habit is `{ id, label, category, status, entries }`, with category `health | fitness | learning | mindfulness` and status `active | paused | archived` (`src/lib/habits.ts`).
- An entry has `date`, `count` and `level`. But the page keeps only dates where `count > 0` and redraws each as `count: 1, level: 4` (`getCompletedDatesForYear` and `buildCalendarData`). **In practice a habit is done or not done.** Quantities are ignored.
- Each habit is a TypeScript file with an array of dated rows (`data/habit-tracker/*.ts`), registered in `registry.ts`. Logging means editing a file and deploying.
- Learning habits today: `study-ml`, `read-book`, and a paused `practice-guitar`.
- Stats are completion rate over elapsed days, current streak and longest streak, per calendar year.
- The data is public on the site.

Not in the model, as far as I could see: notes, links, units, targets, weekly cadence.

**To confirm:** the exploration also reported that the page is built statically, so a current streak stays frozen until the next deploy, and that there are no unit tests for `habits.ts`.

## What fits and what does not

| Practice from the routine | Fits the tracker? | Why |
| --- | --- | --- |
| Daily review of due cards (10 min) | Yes | Done or not done, daily |
| Daily focus block (40 min) | Yes | Same |
| Daily log written | Yes | Same |
| Weekly review | Poorly | A weekly habit would show about 14% completion and a broken streak |
| Recall pass rate, Brier score, skill levels | No | Numbers, not ticks |
| Review scheduling | No | Needs due dates; keep the queue in markdown |
| Experiment results, notes | No | Content, not a tick |
| Delayed recall test (monthly) | No | One number per month |

The tracker also rewards streaks, and the learning evidence is cautious about counters (insight 17). A tick says you sat down, not that you improved. That is acceptable for **hygiene** but the wrong thing to optimize.

## Recommended habits

With no code changes, three entries in `registry.ts`, category `learning`:

| Habit | Tick when | Replaces or overlaps |
| --- | --- | --- |
| `retrieval-review` | You answered the day's due cards closed-book | New |
| `research-focus` | You finished the 40-minute block with something produced | Overlaps `study-ml`. Either rename `study-ml` or start a new one and pause the old, so the streak means one thing |
| `research-log` | You filled the daily log | New |

Keep the definitions strict: a tick means you produced something, not that you opened a file. That protects against the metric drifting into "I looked at it".

Rule of thumb: if you cannot say in one sentence what ticks it, do not add it. A habit you almost never miss stops informing you; consider retiring it into the routine.

Weekly review is better as a calendar block than as a tracker habit.

## Optional tracker changes

These are described, not recommended as a priority. They would take real work on a personal site and the tracker is fine without them.

1. `cadence: 'daily' | 'weekly'`**.** Completion would be weeks done over weeks elapsed, with a streak counted in weeks. This would make a weekly review honest. It touches `HabitDefinition`, `computeYearStats` and the card UI.
2. **Keep real** `count` **values** and map them to heatmap intensity, so "number of cards reviewed" shows up as darker cells. Today `buildCalendarData` flattens everything to level 4. This changes the meaning of existing data (all existing rows are `count: 1`), so it needs a migration decision.
3. **A** `research` **category.** It needs a change to the `HabitCategory` type and to the filter list in `HabitControls.tsx` (per the exploration, to confirm).
4. **Tests for** `habits.ts`**.** Streak logic has none today.
5. **Current streak at request time.** Only if the frozen streak bothers you.

My view: do none of these until the three habits above have run for a month and you can say what was missing.

## Where the measurements live

Keep them in this repository, in your own copies of the [templates](../craft-of-research/templates/): daily log, weekly review, skill tracker, review queue. Reasons:

- They need numbers, dates and free text, which the tracker cannot hold.
- They contain your scores. A public repository and a public site both show them, so decide deliberately which numbers you are comfortable publishing (see the privacy note in Practicing Research).
- A one-line weekly summary can still go public as an update (below).

## Learning in public

What the site has today, from the files I read:

| Section | Folder or file | Format | Use it for |
| --- | --- | --- | --- |
| Notes | `content/notes/<slug>/en/` | `index.mdx` plus `metadata.json` (title, description, date, `status`, tags, optional `kind`) | Study notes, derivations, reproductions, lab logs |
| Paper readings | `content/papers/<slug>/en/` | Same, plus a `paper` block (title, authors, venue, year, url, arxiv, topics) | One paper, my reading of it |
| Updates | `data/updates.json` | `{ id, date, kind, text, href, linkLabel }`, with kinds `study`, `paper-reading`, `experiment`, `writing`, `code`, `milestone` | One-line progress entries |
| Microblog | `content/microblog/<slug>/en/` | Same files, date with a time | A short thought |

Maturity is already modeled by `status`: `seedling`, `growing`, `evergreen`. Use it honestly: most of what you publish from research is a seedling.

**The ladder.** Each step is more effort and more polish; use the lowest one that suits the work.

| Step | Source in this repo | Destination | Effort |
| --- | --- | --- | --- |
| 1. One line | Weekly review | `updates.json` entry, kind `study` or `experiment` | 5 min |
| 2. Short note | `research-log.md` entry | Microblog or a seedling note, kind `lab-log` | 30 min |
| 3. Paper reading | `02-paper-notes/<paper>.md` | `content/papers/<slug>/` | 1 to 2 h |
| 4. Experiment write-up | `04-experiments/E*/README.md` | Note, kind `reproduction` | 2 to 3 h |
| 5. Derivation or explainer | `01-foundations/*.md` | Note, kind `derivation` | 3 h or more |
| 6. Essay or series | Several of the above | Essay or series | Days |

Writing is also learning: explaining something to a beginner exposes the gaps (see the craft doc's advice on building in public and writing to think). Treat the weekend public-note slot in the routine as part of the practice, not an extra.

**Cadence.** One step-1 update per week, one step-2 to 4 item per month. That fits the 30-minute weekend slot only for the small items; a paper reading or write-up takes a weekend of its own, so alternate.

## From notes to a post: a checklist

Before publishing anything from the repository:

- [ ] **Not private.** No patient data, no credentials, no employer-internal data or code, no private repository content. The healthcare track especially: only public or synthetic data. Company data is covered by your own organization's rules, not by this note.
- [ ] **Rights.** Quote little; the book and papers have their own licenses. Link to PDFs rather than re-hosting them. Do not copy copyrighted figures.
- [ ] **Claim is stated first, with its evidence and its limit.** Use the evidence tags from the notes (`(paper)`, `(code)`, `(my take)`) so a conjecture is not read as a result.
- [ ] **Label the status.** `seedling` for first drafts and anything unreplicated. Say if it is a toy or simulation.
- [ ] **Experiments report negative and inconclusive results** the same way as positive ones, including the pre-registered rule.
- [ ] **The prediction is included** if you wrote one before running; it is the honest part.
- [ ] **Math renders.** The site has `react-katex`, and the MDX layer exposes `InlineMath` and `BlockMath` (`Base/components/MDX/MDX.tsx`). I did not find a markdown math plugin, so `$...$` from the notes probably will not render. **To confirm** before converting a derivation.
- [ ] **Links work.** Relative links into this repository will not resolve on the site; replace them with absolute links.
- [ ] **Images** are copied to `public/<section>/<slug>/` and referenced from there.
- [ ] **Tags** exist. Check `content/tags/` before using a new one (**to confirm**).
- [ ] **Add the update line** in `data/updates.json`.

Also check whether the site already covers the topic: there is a note on learning complex skills, so an effective-learning post should link to it.

## Importer design (not built)

Do this by hand a few times first. If the pattern is stable, a small local script in the research repo could:

1. Read only files that opt in, with `publish: true` in a front-matter block. A default of "not published" matters here: this repository also has `research/usp-masters/` with advisor and admissions material, and `careers/` and `papers/` PDFs.
2. Generate `metadata.json` from the front matter (title, description, date, status, kind, tags, the `paper` block).
3. Convert math to `InlineMath` and `BlockMath`, rewrite links, copy images.
4. Write into a local checkout of `iamtk.co` and stop. You review the diff in git and publish yourself.
5. Add the `updates.json` line.

The `iamtk.co` repo has precedent for importer scripts (`packages/scripts`, for example one that fetches READMEs from another repository), **to confirm** before reusing. Nothing there imports from this repository today.

A dry-run mode that only lists what would be published, and why, is worth building first.

## Cautions

- **Public scores.** The tracker and any repository you push are public. Only publish numbers you are comfortable with.
- **Streaks.** They motivate some people and discourage others after a break. Three habits are enough; keep a recovery rule ("two days off is fine, three means shrink the block").
- **Performative publishing.** A post that exists to keep a streak helps nobody. Skip a week when there is nothing to say.
- **Credit.** Name the source of every idea, especially for work built on someone's paper or the book.
- **Evidence limits.** The learning claims here come from math-course studies, extrapolated to research. Say so when you write about them.

## Suggested order

1. Add the three habits to the tracker and run them for four weeks.
2. In week one, publish one `updates.json` line. By week four, one note using the checklist.
3. Review at four weeks: which habits were useful, which numbers you wanted on the tracker, and whether hand-publishing was costly enough to justify a script.
4. Only then consider cadence, counts, a `research` category or an importer.

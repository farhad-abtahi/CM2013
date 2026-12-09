# Results log — `<your track>`, `<your team>`

> **Copy this file into YOUR team's project repository** (not this scaffold repo) as
> `RESULTS.md`, and add one row per iteration as you go — not the night before the deadline.
> It exists because Chapter 16 §16.3 defines an iteration as *done* only when it (1) runs end
> to end to a result, (2) reports the primary metric **with its spread**, (3) is recorded with
> a note saying what changed and why, and (4) is at least as good as your current best —
> **or** says in writing why the change was kept anyway, or that it was reverted. This table is where (2), (3) and (4)
> land; the code or notebook behind each row is where (1) becomes checkable. It also makes writing the report an assembly
> job rather than an archaeology project.
>
> **This file is graded.** `CAPSTONE_REPORT_RUBRIC.md` **Criterion 9 — Iteration & revision
> history (3 pts)** takes `RESULTS.md` as its evidence, and it asks for one specific thing that
> a forward-only log cannot show: **at least one earlier decision you went back and changed
> because of a downstream result**, with the symptom that sent you back named. A row that
> *lowered* the headline metric and was kept for a stated reason is full-marks evidence, not a
> weakness. Rows here are also direct evidence for "Reproducibility & engineering" and "Report
> quality & defence".

**Track:** `<sleep_edf | ecg_cinc2017 | har | ctg_ctu_uhb | emg_ninapro | bci_eegmmidb>` ·
**Split unit:** `<subject | record | recording>` · **Primary metric:** `<Cohen's κ | macro-F1>` ·
**Evaluation mode(s):** `<new-subject | within-subject + new-subject>`

## Iteration log

Paste the metric straight from the harness — `rep["summary"]` prints the required shape, e.g.
`mean cohens_kappa 0.61 (sd 0.12, range 0.34-0.73 across 8 subjects)`. A pooled number with no
spread is half a result.

| # | Date | What changed & why (one line) | Primary metric **with spread** | Better than current best? | Kept? If not better: why kept, or "reverted" | Commit or tag (if you have one) |
|---|---|---|---|---|---|---|
| 1 | 2026-09-29 | *e.g.* supplied baseline, unchanged — establish the floor | mean κ 0.41 (sd 0.09, range 0.29–0.55 across 6 subjects) | — (baseline) | — | `a1b2c3d` |
| 2 | *e.g.* 2026-10-06 | *e.g.* z-score each recording in preprocessing — reduce between-subject amplitude differences | mean κ 0.40 (sd 0.10, range 0.27–0.54 across 6 subjects) | no | *e.g.* not kept: no improvement, within the spread — reverted | `d4e5f6a` |
| 3 |  |  |  | yes / no |  |  |
| 4 |  |  |  | yes / no |  |  |

*"Better" means better under the same honest harness — same split unit, same evaluation mode,
same seed. A change that lowers the metric can still be the right call (simpler, faster, more
robust across subjects, removes a leak). Say so in the column instead of quietly reverting it:
"kept — κ fell 0.02 but the worst-subject κ rose from 0.18 to 0.31" is a stronger result than a
silent higher mean.*

**Log what did not work too.** A change you tried and reverted is a valid, useful row — Criterion 7
asks for at least one alternative that was tested and did not help. "Kept" means adopted into the
pipeline for the next steps.

**What you compare with.** Your *current best* (the *reference*) is the pipeline you have adopted
so far: the supplied baseline at first, then the last row marked "kept". It is not necessarily the
highest number in the table, because you may have kept a lower-scoring change for a stated reason.
Compare each new change with the reference, never with a row you rejected, and say in the row
which one it is.

**Comparing several options in one stage.** If you try two or three alternatives side by side
(e.g. three filters), number the rows 3a, 3b, 3c and compare each with the same reference in the "better" column;
compare them with each other when you explain which one you chose. Mark the one you carried
forward "kept" and say why; the others are "not kept" with the
reason. If the differences are smaller than the spread, say so: "no measurable difference; kept 3b
because it is simpler" is a good row. The next stage starts from the option you carried forward.

**How to organise branches, commits and logs.** We grade the content of your log, not how you
used git. Pick whichever way of working suits your team; all of these are accepted, and so is a
mix:

| Option | How you work | What the "Commit or tag" column holds |
|---|---|---|
| 1. One branch | everyone commits to `main` | the commit hash |
| 2. A branch per person or stage | e.g. preprocessing / features / classifier, merged into `main` later | branch + commit hash |
| 3. A tag (or branch) per iteration | tag the commit of each iteration; kept ones end up in `main`, reverted ones stay where they are | the tag name, or branch + commit hash |

**If unsure:** keep one `RESULTS.md` on `main` and commit it whenever you add rows.

**Tags, for those new to git.** A tag is a name for a commit. Push your work as usual, then:

```
git tag it-07              # name the commit you just made
git push --tags            # a plain `git push` does not send tags
```

You can also tag a commit you made earlier: find its hash with `git log --oneline`, then
`git tag it-03 <hash>` and `git push --tags`. Any unique name works (`it-07`, `nora-it-03`); it does
not have to match the row number.

**No commit for an iteration?** That happens, e.g. a parameter changed and re-run in a notebook.
Write "notebook only" in the column and name the notebook and the configuration you ran
(e.g. "features.ipynb, n_bands=6, everything else as row 4"), since the cell may hold a different value
now. It does not cost points. Committing as you go is still the better habit: it makes your numbers easy to
reproduce, for you and for us.

Whichever option you use:

- keep what your rows refer to (commits, notebooks, configurations) available until grading.
  The simplest way is to keep your branches and tags: on GitHub, check that "Automatically delete
  head branches" is off if you merge branches. Branch names and merge style do not affect marks;
- how you merge into `main` (normal merge, squash or rebase) is up to you. `main` holds your final
  pipeline;
- several rows may share one commit if it contains everything needed to reproduce each of them
  (e.g. a notebook cell that runs several configurations side by side). Then name the
  configuration or cell in the row;
- more than one log file is fine, e.g. one per person or stage in a `results/` folder. `RESULTS.md`
  then holds the baseline and final numbers, the decision and revision logs and who did what, and
  links to the other logs, which must be on `main` when you submit. Each log says which stages it covers. A revision that crosses from one log to another
  (a later stage sending you back to an earlier one) is described in `RESULTS.md`;
- add rows while the work happens; it is far easier than reconstructing them. Started late?
  Enter past iterations now with their real dates, including the ones that failed.

## ⚠️ Before you fill in many rows — the garden of forking paths

The harness guarantees that **no single run** leaks a subject. It cannot guarantee anything
about the *sequence* of runs. Every row in the table above is scored on the **same**
group-aware folds, and those are the same folds that produce the number you will report. Try
twelve configurations against one held-out set and report the best, and the winner was chosen
partly because it happens to suit *these particular subjects*. Its margin over the runner-up is
optimistically biased, and nothing in the report will look wrong. This is a **selection effect**,
not a leak — which is exactly why the leakage guard cannot catch it, and why it has to be
handled by how you *plan* the work rather than by the code.

It bites hardest here because the cohorts are small: a dozen comparisons on five or six subjects
is a great deal of selection pressure on very little data.

Two defensible ways to handle it. **Say in the report which one you used** — Criterion 7 grades
the quality of the comparison, and this is part of that quality:

| approach | what you do | what it costs |
|---|---|---|
| **an explicit development set** | hold out a few groups *up front* as a DEV set; compare every design option on DEV only; run the chosen pipeline **once** on the untouched evaluation folds and report that | fewer groups serving each purpose — painful on these cohorts — and a noisier DEV estimate |
| **a comparison budget** | decide in advance how many configurations you will compare (a handful, not a sweep), write them into this file **before** you run them, and report the count | you may miss a better option, and you have to resist re-opening the budget once you have seen the numbers — which is the whole discipline |

Either way, two habits that cost nothing:

- **Record the count.** "We compared 6 configurations" belongs in the report. A team that
  compares six and says so is doing better science than one that compares twenty and shows a
  longer table.
- **Read a small margin as no margin.** If the difference between two options is smaller than
  the spread across your subjects/folds, it is not a result. Say "no measurable difference; we
  kept the simpler one" — that sentence earns marks, and claiming the 0.01 does not.

**Related, and equally invisible: *where* your preprocessing is fitted.** The notebook builds
features for every recording **before** `evaluate()` cuts the folds. That is safe for everything
the scaffold ships, because all of it is **stateless** — a fixed filter, or a threshold estimated
from one epoch's own samples. It stops being safe the moment you add a stage that **learns**:
CSP, PCA/ICA, a cohort-wide z-score, a learned artifact template. Fit one of those over all the
recordings and every held-out subject has already shaped the transform that built the training
features — and `assert_no_subject_leak` will still pass, because it checks group ids and cannot
see what a filter was learned from. A learned stage must be fitted **inside** the fold: as a step
in the classifier pipeline (cloned and refit per fold) or via `select_features()`. If you added
one, record here which of the two you used.

## Decision log — the choices behind the numbers

Rows above say *what happened*; this says *what you chose and why*, which is what §16.4 asks you
to make traceable and what the report's defence is built from. There is no single correct
pipeline here — the scaffold deliberately ships options, not answers. One line per decision;
add rows as the pipeline grows, and note the alternative you rejected.

| Pipeline module | Option chosen | Alternative(s) considered | Why this one (one sentence) | Iteration | Revised later? |
|---|---|---|---|---|---|
| 1. Data loading | *e.g.* 8 subjects, both nights | more subjects, one night each | subject-level split needs both nights inside one group | 1 | — |
| 2. Preprocessing |  |  |  |  |  |
| 3. Feature extraction |  |  |  |  |  |
| 4. Feature selection | *e.g.* ANOVA `SelectKBest`, `select_k=20` | `select="none"`, tree importances | cheap and easy to read | 1 | *e.g.* **yes, iter 4** — `select_k=20` was a no-op with 14 features (harness said so); switched to `k=6` |
| 5. Classification, incl. `imbalance` | *e.g.* `imbalance="balanced"` | `"none"`, `"resample"`, `"threshold"` | *(if you kept the default, say you looked and why — a silent default earns nothing)* |  |  |
| 6. Inference |  |  |  |  |  |
| 7. Reporting |  |  |  |  |  |

## Revisions — the ones that went **backwards** (Criterion 9's actual evidence)

Adding iterations forward is a to-do list. What this section wants is the place a number
downstream sent you back **up** the pipeline. One row is enough; two is a good project.
The notebook's "Decision points on this track" section has a symptom → stage table to
diagnose from.

| # | The downstream result that triggered it | Which earlier decision it indicted | What you changed | What happened to the metric |
|---|---|---|---|---|
| 1 | *e.g.* worst-subject κ 0.14 vs. mean 0.61 | stage 2 — no per-recording normalisation | z-scored band powers within each recording | mean κ 0.61 → 0.59, **worst subject 0.14 → 0.38** — kept |
| 2 |  |  |  |  |

## Who did what

One line per person per iteration — the honest-disclosure requirement of §16.7, and the evidence
`INDIVIDUAL_ASSESSMENT.md` asks for. The seven modules do **not** have to map one-to-one onto
people: one person may own several modules, two people may share one, and ownership may rotate
between iterations. Record what actually happened.

| Iteration | Who | Modules / tasks owned | Reviewed by |
|---|---|---|---|
| 1 |  |  |  |

## Final numbers (fill in once, at the end)

| | Value | Under what split |
|---|---|---|
| Primary metric, development (mean + spread) |  |  |
| Secondary metrics (macro-F1 / balanced accuracy / per-class recall) |  |  |
| Held-out set — **scored once, never tuned against** |  |  |
| Supplied baseline, same harness |  |  |
| Yardstick from the dataset card (human ceiling / benchmark / chance) |  |  |
| **Configurations compared** before settling (a number) |  | on DEV folds / on the evaluation folds — say which |
| How option comparison was kept separate from final reporting |  | *e.g.* "separate DEV groups" / "budget of 6, fixed in advance" |

*Grading: `CAPSTONE_REPORT_RUBRIC.md` (team, 30 pts) and `INDIVIDUAL_ASSESSMENT.md`
(individual, 10 pts).*

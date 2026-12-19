# Referee reports and response

The note was reviewed by AI agents before release. No human referee has read it. The reports are reproduced unedited.

| File | Reviewer | What it saw | Verdict |
|---|---|---|---|
| `astra-blind-round1.md` | GPT-6.3-Astra, as a workshop referee (`blind-task.md` is its brief) | only the text of the first draft | release after fixes; 5/10, borderline reject for a workshop |
| `astra-data.md` | GPT-6.3-Astra, as a data auditor | the repository; recomputed the results with its own code | numbers trustworthy after the listed corrections |
| `opus-math.md` | Claude Opus 5.5, mathematics and statistics | the repository; re-derived every formula and checked it against the code | sound after corrections; one substantive error (the mechanism reading in Section 3.2) |
| `astra-blind-round2.md` (`blind-task-round2.md`) | GPT-6.3-Astra, same referee, second round | only the text of the revised draft and its own first report | release after six fixes; 6/10 |
| `astra-blind-round3.md` (`blind-task-round3.md`) | GPT-6.3-Astra, same referee, check of the changes | previous and final text and their diff | fit to release and readable after three exact edits, which were applied; 7/10; soundness 3/4, clarity 3/4, significance 2/4 |
| `cold-retell-round1.md`, `cold-retell-round2.md` | GPT-6.3-Astra with no context | abstract and introduction only | a retelling in Russian and a list of terms it could not explain from the text |

Some line references in `astra-data.md` and `opus-math.md` point to the draft as it was when the reviewer read it.

## What the reviewers confirmed

- Both primary tests of Study 2 and all twelve primary decisions of Study 3 were reproduced by an independent paired bootstrap written from scratch (`astra-data.md`). Nine of the twelve Study 3 tests pass; three do not.
- Every table cell that could be recomputed from the per-episode files agreed. The first-decision regrets were regenerated independently from the action sequences.
- The analysis plans were committed before the result files they govern, and no primary test was switched.

## What was changed in response

**Wrong numbers (2).**
- Power of the non-inferiority test: the draft said 24% and 30%. The 30% used a standard error estimated under the observed gap. The note now computes both values under a zero gap: 24% and 26%.
- "All tasks above 175 pixels need a detour" was 298 of 300. Corrected, with the counts.

**Claims that were stronger than the data.**
- The abstract was rewritten around the two matched gains and their difference, names the planner, the 512-pair fit and the shared tasks, and no longer says that every variant "fails": it gives the rates.
- "Simultaneous 97.5% intervals" became "97.5% intervals (Bonferroni for two tests, at least 95% jointly)".
- "Four directions do not match the full correction" became "not shown to match", with the distinction between a failed non-inferiority test (both seeds) and a clear observed loss (seed 3074 only).
- "Beats correcting any other four directions" (introduced in a revision) was wrong: the control is the mean of 20 random subspaces. Corrected.
- The error decomposition is now presented as suggestive. The text states that a shift common to all candidates can also change the chosen action, and that the correction changes the selected candidate in most tasks even under the Euclidean cost.
- "Better first decision" is now "lower mean first-decision regret", with win/tie/loss counts and the mean remaining path in pixels.
- "A floor effect does not explain the result" became "not purely a floor effect".
- Saturation of the Euclidean distance is offered as a possible reason, not a cause.
- The coordinate probe on the shifted layout is described as refitted there, and the transferred probe's score is given too.
- "As good as the full correction" for the truncated cost became the three pairs of counts, "not an equivalence test".
- Appendix D no longer claims that a four-output regression is "not cheaper in any statistical sense"; it states the identity only.

**The one substantive error (found by the mathematics referee).**
- Section 3.2 offered a "plausible reading": the correction improves the action-dependent forecast along a few slow directions that are most of what the slow-feature cost reads. The stored split of the slow-feature error contradicts it: 81-98% of the reduction lies outside the four slowest directions. The paragraph now reports that split, and the fact that correcting those 188 directions alone changed success by +2.5 and -11.0 points, and draws no mechanism from it.

**Further corrections from the mathematics referee.**
- The moved goal is called an algebraic identity; the condition number of the fitted map is stated.
- The ridge on the covariance and the invertibility of the basis are stated.
- The abstract says "changed", not "raised", for the Euclidean gain, whose interval includes zero on one checkpoint.
- The floor-effect argument now uses the nesting of the four rates on seed 3073 and the log-odds scale only on seed 3074.
- Power and conversion figures are labelled post hoc.
- Two characterisations of related work were corrected (Wang et al.; the Ren et al. row of the table).
- The shift is no longer denoted by the same letter as the success rate.

**Round 2 and round 3 of the blind referee.**
- All six required fixes of round 2 and the three exact replacements of round 3 were applied, with most of the optional rewrites. The abstract was shortened.

**Things that were missing.**
- A table of the three studies, and gain columns in the main table.
- The change of task sampling and of the path-length routine between Studies 2 and 3, now in the main text and the limitations.
- The fact that intervals do not include variation between calibration fits, now in the statistics paragraph and the limitations, with the repeated-fit evidence.
- Definitions of the error split, of the rank correlation and of regret where they are first used.
- Which exploratory checks were listed in advance and which were added after results were known.
- A more careful description of what the build script regenerates and what it only reads.

## What was not fixed

These are objections the reviewers raised that text cannot answer. They stand.

- **Significance.** One environment, one model family, a non-standard planner. The blind referee rated significance 2 of 4 in every round; its overall score went from 5 to 7 of 10. New experiments were out of scope.
- **Length.** The note was planned as four to six pages and is ten pages plus appendices. The referee found it somewhat long for one conditional measurement.
- **Calibration variance.** There is one fitted correction per condition; the variation between fits is large and is not in the intervals.
- **Mechanism.** The explanation in Section 3.2 is observational. The referee's proposed tests (same near-goal states for both scorers; varying which directions are weighted independently of which are corrected) were not run.
- **The other-release checkpoint** is evaluated with approximate action scaling and differs in more than one way from the SADL checkpoints.
- **Study 1 timing** cannot be verified from the commit history: its plan was not under version control.
- **The account of who did what** (the "Use of AI" section) is the author's and the agents' own record. The repository cannot authenticate it.
- **Novelty** rests on a targeted literature search, not an exhaustive one.

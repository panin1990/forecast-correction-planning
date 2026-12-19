# Third review — When Does Forecast Correction Help Planning?

The main result survives the revision. I would release after three local edits, not another experiment. The most consequential edit is in §3.2: the other 188 directions account for most of the measured error reduction, but correcting them alone **cost 11.0 percentage points** on one of the two checkpoints tested for episode success.

I checked every hunk of [the diff](changes.diff) against [the final extraction](current.txt), using [the round-2 conditions](round2-review.md#L108-L113). Quotations normalize line breaks and ligatures. I take the direction shares and seed order from [the assignment](task.md#L3); the printed totals do not independently recover them. This is not an audit of the repository, plots, cited papers or underlying observations.

## 1. Round-2 conditions

1. **R1 — NOT RESOLVED (wording only).** [Abstract](current.txt#L17-L19): “The difference between the two gains was the test we had specified in advance, after an exploratory result on a third checkpoint. Computed before rounding, it was +21.3 and +24.8 points, for one fitted map per checkpoint.” The rounding and fit qualifications are present. The first sentence still calls the contrast the test and leaves the subtraction order implicit. The test concerns whether the contrast is positive. See E1.
2. **R2 — RESOLVED.** [§1](current.txt#L53-L55): “Study 2 tested this interaction on two further checkpoints. Study 3 tested transfer to other layouts and partial corrections, and repeated the original-layout comparison as a secondary analysis. Both plans were committed locally before outcomes were known.”
3. **R3 — RESOLVED.** [Table 2](current.txt#L173-L174): “Rows marked ∗ are the two primary tests and carry 97.5% intervals (Bonferroni for two tests, targeting 95% joint coverage); other intervals are descriptive 95% intervals.” A target, not a guarantee.
4. **R4 — RESOLVED.** [§2](current.txt#L192-L194): “All intervals are over tasks and hold the checkpoints and the fitted components fixed: one map and one basis per main condition, and three calibration sets in Figure 4(c).” This agrees with the caption.
5. **R5 — RESOLVED.** [§3.2](current.txt#L287-L289): “These averages therefore suggest a mechanism without identifying it.” The author now reports a separate decomposition rather than inferring error contributions from weights. The old conjecture is gone. E3 addresses two new claims attached to that decomposition.
6. **R6 — RESOLVED (wording only).** [§6](current.txt#L540-L541): “The repository https://github.com/panin1990/forecast-correction-planning contains the code, the analysis plans in its commit history, and the outcome of every variant on every task.” [Disclosure](current.txt#L567-L569): “Before release it was reviewed by GPT-6.3-Astra and Claude Opus 5.5 agents acting as referees; their reports and a point-by-point response are in the repository under paper/reviews.” Present tense is appropriate for the publication version with the author's release check.

## 2. Required edits to changed passages

**E1 — [Abstract, lines 17–19](current.txt#L17-L19).** Replace the two sentences quoted under R1 with:

> After an exploratory result on a third checkpoint, we pre-specified a test of whether correction helped more under slow-feature than Euclidean scoring. With one fitted map per checkpoint, the slow-feature gain minus the Euclidean gain was +21.3 and +24.8 percentage points, computed before rounding.

**E2 — [§3.1, lines 206–208](current.txt#L206-L208).** Replace the sentence beginning “The interaction is not an artefact” with:

> On seed 3073 the two observed Euclidean success rates (16.0%, 19.3%) lie strictly between the two slow-feature rates (14.3%, 39.0%), so the observed interaction stays positive under any strictly increasing rescaling of success.

The transformed contrast is the sum of the two outer gaps. A merely monotone transformation can flatten both gaps, even without being constant everywhere. Nesting concerns these estimates, not an assertion about all population rates or fits.

**E3 — [§3.2, lines 287–289](current.txt#L287-L289) and [324–325](current.txt#L324-L325).** Replace “They also do not localise it” through “Mean squared candidate error is thus a weak guide to the effect on success” with:

> In Study 2, directions outside the four slowest accounted for 98%, 81% and 89% of the reduction in action-dependent error under the slow-feature metric on seeds 3072, 3073 and 3074, respectively. In Study 3, with new tasks and fits, correcting only those other 188 directions rather than none changed episode success by +2.5 pp on seed 3073 and −11.0 pp on seed 3074 (§3.4).

The old sentence has a dangling “Splitting” and no seed labels. A share of the **reduction** does not establish where the **raw** forecast errs most. For example, the 3072 outside reduction is about 0.161, less than half the raw total of 0.710. The “does little” gloss also obscures a substantial observed loss. From [Table 5](current.txt#L701-L704), subtract four-minus-other from four-minus-none: 25.2 − 22.7 = +2.5 and 10.0 − 21.0 = −11.0 pp. The corresponding counts are 94 versus 79 and 221 versus 287. This is a descriptive cross-study comparison, not a test of the mechanism on the same fits.

## 3. Checks on the other changes

- **Pilot and headline.** The pilot difference is −7/512 = −1.37 pp. With 600 tasks, each one-decimal percentage identifies a unique count. [Table 2](current.txt#L179-L185) gives primary interactions (148 − 20)/6 = +21.33 and (224 − 75)/6 = +24.83 pp; mean +23.08 pp. On 3074 the log-odds interaction is +1.56. The secondary repeat there gives (173 − 118)/6 = +9.17 pp. The other release gives (71 − 166)/6 = −15.83 pp despite two positive gains.
- **Error and algebra.** [Table 3](current.txt#L265-L269) gives slow-feature action-dependent reductions of 0.164, 0.672 and 0.701 (23%, 55%, 77%); the reported shares imply roughly 0.161, 0.544 and 0.624 outside the four. The other release's total errors rise from 0.559 to 1.021 and 0.454 to 0.707. The held-out numbers moved from Appendix A without changing. The stated ridge and square basis are consistent with [Appendix D](current.txt#L819-L831): VᵀCV = I gives C⁻¹ = VVᵀ, so Vᵀ preserves the whitened inner product in Euclidean coordinates and the pulled-back projector is orthogonal in that inner product. The moved-goal identity is correct for invertible W. I read the condition number and goal location as separate empirical reports, not one as proof of the other.
- **Transfer and partial corrections.** [Tables 5–7](current.txt#L688-L740) give 3/4 and 6/8 passes; 1 − 0.05/12 = 99.5833%. The 11-pixel interactions are +22.5 and +14.17 pp. At 126 pixels on 3074, +1.5 − (−4.0) = +5.5 pp despite 20 versus 50 successes for corrected slow versus baseline. Refitting both rather than the map alone gives (213 − 274)/6 = −10.17 pp. The revised map/basis headers and reverse-transfer units agree with the numbers.
- **Post hoc diagnostics.** With observed discordance d, the stated normal approximation at zero true difference gives Φ(0.05√(600/d) − 2.64) ≈ 24% and 26%. Conversion is 230/401, 250/314, 347/532 and 460/499, rounding to 57%, 80%, 65% and 92%. The regret comparison now concerns means, not prediction of individual wins. These marginals cannot verify paired bootstrap limits.
- **Remaining changes.** [Table 8](current.txt#L843-L866) gives 28→19, 26→32 and 20→100 at β = 1; every tested β from 1.5 to 3 improves all three counts. The revised Ren row agrees with its footnote; the Wang description now concerns predictive association rather than causal exclusivity. The execution rule, calibration-draw caveat and audit disclosure are consistent with the protocol. I found no further substantive or readability problem in the changed passages.

## 4. First reading and verdict

**Abstract and introduction on one reading: YES.** A new ML reader can tell what was frozen, what was fitted, which gains are being compared and why a positive difference need not mean useful planning after transfer. The introduction gives the subtraction order explicitly. The one-fit limit, large-shift ceiling and approximate comparator keep the result narrow. E1 makes the abstract independently precise; the main result is already understandable.

FIT TO RELEASE as a narrowly scoped technical note with public data and referee reports: **YES AFTER THE EDITS LISTED ABOVE**.

TEXT CLEAR AND READABLE: **YES AFTER THE EDITS LISTED ABOVE**.

Scores for the final text as read: **Soundness 3/4; Clarity 3/4; Significance 2/4; Overall 7/10 (workshop short paper); Confidence 4/5.**

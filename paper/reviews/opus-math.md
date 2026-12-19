# Mathematics and statistics referee report

Reviewer: Claude Opus 5.5 sub-agent, mathematics and statistics referee. Date: 19 Dec 2026.

Version reviewed: the **current** `paper/main.tex` (370 lines, modified 14:33). Numbers were read from `paper/numbers.tex`. I started on an earlier draft. Where that draft had a problem the current text has already fixed, I say so under "Resolved".

Method. I derived every formula myself in the note's column convention. I then checked each one against the row-vector code (`control.py`, `night/src/trial.py`, `final/upstream_sfa/pfi/sfa.py`, `night/transfer/run_transfer.py`) and numerically on the stored Study 2 fit of seed 3073 (`night/runs/3073/fit.npz`), using numpy on the CPU with one thread. I did not run any model.

---

## Findings

### F1. Section 3.2, "A plausible reading …": the proposed mechanism is contradicted by the note's own stored diagnostic. **Severity: error (interpretation)**

**Location.** §3.2, second paragraph: "the ridge map improves the action-dependent forecast along a few slow directions. Those are a small part of the Euclidean total but most of what the slow-feature cost reads." Findings item 2 depends on the same reading.

**Evidence.** `night/src/explain.py` already splits the slow-feature metric into the four slowest directions (`slow4`, `P[:, :4]`) and the other 188 (`rest`, `P[:, 4:]`). The squared $M_\beta$ norm is exactly the sum of the two parts. From `night/runs/real_errors.csv` (Study 2, first decision, 600×64 candidates), the drop in action-dependent error, raw minus corrected, is:

| seed | under $M_\beta$, all directions | slowest 4 | other 188 | share from the other 188 |
|---|---|---|---|---|
| 3072 | 0.164 | 0.004 | 0.160 | 98% |
| 3073 | 0.672 | 0.125 | 0.548 | 81% |
| 3074 | 0.701 | 0.076 | 0.625 | 89% |

The four slowest directions carry 92–95% of the cost **weight** (`fits.csv`). But 81–98% of the reduction in action-dependent error, measured under $M_\beta$, comes from the remaining 188 directions, which carry 5–8% of the weight. Before correction, these directions also hold 30–72% of the raw action-dependent error under $M_\beta$, because the raw forecast errs much more there than in the slowest directions.

The stored data therefore show something different from the sentence in the note. The correction mostly removes large action-dependent errors in directions of moderate weight. It does not mainly act on "a few slow directions that are most of what the cost reads".

The partial-correction results fit this. Correcting the slowest four (`top4`) is worse than the full correction on seed 3074. Correcting all but the slowest four (`rest4`) performs poorly in episodes, even though it removes most of the mean-squared reduction. So mean squared candidate error is a weak guide to the effect on success, which is itself worth saying.

**Correction.** Replace the reading with one the data support, for example:

> "Splitting the slow-feature metric further, most of the reduction in action-dependent error (81–98%) lies outside the four slowest directions, in directions that carry little weight individually but where the raw forecast errs most. Mean squared candidate error therefore does not localise the mechanism; Section 3.4 shows that correcting the four slowest directions alone is not enough."

At minimum, delete "a few" and "most of what the slow-feature cost reads". Findings item 2 is acceptable as worded, because it only says "also reduces the error that differs between candidates".

### F2. §2, "The correction is a change of cost": the moved goal is exact but numerically degenerate, and invertibility is stronger than needed. **Severity: imprecise**

**Derivation.** With $h=g-\bar y+W\bar z$ we have $R(\hat z)-g=W\hat z-h$. Hence $c_M(R(\hat z),g)=\hat z^\top W^\top MW\hat z-2\hat z^\top W^\top Mh+h^\top Mh$ for symmetric $M$. This is Eq. 3, and it is correct.

If $W$ is invertible and $g'=\bar z+W^{-1}(g-\bar y)$, then $Wg'=h$, so $(W\hat z-h)^\top M(W\hat z-h)=(\hat z-g')^\top W^\top MW(\hat z-g')$ exactly, with no dropped constant. This is correct.

In the code's row convention the column matrix is $W=$ `w`$^\top$ and $M=PP^\top$. Numerically, on seed 3073:
- Eq. 3 reproduces the code's score with relative error $7\times10^{-13}$.
- The moved-goal form reproduces it with relative error $2\times10^{-9}$ and the same argmin.
- $PP^\top$ equals $V\mathrm{diag}(w)V^\top$ to $5\times10^{-8}$.

Two problems remain.

1. **Numerical degeneracy.** The fitted $W$ has condition number $8.7\times10^{6}$. 134 of the 192 eigenvalues of $X_c^\top X_c$ are below 1, against a penalty of 0.01. For a typical goal, $\lVert g'-\bar z\rVert\approx 2.7\times10^{3}$, while forecasts lie about 13 from $\bar z$. The moved goal is an algebraic identity, not a meaningful point in latent space. "Scored … against a moved goal" should not be read geometrically.
2. **Invertibility is not required.** For positive semidefinite $M$, $W^\top Mh\in\operatorname{range}(W^\top M^{1/2})=\operatorname{range}(W^\top MW)$. So $g'=(W^\top MW)^{+}W^\top Mh$ always gives $c_M(R(\hat z),g)=c_{W^\top MW}(\hat z,g')+\text{const}$. The conclusion that "each variant is a fixed quadratic cost on the raw forecast" holds without any condition. Eq. 3 alone already gives it, and the note says so.

**Correction.** Append: "($M$ positive semidefinite suffices if $W^{-1}$ is replaced by a pseudo-inverse and a candidate-independent constant is allowed. Our fitted $W$ is invertible but has condition number about $10^7$, so $g'$ lies far outside the range of the latents; the identity is algebraic, not geometric.)"

Also call $W^\top MW$ a "positive semidefinite quadratic form" rather than a "metric". It is positive definite only if $W$ is invertible and $M\succ0$.

### F3. §2, "Two costs": the "small ridge" on $C$ is as large as the smallest eigenvalue of $C$. **Severity: imprecise**

`SlowBasis` adds $\varepsilon=10^{-6}\,s_{\max}$ to every eigenvalue of $C$. On seed 3073, $\varepsilon=3.7\times10^{-5}$, which is larger than the smallest eigenvalue, $2.3\times10^{-5}$. The normalisation $V^\top CV=I$ therefore holds only for the regularised matrix. For the plain sample covariance, $\max|V^\top CV-I|=0.49$ and the smallest diagonal entry is 0.51. For the regularised matrix the deviation is $5\times10^{-12}$. The note's "(with a small ridge)" is honest but not reproducible.

**Correction.** "… the covariance $C$ of the latents, regularised by adding $10^{-6}$ times its largest eigenvalue to the diagonal, and the uncentred second moment $C_\Delta$ … We solve $C_\Delta V=CV\Lambda$ with $V^\top CV=I$ for this regularised $C$; $V$ is square and invertible (all 192 directions are kept)."

Invertibility of $V$ is also needed in Appendix D (see F9).

### F4. Abstract: "raised success … by +3.3 … points". **Severity: imprecise (inferential weight)**

The Euclidean gain on seed 3073 is +3.3 pp with 95% interval [−0.3, +7.0], so the data do not show that it is positive. Write "changed success … by +3.3 and +12.5 points". Alternatively, say that the Euclidean gain is not distinguishable from zero on one checkpoint.

### F5. The primary tests concern one fitted map, while the headline wording reads as if it were about the procedure. **Severity: imprecise (inferential weight)**

The Statistics paragraph and the "One fit per condition" limitation are correct: the intervals condition on one correction and one basis. Even so, the note's own repeated fits show variation comparable to the effects:
- seed 3072: 38, 40 and 36 successes with three new calibrations, against 23 out of 80 with the original;
- seed 3073: the Euclidean gain flips sign with a second calibration draw, from +5.8 to −8.3 pp;
- seed 3073 does +17.8 pp better on its own layout with maps fitted on another layout.

The abstract and Findings item 1 say "the correction raised …" and "the interaction is …". Readers will take this as a statement about fitting a 512-pair correction. It is a statement about one fitted map per checkpoint.

**Correction.** Add one clause to Findings item 1 (or the abstract): "for one fitted correction per checkpoint; refitting on new calibration data changes these numbers substantially (Section 3.3)."

### F6. §3.1, floor effect and log-odds: the argument is sound but weaker than it could be. **Severity: imprecise / improvement**

The log-odds check (`build.py:logodds`) does what the note says: log-odds of the marginal success rates, 0.5 added to counts, paired task bootstrap, labelled post hoc. Its results are +1.11 [+0.76, +1.46] and +1.56 [+1.23, +1.93].

A logit check covers only one scale, though. A stronger result, free of any transformation, is available for two of the three SADL seeds.
- **Seed 3073.** The cell means are $C=14.3<A=16.0<B=19.3<D=39.0$, so $[A,B]\subset[C,D]$. For every strictly increasing transform $f$, $f(D)-f(C)>f(B)-f(A)$. No monotone rescaling can remove the interaction.
- **Seed 3072.** The Euclidean gain is negative and the slow-feature gain positive. This is a crossover, which is invariant under any monotone transform.
- **Seed 3074.** The cell means are $A=43.7<C=52.3<B=56.2<D=89.7$. The intervals are not nested, so some monotone transform compressing the top of the scale removes the interaction. Here the claim rests on the choice of the logit scale.

**Correction.** "The interaction cannot be removed by any monotone rescaling of the success probability on seeds 3073 and 3072 (the cell means are nested or cross); on seed 3074 it keeps its sign on the log-odds scale (+1.56; post hoc)."

### F7. §3.4, power: correct as computed, but it should be labelled post hoc where it is stated. **Severity: stylistic**

`build.py` computes $\Phi\bigl(0.05/\sqrt{\hat p_d/600}-z_{1-0.05/12}\bigr)$ with the observed discordance $\hat p_d$ (0.407 and 0.372). It assumes a true difference of 0, so the paired variance is $p_d/n$. I recomputed 23.6% and 26.5%, which the text gives as 24% and 26%. Both are correct.

The earlier draft's 30% came from the `achieved` row of `power.csv`. That row uses the bootstrap SE, which reflects the observed difference of −18.8 pp, not a true difference of zero. The current draft is right to use $\sqrt{p_d/n}$.

Plugging the observed discordance into a power formula is a post-hoc power calculation. Deviation (iv) says so, but §3.4 does not.

**Correction.** Insert "(normal approximation, using the observed discordance; computed post hoc)". The planned figure in `power.csv` at discordance 0.3 was 34%. Stating that the plan assumed lower discordance would help the reader.

The non-inferiority wording itself is correct. The note says "does not pass on either … leaves the question open" for seed 3073 and gives seed 3074 as "a substantial observed loss". It nowhere treats failure to show non-inferiority as proof of inferiority. Optionally, for seed 3074: "the descriptive 95% interval lies entirely below −5 pp".

### F8. §3.4, coverage and conversion: post hoc, conditioned on a post-treatment event, no interval. **Severity: imprecise**

`replay.py` counts a task as covered if, at any decision, at least one of the 64 candidates from the current state passes within 16 px of the goal. "Conversion" is successes divided by covered tasks. This is a valid conditional rate, since every success implies the state was covered (asserted in `replay.py`). The counts agree: 230/401 = 57%, 250/314 = 80%.

However:
- (a) The comparison conditions on an event that the policy itself causes. The note says so ("not causal"), which is good.
- (b) This conversion analysis is not in either plan. The night plan lists coverage only as a first-proposal diagnostic.
- (c) No interval is given.

**Correction.** Add "post hoc, no interval" to the sentence. The current hypothesis wording ("One hypothesis is …") is appropriately cautious.

### F9. Appendix D: correct, but state that $V$ is invertible; one sharper characterisation is available. **Severity: stylistic**

**Derivation.** Let $q=V^\top(\hat z-g)$. Since $M_\beta=V\mathrm{diag}(w)V^\top$, the cost is $\sum_j w_jq_j^2$. Requiring $V^\top(\hat z'-g)=q+SS^\top V^\top\delta$ gives $\hat z'=\hat z+V^{-\top}SS^\top V^\top\delta$, so $L=V^{-\top}SS^\top V^\top$. This is correct and needs $V$ square and invertible.

$L^2=L$ because $S^\top S=I$. $L$ is not symmetric (on seed 3073, $\max|L-L^\top|=2.0$), so in Euclidean terms it is indeed oblique. It is, however, the orthogonal projection for the inner product $\langle a,b\rangle=a^\top VV^\top b=a^\top C^{-1}b$: $VV^\top L=VSS^\top V^\top$ is symmetric. For axis-aligned $S$ it is also $M_\beta$-self-adjoint (checked to $2\times10^{-7}$); for random $S$ it is not.

The code matches in the row convention:
- `run_transfer.evaluate` builds `x=(p-g)@V` and `y=(R(p)-g)@V`;
- `top4` replaces the first four coordinates;
- `rand` computes `x+((y-x)@Q)@Q.T`.

This is exactly $q+QQ^\top V^\top\delta$. The identity reproduces to $6\times10^{-13}$.

**Correction.** "…with $V$ square and invertible, $L=V^{-\top}SS^\top V^\top$ … It is the orthogonal projection in the whitened inner product $a^\top C^{-1}b$ (since $V^\top CV=I$), and an oblique projection in the Euclidean one."

Optionally add: for random $S$, $\mathrm{diag}(w)$ and $SS^\top$ do not commute, so the cost does not split into a subspace part and a complement part.

### F10. Related work, Wang et al.: overstated. **Severity: imprecise**

"Show in a gridworld that only error along decision-relevant directions affects behaviour." The paper (`2609.32322`, abstract) shows that error on decision-relevant state **dimensions** predicts planning much better than total error ($\rho=-0.84$ against $-0.25$). It does not show that other error has no effect.

**Correction.** "show in a factored gridworld that error on decision-relevant state dimensions predicts planning success far better than total prediction error".

### F11. Table 3, Ren et al. row: incomplete. **Severity: imprecise**

The "Predictor" column says "retrained on-policy". But the 1.7% → 77.8% result the note quotes is with the **official, unchanged** predictor (Ren et al., Sec. 5.1 and Table 1). Retraining is their additional step.

**Correction.** Write "unchanged; also retrained on-policy". The footnote about Table 11 is accurate (`final/sfa-paper.txt`, l. 1164).

### F12. Introduction: the 26% MSE reduction is not typical of the confirmatory checkpoints. **Severity: imprecise (framing)**

The pilot's 26.3% reduction comes from `sadl.npz`, which uses the default task distribution. On the Study 2 held-out pairs, the Euclidean error falls by only 1% and 3% on seeds 3073 and 3074 (11% on seed 3072), against 58% and 82% under $M_\beta$ (Appendix A). Readers will carry the "−26%" into the main results. The Appendix A numbers actually support the note's thesis better.

**Correction.** Add to §3.2 or Findings item 2: "on the Study 2 held-out pairs the correction lowers the Euclidean error by only 1–3% on seeds 3073 and 3074, against 58–82% under $M_\beta$."

### F13. Study 2 multiplicity: correct, but conservative and slightly mis-framed. **Severity: stylistic**

Two two-sided 97.5% intervals give simultaneous coverage of at least 95% (Bonferroni). The caption says this correctly. But the plan's decision rule was that **both** lower bounds exceed 0. That is an intersection–union (conjunction) test, which controls the error rate at the per-test level without any adjustment. The directional test "lower 97.5% bound > 0" also has one-sided level 1.25% per test. The adjustment is therefore valid but conservative. No change is needed; one clause would help: "(the plan required both bounds to exceed zero, for which this adjustment is conservative)".

### F14. Notation: $s$ means two things. **Severity: stylistic**

In §2, $s$ is both the shift in the cross-term statement and the success rate in Eq. 4. Rename the shift to $\sigma$ or $b$.

The earlier draft's clash between $u,v$ (means) and $v_j$ (eigenvectors) is fixed by $\bar z,\bar y$.

### F15. §3.4, "regret": endpoint only. **Severity: stylistic**

`firststep.py` measures regret as the exact path length from the **endpoint** of the 25-step sequence: $(d_{\text{pick}}-\min d)/\mathrm{range}\,d$ over the 64 candidates. A candidate that passes within 16 px of the goal mid-sequence, which counts as success, can still have positive regret. I checked that the picks recomputed in `firststep.py` equal the executed picks for all six arms on both seeds (100%).

**Correction.** Add "measured at the endpoint of the sequence" to the Figure 3 caption.

---

## Resolved since the earlier draft

These were problems in the earlier draft that the current text no longer has.

- **"Only the second can change which candidate has the lowest cost, apart from the cross term."** This was misleading. The error common to the candidates changes cost differences through $2\bar e^\top M\bigl((y_i-g)-(y_j-g)\bigr)+2\bar e^\top M(\varepsilon_i-\varepsilon_j)$, so it can change the choice. The current text ("Both parts can change the chosen action … suggest a mechanism without identifying it") is correct.
- **"Changes … only through $2(\hat z_i-\hat z_j)^\top Ms$."** Now "by exactly …, which can reverse their order". For symmetric $M$, $c(\hat z_i+s)-c(\hat z_j+s)=c(\hat z_i)-c(\hat z_j)+2(\hat z_i-\hat z_j)^\top Ms$, so this is correct. "Symmetric $M$" is now stated.
- **Power "24% and 30%".** The 30% came from the bootstrap SE under the observed difference, not under a zero difference. Now 24% and 26%, which is correct (F7).
- **"Simultaneous 97.5% intervals".** Now "97.5% intervals (Bonferroni …, at least 95% jointly)", which is correct.
- **Truncated cost "is as good as the full correction".** Now "similar counts and not an equivalence test", which is correct.
- **Appendix D "not a cheaper estimator in any statistical sense".** Removed. The linearity claim that remains is correct (see below).

---

## Verified as correct

**Eq. 1, ridge objective.** The code solves $(X_c^\top X_c+0.01I)\,w=X_c^\top Y_c$ for row vectors. In column form $W=Y_c^\top X_c(X_c^\top X_c+0.01I)^{-1}$, which is the minimiser of the stated objective. My implementation and the code agree to $2.6\times10^{-5}$, the precision of float32 storage.

The penalty is on $W$ only. The intercept $\bar y-W\bar z$ is unpenalised, which is implicit in the centring, and the note's equation shows this correctly. $\bar z$ and $\bar y$ are the means over the 512 fitting pairs.

**Eq. 2.** The weights are $w_j=(\lambda_j/\lambda_1)^{-\beta}$ with $\lambda_1$ the smallest eigenvalue (`eigh` returns them ascending). `projector` uses $P=V\sqrt{w}$, so the code's cost $\lVert(p-g)P\rVert^2$ equals $(z-g)^\top M_\beta(z-g)$. The normalisation by $\lambda_1$ does not affect the argmin.

The definitions of $C$ and $C_\Delta$ are also right: $C$ is centred with $N-1$; $C_\Delta$ is the uncentred second moment over 19,000 stride-5 pairs. A small $\lambda$ means slow relative to spread, i.e. a small Rayleigh quotient. One caveat on $C$ is in F3.

**Eq. 3, moved goal, metric $W^\top MW$.** Correct; derivations and numerical checks are in F2.

**Cross term.** Correct as now worded.

**Eq. 4.** The interaction is a difference of differences of success proportions, equal to the mean over tasks of $D-C-B+A$ (`stats.py:contrasts`, `stats_transfer` expression `DOO-CO-BO+A`). The added remark that $I$ can be positive when the corrected slow-feature planner is worse than the baseline is correct; seed 3074 at 126 px is an example.

**Appendix D, algebra.** Correct and matches the code (F9).

**Appendix D, "ridge regression is linear in its targets".** Correct: $B_S=S^\top V^\top W$ for targets $S^\top V^\top(y_i-\bar y)$, with the same inputs, centring and penalty, because the penalty does not involve the targets. `fit_check.py` confirms this to $<10^{-7}$ in double precision. Against the stored map the difference is at most $2.3\times10^{-6}$ (`fits.csv`), so "below $2.5\times10^{-5}$" is true but loose.

**"Under a cost truncated to $k$ directions, correcting those $k$ and correcting all are the same policy."** Correct. The truncated cost $\sum_{j\le k}w_jq_j^2$ depends only on the first $k$ coordinates, so scores, argmin with first-index tie-breaking, and by induction the whole closed loop coincide. In the code, `grid.py` builds `trunc` from raw coordinates and `both` from corrected coordinates restricted to the same first $k$.

**Random-subspace weight.** For Haar-distributed $S$, $\mathbb{E}[SS^\top]=(k/192)I$, so the expected weight share is $4/192=2.1\%$. The realised mean over the 20 subspaces is 1.7%. Both are correct.

**Bootstrap.**
- Studies 2 and 3 resample whole tasks with one count matrix shared by all arms and contrasts, which is a correct paired percentile bootstrap: 10,000 draws with PCG64 seed 129001 (`stats.py:counts`) and 40,000 with seed 601219 (`stats_transfer.replicates`).
- Study 1 uses 5,000 draws (`final/factor.py`).
- The 97.5% intervals are the 1.25th and 98.75th percentiles.
- The Study 3 bounds are the $100\cdot0.05/12=0.417$th percentile, compared with a strict ">" against the threshold. Bonferroni over 12 one-sided tests gives family-wise error at most 5%, as stated.
- With 600 tasks and bounded contrasts the percentile bootstrap is appropriate. About 167 draws lie in the tail at $\alpha/12$, so Monte Carlo error is small.
- The intervals describe task sampling (including the candidate sequences, which are drawn per task) conditional on the fits, exactly as the Statistics paragraph says.

**Pre-specification and timing.** Plan commits came before the result files: `36eba9f` at 03:30, `night/runs/3073` written from 03:33; `6468ea7` at 05:08, transfer cache from 05:22. The primary families in the note match `night/LOCK.md` and `night/transfer/LOCK.md`, and the mean of the two interactions is listed in the plan as descriptive. Post-hoc items are labelled as such: log-odds, the both-minus-correction-only contrast, first-decision comparisons, power, and the second calibration draw. The exception is conversion (F8).

**Table 2 (`explain.py` and `real_ci.py`).**
- The residual is (forecast, raw or corrected) minus the encoder latent of the frame rendered at the candidate's true endpoint, for the 64 first-decision candidates of every Study 2 task.
- Residuals are projected by $I/\sqrt{192}$ (L2) or by $P$ (slow-feature).
- "Common" is $\lVert\text{mean over the 64}\rVert^2$; "action-dependent" is the mean over the 64 of $\lVert e_i-\bar e\rVert^2$. Both are averaged over the 600 tasks, and total = common + action-dependent exactly.
- "L2" is therefore a per-dimension mean square, and the slow-feature column is $e^\top M_\beta e$.
- The intervals are a 10,000-draw task bootstrap of the per-task change (descriptive).
- The current caption describes all of this accurately, and the "gain" columns are $B-A$ and $D-C$.
- The interpretation is a separate problem (F1).

**§3.2, rank correlations.** These are the per-task Spearman correlation between cost and exact path length from the endpoint, averaged over tasks (`night/audit/candidates.py`). The values match. "The correction does change the selected candidate in most tasks" is true: arms A and B pick the same candidate in only 19% (seed 3073) and 29% (seed 3074) of tasks.

**§3.4, first-decision regret.** As defined in the Figure 3 caption and `firststep.py`, with a 40,000-draw paired bootstrap, labelled post hoc. The win/loss counts and mean remaining path lengths are consistent with it.

**Interaction numbers in the text.**
- Band interactions are not positive below 100 px: −7, −6 and 0 pp.
- On seed 3074 at 126 px, $I>0$ while the corrected slow-feature planner (3.3%) is worse than the baseline (8.3%).
- All checked against the per-episode CSVs.

**Related work, checked against the local full texts.**
- Cheung & He: −93.1% error and −0.67 pp on TwoRoom (Table 2).
- Ren et al.: 1.7% → 77.8% on far goals; β = 2 fixed; Table 11 contents; CEM with 300 samples, best 30, 30 iterations.
- Jang & Ryoo: 60.0 → 96.7; "Our method repairs only the cost"; the encoder and predictor stay frozen.
- Bui et al.: k = 42; a post-training projection with the predictor unchanged.
- Niu et al.: offset plus action-dependent part; "The offset effectively shifts the planner's goal".
- Zou et al.: 94% on PushObj (their main task); squared-error costs.
- Min et al.: centre/response split; oracles that are not deployable; native cost.
- Hu, Kang and Fang et al.: representation retrained, planner and cost kept.

All accurate except F10 and F11.

**Novelty statement.** It is worded defensibly. It is narrow (a fitted post-hoc correction × cost geometry × shared candidates), hedged ("targeted rather than exhaustive"), and offers a replication reading. Given Min et al. and Zou et al., who use the same split and the same identity, the note correctly limits its claim to the crossing.

---

## Verdict

**Sound after the listed corrections.**

The mathematics is correct: Eqs. 1–4, the moved goal, the metric $W^\top MW$, the cross term, Appendix D with $L=V^{-\top}SS^\top V^\top$, linearity of ridge in its targets, and the truncated-cost equivalence all agree with my derivations and with the row-vector code. Only conditions and precision are missing (F2, F3, F9).

The statistics are correctly described and appropriate:
- paired task bootstrap;
- Bonferroni at 2 and at 12 tests;
- the interaction on the probability scale;
- non-inferiority worded as "not shown", not as "shown inferior";
- power recomputed as 24% and 26%.

The one substantive error is the mechanism reading in §3.2 (F1), which the stored split of the slow-feature metric contradicts. F4 and F5 give the headline wording slightly more weight than one fitted map per checkpoint supports.

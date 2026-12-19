# Independent pre-release data audit

**Verdict: yes after the listed corrections.** Both Study 2 confirmations and all 12 Study 3 decisions reproduce. Nine of the latter clear their adjusted bounds; three do not. The main risks are overclaiming what four directions accomplish, interpreting diagnostics as mechanisms, and overstating what was planned or can be rebuilt.

**Version.** Baseline: 19 December 2026, 13:59 +05 compiled draft. The [manuscript](<../main.tex>) and generated numbers changed during review. “Revised” marks fixes I saw in later source or values, not certification of a final PDF. I count each issue once, including fixes seen in progress and one new overclaim in the revision.

## Discrepancies and suggested wording

| Location | Note says | Data give / suggested correction | Severity |
|---|---|---|---|
| 1. §3.4, power | 24% and 30% at observed discordance if the true difference is zero | **Revised in generated values.** 24% and **26%** at zero gap. The old 30% uses the observed-gap bootstrap SE. Formula below. | wrong number |
| 2. Appendix C, distance | All tasks above 175 px need a detour | **298/300**, not 300/300. Two straight paths in the 175–200 band. Say “all but two”; six of the first 200 need a detour. | wrong number |
| 3. Abstract, ranges | −5 to +20 pp and +20 to +37 pp “across our runs” | **Partly revised.** Rounded extremes for **Table 1 SADL far rows**, not all original-layout experiments. Exact ranges −5.17 to +19.67 and +20.50 to +37.33; the second 3073 calibration gives −8.33 Euclidean. Say “in the original-layout SADL comparisons in Table 1, about …”. | misleading wording |
| 4. Abstract, large shift | “every variant fails until the correction is refitted” | **Partly revised.** None of eight unrefitted cells is zero. Basis-only refits reach 9.50% and 13.17%. Drop “until/unless”: “With neither component refitted all four solve under 9%; refitting the correction alone raises D to 26% and 46%.” | misleading wording |
| 5. Abstract and §1 | Four directions “do not match” / “not sufficient” | **Revised in abstract.** Noninferiority not established on either. A loss larger than 5 pp is clear descriptively only on 3074. On 3073 the interval crosses both −5 and 0. Use the revised abstract's distinction in headings too. | misleading wording |
| 6. §1 finding 4, revision | “beats correcting any other four” | No such test. Say “beats no correction, correcting the complementary 188 directions, and the mean of 20 random 4D subspaces.” Gaussian QR subspaces are not all other four-axis subsets. | misleading wording |
| 7. §1 finding 1 | “simultaneous 97.5% intervals” | **Revised.** Marginal 97.5% intervals, Bonferroni targeting ≥95% family coverage, not 97.5% joint. Bootstrap coverage is nominal. | misleading wording |
| 8. §1 finding 2; §3.2 | Euclidean correction removes “only” common error, which “barely affects the choice”; ranking “unchanged” | Small centered changes with intervals spanning zero, not proof of no change. Mean rank correlations barely change **but A and B pick different candidates on 486/600 and 424/600 tasks**. This does not isolate the shift alone. Say “mainly reduces common error and changes mean rank correlation little.” | misleading wording |
| 9. §1 finding 4; §3.4 | “a better first decision”; approaches well but finishes badly | Say “lower **mean normalized remaining-path regret** on the first decision.” More than half tie on each checkpoint. Coverage denominators differ by policy; retain the noncausal caveat. No isolation of fast directions near the goal. | misleading wording |
| 10. §2, Appendix A | Six decisions and [175,250) broadly describe Studies 1–2 | **Partly revised.** Study 1 near was [25,75), **two** 25-step decisions. State “far tasks” in Appendix A and note redraw of starts with no eligible goal in 51,200 proposals. Near/far also changes budget. | minor |
| 11. §2, costs | Four directions carry 92.1% and 95.1% on the two checkpoints | Correct **for Study 3 O**. Study 2 fits give 91.58% and 95.27%. Label the fit, not an intrinsic checkpoint constant. | minor |
| 12. §3.1 and further checks | “no interaction” near; “absent below about 100 pixels” | Near −0.33 pp [−6.2,5.5]; first three 150-step bands −7, −6, 0. Say “no clear positive interaction in these samples,” not equivalence to zero. | misleading wording |
| 13. §3.1, floor | “A floor effect does not explain the result” | 3074 baseline 43.67% and positive log-odds interactions argue against a **pure** floor artifact. Say “unlikely to be solely a floor effect.” | misleading wording |
| 14. §3.1, Study 3 O | 3074 “now also helps” under Euclidean cost | Already +12.50 pp in Study 2, then +19.67 pp. Say “helps more under Euclidean cost than in Study 2.” Different sampling, tasks and fits preclude attribution. | misleading wording |
| 15. §3.2, saturation | Euclidean cost misleads “because” it saturates | Negative rank correlations on 3073/74 and a binned curve on 3072 are consistent with, not a test of, this cause. Say “one possible explanation is saturation.” | misleading wording |
| 16. §3.3, encoder | A coordinate probe “keeps” R² ≈.95/.99 | Probes **refitted on L**, not generalization of the original probe. O-trained probes score .863/.982 there. Say “a probe trained and tested on separate grid subsets of the new layout obtains …”. | misleading wording |
| 17. §3.3, refits | Both “does not help further”; source effects mix with noise “of this size” | L both-minus-correction −2.00 [−5.0,1.0] and −10.17 [−14.3,−6.0] pp. Say “no observed additional gain on L.” Three draws on **3072, 80 tasks** illustrate variability, not its magnitude on other models/maps. | misleading wording |
| 18. §3.3, calibration | Original D 28.7% | 23/80 = 28.75%; use 28.8% or print the count. Avoid binary-float rounding at half-ties; 159/240 = 66.25% likewise. | minor |
| 19. Further checks, Appendix C | Checks on 3072 “were not pre-specified” | Several were **prospectively specified as exploratory** in [the addendum](<../../night/EXPLORATORY.md>) and [spectral design](<../../night/spectral/DESIGN.md>); not primary ≠ not specified. Appendix also covers 3073/74. Distinguish post-hoc new draws. | misleading wording |
| 20. Further checks, calibration | Success grows with calibration count | Trend, not monotone: mean D 12.92% at 16 pairs, 9.17% at 32. Say “generally increases, especially at larger sample sizes.” Points within a repeat use nested prefixes. | minor |
| 21. Appendix C, Table 7 | Truncation “is as good as” full correction | **Revised.** 45 vs 47, 62 vs 58, 116 vs 116 out of 128, no equivalence test. Identical policies only if the cost is already truncated and the only difference is correction of unused outputs. | misleading wording |
| 22. §5, Appendix A/C | Study 2 band violation only; “at most 0.2 pp” | Study 1 far has **two** below 175, Study 2 one, distance sweep one wrong band. Largest Study 2 shift 0.2098 pp; say “about 0.2 pp” or “<0.21 pp.” Keep original rows in main analysis. | minor |
| 23. §6 / AI | Build regenerates everything from per-episode files; “every number generated by script” | It assembles stored summaries, intervals and diagnostics **and checks 111 selected estimates**. Several inputs need caches, grids or separate scripts; literature values and prose constants are not all generated. Distinguish validation from regeneration. | misleading wording |
| 24. §6 / AI | Reports **and changes made in response** are in the repository | Reviews existed, but no response log at inspection; paper tree ignored by this checkout and not tracked. Verify release manifest, include responses or narrow statement. | misleading wording |
| 25. Appendix D | 192→4 regression “not a cheaper estimator in any statistical sense” | Linearity proves identical four fitted outputs at fixed design, targets, basis and penalty. No general cost or sample-efficiency bound. Replace with “fitting only these outputs gives the same predictions as projecting the full ridge fit.” | misleading wording |
| 26. §5, scope | “All positive results” on SADL | Positive **interactions** in the main comparison, not all gains: LeWM improves under both costs. Retain the scaler caveat in the abstract too. | minor |
| 27. §2 and Figure 1 | Table 1 and Figure 1 “give the four success rates”; best-vs-baseline reported separately | Figure 1 shows changes, not levels. D is not necessarily best (on L 3074, A wins). Say “Table 1 gives rates and Figure 1 contrasts; D−A is the joint change, not a selected maximum.” | minor |

## Checked-correct results

**Method.** No import or reuse of the paper builder or repository statistics routines. Single-threaded independent array arithmetic on saved tasks, trajectories, forecasts and fits; no model, GPU or MPS execution. A/B = raw/corrected Euclidean, C/D = raw/corrected slow-feature; O fits for zero-shot transfer. Form signed **task-level** differences, I = D−C−B+A, before averaging. Resample n task indices with replacement retaining all arms together and take empirical percentiles. PCG64 seed 77717, 50,000 draws per main dataset; independent 20,000+ draws for exploratory and diagnostic checks. Intervals below are mine, not transcriptions. Bootstrap discreteness within 0.7 pp is not flagged. Average 20 random outcomes within task first; never pool model seeds or subspaces as independent tasks.

### Pilot, Study 1, Table 1 and Figure 1

- Pilot centered ridge by augmented least squares, first 512 of 640: held-out MSE .540253 → .398279 (−26.28%). On 512 episodes 242 → 235 successes (47.27 → 45.90%, −1.37 pp, paired 95% [−4.69,1.76]). No demonstrated planning gain.
- I checked both Study 1 hit arrays, coordinate alignment across Study 2 files and Study 3 map/model alignment. Recomputed strict hits from all six Study 2 trajectory stages matched every arm. All Study 3 final cache hits matched paired CSVs (38 O, 9 U, 9 L arms per model). This verifies the saved records, not fresh neural inference.

All n=600. Divide counts by 6 for percentages. Changes and intervals in pp; **97.5%** for the starred rows, descriptive 95% otherwise.

| Study/model | A/B/C/D successes | B−A | D−C | C−A | D−A | I [interval] |
|---|---|---:|---:|---:|---:|---|
| 1 near 3072 | 500/499/448/445 | −0.17 | −0.50 | −8.67 | −9.17 | −0.33 [−6.17,5.50] |
| 1 far 3072 | 102/97/76/226 | −0.83 | +25.00 | −4.33 | +20.67 | +25.83 [20.50,31.17] |
| 2 3072 | 108/77/74/197 | −5.17 | +20.50 | −5.67 | +14.83 | +25.67 [20.50,30.67] |
| 2 3073* | 96/116/86/234 | +3.33 | +24.67 | −1.67 | +23.00 | +21.33 [15.00,27.67] |
| 2 3074* | 262/337/314/538 | +12.50 | +37.33 | +8.67 | +46.00 | +24.83 [17.00,32.67] |
| 2 LeWM proxy | 109/275/398/469 | +27.67 | +11.83 | +48.17 | +60.00 | −15.83 [−22.17,−9.50] |
| 3 O 3073 | 84/123/79/250 | +6.50 | +28.50 | −0.83 | +27.67 | +22.00 [16.17,27.67] |
| 3 O 3074 | 233/351/287/460 | +19.67 | +28.83 | +9.00 | +37.83 | +9.17 [2.00,16.33] |

- Study 2 paired wins/losses B vs A = 75/55 and 176/101; D vs C = 181/33 and 240/16. Both primary lower endpoints exceed zero; D−A and D−C positive. Planned equal-weight mean I maintaining model pairs by task +23.08 [18.58,27.50] pp. Worth reporting or linking as secondary.
- Half-count marginal log-odds interactions log((hits+.5)/(600−hits+.5)) combined as D−C−B+A give +1.108 [0.766,1.460] and +1.559 [1.219,1.918]; uncorrected +1.111 and +1.565. Post hoc, not conditional odds ratios.
- Opposite sign on the other release is real in these rows. The [loader](<../../night/src/trial.py#L29-L32>) uses zero mean and SD of the first 512 generated action sequences, not verified original normalization. This is a proxy comparison.

### Table 2, rank and error diagnostics

I used saved forecasts and realized endpoint latents for 600×64 first candidates per model. Divide error vectors by √192 for Euclidean or project with the weighted basis for slow-feature. Split squared norm of the candidate mean from mean squared norm about that mean; bootstrap tasks, not candidates. Cells and zero-inclusion marks reproduce. Relative changes (%) and mean within-task correlations:

| Model | Euclidean common / centered | Slow common / centered | Spearman A / B / C / D | Held-out Euclidean / slow, % |
|---|---|---|---|---|
| 3072 | −52.92 / +0.24 | −49.94 / −23.11 | −.053 / −.077 / .149 / .389 | −11.31 / −42.53 |
| 3073 | −60.85 / +1.38 | −70.64 / −55.19 | −.276 / −.265 / .073 / .424 | −1.30 / −58.14 |
| 3074 | −57.84 / −0.32 | −87.52 / −77.25 | −.254 / −.248 / .433 / .605 | −3.11 / −81.50 |
| LeWM proxy | −62.60 / +101.53 | −78.95 / +117.58 | −.084 / −.122 / .432 / .353 | +133.00 / +98.71 |

- Example common/centered pairs 3073: Euclidean .04559/.39849 → .01785/.40397; slow .36296/1.21803 → .10656/.54583. 3074: .02980/.27182 → .01256/.27097 and .23225/.90740 → .02898/.20644. Only SADL Euclidean centered changes have intervals including zero. Held-out numbers use the last 128 of 640.
- The 3072 saturation values 55 and 265 px are first **10-pixel bin centers** reaching 90% of the maximum binned mean. On 128 tasks shift-only / none / action-relative-only / full slow successes = 11 / 12 / 41 / 47. Descriptive evidence, not mechanism proof.

### Study 3: Table 4, all 12 locked tests

One-sided lower percentile **0.416667%** (probability .05/12). Strictly exceed 0, except top4−D must strictly exceed −5 pp. Brackets are ordinary **95%** descriptions, not the basis for decisions.

| Test | Model | Estimate [95%], pp | Adjusted lower, pp | Decision |
|---|---:|---|---:|---|
| U, I | 3073 | +22.50 [17.33,27.67] | +15.50 | met |
| U, I | 3074 | +14.17 [7.00,21.33] | +4.67 | met |
| L, I | 3073 | −1.00 [−3.00,1.00] | −3.67 | indeterminate |
| L, I | 3074 | +5.50 [2.50,8.50] | +1.50 | met |
| O, top4−D | 3073 | −3.33 [−8.33,1.67] | −10.17 | indeterminate |
| O, top4−D | 3074 | −18.83 [−23.50,−14.17] | −25.17 | indeterminate |
| O, top4−C | 3073 | +25.17 [20.67,29.83] | +19.00 | met |
| O, top4−C | 3074 | +10.00 [5.17,15.00] | +3.33 | met |
| O, top4−rest | 3073 | +22.67 [17.83,27.50] | +16.17 | met |
| O, top4−rest | 3074 | +21.00 [15.67,26.33] | +13.67 | met |
| O, top4−random mean | 3073 | +22.94 [18.81,27.14] | +17.33 | met |
| O, top4−random mean | 3074 | +12.55 [8.73,16.40] | +7.34 | met |

“Not met” is acceptable as insufficient lower bound, not proof of the opposite. No locked reverse inferiority test. “Persists” for the small shift means **still positive**, not unchanged in magnitude. On L 3074 B−A = −4.0, D−C = +1.5; hence I = +5.5 despite D−A = −5.0. Correct distinction between interaction and utility.

**Power.** For paired binary differences with discordance q and mean δ, variance is q−δ². At δ=0, power ≈ Φ(.05/√(q/600) − Φ⁻¹(1−.05/12)). At q=.05/.10/.20/.30 this is 99.77/89.15/54.00/34.38%. At 244/600 and 223/600 it is **23.65/26.46%**. Original [power output](<../../night/transfer/power.csv>) used observed bootstrap SE .026071/.023596, yielding 23.56/30.18% (see [producer](<../../night/transfer/stats_transfer.py#L95-L100>)). Later [paper calculation](<../code/build.py#L175-L176>) correctly uses q at zero gap. This is sensitivity analysis, not the probability that a conclusion is true.

### Tables 5–6, Figures 2–3 and Appendix B

Rates in %, D refit columns **correction only / basis only / both**. Shifts from y=49 are 11 and 126 px.

| Model/map | A/B/C/D with O fits | D with refits |
|---|---|---|
| 3073 U | 11.17 / 15.00 / 10.33 / 36.67 | 44.83 / 29.67 / 54.50 |
| 3073 L | 1.33 / 3.83 / 0.33 / 1.83 | 25.83 / 9.50 / 23.83 |
| 3074 U | 38.50 / 48.33 / 45.33 / 69.33 | 72.83 / 66.50 / 71.17 |
| 3074 L | 8.33 / 4.33 / 1.83 / 3.33 | 45.67 / 13.17 / 35.50 |

- L local Euclidean B = 125/600 and 169/600. Both-minus-correction-only intervals on U [5.0,14.33] and [−5.17,1.83] pp; L in row 17 above. Reverse transfer to O of both U/L vs native D: 3073 +17.83 [12.67,23.17] / −26.83 [−31.17,−22.50]; 3074 −3.00 [−7.83,1.83] / −48.33 [−53.00,−43.67]. Table 6 mixed arms agree too.
- O top4 / rest / top8 / top16: 3073 38.33 / 15.67 / 38.83 / 39.50%; 3074 57.83 / 36.83 / 57.33 / 65.67%. Random mean (min–max across 20 subspaces) 15.39 (11.17–19.67) and 45.28 (37.83–56.50)%. Random subspaces average 1.704% / 1.663% of weight vs top4 92.086% / 95.115%; D first-decision score shares are different quantities, 96.19% / 98.31%. The comparison does not isolate slowness from weight.
- Independently generated O proposals, stepped the 25-step paths arithmetically and computed exact geodesics. All six first picks per task agreed with online caches; (distance−minimum)/(maximum−minimum) agreed with [task regrets](<../data/firststep_tasks.csv>) to 0.0000005. C / D / rest / top4 means .711 / .496 / .756 / .401 and .400 / .333 / .600 / .286. Top4−D −.095 [−.117,−.074] and −.047 [−.065,−.030]. Better/worse/tied **185/72/343** and **152/82/366**. Mean remaining path also decreases (185.44 → 169.74, 157.16 → 149.22 px).
- Coverage is an OR over active stages for **any offered candidate** entering radius 16 at steps 1–25, not all feasible paths or a common set of visited states. Top4 vs D conversions: 230/401 = 57.36% vs 250/314 = 79.62%; 347/532 = 65.23% vs 460/499 = 92.18%. Denominators rebuilt from stage flags; numerator is episode success.
- From saved [encoder probe](<../../night/transfer/encoder.py>) inputs: local L R² .9531/.9934 vs O-trained .8629/.9820. O-basis distance vs path rank correlation on O .9486/.9558; U .9112/.9426; L .5482/.6486. The coordinate probe is diagnostic, not part of the policy.

### Appendix C, Table 7, Figure 4 and Appendix D

- Distance sweep, 100 per nominal band starting at 25 px: I = −7, −6, 0, 19, 17, 24, 45, 33, 27 pp. Straight counts 100, 94, 86, 65, 38, 19, 2, 0, 0. Detour I +30.04 [23.99,36.09] pp on 496 vs direct +0.74 [−3.71,5.20] on 404. Distance and visibility are confounded as stated.
- Calibration size 8,16,…,1024, three nested series, same 80 tasks. Average D percentages 11.25, 12.92, 9.17, 14.17, 19.17, 34.17, 47.50, 66.25; B 8.33, 10.83, 8.75, 10.83, 10.00, 14.17, 13.75, 20.00; raw A/C 18.75/10.00. D at 512: 38, 40, 36 successes vs 23 original. Task intervals do not cover the population of calibration draws.
- Fixed 256 vs 4×64 CEM, n=144: I +13.89 [4.86,22.92] vs +41.67 [31.25,52.78]; D−A +17.36 vs +15.28. Fixed 32/128, n=120: +42.50/+27.50. Positive interaction at these budgets, not validation of standard CEM. Post-hoc replacement calibration, n=120: I 3073 +19.17 → +28.33, B−A +5.83 → −8.33; I 3074 +35.83 → +35.00.
- Summed **all 138 numeric cells** of Table 7 from the 128-row spectral files per model. No discrepancies. β=0 reduces full-correction success on all three, β=1 mixed, tested 1.5 through 3 improve all. At β=2, truncated corrected minus full differences −1.56 [−6.25,2.34], +3.13 [−3.13,9.38], 0 [about −3.9,4.7] pp. Study 2 subset, not new confirmatory data.
- The quadratic expansion, invertible-W goal shift, cross term and partial projection follow by substitution. Projection is idempotent, generally oblique in original coordinates. Independent augmented least squares verifies the [direct four-output check](<../../night/transfer/fresh.py#L20-L22>): centering in stored FP32 before solving in double gives max difference ≤2.441×10⁻⁵ across O/U/L first candidates, no first-pick changes. Centering in double instead can reach 2.63×10⁻⁵; the tolerance is implementation-specific.

### Geometry, plans and provenance

- Independent shortest paths on start, goal and four channel corners, rejecting segments through solid wall (x=100…124, channel y=center±15.75). Study 1 straight counts near/far 585/10. Far zero-based rows 344 and 452 are 167.06 and 164.25 px. Study 2 has 14 straight; row 278 is 172.08. Removing it gives I 25.876%, 21.536%, 24.875% on 3072–74; neither confirmation depends on it. Distance row 769 is 191.38, not 200–225. All Study 3 pairs in band. O/U/L means 206.525/209.758/208.249, detours 593/592/598. [Study 1](<../../final/factor.py#L5-L26>) and [Study 2](<../../night/src/trial.py#L7-L16>) sample the goal conditional on the start; [Study 3](<../../night/transfer/maps.py>) rejects whole pairs.
- [Study 2 lock](<../../night/LOCK.md>) `36eba9f` (03:30:35 +05) precedes summary `b42d29b` (04:13:04) and paired results `fcba075` (04:38:42). [Study 3 lock](<../../night/transfer/LOCK.md>) `6468ea7` (05:08:50) precedes paired results `05d43cf` (06:04:23). Both files unchanged. Primary families, signs, sample sizes, paired estimands, bootstrap levels, margins and thresholds match. No evidence of switching primary tests or post-outcome exclusions. Say **private plans committed before the recorded results**, not externally timestamped preregistrations or independent proof that no outcome existed. Study 1 timing cannot be established by these commits.
- Common actions indexed by task and stage. Default generation adds a base Gaussian, five Gaussian blocks repeated five times (scale .85) and step noise (.22), clipped to [−1,1]. First argmin, terminal score, hit at any executed step; 512 calibration pairs, 1,000×20 basis observations and 19,000 five-step differences. Common random inputs do not make fits independent. “No training” should refer to **the world model**; ridge and basis are fitted.
- [Study 2 log](<../../night/LOG.md>) records two pre-evaluation redraws per rule, resumptions, a smooth stress test after seeing 3073 and separate new calibration after main analysis. [Study 3 log](<../../night/transfer/LOG.md>) records invalid reset at 512001, discarded calibration, border fix `5093d88`, fallback seed offset and static rendering. [Transfer notes](<../../night/transfer/README.md#L12>) distinguish the changed hashed exploratory script from reuse of one renderer per map in the main implementation. Specify reuse was checked on probes/reference trajectories, not all possible states; the lock mentions per-task environment seeds. No evidence this changed a primary comparison. First-stage diagnostics planned broadly; specific regret intervals, logit checks and extra both-minus-R contrasts not locked primary tests.
- **Figures at 110 dpi.** All four inspected visually against tables; verified inspected PNGs pixel-identical to in-memory 110 dpi renders of figure PDFs. [Forest](<../fig/forest.pdf>) 873×358: 11 rows, negative I only LeWM and L 3073; bars ordinary 95%, not adjusted. [Transfer](<../fig/transfer.pdf>) 596×286: layouts and five bars per comparison agree with source arms. [Partial](<../fig/partial.pdf>) 627×260: groups in correct order, regret lower is better. [Extras](<../fig/extras.pdf>) 649×258: nonmonotonic size curve and distance changes agree, whiskers in b/c, not a. No reversal or axis error found.

## What could not be verified

- Table 3 “this note” matches the code. External rows, cited percentages, releases, novelty/priority and two rounds of arXiv/Crossref verification are not established by local episode data. This is not an independent literature audit. No fresh model execution, weight provenance check, resource benchmark or paid-compute history audit.
- The [builder](<../code/build.py#L52-L111>) reads stored estimates and intervals, then checks 20 + 2×41 + 9 = 111 points. I inspected dependencies without running it or borrowing statistical routines. Local caches and stored grid curves permit diagnostic checks but cannot establish clean-checkout reproducibility. Preserve the inputs or identify what needs weights.
- **AI disclosure:** the local archive author, timestamps, scripts, plans, notes and review texts support a documented work sequence. They do not authenticate human versus agent contributions, the GPT-6.3-Astra, Claude Opus 5.5 or `claude-fable-5-2` assignments, prompts, authorship or who made decisions. Treat these as the author's account. The three pre-existing review files were two reviews and a task brief; they do not themselves document all responses. No configured remote or tracked paper tree established what readers will receive. Verify the public bundle before asserting availability.

**Severity counts (27 rows including identified revisions): 2 wrong number; 18 misleading wording; 7 minor.**

**Verdict: yes after the listed corrections.**

# TwoRoom mechanism checks · v1.1.0

Exploratory follow-up, 22 December 2026. The same 600 new tasks were used across models and across the two fresh runs; they are **not** independent replications of one another. SADL 3072/3073/3074 are training seeds, not different architectures. `lewm` is another release with approximate action scaling. All runs here use the original map.

## Verify from a clean checkout

Run from the repository root, with Python 3.11 and NumPy (tested with 2.2.6). No model files, network, PyTorch, simulator installation or private caches are needed. Use normal Python, not `-O`. The verifier uses a temporary directory inside `mechanism/` and does not replace the reference tables.

```sh
# Optional in a clean environment: python -m pip install numpy==2.2.6
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python mechanism/verify.py
```

Expected last lines: `estimates.csv 634 rows OK` and `factor_estimates.csv 96 rows OK`. This checks per-task outcomes exactly and table keys, denominators, point estimates and intervals to 0.00101 absolute tolerance (one last reported decimal unit for the rounded table, allowing for floating-point reductions). For separate CSV regeneration, **overwriting** the two tables in a disposable checkout:

```sh
python mechanism/stats.py          # includes replay; writes replay*.npz and estimates.csv
python mechanism/factor_stats.py   # writes factor_estimates.csv
```

`python mechanism/replay.py` runs only the Study 2/3 replay. It regenerates all 64 candidate paths at each live state, not just the selected one. `verify.py` additionally replays selected actions for both fresh experiments, checks all 7,200 shared binary outcomes across those runs, and checks the four unswitched Study 2 baselines against published task rows. It **does not** recompute neural scores or independently verify the selection of an argmin. For the original Study 2 switch and refit interventions, only paired outcomes, not action logs, were retained. Those contrasts and intervals are independently computable from the supplied CSVs, but reproducing their trajectories needs inference.

## Inputs and reconstruction

- [choices.npz](choices.npz) contains integer indices (0–63; −1 for inactive states) and the fresh task coordinates only. Load with `numpy.load(..., allow_pickle=False)`. No forecasts, images, fitted arrays or weights. `s2_MODEL` has axes block × task × source policy × scoring policy (6 × 600 × 4 × 4, A–D); its diagonal gives the actual choices. `s3_MODEL` has only the actual choices (6 × 600 × 4, A/BO/CO/DOO). `fresh_MODEL` and `factor_MODEL` have 8 source arms in CSV order and respectively 6 and 8 scoring policies in alphabetical order. `xy` has shape (600, 2, 2), start then goal, x then y.
- Study 2 uses [paired CSVs](../night/paired/) with coordinates and success flags. Study 3 uses [tasks.csv](../night/transfer/tasks.csv), map O, and `night/transfer/paired{3073,3074}O.csv`. [geo_check.py](../night/audit/geo_check.py) supplies the obstacle-aware endpoint distance. The NumPy implementation mirrors [control.actions](../control.py) and [maps.step](../night/transfer/maps.py). Candidate seeds are 126000+t, 510100+t and 841100+t for Study 2, Study 3 and fresh respectively, t=0…5. A hit requires distance strictly below 16 pixels on any of 150 steps. Crossings count through the first hit, not after it.
- `switchMODEL.csv` follows the Study 2 task order. `freshMODEL.csv` and `factor/freshMODEL.csv` follow the new draw order ([maps.tasks](../night/transfer/maps.py), seed 841000, geodesic in [175, 250) pixels). Each row is a task; summing a column gives the success count. Models 3073 and 3074 have both fresh files; 3072 and `lewm` have only the factorial run. Study 2 fits were reused on fresh tasks.

## Policy key and estimands

| Forecast | Euclidean distance | Slow-feature distance |
|---|---|---|
| Raw p | A | C |
| Affine-corrected q | B | D |
| Common shift only, p + m | G | E |
| Deviations only, q − m | H | F |

Here m is the mean of q − p over the 64 candidates **at that state**. It is not a global bias or a component of observed prediction error. A common shift can change rankings relative to a fixed goal. Two-letter labels indicate the policy before and after the first change of side relative to the start (x < 112 vs x ≥ 112). The switch takes effect at the next 25-step decision boundary, up to 24 steps later, and is never reversed. It uses coordinates for diagnosis, not an image-only policy. `B1/D1` and `B2/D2` substitute the alternate Study 2 and Study 3 O affine fits, respectively, retaining the original distance transform.

[estimates.csv](estimates.csv): rates are percentages, differences are percentage points, except `first` in pixels. `crossed`, `available` (ever had a candidate that hit) and `hit` count opposite-side events divided by **all 600** tasks. To recover raw counts multiply the reported percentage by six and round. The opposite-side subsets have 588 and 594 tasks in Studies 2 and 3. Study 2 state-level rows use only opposite-side tasks: `first_A` is remaining geodesic at block one's endpoint, not a minimum; `cross_A` is crossing selection before passage given at least one crossing candidate; `finish_A` is hit selection after passage given at least one hit candidate. The suffix identifies the policy supplying states. Denominators are eligible states, resampled in task clusters. These are local comparisons, not episode success probabilities. `before` and `after` average the two switch orders and sum to D−C by construction, not as a unique causal allocation.

[factor_estimates.csv](factor_estimates.csv): `overall` = (D−C)−(B−A). Adding deviations first gives (F−C)−(H−A), followed by (D−F)−(B−H). Adding shifts first gives (E−C)−(G−A), followed by (D−E)−(B−G). Both orders telescope to `overall`; attribution is order-dependent. `nonadditive_slow` = D−F−E+C and `nonadditive_euclid` = B−H−G+A. All intervals are descriptive percentile intervals from 10,000 paired task resamples, without multiplicity correction or training-seed uncertainty. Seeds 22012026 and 841199 differ between tables, so shared intervals need not match exactly.

Original internal notes in Russian, preserved in chronological order: [initial replay plan](PASSPORT.md), [fresh predictions after replay](FRESH.md), [factorial control after fresh outcomes](CONTROL.md). These were not public preregistrations. The initial note describes internal use at the time; the follow-up was subsequently included in v1.1.0.

## Optional inference path (not a clean-checkout command)

Use a separate checkout. Follow the [Study 2](../night/README.md) and [Study 3](../night/transfer/README.md) setup first. External model/environment dependencies and local inference logs are not supplied here. Specifically, the scripts expect `night/runs/MODEL/{fit,s0,…,s5}.npz`, `night/runs/newMODEL/fit.npz` for the two main models and `night/transfer/cache/MODELO_{fit,0,…,5}.npz` for those models (`MODEL` is a placeholder; O denotes the original layout). The fresh duplicate check uses 3073's Study 3 task coordinates, shared across models. The original runs used PyTorch 2.7.1 on MPS. Hardware and batching can change close rankings. Run one job at a time; fresh stage files are resumed if present. Start without `freshMODEL_t.npz` in either output folder. This sequence replaces outcome CSVs and the compact archive; keep the release copy separate for comparison.

```sh
set -e
export PYTHONPATH=.:final:night/src:night/transfer:night/audit
for n in 3073 3074; do
  python mechanism/switch.py "$n"
  python mechanism/fresh.py "$n"
  python mechanism/check.py "$n"
done
for n in 3073 3074 3072 lewm; do
  python mechanism/factor.py "$n"
  PYTHONPATH=mechanism:$PYTHONPATH python -c 'import check,sys; check.out /= "factor"; check.check(sys.argv[1])' "$n"
done
python mechanism/export_choices.py
python mechanism/verify.py
```

[check.py](check.py) uses the reference simulator on fresh logged selections. [independent.py](independent.py) is an optional historical Study 2 path audit, not the table generator: it also inspects a stricter room-exit rule and may count crossings later in the final block after a hit. Use [replay.py](replay.py) for the reported first-hit convention.

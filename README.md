# When Does Forecast Correction Help Planning? Evidence from Frozen JEPA World Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25445356.svg)](https://doi.org/10.5281/zenodo.25445356)

**Alexander Panin** · [ORCID 0009-0003-3750-5870](https://orcid.org/0009-0003-3750-5870) · Technical research note · Not externally peer reviewed

[English PDF](https://github.com/panin1990/forecast-correction-planning/releases/download/v1.0.0/Forecast-correction-note.pdf) · [Объяснение на русском (PDF)](https://github.com/panin1990/forecast-correction-planning/releases/download/v1.0.0/Forecast-correction-explained-ru.pdf) · [Русский текст](paper/explain-ru.md)

**Does a more accurate forecast help a planner reach its goal?** We held each world model fixed and tested the same affine forecast correction under two ways of scoring distance to the goal. On the original TwoRoom layout, the gain in success was larger under slow-feature scoring on all three tested SADL LeWorldModel checkpoints.

### Primary results · Study 2

Change in success after correction, in percentage points (pp), on the same 600 far-goal tasks:

| SADL checkpoint | Euclidean gain | Slow-feature gain | Difference in gains | 97.5% CI for difference |
|---|---:|---:|---:|---:|
| 3073 | +3.3 | +24.7 | **+21.3** | +15.0 to +27.7 |
| 3074 | +12.5 | +37.3 | **+24.8** | +17.0 to +32.8 |

Differences are computed before rounding. Paired bootstrap intervals resample tasks, holding each fitted map and checkpoint fixed. The two intervals use a Bonferroni adjustment for 95% joint coverage.

![Effects of correction under both costs and their difference across studies, layouts and checkpoints](paper/fig/forest.png)

Euclidean gains varied across checkpoints and studies. On checkpoint 3074 the gain was +12.5 pp in Study 2 and +19.7 pp in Study 3 on the original layout. The ordering reversed on a checkpoint from another release tested with approximate action scaling. After a large door shift, success remained low without refitting. The study did not establish that correcting only four directions could replace the full correction.

[LaTeX](paper/main.tex) · [Bibliography](paper/refs.bib) · [AI review reports and response](paper/reviews/)

### One recorded task, four planners

![Four recorded paths: only the corrected variants reach the green goal region on this task](paper/fig/trajectories.gif)

Study 1, checkpoint 3072, [far-goal task index 17](final/geometry/far.npz) (zero-based). The animation advances two recorded steps per frame and stops each trace at first success or the time limit. The shaded barrier marks the excluded region for the agent’s centre. This example was selected to show both corrected planners reaching the goal; it is not an estimate of average performance.

## Rebuild the numbers, tables and figures (no weights, no GPU)

```bash
python -m venv paper/.venv && paper/.venv/bin/pip install numpy==2.2.6 matplotlib
PY=paper/.venv/bin/python bash paper/build.sh        # needs tectonic for the PDF step
```

`paper/code/build.py` reads the per-episode outcome files, recomputes the point estimates, compares them with the stored summaries
and writes `paper/numbers.tex`, `paper/tables/*.tex` and `paper/fig/*.pdf`. `paper/code/firststep.py`, which produced
`paper/data/firststep*.csv`, is the one script here that needs the cached forecasts of a full run. Two older scripts re-derive the bootstrap tables of the
confirmatory studies from the per-episode files: `python night/src/portable.py` (Study 2) and `python night/transfer/from_csv.py`
(Study 3; needs scipy).

## Where things are

| Path | Content |
|---|---|
| `paper/` | the note, its build script, generated tables and figures, reviews |
| `night/LOCK.md`, `night/transfer/LOCK.md` | analysis plans of Study 2 and Study 3, committed before their outcomes (commits `36eba9f`, `6468ea7`) |
| `night/paired/*.csv` | per-episode outcomes of Study 2 and of the exploratory checks |
| `night/transfer/paired*.csv`, `contrasts.csv` | per-episode outcomes and all contrasts of Study 3 |
| `final/` | Study 1 (exploratory) and the earlier diagnostic experiment |
| `night/src`, `night/transfer`, `night/spectral`, `night/cem`, `night/abl` | experiment code |
| `control.py`, `model.py`, `sadl_model.py`, `env*.py` | planner helpers, inference ports of the models, the environment |

Names used in the data files: `A` raw forecast + Euclidean cost, `B` corrected + Euclidean, `C` raw + slow-feature,
`D` corrected + slow-feature. In Study 3, `Dxy` means the correction was fitted on layout `x` and the slow-feature basis on layout
`y`, with `O` the original layout, `U` the door moved 11 px and `L` the door moved 126 px.

## Rerunning the experiments

The model weights are not in this repository. They are public: the SADL checkpoints at
[DavidSunok/SADL](https://huggingface.co/DavidSunok/SADL) (revision `d44b6a05`) and the original LeWorldModel checkpoint at
[quentinll/lewm-tworooms](https://huggingface.co/quentinll/lewm-tworooms); SHA-256 digests are in `night/models.sha256`.
`night/README.md` and `night/transfer/README.md` (in Russian) describe the full runs. They were made on an Apple M1 Pro laptop with
PyTorch 2.7.1 (MPS); exact package versions are in `baseline/requirements.txt`.

## About the working files

The experiments were run as a private study and the working documents under `final/` and `night/` (plans and internal reports,
several of them in Russian and marked "private" or "not a publication") are kept unchanged so that the commit history shows what was
planned before which results. The note in `paper/` is the only text written for readers.

## How this work was made

Most of the work was done by AI agents under the author's direction; see the "Use of AI and author contributions" section of the note.

## Licence

Code: MIT ([LICENSE](LICENSE)). Original text and figures of the note and Russian explanation: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party code included in this repository is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

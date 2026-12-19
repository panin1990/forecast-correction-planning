# When Does Forecast Correction Help Planning?

Code, data and text for the technical note
**"When Does Forecast Correction Help Planning? Evidence from Frozen JEPA World Models"** (Alexander Panin, December 2026).

- Note (PDF): [paper/main.pdf](paper/main.pdf)
- LaTeX and BibTeX sources: [paper/main.tex](paper/main.tex), [paper/refs.bib](paper/refs.bib)
- Referee reports and the response to them: [paper/reviews/](paper/reviews/)
- Plain-language explanation in Russian: [paper/explain-ru.md](paper/explain-ru.md)

## What the note shows

A frozen latent world model plans by scoring predicted outcomes against a goal. We fit a small affine map that moves the model's
forecasts towards the embeddings of the frames that were actually reached, and ask whether this helps planning. On three released
SADL LeWorldModel checkpoints in the TwoRoom task with far goals, it depends on the planning cost: the correction helps a little or
not at all under the Euclidean cost and a lot under a slow-feature cost. The difference was confirmed on two checkpoints under an
analysis plan committed before the data. It has clear limits, which the note reports: a checkpoint from another release shows the
opposite ordering, transfer to a layout with the door far away fails without refitting, and correcting four directions does not
replace the full correction. No new method is proposed.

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

The experiments were run as a private study and the working documents under `final/` and `night/` (plans, logs, internal reports,
several of them in Russian and marked "private" or "not a publication") are kept unchanged so that the commit history shows what was
planned before which results. The note in `paper/` is the only text written for readers.

## How this work was made

Most of the work was done by AI agents under the author's direction; see the "Use of AI" section of the note.

## Licence

Code: MIT ([LICENSE](LICENSE)). Text and figures of the note: CC BY 4.0. Third-party code included in this repository is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

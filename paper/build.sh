#!/bin/bash
# Rebuild numbers, tables, figures and the PDF. Run from the repository root: bash paper/build.sh
set -eu
PY=${PY:-paper/.venv/bin/python}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/paper/.mpl}
"$PY" paper/code/build.py
cd paper && tectonic -Z continue-on-errors main.tex 2>&1 | grep -E "^(error|warning|!)|Undefined|undefined|Overfull|Writing" || true

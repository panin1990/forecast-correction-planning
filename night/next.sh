#!/bin/bash
set -eu
P=${P:-../../../.pilot-env/bin/python}
export PYTHONPATH=.:final:night/src:night/abl
"$P" -u night/src/independent.py
"$P" -u night/src/extra.py k32 k128 short smooth swap flip distance swapfit
"$P" -u night/src/explain.py
"$P" -u night/src/extra.py ablate size

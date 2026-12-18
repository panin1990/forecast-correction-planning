#!/bin/bash
set -eu
export P=${P:-../../../.pilot-env/bin/python}
export PYTHONPATH=.:final:night/src:night/abl
shasum -a 256 -c final/SHA256.lock final/sfa.sha256 night/models.sha256
mkdir -p night/runs
"$P" -m pytest -q night/src
if [ ! -f night/models/raw/first.npz ]; then "$P" night/models/first.py; fi
"$P" -u night/src/trial.py 3073 3074 3072 lewm
bash night/next.sh

#!/bin/bash
set -eu
export P=${P:-../../../.pilot-env/bin/python}
export PYTHONPATH=.:final:night/src:night/abl:night/cem:night/stats OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c final/SHA256.lock final/sfa.sha256 night/models.sha256
mkdir -p night/runs night/models/raw
if [ ! -f night/models/raw/first.npz ]; then "$P" night/models/first.py; fi
"$P" -m pytest -q night/src night/abl night/cem night/stats
for name in 3073 3074 3072 lewm; do bash night/safe.sh night/src/trial.py "$name";done
for tag in k32 k128 short smooth swap flip distance swapfit size ablate;do bash night/safe.sh night/src/extra.py "$tag";done
bash night/safe.sh night/cem/cem.py
for name in 3073 3074;do bash night/safe.sh night/src/repeat.py "$name";done
for name in 3073 3074 3072 lewm;do bash night/safe.sh night/src/explain.py "$name";done
bash night/safe.sh night/src/explain.py
if [ ! -f night/abl/out/table.csv ];then bash night/safe.sh night/abl/ablate.py;fi
for script in night/stats/stats.py night/audit/check.py night/src/{independent,opportunities,sensitivity,verify_extra,table,charts,example}.py;do "$P" "$script";done
for script in night/audit/candidates.py night/src/{controls,real_ci,export,portable}.py;do "$P" "$script";done

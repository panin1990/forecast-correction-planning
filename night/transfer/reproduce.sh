#!/bin/bash
set -eu
export PYTHONPATH=.:final:night/src:night/transfer:night/audit:night/spectral OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export P=${P:-../../../.pilot-env/bin/python}
mkdir -p night/{transfer,spectral}/cache
case ${1:-tables} in
 transfer) bash night/transfer/run.sh;;
 probes) for n in 3073 3074;do bash night/safe.sh night/transfer/encoder.py "$n";done;;
 live) for n in 3072 3073 3074;do bash night/safe.sh night/spectral/live.py "$n";done;;
 offline) "$P" night/spectral/offline.py; "$P" night/spectral/crosscheck.py;;
 tables) for m in difficulty fit_check stats_transfer fresh replay;do "$P" "night/transfer/$m.py";done;;
 test) "$P" -m pytest -q night/transfer night/spectral;;
 grid) "$P" night/spectral/live_check.py;;
 *) exit 2;;
esac

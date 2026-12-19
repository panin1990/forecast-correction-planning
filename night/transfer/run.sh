#!/bin/bash
set -eu
for h in fitO fitU fitL O U L; do
 for s in 3073 3074;do
   if [[ $h == fit* ]];then path=night/transfer/cache/${s}${h:3}_fit.npz;else path=night/transfer/cache/${s}${h}_5.npz;fi
   if [[ ! -f $path ]];then echo "$s $h $(date)";bash night/safe.sh night/transfer/run_transfer.py "$s" "$h";fi
 done
done
